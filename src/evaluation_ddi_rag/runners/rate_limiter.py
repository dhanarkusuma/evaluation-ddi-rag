from __future__ import annotations

import random
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_TRY_AGAIN_RE = re.compile(
    r"try again in\s+(?:(\d+)\s*m\s*)?([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b",
    re.IGNORECASE,
)
_DURATION_TOKEN_RE = re.compile(
    r"^(?:(\d+)m)?([0-9]+(?:\.[0-9]+)?)(ms|s)$",
    re.IGNORECASE,
)


def estimate_message_tokens(
    messages: Sequence[Mapping[str, str]],
    *,
    completion_reserve: int = 128,
) -> int:
    """Conservatively estimate prompt + completion tokens for proactive TPM pacing."""
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    # Divide by 3 (conservative for clinical/JSON punctuation) + chat framing + reserve
    return max(1, (total_chars // 3) + (8 * len(messages)) + completion_reserve)


_STATUS_CODE_RE = re.compile(
    r"\b(?:error\s+code|status(?:\s+code|_code)?)\s*[:=]\s*(\d{3})\b",
    re.IGNORECASE,
)


def _extract_http_status_code(exc: BaseException) -> int | None:
    """Extract numeric HTTP status code from SDK exceptions or error messages."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
        if isinstance(val, str) and val.strip().isdigit():
            parsed = int(val.strip())
            if 100 <= parsed <= 599:
                return parsed
    m = _STATUS_CODE_RE.search(str(exc))
    if m:
        return int(m.group(1))
    return None


def is_rate_limit_error(exc: BaseException) -> bool:
    """Return True if `exc` represents an HTTP 429 / provider rate-limit error."""
    status = _extract_http_status_code(exc)
    if status == 429:
        return True
    cls_name = exc.__class__.__name__.lower()
    if "ratelimit" in cls_name or "resourceexhausted" in cls_name:
        return True
    msg = str(exc).lower()
    return (
        "error code: 429" in msg
        or "rate limit" in msg
        or "too many requests" in msg
    )


def is_unsupported_response_format_error(exc: BaseException) -> bool:
    """Return True if `exc` is an HTTP 400 rejection caused by unsupported `response_format` / `json_schema`."""
    status = _extract_http_status_code(exc)
    msg = str(exc).lower()
    is_400_like = (
        status == 400
        or "badrequest" in exc.__class__.__name__.lower()
        or "invalid_request_error" in msg
        or "bad request" in msg
    )
    if not is_400_like:
        return False
    format_markers = (
        "response_format",
        "json_object",
        "json_schema",
        "output_config",
        "structured output",
        "cannot handle the requested parameters",
    )
    return any(marker in msg for marker in format_markers)


def is_non_retryable_api_error(exc: BaseException) -> bool:
    """Return True for fatal client/auth/credit/parameter errors that must fail fast without retrying."""
    if is_rate_limit_error(exc) or is_unsupported_response_format_error(exc):
        return False

    status = _extract_http_status_code(exc)
    if status in {400, 401, 402, 403, 404, 422}:
        return True

    cls_name = exc.__class__.__name__.lower()
    if any(
        k in cls_name
        for k in (
            "authenticationerror",
            "permissiondeniederror",
            "notfounderror",
            "badrequesterror",
            "unprocessableentityerror",
        )
    ):
        return True

    msg = str(exc).lower()
    fatal_phrases = (
        "insufficient credits",
        "requires more credits",
        "invalid api key",
        "incorrect api key",
        "unauthorized",
        "no endpoints found",
        "invalid_request_error",
    )
    return any(phrase in msg for phrase in fatal_phrases)


def is_transient_provider_error(exc: BaseException) -> bool:
    """Return True for transient upstream errors (429, 5xx, 529 Anthropic overloaded, empty choices)."""
    if is_rate_limit_error(exc):
        return True
    status = _extract_http_status_code(exc)
    if status in {408, 409, 500, 502, 503, 504, 529}:
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "overloaded",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "empty choices",
            "timed out",
        )
    )


def _parse_duration_header(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    try:
        return max(0.0, float(s))
    except ValueError:
        pass
    m = _DURATION_TOKEN_RE.match(s)
    if not m:
        return None
    mins = float(m.group(1)) if m.group(1) else 0.0
    val = float(m.group(2))
    unit = m.group(3).lower()
    secs = (val / 1000.0) if unit == "ms" else val
    return max(0.0, mins * 60.0 + secs)


def parse_retry_after_seconds(exc: BaseException) -> float | None:
    """Extract provider-recommended retry delay (in seconds) from headers or error text."""
    resp: Any = getattr(exc, "response", None)
    headers: Any = getattr(resp, "headers", None) if resp is not None else None
    if isinstance(headers, Mapping):
        lower_headers = {str(k).lower(): str(v) for k, v in headers.items()}
        if "retry-after-ms" in lower_headers:
            try:
                return max(0.0, float(lower_headers["retry-after-ms"]) / 1000.0)
            except ValueError:
                pass
        for key in (
            "retry-after",
            "x-ratelimit-reset-tokens",
            "x-ratelimit-reset-requests",
        ):
            if key in lower_headers:
                parsed = _parse_duration_header(lower_headers[key])
                if parsed is not None:
                    return parsed

    match = _TRY_AGAIN_RE.search(str(exc))
    if match:
        mins = float(match.group(1)) if match.group(1) else 0.0
        val = float(match.group(2))
        unit = match.group(3).lower()
        secs = (val / 1000.0) if unit == "ms" else val
        return max(0.0, mins * 60.0 + secs)

    return None


def compute_backoff_seconds(
    exc: BaseException,
    attempt: int,
    *,
    rng: random.Random | None = None,
) -> float:
    """Compute jittered retry delay respecting `Retry-After` / `'Please try again in ...'`."""
    active_rng = rng if rng is not None else random
    if is_rate_limit_error(exc):
        hint = parse_retry_after_seconds(exc)
        jitter = active_rng.uniform(0.20, 0.85)
        if hint is not None and attempt <= 2:
            return max(hint + 0.25, 0.50) + jitter
        exp_floor = min(1.5 * (2 ** max(0, attempt - 1)), 30.0)
        base = max(hint + 0.25 if hint is not None else 0.0, exp_floor)
        return base + jitter

    return min(float(2 ** max(1, attempt)), 12.0) + active_rng.uniform(0.10, 0.45)


class TokenRateLimiter:
    """Thread-safe GCRA (Generic Cell Rate Algorithm) pacer for TPM and RPM limits.

    Staggers concurrent worker threads smoothly across each minute using virtual
    slot reservation (`_next_free_time`) so threads sleep outside the lock and never
    trigger synchronized thundering-herd bursts against OpenAI/Gemini TPM caps.
    """

    def __init__(
        self,
        *,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        safety_margin: float = 0.85,
        burst_window_seconds: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (0.05 <= safety_margin <= 1.0):
            raise ValueError(f"safety_margin must be in [0.05, 1.0], got {safety_margin}")
        self.tpm_limit = tpm_limit if (tpm_limit and tpm_limit > 0) else None
        self.rpm_limit = rpm_limit if (rpm_limit and rpm_limit > 0) else None
        self.safety_margin = safety_margin
        self.burst_window_seconds = max(0.0, burst_window_seconds)
        self._clock = clock
        self._sleep = sleeper

        self._effective_tps: float | None = (
            (self.tpm_limit * self.safety_margin) / 60.0
            if self.tpm_limit is not None
            else None
        )
        self._min_req_interval: float = (
            60.0 / (self.rpm_limit * self.safety_margin)
            if self.rpm_limit is not None
            else 0.0
        )
        self._lock = threading.Lock()
        self._next_free_time: float = 0.0

    @property
    def enabled(self) -> bool:
        return self._effective_tps is not None or self._min_req_interval > 0.0

    def acquire(self, estimated_tokens: int) -> float:
        """Reserve capacity for `estimated_tokens` and sleep until the scheduled slot."""
        if not self.enabled:
            with self._lock:
                now = self._clock()
                wait_s = max(0.0, self._next_free_time - now)
            if wait_s > 0.0:
                self._sleep(wait_s)
            return wait_s

        tokens = max(1, int(estimated_tokens))
        token_interval = (
            (tokens / self._effective_tps) if self._effective_tps is not None else 0.0
        )
        step = max(token_interval, self._min_req_interval)

        with self._lock:
            now = self._clock()
            earliest_floor = now - self.burst_window_seconds
            base_time = max(self._next_free_time, earliest_floor)
            scheduled_start = max(now, base_time)
            self._next_free_time = base_time + step
            wait_s = max(0.0, scheduled_start - now)

        if wait_s > 0.0:
            self._sleep(wait_s)
        return wait_s

    def reconcile(self, estimated_tokens: int, actual_tokens: int) -> None:
        """Adjust virtual schedule when actual API token usage differs from estimate."""
        if self._effective_tps is None or actual_tokens <= 0:
            return
        delta_tokens = actual_tokens - max(1, int(estimated_tokens))
        if delta_tokens == 0:
            return
        delta_s = delta_tokens / self._effective_tps
        with self._lock:
            now = self._clock()
            self._next_free_time = max(
                now - self.burst_window_seconds,
                self._next_free_time + delta_s,
            )

    def notify_rate_limit(self, cooldown_seconds: float) -> None:
        """Push back all worker threads when the provider signals an HTTP 429."""
        if cooldown_seconds <= 0.0:
            return
        with self._lock:
            now = self._clock()
            self._next_free_time = max(self._next_free_time, now + cooldown_seconds)
