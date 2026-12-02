from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from evaluation_ddi_rag.config import (
    OPENROUTER_DEFAULT_BASE_URL,
    JudgeConfig,
    is_claude_adaptive_thinking_model,
)
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners.base import JudgeOutput, QARunOutput
from evaluation_ddi_rag.runners.checkpoint import JSONLCheckpoint
from evaluation_ddi_rag.runners.json_utils import (
    build_openai_chat_kwargs,
    build_openrouter_headers,
    extract_json_object,
)
from evaluation_ddi_rag.runners.prompts import (
    JUDGE_SYSTEM_PROMPT,
    JUDGE_USER_PROMPT_TEMPLATE,
    build_judge_messages,
)
from evaluation_ddi_rag.runners.rate_limiter import (
    TokenRateLimiter,
    compute_backoff_seconds,
    estimate_message_tokens,
    is_non_retryable_api_error,
    is_rate_limit_error,
    is_unsupported_response_format_error,
)

logger = logging.getLogger(__name__)

StalePolicy = Literal["rejudge", "error", "ignore"]
_LEGACY_FALLBACK_PREFIX = "Parse fallback:"


def compute_judge_input_hash(
    user_query: str,
    retrieved_context: str,
    llm_output: Mapping[str, Any] | BaseModel | None,
) -> str:
    """Compute a deterministic SHA-256 hash over canonicalized judge inputs."""
    out_dict: dict[str, Any]
    if llm_output is None:
        out_dict = {}
    elif isinstance(llm_output, BaseModel):
        out_dict = llm_output.model_dump()
    else:
        out_dict = dict(llm_output)

    canonical = json.dumps(
        {
            "user_query": user_query.strip(),
            "retrieved_context": retrieved_context.strip(),
            "llm_output": out_dict,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def compute_judge_prompt_hash() -> str:
    """Compute a deterministic SHA-256 hash of the active Judge prompt templates."""
    payload = f"{JUDGE_SYSTEM_PROMPT}\n---\n{JUDGE_USER_PROMPT_TEMPLATE}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def is_parse_fallback_record(record: Mapping[str, Any]) -> bool:
    """Detect whether a persisted judge JSONL record came from a parse fallback."""
    if "parse_fallback" in record:
        return bool(record["parse_fallback"])
    rationale = str(record.get("rationale", ""))
    return rationale.startswith(_LEGACY_FALLBACK_PREFIX)


@dataclass(frozen=True, slots=True)
class JudgeLoadResult:
    """Deduplicated snapshot loaded from an append-only `judge_eval.jsonl` file."""

    records: dict[str, dict[str, JudgeOutput]]
    raw_by_key: dict[tuple[str, str], dict[str, Any]]
    total_lines_loaded: int
    unique_pairs_loaded: int
    duplicate_overwrites: int
    parse_fallback_count: int
    legacy_no_hash_count: int
    models_observed: tuple[str, ...]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "total_lines_loaded": self.total_lines_loaded,
            "unique_pairs_loaded": self.unique_pairs_loaded,
            "duplicate_overwrites": self.duplicate_overwrites,
            "parse_fallback_count": self.parse_fallback_count,
            "legacy_no_hash_count": self.legacy_no_hash_count,
            "models_observed": list(self.models_observed),
        }


@dataclass(frozen=True, slots=True)
class JudgeAuditPlan:
    """Pre-execution dry-run plan or post-execution audit summary for `LLMJudge`."""

    expected_tasks: int
    reused_from_cache: int
    stale_count: int
    fallback_retry_count: int
    missing_count: int
    total_actionable_tasks: int
    pending_tasks: int
    newly_judged: int
    remaining_parse_fallbacks: int
    estimated_prompt_tokens: int
    estimated_total_tokens: int
    systems: tuple[str, ...]
    stale_keys: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_tasks": self.expected_tasks,
            "completed_tasks": self.reused_from_cache + self.newly_judged,
            "reused_from_cache": self.reused_from_cache,
            "stale_count": self.stale_count,
            "fallback_retry_count": self.fallback_retry_count,
            "missing_count": self.missing_count,
            "total_actionable_tasks": self.total_actionable_tasks,
            "pending_tasks": self.pending_tasks,
            "newly_judged": self.newly_judged,
            "remaining_parse_fallbacks": self.remaining_parse_fallbacks,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "estimated_total_tokens": self.estimated_total_tokens,
            "systems": list(self.systems),
        }


def load_judge_records(checkpoint_path: Path | str) -> JudgeLoadResult:
    """Load `judge_eval.jsonl` with last-write-wins deduplication per `(query_id, system_name)`."""
    ckpt = JSONLCheckpoint(checkpoint_path)
    raw_lines = ckpt.load_all()

    records: dict[str, dict[str, JudgeOutput]] = {}
    raw_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_overwrites = 0

    for row in raw_lines:
        q_id = str(row.get("query_id", "")).strip()
        s_name = str(row.get("system_name", "")).strip()
        if not q_id or not s_name:
            continue
        try:
            jo = JudgeOutput(
                extrinsic_hallucination=row["extrinsic_hallucination"],
                json_consistency=row["json_consistency"],
                rationale=str(row.get("rationale", "")),
            )
        except Exception:  # noqa: BLE001, S112
            continue

        key = (q_id, s_name)
        if key in raw_by_key:
            duplicate_overwrites += 1
        raw_by_key[key] = row
        records.setdefault(s_name, {})[q_id] = jo

    parse_fallback_count = 0
    legacy_no_hash_count = 0
    models_set: set[str] = set()

    for raw in raw_by_key.values():
        if is_parse_fallback_record(raw):
            parse_fallback_count += 1
        if not raw.get("input_hash"):
            legacy_no_hash_count += 1
        model_val = str(raw.get("judge_model", "")).strip()
        if model_val:
            models_set.add(model_val)

    return JudgeLoadResult(
        records=records,
        raw_by_key=raw_by_key,
        total_lines_loaded=len(raw_lines),
        unique_pairs_loaded=len(raw_by_key),
        duplicate_overwrites=duplicate_overwrites,
        parse_fallback_count=parse_fallback_count,
        legacy_no_hash_count=legacy_no_hash_count,
        models_observed=tuple(sorted(models_set)),
    )


class LLMJudge:
    """Blind, system-shuffled extrinsic hallucination and internal consistency evaluator."""

    def __init__(
        self,
        config: JudgeConfig | None = None,
        *,
        mock_fn: Callable[[list[dict[str, str]]], str] | None = None,
        rate_limiter: TokenRateLimiter | None = None,
    ) -> None:
        self.config = config if config is not None else JudgeConfig()
        self.mock_fn = mock_fn
        self.rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else TokenRateLimiter(
                tpm_limit=self.config.tpm_limit,
                rpm_limit=self.config.rpm_limit,
                safety_margin=self.config.safety_margin,
            )
        )
        self._openai_client: Any = None
        self._gemini_client: Any = None
        self._downgraded_prompt_only: bool = False
        self.last_run_summary: JudgeAuditPlan | None = None

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as err:
                raise ImportError(
                    "openai package is required for Judge OpenAI / OpenRouter provider."
                ) from err

            if self.config.provider == "openrouter":
                api_key = self.config.api_key or os.environ.get(
                    "OPENROUTER_API_KEY", ""
                )
                if not api_key:
                    raise ValueError(
                        "OPENROUTER_API_KEY (or JUDGE_API_KEY) is required when JUDGE_PROVIDER='openrouter'."
                    )
                base_url = (
                    self.config.base_url
                    or os.environ.get("OPENROUTER_BASE_URL")
                    or OPENROUTER_DEFAULT_BASE_URL
                )
                default_headers = build_openrouter_headers(
                    app_name=self.config.openrouter_app_name,
                    site_url=self.config.openrouter_site_url,
                )
                self._openai_client = OpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    default_headers=default_headers or None,
                    timeout=self.config.timeout_seconds,
                    max_retries=0,
                )
            else:
                api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY", "")
                self._openai_client = OpenAI(
                    api_key=api_key,
                    base_url=self.config.base_url,
                    timeout=self.config.timeout_seconds,
                    max_retries=0,
                )
        return self._openai_client

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is None:
            try:
                from google import genai
            except ImportError as err:
                raise ImportError(
                    "google-genai package is required for Judge Gemini provider."
                ) from err
            api_key = self.config.api_key or os.environ.get("GEMINI_API_KEY", "")
            self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _call_raw_mock(self, messages: list[dict[str, str]]) -> str:
        if self.mock_fn is not None:
            return self.mock_fn(messages)

        # Impartial deterministic audit heuristic
        user_msg = messages[-1]["content"] if messages else ""
        if "hallucinated_flag" in user_msg or (
            "<retrieved_context>\n\n</retrieved_context>" in user_msg
            and '"has_interaction": true' in user_msg
        ):
            verdict = {
                "extrinsic_hallucination": 1,
                "json_consistency": 1,
                "rationale": "Introduced interactions not present in empty retrieved context.",
            }
        elif "contradictory_flag" in user_msg:
            verdict = {
                "extrinsic_hallucination": 0,
                "json_consistency": 0,
                "rationale": "Narrative contradicts structured has_interaction boolean.",
            }
        else:
            verdict = {
                "extrinsic_hallucination": 0,
                "json_consistency": 1,
                "rationale": "Response is fully grounded in retrieved evidence.",
            }
        return json.dumps(verdict)

    def _call_raw_openai(
        self,
        messages: list[dict[str, str]],
        *,
        force_prompt_only: bool = False,
    ) -> tuple[str, int]:
        client = self._get_openai_client()
        req_kwargs = build_openai_chat_kwargs(
            provider=self.config.provider,
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            seed=self.config.seed,
            max_tokens=self.config.max_tokens,
            json_mode=self.config.json_mode,
            reasoning_effort=self.config.reasoning_effort,
            openrouter_provider_order=self.config.openrouter_provider_order,
            openrouter_allow_fallbacks=self.config.openrouter_allow_fallbacks,
            schema_name="judge_verdict",
            pydantic_schema=JudgeOutput.model_json_schema(),
            default_openrouter_max_tokens=512,
            force_prompt_only=force_prompt_only or self._downgraded_prompt_only,
        )
        response = client.chat.completions.create(**req_kwargs)

        err_obj = getattr(response, "error", None)
        if err_obj:
            code = (
                err_obj.get("code")
                if isinstance(err_obj, Mapping)
                else getattr(err_obj, "code", None)
            )
            msg = (
                err_obj.get("message")
                if isinstance(err_obj, Mapping)
                else str(err_obj)
            )
            exc = RuntimeError(f"OpenRouter error (status_code={code}): {msg}")
            if isinstance(code, int):
                exc.status_code = code  # type: ignore[attr-defined]
            raise exc

        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("Judge provider returned empty choices payload.")

        choice = choices[0]
        total_tok = (
            (getattr(response.usage, "total_tokens", 0) or 0)
            if response.usage
            else 0
        )
        return choice.message.content or "{}", int(total_tok)

    def _call_raw_gemini(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        from google.genai import types

        client = self._get_gemini_client()
        system_instr = messages[0]["content"] if len(messages) > 1 else ""
        user_content = messages[-1]["content"]

        cfg = types.GenerateContentConfig(
            system_instruction=system_instr if system_instr else None,
            temperature=self.config.temperature,
            seed=self.config.seed,
            response_mime_type="application/json",
        )
        response = client.models.generate_content(
            model=self.config.model,
            contents=user_content,
            config=cfg,
        )
        p_tok = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        c_tok = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        return response.text or "{}", int(p_tok) + int(c_tok)

    def _call_judge_with_retry(self, messages: list[dict[str, str]]) -> str:
        attempts = 0
        last_err: Exception | None = None
        comp_reserve = (
            384 if is_claude_adaptive_thinking_model(self.config.model) else 128
        )
        est_tokens = estimate_message_tokens(messages, completion_reserve=comp_reserve)
        max_attempts = (
            self.config.max_retries
            if self.config.provider == "mock"
            else max(self.config.max_retries, 8)
        )
        force_prompt_only = self._downgraded_prompt_only

        while attempts < max_attempts:
            attempts += 1
            if self.config.provider != "mock":
                self.rate_limiter.acquire(est_tokens)
            try:
                if self.config.provider == "mock":
                    return self._call_raw_mock(messages)
                if self.config.provider in (
                    "openai",
                    "openrouter",
                    "openai_compatible",
                ):
                    raw_text, actual_tok = self._call_raw_openai(
                        messages, force_prompt_only=force_prompt_only
                    )
                    self.rate_limiter.reconcile(est_tokens, actual_tok)
                    return raw_text
                if self.config.provider == "gemini":
                    raw_text, actual_tok = self._call_raw_gemini(messages)
                    self.rate_limiter.reconcile(est_tokens, actual_tok)
                    return raw_text
                raise ValueError(f"Unknown judge provider: '{self.config.provider}'")
            except Exception as e:
                last_err = e
                if (
                    not force_prompt_only
                    and self.config.provider
                    in ("openai", "openrouter", "openai_compatible")
                    and is_unsupported_response_format_error(e)
                ):
                    force_prompt_only = True
                    self._downgraded_prompt_only = True
                    attempts -= 1
                    logger.warning(
                        "Judge model '%s' rejected structured response_format; "
                        "downgrading to prompt_only JSON extraction.",
                        self.config.model,
                    )
                    continue
                if is_non_retryable_api_error(e):
                    raise RuntimeError(
                        f"Judge failed with non-retryable error: {e}"
                    ) from e

                rate_limited = is_rate_limit_error(e)
                allowed = (
                    max_attempts if rate_limited else self.config.max_retries
                )
                wait_s = compute_backoff_seconds(e, attempts)
                if rate_limited and self.config.provider != "mock":
                    self.rate_limiter.notify_rate_limit(wait_s)
                logger.warning(
                    "Judge transient error (attempt %d/%d, retry_in=%.2fs): %s",
                    attempts,
                    allowed,
                    wait_s if attempts < allowed else 0.0,
                    e,
                )
                if attempts >= allowed:
                    break
                time.sleep(wait_s)

        raise RuntimeError(
            f"Judge failed after {attempts} attempts: {last_err}"
        ) from last_err

    def _evaluate_single_detailed(
        self,
        item: QABenchmarkItem,
        run_output: QARunOutput,
    ) -> tuple[JudgeOutput, bool]:
        """Audit a single response strictly without system name leakage, returning `(verdict, is_parse_fallback)`."""
        messages = build_judge_messages(
            user_query=item.user_query,
            retrieved_context=run_output.retrieved_context,
            ground_truth_interactions=item.ground_truth_interactions,
            llm_output=run_output.llm_output if run_output.llm_output else {},
        )

        raw = self._call_judge_with_retry(messages)
        try:
            parsed = extract_json_object(raw)
            return JudgeOutput.model_validate(parsed), False
        except Exception as e:  # noqa: BLE001
            logger.warning("Judge parse error on query_id=%s: %s", item.query_id, e)
            return (
                JudgeOutput(
                    extrinsic_hallucination=0,
                    json_consistency=1,
                    rationale=f"{_LEGACY_FALLBACK_PREFIX} {raw[:150]}",
                ),
                True,
            )

    def evaluate_single(
        self,
        item: QABenchmarkItem,
        run_output: QARunOutput,
    ) -> JudgeOutput:
        """Audit a single response strictly without system name leakage."""
        verdict, _ = self._evaluate_single_detailed(item, run_output)
        return verdict

    def _is_record_stale(
        self,
        raw_record: Mapping[str, Any],
        expected_input_hash: str,
        expected_prompt_hash: str,
    ) -> bool:
        rec_input_hash = raw_record.get("input_hash")
        if not rec_input_hash or str(rec_input_hash) != expected_input_hash:
            return True
        rec_model = raw_record.get("judge_model")
        if rec_model is not None and str(rec_model) != self.config.model:
            return True
        rec_prompt_hash = raw_record.get("judge_prompt_hash")
        return bool(
            rec_prompt_hash is not None
            and str(rec_prompt_hash) != expected_prompt_hash
        )

    def plan_runs(
        self,
        items: Sequence[QABenchmarkItem],
        system_runs: Mapping[str, Sequence[QARunOutput]],
        checkpoint_path: Path | str,
        *,
        seed: int = 42,
        stale_policy: StalePolicy = "rejudge",
        retry_fallbacks: bool = True,
        force_rejudge: bool = False,
        limit: int | None = None,
    ) -> tuple[
        JudgeAuditPlan,
        dict[str, dict[str, JudgeOutput]],
        list[tuple[str, str, QARunOutput, QABenchmarkItem, str]],
        dict[tuple[str, str], bool],
    ]:
        """Inspect checkpoint provenance and build deterministic shuffled blind evaluation queue."""
        if stale_policy not in ("rejudge", "error", "ignore"):
            raise ValueError(
                f"Invalid stale_policy={stale_policy!r}; expected 'rejudge', 'error', or 'ignore'."
            )

        items_by_id = {it.query_id: it for it in items}
        prompt_hash = compute_judge_prompt_hash()
        loaded = (
            JudgeLoadResult(
                records={},
                raw_by_key={},
                total_lines_loaded=0,
                unique_pairs_loaded=0,
                duplicate_overwrites=0,
                parse_fallback_count=0,
                legacy_no_hash_count=0,
                models_observed=(),
            )
            if force_rejudge
            else load_judge_records(checkpoint_path)
        )

        results: dict[str, dict[str, JudgeOutput]] = {
            sys_name: {} for sys_name in system_runs
        }
        active_fallbacks: dict[tuple[str, str], bool] = {}

        expected_tasks = 0
        reused_from_cache = 0
        stale_count = 0
        fallback_retry_count = 0
        missing_count = 0
        stale_keys: list[tuple[str, str]] = []
        eval_tasks: list[tuple[str, str, QARunOutput, QABenchmarkItem, str]] = []

        for sys_name, outputs in system_runs.items():
            for out in outputs:
                it = items_by_id.get(out.query_id)
                if it is None:
                    continue
                expected_tasks += 1
                key = (out.query_id, sys_name)
                input_hash = compute_judge_input_hash(
                    user_query=it.user_query,
                    retrieved_context=out.retrieved_context,
                    llm_output=out.llm_output,
                )

                if force_rejudge:
                    missing_count += 1
                    eval_tasks.append((out.query_id, sys_name, out, it, input_hash))
                    continue

                raw_rec = loaded.raw_by_key.get(key)
                cached_jo = loaded.records.get(sys_name, {}).get(out.query_id)

                if raw_rec is None or cached_jo is None:
                    missing_count += 1
                    eval_tasks.append((out.query_id, sys_name, out, it, input_hash))
                    continue

                is_fb = is_parse_fallback_record(raw_rec)
                if is_fb and retry_fallbacks:
                    fallback_retry_count += 1
                    eval_tasks.append((out.query_id, sys_name, out, it, input_hash))
                    continue

                is_stale = self._is_record_stale(raw_rec, input_hash, prompt_hash)
                if is_stale and stale_policy != "ignore":
                    stale_count += 1
                    stale_keys.append((sys_name, out.query_id))
                    eval_tasks.append((out.query_id, sys_name, out, it, input_hash))
                    continue

                reused_from_cache += 1
                results.setdefault(sys_name, {})[out.query_id] = cached_jo
                active_fallbacks[key] = is_fb

        if stale_policy == "error" and stale_keys:
            preview = ", ".join(f"{s}:{q}" for s, q in stale_keys[:5])
            raise ValueError(
                f"Detected {len(stale_keys)} stale or unverified judge checkpoint entries "
                f"(first examples: {preview}). Re-run with --stale-policy rejudge or --force-rejudge."
            )

        rng = random.Random(seed)
        rng.shuffle(eval_tasks)

        total_actionable = len(eval_tasks)
        if limit is not None and limit > 0:
            eval_tasks = eval_tasks[:limit]

        est_prompt_tokens = 0
        est_total_tokens = 0
        comp_reserve = (
            384 if is_claude_adaptive_thinking_model(self.config.model) else 128
        )
        for _, _, out, it, _ in eval_tasks:
            msgs = build_judge_messages(
                user_query=it.user_query,
                retrieved_context=out.retrieved_context,
                ground_truth_interactions=it.ground_truth_interactions,
                llm_output=out.llm_output if out.llm_output else {},
            )
            est_prompt_tokens += estimate_message_tokens(msgs, completion_reserve=0)
            est_total_tokens += estimate_message_tokens(
                msgs, completion_reserve=comp_reserve
            )

        rem_fallbacks = sum(1 for v in active_fallbacks.values() if v)
        plan = JudgeAuditPlan(
            expected_tasks=expected_tasks,
            reused_from_cache=reused_from_cache,
            stale_count=stale_count,
            fallback_retry_count=fallback_retry_count,
            missing_count=missing_count,
            total_actionable_tasks=total_actionable,
            pending_tasks=len(eval_tasks),
            newly_judged=0,
            remaining_parse_fallbacks=rem_fallbacks,
            estimated_prompt_tokens=est_prompt_tokens,
            estimated_total_tokens=est_total_tokens,
            systems=tuple(system_runs.keys()),
            stale_keys=tuple(stale_keys),
        )
        return plan, results, eval_tasks, active_fallbacks

    def evaluate_runs(
        self,
        items: Sequence[QABenchmarkItem],
        system_runs: Mapping[str, Sequence[QARunOutput]],
        checkpoint_path: Path | str,
        *,
        seed: int = 42,
        max_workers: int = 1,
        show_progress: bool = False,
        stale_policy: StalePolicy = "rejudge",
        retry_fallbacks: bool = True,
        force_rejudge: bool = False,
        dry_run: bool = False,
        limit: int | None = None,
    ) -> dict[str, dict[str, JudgeOutput]]:
        """Shuffle and audit across multiple systems blindly with provenance-aware checkpoint persistence."""
        plan, results, eval_tasks, active_fallbacks = self.plan_runs(
            items=items,
            system_runs=system_runs,
            checkpoint_path=checkpoint_path,
            seed=seed,
            stale_policy=stale_policy,
            retry_fallbacks=retry_fallbacks,
            force_rejudge=force_rejudge,
            limit=limit,
        )

        if dry_run or not eval_tasks:
            self.last_run_summary = plan
            return results

        ckpt_file = Path(checkpoint_path)
        if force_rejudge and ckpt_file.exists():
            ckpt_file.unlink()

        checkpoint = JSONLCheckpoint(ckpt_file)
        prompt_hash = compute_judge_prompt_hash()
        base_offset = plan.reused_from_cache
        newly_judged = 0

        def _build_payload(
            idx: int,
            q_id: str,
            s_name: str,
            jo: JudgeOutput,
            is_fb: bool,
            in_hash: str,
        ) -> dict[str, Any]:
            return {
                "query_id": q_id,
                "system_name": s_name,
                "anonymized_run_id": f"eval_task_{base_offset + idx:05d}",
                "extrinsic_hallucination": jo.extrinsic_hallucination,
                "json_consistency": jo.json_consistency,
                "rationale": jo.rationale,
                "parse_fallback": is_fb,
                "input_hash": in_hash,
                "judge_provider": self.config.provider,
                "judge_model": self.config.model,
                "judge_prompt_hash": prompt_hash,
                "evaluated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }

        if max_workers <= 1 or len(eval_tasks) <= 1:
            for idx, (q_id, s_name, out, it, in_hash) in enumerate(eval_tasks, 1):
                if show_progress and (
                    idx == 1 or idx % 50 == 0 or idx == len(eval_tasks)
                ):
                    print(
                        f"[judge] Auditing task {idx}/{len(eval_tasks)} (query_id={q_id})",
                        flush=True,
                    )

                jo, is_fb = self._evaluate_single_detailed(it, out)
                results.setdefault(s_name, {})[q_id] = jo
                active_fallbacks[(q_id, s_name)] = is_fb
                newly_judged += 1
                checkpoint.append(
                    _build_payload(idx, q_id, s_name, jo, is_fb, in_hash)
                )
        else:
            if self.config.provider in (
                "openai",
                "openrouter",
                "openai_compatible",
            ):
                self._get_openai_client()
            elif self.config.provider == "gemini":
                self._get_gemini_client()
            done_count = 0
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {
                    pool.submit(self._evaluate_single_detailed, it, out): (
                        idx,
                        q_id,
                        s_name,
                        in_hash,
                    )
                    for idx, (q_id, s_name, out, it, in_hash) in enumerate(
                        eval_tasks, 1
                    )
                }
                for fut in as_completed(fut_map):
                    idx, q_id, s_name, in_hash = fut_map[fut]
                    jo, is_fb = fut.result()
                    results.setdefault(s_name, {})[q_id] = jo
                    active_fallbacks[(q_id, s_name)] = is_fb
                    newly_judged += 1
                    checkpoint.append(
                        _build_payload(idx, q_id, s_name, jo, is_fb, in_hash)
                    )
                    done_count += 1
                    if show_progress and (
                        done_count == 1
                        or done_count % 100 == 0
                        or done_count == len(eval_tasks)
                    ):
                        print(
                            f"[judge] Completed {done_count}/{len(eval_tasks)} blinded audit tasks",
                            flush=True,
                        )

        rem_fallbacks = sum(1 for v in active_fallbacks.values() if v)
        self.last_run_summary = JudgeAuditPlan(
            expected_tasks=plan.expected_tasks,
            reused_from_cache=plan.reused_from_cache,
            stale_count=plan.stale_count,
            fallback_retry_count=plan.fallback_retry_count,
            missing_count=plan.missing_count,
            total_actionable_tasks=plan.total_actionable_tasks,
            pending_tasks=plan.pending_tasks,
            newly_judged=newly_judged,
            remaining_parse_fallbacks=rem_fallbacks,
            estimated_prompt_tokens=plan.estimated_prompt_tokens,
            estimated_total_tokens=plan.estimated_total_tokens,
            systems=plan.systems,
            stale_keys=plan.stale_keys,
        )
        return results
