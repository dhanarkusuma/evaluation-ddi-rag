from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.config import (
    OPENROUTER_DEFAULT_BASE_URL,
    QAConfig,
    is_claude_adaptive_thinking_model,
)
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners.base import (
    BaseRAGAdapter,
    LLMOutput,
    PairStatus,
    QARunOutput,
    RunTelemetry,
    encode_pair_key,
)
from evaluation_ddi_rag.runners.checkpoint import JSONLCheckpoint
from evaluation_ddi_rag.runners.json_utils import (
    build_openai_chat_kwargs,
    build_openrouter_headers,
    extract_json_object,
)
from evaluation_ddi_rag.runners.prompts import build_qa_messages
from evaluation_ddi_rag.runners.rate_limiter import (
    TokenRateLimiter,
    compute_backoff_seconds,
    estimate_message_tokens,
    is_non_retryable_api_error,
    is_rate_limit_error,
    is_unsupported_response_format_error,
)

logger = logging.getLogger(__name__)


class SharedLLMGenerator:
    """Locked generator executing standardized inference and JSON schema parsing."""

    def __init__(
        self,
        config: QAConfig | None = None,
        *,
        mock_fn: Callable[[list[dict[str, str]]], str] | None = None,
        rate_limiter: TokenRateLimiter | None = None,
    ) -> None:
        self.config = config if config is not None else QAConfig()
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

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as err:
                raise ImportError(
                    "openai package is required for OpenAI / OpenRouter provider. Run 'uv add openai'."
                ) from err

            if self.config.provider == "openrouter":
                api_key = self.config.api_key or os.environ.get(
                    "OPENROUTER_API_KEY", ""
                )
                if not api_key:
                    raise ValueError(
                        "OPENROUTER_API_KEY (or GENERATOR_API_KEY) is required when GENERATOR_PROVIDER='openrouter'."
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
                    "google-genai package is required for Gemini provider. Run 'uv add google-genai'."
                ) from err
            api_key = self.config.api_key or os.environ.get("GEMINI_API_KEY", "")
            self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _generate_raw_mock(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        if self.mock_fn is not None:
            raw = self.mock_fn(messages)
            return raw, 100, 50

        # Deterministic default mock behavior based on messages content
        user_msg = messages[-1]["content"] if messages else ""
        if "NO_DDI_FOUND_IN_RETRIEVAL" in user_msg or "<context>\n\n</context>" in user_msg or "UNRESOLVED_ENTITY" in user_msg:
            resp = {
                "has_interaction": False,
                "interactions": [],
                "answer": "No documented drug-drug interaction was found in the provided evidence.",
            }
        elif "Major" in user_msg or "Moderate" in user_msg or "Minor" in user_msg:
            resp = {
                "has_interaction": True,
                "interactions": [
                    {
                        "drug_a": "DrugA",
                        "drug_b": "DrugB",
                        "severity": "Major" if "Major" in user_msg else "Moderate",
                        "interaction_categories": ["Metabolism"],
                    }
                ],
                "answer": "A documented interaction was found between DrugA and DrugB.",
            }
        else:
            resp = {
                "has_interaction": False,
                "interactions": [],
                "answer": "No documented drug-drug interaction was found in the provided evidence.",
            }
        return json.dumps(resp), 120, 45

    def _generate_raw_openai(
        self,
        messages: list[dict[str, str]],
        *,
        force_prompt_only: bool = False,
    ) -> tuple[str, int, int]:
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
            schema_name="qa_response",
            pydantic_schema=LLMOutput.model_json_schema(),
            default_openrouter_max_tokens=1024,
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
            raise RuntimeError("Generator provider returned empty choices payload.")

        choice = choices[0]
        content = choice.message.content or "{}"
        p_tok = getattr(response.usage, "prompt_tokens", 0) if response.usage else 0
        c_tok = getattr(response.usage, "completion_tokens", 0) if response.usage else 0
        return content, int(p_tok or 0), int(c_tok or 0)

    def _generate_raw_gemini(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, int, int]:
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
        raw_text = response.text or "{}"
        p_tok = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        c_tok = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        return raw_text, p_tok, c_tok

    def _call_provider_with_retry(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, int, int]:
        attempts = 0
        last_err: Exception | None = None
        comp_reserve = (
            384 if is_claude_adaptive_thinking_model(self.config.model) else 160
        )
        est_tokens = estimate_message_tokens(
            messages, completion_reserve=comp_reserve
        )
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
                    return self._generate_raw_mock(messages)
                if self.config.provider in (
                    "openai",
                    "openrouter",
                    "openai_compatible",
                ):
                    raw_text, p_tok, c_tok = self._generate_raw_openai(
                        messages, force_prompt_only=force_prompt_only
                    )
                    self.rate_limiter.reconcile(est_tokens, p_tok + c_tok)
                    return raw_text, p_tok, c_tok
                if self.config.provider == "gemini":
                    raw_text, p_tok, c_tok = self._generate_raw_gemini(messages)
                    self.rate_limiter.reconcile(est_tokens, p_tok + c_tok)
                    return raw_text, p_tok, c_tok
                raise ValueError(f"Unknown generator provider: '{self.config.provider}'")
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
                        "Generator model '%s' rejected structured response_format; "
                        "downgrading to prompt_only JSON extraction.",
                        self.config.model,
                    )
                    continue
                if is_non_retryable_api_error(e):
                    raise RuntimeError(
                        f"Failed LLM generation with non-retryable error: {e}"
                    ) from e

                rate_limited = is_rate_limit_error(e)
                allowed = max_attempts if rate_limited else self.config.max_retries
                wait_s = compute_backoff_seconds(e, attempts)
                if rate_limited and self.config.provider != "mock":
                    self.rate_limiter.notify_rate_limit(wait_s)
                logger.warning(
                    "Transient error during generation (attempt %d/%d, retry_in=%.2fs): %s",
                    attempts,
                    allowed,
                    wait_s if attempts < allowed else 0.0,
                    e,
                )
                if attempts >= allowed:
                    break
                time.sleep(wait_s)

        raise RuntimeError(
            f"Failed LLM generation after {attempts} attempts: {last_err}"
        ) from last_err

    def generate(
        self,
        user_query: str,
        retrieved_context: str,
        retrieval_latency_ms: float = 0.0,
    ) -> tuple[LLMOutput, RunTelemetry, bool, str | None]:
        """Perform controlled QA inference, response validation, and telemetry tracking."""
        messages = build_qa_messages(
            user_query=user_query,
            retrieved_context=retrieved_context,
        )

        t0 = time.perf_counter()
        raw_text = ""
        p_tokens, c_tokens = 0, 0
        parse_error = False
        error_msg: str | None = None

        try:
            raw_text, p_tokens, c_tokens = self._call_provider_with_retry(messages)
        except Exception as err:  # noqa: BLE001
            parse_error = True
            error_msg = f"Generation failed: {err}"
            raw_text = "{}"

        t1 = time.perf_counter()
        gen_latency_ms = (t1 - t0) * 1000.0

        telemetry = RunTelemetry(
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=round(gen_latency_ms, 2),
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
        )

        llm_output: LLMOutput
        if not parse_error:
            try:
                parsed_json = extract_json_object(raw_text)
                llm_output = LLMOutput.model_validate(parsed_json)
            except Exception as e:  # noqa: BLE001
                parse_error = True
                error_msg = f"JSON parse/validation error: {e}"
                llm_output = LLMOutput(
                    has_interaction=False,
                    interactions=[],
                    answer=f"Parse failure: {raw_text[:200]}",
                )
        else:
            llm_output = LLMOutput(
                has_interaction=False,
                interactions=[],
                answer="Generation error encountered.",
            )

        return llm_output, telemetry, parse_error, error_msg

    def run_item(
        self,
        adapter: BaseRAGAdapter,
        item: QABenchmarkItem,
    ) -> QARunOutput:
        """Run retrieval and controlled generation for a single benchmark query."""
        retrieve_fn: Any = adapter.retrieve
        try:
            retrieval = retrieve_fn(
                item.user_query,
                query_id=item.query_id,
                base_group_id=item.base_group_id,
            )
        except TypeError:
            retrieval = adapter.retrieve(item.user_query)
        llm_output, telemetry, parse_error, error_msg = self.generate(
            user_query=item.user_query,
            retrieved_context=retrieval.context_text,
            retrieval_latency_ms=retrieval.retrieval_latency_ms,
        )

        statuses: dict[str, PairStatus] = {
            encode_pair_key(pair): status
            for pair, status in retrieval.pairwise_statuses.items()
        }

        return QARunOutput(
            query_id=item.query_id,
            system_name=adapter.system_name,
            retrieved_context=retrieval.context_text,
            retrieved_pairs=list(retrieval.retrieved_pairs),
            linked_rxcuis=list(retrieval.linked_rxcuis),
            unresolved_mentions=list(retrieval.unresolved_mentions),
            pairwise_statuses=statuses,
            llm_output=llm_output,
            parse_error=parse_error,
            error_message=error_msg,
            telemetry=telemetry,
            raw_metadata=dict(retrieval.raw_metadata),
        )

    def run_benchmark(
        self,
        adapter: BaseRAGAdapter,
        items: Sequence[QABenchmarkItem],
        checkpoint_path: Path | str,
        *,
        max_workers: int = 1,
        show_progress: bool = False,
    ) -> list[QARunOutput]:
        """Execute benchmark evaluation with crash-safe JSONL checkpointing and idempotent resume."""
        checkpoint = JSONLCheckpoint(checkpoint_path)
        completed_ids = checkpoint.load_completed_query_ids()
        existing_outputs = {
            rec.query_id: rec for rec in checkpoint.load_qa_outputs()
        }

        pending = [
            it
            for it in items
            if not (it.query_id in completed_ids and it.query_id in existing_outputs)
        ]

        if max_workers <= 1 or len(pending) <= 1:
            for idx, item in enumerate(pending, 1):
                if show_progress and (idx == 1 or idx % 50 == 0 or idx == len(pending)):
                    print(
                        f"[{adapter.system_name}] Processing {idx}/{len(pending)} (query_id={item.query_id})",
                        flush=True,
                    )
                run_output = self.run_item(adapter, item)
                checkpoint.append(run_output)
                existing_outputs[item.query_id] = run_output
        else:
            # Warm adapter cache and HTTP client once on main thread before spawning workers
            if hasattr(adapter, "_ensure_cache_loaded"):
                adapter._ensure_cache_loaded()  # type: ignore[attr-defined]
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
                future_to_item = {
                    pool.submit(self.run_item, adapter, item): item
                    for item in pending
                }
                for fut in as_completed(future_to_item):
                    run_output = fut.result()
                    checkpoint.append(run_output)
                    existing_outputs[run_output.query_id] = run_output
                    done_count += 1
                    if show_progress and (done_count == 1 or done_count % 50 == 0 or done_count == len(pending)):
                        print(
                            f"[{adapter.system_name}] Completed {done_count}/{len(pending)} pending queries",
                            flush=True,
                        )

        return [existing_outputs[it.query_id] for it in items if it.query_id in existing_outputs]
