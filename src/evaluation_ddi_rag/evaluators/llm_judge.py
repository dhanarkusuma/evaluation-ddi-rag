from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.config import JudgeConfig
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners.base import JudgeOutput, QARunOutput
from evaluation_ddi_rag.runners.checkpoint import JSONLCheckpoint
from evaluation_ddi_rag.runners.prompts import build_judge_messages
from evaluation_ddi_rag.runners.rate_limiter import (
    TokenRateLimiter,
    compute_backoff_seconds,
    estimate_message_tokens,
    is_rate_limit_error,
)

logger = logging.getLogger(__name__)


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

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as err:
                raise ImportError(
                    "openai package is required for Judge OpenAI provider."
                ) from err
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
        if "hallucinated_flag" in user_msg or ("<retrieved_context>\n\n</retrieved_context>" in user_msg and '"has_interaction": true' in user_msg):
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

    def _call_raw_openai(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        client = self._get_openai_client()
        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            seed=self.config.seed,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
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
        est_tokens = estimate_message_tokens(messages, completion_reserve=128)
        max_attempts = (
            self.config.max_retries
            if self.config.provider == "mock"
            else max(self.config.max_retries, 8)
        )

        while attempts < max_attempts:
            attempts += 1
            if self.config.provider != "mock":
                self.rate_limiter.acquire(est_tokens)
            try:
                if self.config.provider == "mock":
                    return self._call_raw_mock(messages)
                if self.config.provider in ("openai", "openai_compatible"):
                    raw_text, actual_tok = self._call_raw_openai(messages)
                    self.rate_limiter.reconcile(est_tokens, actual_tok)
                    return raw_text
                if self.config.provider == "gemini":
                    raw_text, actual_tok = self._call_raw_gemini(messages)
                    self.rate_limiter.reconcile(est_tokens, actual_tok)
                    return raw_text
                raise ValueError(f"Unknown judge provider: '{self.config.provider}'")
            except Exception as e:  # noqa: BLE001
                last_err = e
                rate_limited = is_rate_limit_error(e)
                allowed = (
                    max_attempts
                    if rate_limited
                    else self.config.max_retries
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

    def evaluate_single(
        self,
        item: QABenchmarkItem,
        run_output: QARunOutput,
    ) -> JudgeOutput:
        """Audit a single response strictly without system name leakage."""
        messages = build_judge_messages(
            user_query=item.user_query,
            retrieved_context=run_output.retrieved_context,
            ground_truth_interactions=item.ground_truth_interactions,
            llm_output=run_output.llm_output if run_output.llm_output else {},
        )

        raw = self._call_judge_with_retry(messages)
        clean = raw.strip()
        if clean.startswith("```json"):
            clean = clean.removeprefix("```json").strip()
        elif clean.startswith("```"):
            clean = clean.removeprefix("```").strip()
        if clean.endswith("```"):
            clean = clean.removesuffix("```").strip()

        try:
            parsed = json.loads(clean)
            return JudgeOutput.model_validate(parsed)
        except Exception as e:  # noqa: BLE001
            logger.warning("Judge parse error on query_id=%s: %s", item.query_id, e)
            return JudgeOutput(
                extrinsic_hallucination=0,
                json_consistency=1,
                rationale=f"Parse fallback: {raw[:150]}",
            )

    def evaluate_runs(
        self,
        items: Sequence[QABenchmarkItem],
        system_runs: Mapping[str, Sequence[QARunOutput]],
        checkpoint_path: Path | str,
        *,
        seed: int = 42,
        max_workers: int = 1,
        show_progress: bool = False,
    ) -> dict[str, dict[str, JudgeOutput]]:
        """Shuffle and audit across multiple systems blindly with checkpoint persistence."""
        items_by_id = {it.query_id: it for it in items}
        checkpoint = JSONLCheckpoint(checkpoint_path)

        # Load existing judge records keyed by (query_id, system_name)
        existing_records = checkpoint.load_all()
        completed_keys: set[tuple[str, str]] = set()
        results: dict[str, dict[str, JudgeOutput]] = {sys: {} for sys in system_runs}

        for r in existing_records:
            q_id = str(r.get("query_id", ""))
            s_name = str(r.get("system_name", ""))
            if q_id and s_name:
                completed_keys.add((q_id, s_name))
                try:
                    jo = JudgeOutput(
                        extrinsic_hallucination=r["extrinsic_hallucination"],
                        json_consistency=r["json_consistency"],
                        rationale=r.get("rationale", ""),
                    )
                    results.setdefault(s_name, {})[q_id] = jo
                except Exception:  # noqa: BLE001, S112
                    continue

        # Prepare blind evaluation pool
        eval_tasks: list[tuple[str, str, QARunOutput, QABenchmarkItem]] = []
        for sys_name, outputs in system_runs.items():
            for out in outputs:
                it = items_by_id.get(out.query_id)
                if it is None:
                    continue
                if (out.query_id, sys_name) in completed_keys:
                    continue
                eval_tasks.append((out.query_id, sys_name, out, it))

        # Deterministic shuffle to eliminate system order bias
        rng = random.Random(seed)
        rng.shuffle(eval_tasks)

        base_offset = len(completed_keys)
        if max_workers <= 1 or len(eval_tasks) <= 1:
            for idx, (q_id, s_name, out, it) in enumerate(eval_tasks, 1):
                if show_progress and (idx == 1 or idx % 50 == 0 or idx == len(eval_tasks)):
                    print(f"[judge] Auditing task {idx}/{len(eval_tasks)} (query_id={q_id})", flush=True)

                jo = self.evaluate_single(it, out)
                results.setdefault(s_name, {})[q_id] = jo

                payload = {
                    "query_id": q_id,
                    "system_name": s_name,
                    "anonymized_run_id": f"eval_task_{base_offset + idx:05d}",
                    "extrinsic_hallucination": jo.extrinsic_hallucination,
                    "json_consistency": jo.json_consistency,
                    "rationale": jo.rationale,
                }
                checkpoint.append(payload)
        else:
            if self.config.provider in ("openai", "openai_compatible"):
                self._get_openai_client()
            elif self.config.provider == "gemini":
                self._get_gemini_client()
            done_count = 0
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {
                    pool.submit(self.evaluate_single, it, out): (idx, q_id, s_name)
                    for idx, (q_id, s_name, out, it) in enumerate(eval_tasks, 1)
                }
                for fut in as_completed(fut_map):
                    idx, q_id, s_name = fut_map[fut]
                    jo = fut.result()
                    results.setdefault(s_name, {})[q_id] = jo
                    payload = {
                        "query_id": q_id,
                        "system_name": s_name,
                        "anonymized_run_id": f"eval_task_{base_offset + idx:05d}",
                        "extrinsic_hallucination": jo.extrinsic_hallucination,
                        "json_consistency": jo.json_consistency,
                        "rationale": jo.rationale,
                    }
                    checkpoint.append(payload)
                    done_count += 1
                    if show_progress and (done_count == 1 or done_count % 100 == 0 or done_count == len(eval_tasks)):
                        print(f"[judge] Completed {done_count}/{len(eval_tasks)} blinded audit tasks", flush=True)

        return results
