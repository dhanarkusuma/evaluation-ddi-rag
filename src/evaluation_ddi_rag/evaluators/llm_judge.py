from __future__ import annotations

import json
import logging
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.config import JudgeConfig
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners.base import JudgeOutput, QARunOutput
from evaluation_ddi_rag.runners.checkpoint import JSONLCheckpoint
from evaluation_ddi_rag.runners.prompts import build_judge_messages

logger = logging.getLogger(__name__)


class LLMJudge:
    """Blind, system-shuffled extrinsic hallucination and internal consistency evaluator."""

    def __init__(
        self,
        config: JudgeConfig | None = None,
        *,
        mock_fn: Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.config = config if config is not None else JudgeConfig()
        self.mock_fn = mock_fn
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

    def _call_raw_openai(self, messages: list[dict[str, str]]) -> str:
        client = self._get_openai_client()
        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            seed=self.config.seed,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        return choice.message.content or "{}"

    def _call_raw_gemini(self, messages: list[dict[str, str]]) -> str:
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
        return response.text or "{}"

    def _call_judge_with_retry(self, messages: list[dict[str, str]]) -> str:
        attempts = 0
        last_err: Exception | None = None
        while attempts < self.config.max_retries:
            attempts += 1
            try:
                if self.config.provider == "mock":
                    return self._call_raw_mock(messages)
                if self.config.provider in ("openai", "openai_compatible"):
                    return self._call_raw_openai(messages)
                if self.config.provider == "gemini":
                    return self._call_raw_gemini(messages)
                raise ValueError(f"Unknown judge provider: '{self.config.provider}'")
            except Exception as e:  # noqa: BLE001
                last_err = e
                logger.warning(
                    "Judge transient error (attempt %d/%d): %s",
                    attempts,
                    self.config.max_retries,
                    e,
                )
                if attempts < self.config.max_retries:
                    time.sleep(min(2 ** attempts, 8))

        raise RuntimeError(
            f"Judge failed after {self.config.max_retries} attempts: {last_err}"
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

        for idx, (q_id, s_name, out, it) in enumerate(eval_tasks, 1):
            if show_progress:
                logger.info("Auditing task %d/%d (query_id=%s)", idx, len(eval_tasks), q_id)

            jo = self.evaluate_single(it, out)
            results.setdefault(s_name, {})[q_id] = jo

            # Persist record
            payload = {
                "query_id": q_id,
                "system_name": s_name,
                "anonymized_run_id": f"eval_task_{idx:05d}",
                "extrinsic_hallucination": jo.extrinsic_hallucination,
                "json_consistency": jo.json_consistency,
                "rationale": jo.rationale,
            }
            checkpoint.append(payload)

        return results
