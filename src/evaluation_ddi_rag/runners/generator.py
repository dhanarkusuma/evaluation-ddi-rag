from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.config import QAConfig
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
from evaluation_ddi_rag.runners.prompts import build_qa_messages

logger = logging.getLogger(__name__)


class SharedLLMGenerator:
    """Locked generator executing standardized inference and JSON schema parsing."""

    def __init__(
        self,
        config: QAConfig | None = None,
        *,
        mock_fn: Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.config = config if config is not None else QAConfig()
        self.mock_fn = mock_fn
        self._openai_client: Any = None
        self._gemini_client: Any = None

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as err:
                raise ImportError(
                    "openai package is required for OpenAI provider. Run 'uv add openai'."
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
        self, messages: list[dict[str, str]]
    ) -> tuple[str, int, int]:
        client = self._get_openai_client()
        response = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            seed=self.config.seed,
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        content = choice.message.content or "{}"
        p_tok = getattr(response.usage, "prompt_tokens", 0) if response.usage else 0
        c_tok = getattr(response.usage, "completion_tokens", 0) if response.usage else 0
        return content, p_tok, c_tok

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
        while attempts < self.config.max_retries:
            attempts += 1
            try:
                if self.config.provider == "mock":
                    return self._generate_raw_mock(messages)
                if self.config.provider in ("openai", "openai_compatible"):
                    return self._generate_raw_openai(messages)
                if self.config.provider == "gemini":
                    return self._generate_raw_gemini(messages)
                raise ValueError(f"Unknown generator provider: '{self.config.provider}'")
            except Exception as e:  # noqa: BLE001
                last_err = e
                logger.warning(
                    "Transient error during generation (attempt %d/%d): %s",
                    attempts,
                    self.config.max_retries,
                    e,
                )
                if attempts < self.config.max_retries:
                    time.sleep(min(2 ** attempts, 8))

        raise RuntimeError(
            f"Failed LLM generation after {self.config.max_retries} attempts: {last_err}"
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
                # Clean possible markdown wrap if returned
                clean_text = raw_text.strip()
                if clean_text.startswith("```json"):
                    clean_text = clean_text.removeprefix("```json").strip()
                elif clean_text.startswith("```"):
                    clean_text = clean_text.removeprefix("```").strip()
                if clean_text.endswith("```"):
                    clean_text = clean_text.removesuffix("```").strip()

                parsed_json = json.loads(clean_text)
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
        show_progress: bool = False,
    ) -> list[QARunOutput]:
        """Execute benchmark evaluation with crash-safe JSONL checkpointing and idempotent resume."""
        checkpoint = JSONLCheckpoint(checkpoint_path)
        completed_ids = checkpoint.load_completed_query_ids()
        existing_outputs = {
            rec.query_id: rec for rec in checkpoint.load_qa_outputs()
        }

        results: list[QARunOutput] = []
        for idx, item in enumerate(items, 1):
            if item.query_id in completed_ids and item.query_id in existing_outputs:
                results.append(existing_outputs[item.query_id])
                continue

            if show_progress:
                logger.info(
                    "[%s] Processing %d/%d (query_id=%s)",
                    adapter.system_name,
                    idx,
                    len(items),
                    item.query_id,
                )

            run_output = self.run_item(adapter, item)
            checkpoint.append(run_output)
            existing_outputs[item.query_id] = run_output
            results.append(run_output)

        return results
