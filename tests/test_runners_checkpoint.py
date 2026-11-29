from __future__ import annotations

import json
from pathlib import Path

from evaluation_ddi_rag.config import QAConfig
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners import (
    JSONLCheckpoint,
    NoRAGAdapter,
    RetrievalResult,
    SharedLLMGenerator,
)


class MockRetryingAdapter:
    """Mock adapter returning controlled contexts for 10 queries."""

    system_name: str = "mock_adapter"

    def retrieve(self, query: str) -> RetrievalResult:
        if "fail_parse" in query:
            context = "Some text with broken json response trigger"
        elif "interact" in query:
            context = "Evidence: DrugA and DrugB have Major interaction."
        else:
            context = "NO_DDI_FOUND_IN_RETRIEVAL"

        return RetrievalResult(
            context_text=context,
            retrieved_pairs=(("101", "102"),) if "interact" in query else (),
            retrieval_latency_ms=12.5,
            linked_rxcuis=("101", "102"),
            unresolved_mentions=(),
            pairwise_statuses={},
        )


def _make_10_test_items() -> list[QABenchmarkItem]:
    items: list[QABenchmarkItem] = []
    for i in range(1, 11):
        if i == 5:
            # Query triggering a JSON parse error
            user_q = f"Query {i} please fail_parse"
        elif i % 2 == 0:
            user_q = f"Query {i} do they interact?"
        else:
            user_q = f"Query {i} safe check"

        item = QABenchmarkItem(
            query_id=f"q_{i:04d}",
            base_group_id=f"group_{i:04d}",
            sampling_type="one_interaction",
            topology="pair",
            is_negative=(i % 2 != 0),
            user_query=user_q,
            entities=(
                EvalEntity("DrugA", "101", "DrugA", "Canonical"),
                EvalEntity("DrugB", "102", "DrugB", "Canonical"),
            ),
            ground_truth_interactions=(),
        )
        items.append(item)
    return items


def test_norag_adapter() -> None:
    adapter = NoRAGAdapter()
    assert adapter.system_name == "no_rag"
    res = adapter.retrieve("Can aspirin and warfarin be taken together?")
    assert res.context_text == ""
    assert res.retrieved_pairs == ()
    assert res.retrieval_latency_ms == 0.0


def test_checkpoint_append_and_resume(tmp_path: Path) -> None:
    ckpt_file = tmp_path / "test_checkpoint.jsonl"
    ckpt = JSONLCheckpoint(ckpt_file)

    assert ckpt.load_completed_query_ids() == set()

    record1 = {
        "query_id": "q_0001",
        "system_name": "mock",
        "retrieved_context": "test",
        "retrieved_pairs": [],
        "telemetry": {},
    }
    ckpt.append(record1)

    assert ckpt.load_completed_query_ids() == {"q_0001"}
    records = ckpt.load_all()
    assert len(records) == 1
    assert records[0]["query_id"] == "q_0001"


def test_generator_mock_retry_and_parse_error(tmp_path: Path) -> None:
    # Custom mock function simulating parse failure on item 5
    def custom_mock(messages: list[dict[str, str]]) -> str:
        last_content = messages[-1]["content"]
        if "fail_parse" in last_content:
            return "This is NOT valid JSON {{{ bad format"
        if "interact" in last_content:
            return json.dumps({
                "has_interaction": True,
                "interactions": [
                    {
                        "drug_a": "DrugA",
                        "drug_b": "DrugB",
                        "severity": "Major",
                        "interaction_categories": ["Metabolism"],
                    }
                ],
                "answer": "DrugA and DrugB interact with Major severity.",
            })
        return json.dumps({
            "has_interaction": False,
            "interactions": [],
            "answer": "No interaction found in evidence.",
        })

    config = QAConfig(provider="mock", max_retries=2)
    generator = SharedLLMGenerator(config=config, mock_fn=custom_mock)
    adapter = MockRetryingAdapter()
    items = _make_10_test_items()

    ckpt_path = tmp_path / "smoke_run.jsonl"

    # 1. Run first 4 items simulating a crash before completing all 10
    first_batch = items[:4]
    outputs_batch1 = generator.run_benchmark(
        adapter, first_batch, checkpoint_path=ckpt_path
    )
    assert len(outputs_batch1) == 4

    checkpoint = JSONLCheckpoint(ckpt_path)
    assert len(checkpoint.load_completed_query_ids()) == 4

    # 2. Resume benchmark with all 10 items
    outputs_all = generator.run_benchmark(
        adapter, items, checkpoint_path=ckpt_path
    )
    assert len(outputs_all) == 10
    assert len(checkpoint.load_completed_query_ids()) == 10

    # Verify item 5 had parse_error logged cleanly without crashing the batch
    item_5_output = next(o for o in outputs_all if o.query_id == "q_0005")
    assert item_5_output.parse_error is True
    assert item_5_output.error_message is not None
    assert "JSON parse/validation error" in item_5_output.error_message
    assert item_5_output.llm_output is not None
    assert item_5_output.llm_output.has_interaction is False

    # Verify item 2 had valid interaction extracted
    item_2_output = next(o for o in outputs_all if o.query_id == "q_0002")
    assert item_2_output.parse_error is False
    assert item_2_output.llm_output is not None
    assert item_2_output.llm_output.has_interaction is True
    assert len(item_2_output.llm_output.interactions) == 1
    assert item_2_output.llm_output.interactions[0].severity == "Major"

    # Verify telemetry exists on all records
    for out in outputs_all:
        assert out.telemetry.retrieval_latency_ms >= 0.0
        assert out.telemetry.generation_latency_ms >= 0.0
        assert out.telemetry.prompt_tokens > 0
        assert out.telemetry.completion_tokens > 0
