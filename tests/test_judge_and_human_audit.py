from __future__ import annotations

import csv
from pathlib import Path

from evaluation_ddi_rag.config import JudgeConfig
from evaluation_ddi_rag.evaluators import (
    LLMJudge,
    compute_human_audit_agreement,
    export_human_audit_csv,
)
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import QABenchmarkItem
from evaluation_ddi_rag.runners import LLMOutput, QARunOutput


def test_llm_judge_and_human_audit(tmp_path: Path) -> None:
    # 1. Build test items across 5 categories
    categories = [
        "one_interaction",
        "chained_interaction",
        "mixed_complexity",
        "high_level_full_brand_alias",
        "negative_interaction",
    ]

    items: list[QABenchmarkItem] = []
    run_outputs: list[QARunOutput] = []

    for i in range(1, 26):
        cat = categories[(i - 1) % len(categories)]
        q_id = f"q_{i:04d}"
        it = QABenchmarkItem(
            query_id=q_id,
            base_group_id=f"bg_{i:04d}",
            sampling_type=cat,  # type: ignore[arg-type]
            topology="pair",
            is_negative=(cat == "negative_interaction"),
            user_query=f"Can DrugA and DrugB be used safely ({i})?",
            entities=(
                EvalEntity("DrugA", "1191", "DrugA", "Canonical"),
                EvalEntity("DrugB", "11289", "DrugB", "Canonical"),
            ),
            ground_truth_interactions=(),
        )
        items.append(it)

        out = QARunOutput(
            query_id=q_id,
            system_name="hybrid_5_3",
            retrieved_context="Context for query " + q_id,
            retrieved_pairs=[("1191", "11289")],
            llm_output=LLMOutput(
                has_interaction=True,
                interactions=[],
                answer=f"Answer for {q_id}",
            ),
        )
        run_outputs.append(out)

    system_runs = {"hybrid_5_3": run_outputs}

    # 2. Test LLMJudge with mock
    judge_ckpt = tmp_path / "judge_ckpt.jsonl"
    judge = LLMJudge(config=JudgeConfig(provider="mock"))

    judge_results = judge.evaluate_runs(
        items=items,
        system_runs=system_runs,
        checkpoint_path=judge_ckpt,
        seed=42,
    )

    assert "hybrid_5_3" in judge_results
    assert len(judge_results["hybrid_5_3"]) == 25
    for q_id, jo in judge_results["hybrid_5_3"].items():
        assert jo.extrinsic_hallucination in (0, 1)
        assert jo.json_consistency in (0, 1)
        assert len(jo.rationale) > 0

    # 3. Test export_human_audit_csv
    audit_csv = tmp_path / "human_audit.csv"
    key_file = tmp_path / "human_audit.key.json"

    exported_path = export_human_audit_csv(
        items=items,
        system_runs=system_runs,
        out_csv_path=audit_csv,
        key_file_path=key_file,
        n_samples=15,
        seed=42,
    )

    assert exported_path.exists()
    assert key_file.exists()

    with open(audit_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15
    for row in rows:
        assert row["audit_id"].startswith("AUDIT_")
        assert "user_query" in row
        assert "llm_answer" in row
        # Blinded: system_name must NOT appear as a column
        assert "system_name" not in row

    # 4. Simulate human annotations and test compute_human_audit_agreement
    for row in rows:
        row["human_extrinsic_hallucination"] = "0"
        row["human_json_consistency"] = "1"

    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    agreement = compute_human_audit_agreement(
        human_csv_path=audit_csv,
        judge_records=judge_results,
        key_file_path=key_file,
    )

    assert agreement["n_annotated"] == 15
    assert agreement["hallucination_agreement_pct"] >= 0.0
    assert agreement["consistency_agreement_pct"] >= 0.0
