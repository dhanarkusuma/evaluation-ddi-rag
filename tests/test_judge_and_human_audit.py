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
from evaluation_ddi_rag.runners import (
    LLMOutput,
    QARunOutput,
    TokenRateLimiter,
    compute_backoff_seconds,
    is_rate_limit_error,
    parse_retry_after_seconds,
)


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


def test_judge_429_rate_limiter_and_retry_after_parsing() -> None:
    err_msg = (
        "Error code: 429 - Rate limit reached for gpt-4o in organization "
        "org-example on tokens per min (TPM): Limit 450000, Used 450000, "
        "Requested 755. Please try again in 101ms."
    )
    exc = RuntimeError(err_msg)
    assert is_rate_limit_error(exc) is True
    retry_hint = parse_retry_after_seconds(exc)
    assert retry_hint is not None
    assert abs(retry_hint - 0.101) < 1e-6

    backoff_1 = compute_backoff_seconds(exc, attempt=1)
    backoff_3 = compute_backoff_seconds(exc, attempt=3)
    assert 0.5 <= backoff_1 <= 2.0
    assert backoff_3 > backoff_1

    # Verify GCRA TokenRateLimiter staggers slots smoothly under 450k TPM * 0.80 = 360k TPM (6000 tok/s)
    fake_now = [100.0]
    slept: list[float] = []

    def fake_clock() -> float:
        return fake_now[0]

    def fake_sleep(dt: float) -> None:
        slept.append(dt)
        fake_now[0] += dt

    limiter = TokenRateLimiter(
        tpm_limit=450_000,
        safety_margin=0.80,
        burst_window_seconds=0.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    # 1st acquire of 3000 tokens -> immediate (0s sleep), advances next_free_time by 0.5s
    assert limiter.acquire(3000) == 0.0
    # 2nd acquire of 3000 tokens at same timestamp -> sleeps 0.5s
    w2 = limiter.acquire(3000)
    assert abs(w2 - 0.5) < 1e-6
    # Explicit 429 cooldown pushes schedule forward
    limiter.notify_rate_limit(2.0)
    w3 = limiter.acquire(600)
    assert abs(w3 - 2.0) < 1e-6

    # Verify JudgeConfig auto-defaults gpt-4o to 450,000 TPM when unset
    cfg = JudgeConfig.from_env(env_path=None)
    assert cfg.safety_margin == 0.85


def test_outcome_stratified_human_audit_and_imbalance_metrics(tmp_path: Path) -> None:
    import json

    from evaluation_ddi_rag.runners.base import JudgeOutput

    items: list[QABenchmarkItem] = []
    run_outputs: list[QARunOutput] = []
    judge_records: dict[str, dict[str, JudgeOutput]] = {"sys_a": {}}

    for i in range(1, 31):
        q_id = f"q_{i:04d}"
        items.append(
            QABenchmarkItem(
                query_id=q_id,
                base_group_id=f"bg_{i:04d}",
                sampling_type="one_interaction",
                topology="pair",
                is_negative=False,
                user_query=f"Check DDI for pair {i}",
                entities=(
                    EvalEntity("DrugA", "1191", "DrugA", "Canonical"),
                    EvalEntity("DrugB", "11289", "DrugB", "Canonical"),
                ),
                ground_truth_interactions=(),
            )
        )
        run_outputs.append(
            QARunOutput(
                query_id=q_id,
                system_name="sys_a",
                retrieved_context=f"Context {i}",
                retrieved_pairs=[("1191", "11289")],
                llm_output=LLMOutput(
                    has_interaction=True,
                    interactions=[],
                    answer=f"Answer {i}",
                ),
            )
        )
        if i <= 4:
            jo = JudgeOutput(extrinsic_hallucination=0, json_consistency=0, rationale="Inconsistent")
        elif i <= 10:
            jo = JudgeOutput(extrinsic_hallucination=1, json_consistency=1, rationale="Hallucinated")
        else:
            jo = JudgeOutput(extrinsic_hallucination=0, json_consistency=1, rationale="Clean")
        judge_records["sys_a"][q_id] = jo

    audit_csv = tmp_path / "stratified.csv"
    key_file = tmp_path / "stratified.key.json"
    export_human_audit_csv(
        items=items,
        system_runs={"sys_a": run_outputs},
        out_csv_path=audit_csv,
        key_file_path=key_file,
        n_samples=12,
        seed=101,
        judge_records=judge_records,
        min_judge_hallucination=4,
        min_judge_consistency_fail=3,
        exclude_pairs={("sys_a", "q_0030")},
    )

    key_map = json.loads(key_file.read_text(encoding="utf-8"))
    assert len(key_map) == 12
    assert all(m["query_id"] != "q_0030" for m in key_map.values())
    strata = [m["judge_stratum"] for m in key_map.values()]
    assert strata.count("JUDGE_CONSISTENCY_FAIL") == 3
    assert strata.count("JUDGE_HALLUCINATION_ONLY") == 4
    assert strata.count("JUDGE_CLEAN") == 5
    assert all(m["sampling_weight"] > 0 for m in key_map.values())

    # Simulate realistic human labels matching Judge on 11/12 (1 FP on hallucination)
    with open(audit_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    flipped = False
    for row in rows:
        meta = key_map[row["audit_id"]]
        jo = judge_records[meta["system_name"]][meta["query_id"]]
        h_hal = jo.extrinsic_hallucination
        if h_hal == 1 and not flipped:
            h_hal = 0
            flipped = True
        row["human_extrinsic_hallucination"] = str(h_hal)
        row["human_json_consistency"] = str(jo.json_consistency)

    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    res = compute_human_audit_agreement(audit_csv, judge_records, key_file)
    assert res["n_annotated"] == 12
    assert res["hallucination_gwet_ac1"] is not None
    assert res["hallucination_pabak"] is not None
    assert res["consistency_cohen_kappa"] == 1.0
    assert res["consistency_details"]["degenerate_zero_variance"] is False
    assert "population_weighted" in res
    assert "per_system" in res and "sys_a" in res["per_system"]

