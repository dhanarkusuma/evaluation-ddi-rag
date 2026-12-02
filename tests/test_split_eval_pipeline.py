from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import pytest

from evaluation_ddi_rag.cli import build_parser
from evaluation_ddi_rag.config import JudgeConfig
from evaluation_ddi_rag.evaluators import (
    LLMJudge,
    compute_judge_input_hash,
    load_judge_records,
)
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import (
    GroundTruthInteraction,
    QABenchmarkItem,
    write_qa_benchmark,
)
from evaluation_ddi_rag.runners import (
    JSONLCheckpoint,
    LLMOutput,
    QARunOutput,
)


def _make_sample_items(n: int = 4) -> list[QABenchmarkItem]:
    gt = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=(
            "Interaction involving blood and blood forming organs drugs",
        ),
        resolution_type="IN-IN",
    )
    items: list[QABenchmarkItem] = []
    for idx in range(1, n + 1):
        is_neg = idx % 2 == 0
        items.append(
            QABenchmarkItem(
                query_id=f"q_{idx:04d}",
                base_group_id=f"bg_{idx:04d}",
                sampling_type="negative_interaction" if is_neg else "one_interaction",
                topology="pair",
                is_negative=is_neg,
                negative_subtype="hard_in_corpus" if is_neg else None,
                user_query=f"Clinical DDI check #{idx}: warfarin and aspirin?",
                entities=(
                    EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
                    EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
                ),
                ground_truth_interactions=() if is_neg else (gt,),
            )
        )
    return items


def test_judge_provenance_hash_stale_detection_and_fallback_retry(
    tmp_path: Path,
) -> None:
    items = _make_sample_items(2)
    out_orig = LLMOutput(
        has_interaction=False,
        interactions=[],
        answer="No documented interaction found.",
    )
    h1 = compute_judge_input_hash(items[0].user_query, "ctx A", out_orig)
    h2 = compute_judge_input_hash(items[0].user_query, "ctx A", out_orig)
    h_changed = compute_judge_input_hash(
        items[0].user_query,
        "ctx A",
        LLMOutput(has_interaction=True, interactions=[], answer="Changed answer."),
    )
    assert h1 == h2
    assert h1.startswith("sha256:")
    assert h1 != h_changed

    system_runs: dict[str, list[QARunOutput]] = {
        "hybrid_k2_5_3": [
            QARunOutput(
                query_id=it.query_id,
                system_name="hybrid_k2_5_3",
                retrieved_context=f"Hybrid ctx {it.query_id}",
                llm_output=out_orig,
            )
            for it in items
        ],
        "kg_ddi": [
            QARunOutput(
                query_id=it.query_id,
                system_name="kg_ddi",
                retrieved_context=f"KG ctx {it.query_id}",
                llm_output=out_orig,
            )
            for it in items
        ],
    }

    call_log: list[str] = []
    fail_first_kg_q2 = {"active": True}

    def stateful_mock(messages: list[dict[str, str]]) -> str:
        user_prompt = messages[-1]["content"]
        call_log.append(user_prompt)
        if fail_first_kg_q2["active"] and "KG ctx q_0002" in user_prompt:
            return "BROKEN JSON {{{ not parseable"
        return json.dumps(
            {
                "extrinsic_hallucination": 0,
                "json_consistency": 1,
                "rationale": "Grounded and consistent.",
            }
        )

    judge_ckpt = tmp_path / "judge_eval.jsonl"
    judge = LLMJudge(
        config=JudgeConfig(provider="mock", model="mock-judge-v1"),
        mock_fn=stateful_mock,
    )

    # Run 1: 4 tasks executed, 1 hits parse fallback (KG q_0002)
    judge.evaluate_runs(items=items, system_runs=system_runs, checkpoint_path=judge_ckpt)
    assert len(call_log) == 4
    assert judge.last_run_summary is not None
    assert judge.last_run_summary.newly_judged == 4
    assert judge.last_run_summary.remaining_parse_fallbacks == 1

    loaded_1 = load_judge_records(judge_ckpt)
    assert loaded_1.unique_pairs_loaded == 4
    assert loaded_1.parse_fallback_count == 1
    assert loaded_1.legacy_no_hash_count == 0
    assert loaded_1.models_observed == ("mock-judge-v1",)

    # Run 2: Fix mock -> auto-retries ONLY the 1 parse_fallback entry
    fail_first_kg_q2["active"] = False
    call_log.clear()
    judge.evaluate_runs(items=items, system_runs=system_runs, checkpoint_path=judge_ckpt)
    assert len(call_log) == 1
    assert judge.last_run_summary is not None
    assert judge.last_run_summary.reused_from_cache == 3
    assert judge.last_run_summary.fallback_retry_count == 1
    assert judge.last_run_summary.newly_judged == 1
    assert judge.last_run_summary.remaining_parse_fallbacks == 0

    loaded_2 = load_judge_records(judge_ckpt)
    assert loaded_2.total_lines_loaded == 5
    assert loaded_2.unique_pairs_loaded == 4
    assert loaded_2.duplicate_overwrites == 1
    assert loaded_2.parse_fallback_count == 0

    # Run 3: Identical inputs -> 100% cache hit (0 API calls)
    call_log.clear()
    judge.evaluate_runs(items=items, system_runs=system_runs, checkpoint_path=judge_ckpt)
    assert len(call_log) == 0
    assert judge.last_run_summary is not None
    assert judge.last_run_summary.reused_from_cache == 4

    # Mutate 1 prediction in kg_ddi (simulating a single-arm re-prediction)
    system_runs["kg_ddi"][0] = system_runs["kg_ddi"][0].model_copy(
        update={
            "llm_output": LLMOutput(
                has_interaction=True,
                interactions=[],
                answer="Updated KG answer after ContextBuilder fix.",
            )
        }
    )

    # stale_policy='error' must fail fast without calling LLM
    with pytest.raises(ValueError, match="kg_ddi:q_0001"):
        judge.evaluate_runs(
            items=items,
            system_runs=system_runs,
            checkpoint_path=judge_ckpt,
            stale_policy="error",
        )
    assert len(call_log) == 0

    # stale_policy='ignore' must reuse old verdict with 0 LLM calls
    judge.evaluate_runs(
        items=items,
        system_runs=system_runs,
        checkpoint_path=judge_ckpt,
        stale_policy="ignore",
    )
    assert len(call_log) == 0

    # stale_policy='rejudge' (default) re-audits ONLY the 1 mutated (kg_ddi, q_0001) pair
    judge.evaluate_runs(
        items=items,
        system_runs=system_runs,
        checkpoint_path=judge_ckpt,
        stale_policy="rejudge",
    )
    assert len(call_log) == 1
    assert judge.last_run_summary is not None
    assert judge.last_run_summary.stale_count == 1
    assert judge.last_run_summary.reused_from_cache == 3
    assert judge.last_run_summary.newly_judged == 1

    # Legacy checkpoint compatibility (no input_hash, no parse_fallback field)
    legacy_ckpt = tmp_path / "legacy_judge.jsonl"
    legacy_ckpt.write_text(
        json.dumps(
            {
                "query_id": "q_0001",
                "system_name": "no_rag",
                "anonymized_run_id": "eval_task_00001",
                "extrinsic_hallucination": 0,
                "json_consistency": 1,
                "rationale": "Parse fallback: malformed output",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    legacy_loaded = load_judge_records(legacy_ckpt)
    assert legacy_loaded.unique_pairs_loaded == 1
    assert legacy_loaded.legacy_no_hash_count == 1
    assert legacy_loaded.parse_fallback_count == 1


def test_cli_split_pipeline_end_to_end_and_offline_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    items = _make_sample_items(4)
    bench_path = tmp_path / "qa_benchmark.jsonl"
    write_qa_benchmark(items, bench_path)

    # Custom .env setting live OpenAI Judge with NO API keys to prove offline safety
    custom_env = tmp_path / "isolated.env"
    custom_env.write_text(
        "JUDGE_PROVIDER=openai\nJUDGE_MODEL=gpt-4o\nJUDGE_API_KEY=\nOPENAI_API_KEY=\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)

    parser = build_parser()

    # 1. Stage A1: Generate predictions (mock)
    pred_file = tmp_path / "outputs" / "qa_no_rag.jsonl"
    args_run = parser.parse_args(
        [
            "run-qa",
            "--system",
            "no_rag",
            "--benchmark",
            str(bench_path),
            "--out",
            str(pred_file),
            "--provider",
            "mock",
            "--env-file",
            str(custom_env),
        ]
    )
    assert args_run.func(args_run) == 0
    assert pred_file.exists()

    # 2. Stage A2: Verify predictions & emit prediction_manifest.json
    pred_manifest = tmp_path / "outputs" / "prediction_manifest.json"
    args_verify = parser.parse_args(
        [
            "verify-predictions",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={pred_file}",
            "--manifest-out",
            str(pred_manifest),
        ]
    )
    assert args_verify.func(args_verify) == 0
    assert pred_manifest.exists()
    manifest_data = json.loads(pred_manifest.read_text(encoding="utf-8"))
    assert manifest_data["benchmark"]["total_queries"] == 4
    assert manifest_data["systems"]["no_rag"]["unique_query_ids"] == 4
    assert manifest_data["systems"]["no_rag"]["missing_query_ids"] == 0

    # 3. Stage A3: Deterministic-only report ($0, no Judge)
    det_report = tmp_path / "reports" / "comparative_report_deterministic.json"
    args_det = parser.parse_args(
        [
            "evaluate-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={pred_file}",
            "--out",
            str(det_report),
        ]
    )
    assert args_det.func(args_det) == 0
    det_json = json.loads(det_report.read_text(encoding="utf-8"))
    assert det_json["metadata"]["judge"]["mode"] == "none"
    assert "judge" not in det_json["overall"]["no_rag"]

    # 4. Stage B1: Judge dry-run (configured with openai gpt-4o & NO API key -> 0 network calls!)
    judge_file = tmp_path / "outputs" / "judge_eval.jsonl"
    capsys.readouterr()
    args_dry = parser.parse_args(
        [
            "judge-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={pred_file}",
            "--out",
            str(judge_file),
            "--env-file",
            str(custom_env),
            "--dry-run",
            "--json",
        ]
    )
    assert args_dry.func(args_dry) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["plan"]["expected_tasks"] == 4
    assert dry_out["plan"]["pending_tasks"] == 4
    assert dry_out["plan"]["estimated_total_tokens"] > 0
    assert not judge_file.exists()

    # 5. Stage B2: Execute isolated Blind Judge (with --provider mock override)
    judge_manifest = tmp_path / "outputs" / "judge_manifest.json"
    args_judge = parser.parse_args(
        [
            "judge-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={pred_file}",
            "--out",
            str(judge_file),
            "--manifest-out",
            str(judge_manifest),
            "--provider",
            "mock",
            "--env-file",
            str(custom_env),
        ]
    )
    assert args_judge.func(args_judge) == 0
    assert judge_file.exists()
    assert judge_manifest.exists()
    jm_data = json.loads(judge_manifest.read_text(encoding="utf-8"))
    assert jm_data["summary"]["newly_judged"] == 4
    assert jm_data["prediction_manifest_path"] == str(pred_manifest)

    # 6. Stage B3: Offline final report assembly (--judge-results with openai env & NO API key!)
    final_report = tmp_path / "reports" / "comparative_report.json"
    args_final = parser.parse_args(
        [
            "evaluate-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={pred_file}",
            "--judge-results",
            str(judge_file),
            "--out",
            str(final_report),
            "--env-file",
            str(custom_env),
        ]
    )
    assert args_final.func(args_final) == 0
    final_json = json.loads(final_report.read_text(encoding="utf-8"))
    assert final_json["metadata"]["judge"]["mode"] == "offline_results"
    assert final_json["overall"]["no_rag"]["judge"]["evaluated_queries"] == 4

    # 7. Stage B4: Human audit export & agreement scoring
    audit_csv = tmp_path / "reports" / "human_audit.csv"
    audit_key = tmp_path / "reports" / "human_audit.key.json"
    args_exp = parser.parse_args(
        [
            "export-human-audit",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={pred_file}",
            "--n",
            "4",
            "--out",
            str(audit_csv),
            "--key-file",
            str(audit_key),
        ]
    )
    assert args_exp.func(args_exp) == 0
    with open(audit_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["human_extrinsic_hallucination"] = "0"
        r["human_json_consistency"] = "1"
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    agree_out = tmp_path / "reports" / "human_audit_agreement.json"
    args_score = parser.parse_args(
        [
            "score-human-audit",
            "--csv",
            str(audit_csv),
            "--key-file",
            str(audit_key),
            "--judge-checkpoint",
            str(judge_file),
            "--out",
            str(agree_out),
        ]
    )
    assert args_score.func(args_score) == 0
    agree_data = json.loads(agree_out.read_text(encoding="utf-8"))
    assert agree_data["n_annotated"] == 4
    assert agree_data["hallucination_agreement_pct"] == 100.0


def test_cli_split_pipeline_validation_guards(tmp_path: Path) -> None:
    items = _make_sample_items(4)
    bench_path = tmp_path / "qa_benchmark.jsonl"
    write_qa_benchmark(items, bench_path)

    # Write an incomplete prediction file (only 3 of 4 queries)
    partial_pred = tmp_path / "qa_partial.jsonl"
    ckpt = JSONLCheckpoint(partial_pred)
    for it in items[:3]:
        ckpt.append(
            QARunOutput(
                query_id=it.query_id,
                system_name="no_rag",
                retrieved_context="",
                llm_output=LLMOutput(
                    has_interaction=False,
                    interactions=[],
                    answer="No interaction.",
                ),
            )
        )

    parser = build_parser()

    # verify-predictions fails on incomplete file unless --allow-partial
    args_v_fail = parser.parse_args(
        [
            "verify-predictions",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--no-manifest",
        ]
    )
    assert args_v_fail.func(args_v_fail) == 1

    args_v_ok = parser.parse_args(
        [
            "verify-predictions",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--allow-partial",
            "--no-manifest",
        ]
    )
    assert args_v_ok.func(args_v_ok) == 0

    # judge-qa fails on incomplete prediction file without --allow-partial
    judge_file = tmp_path / "judge_partial.jsonl"
    args_j_fail = parser.parse_args(
        [
            "judge-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--out",
            str(judge_file),
            "--provider",
            "mock",
        ]
    )
    assert args_j_fail.func(args_j_fail) == 1

    # Complete the 4th prediction, then judge only 2 items (--limit 2)
    ckpt.append(
        QARunOutput(
            query_id=items[3].query_id,
            system_name="no_rag",
            retrieved_context="",
            llm_output=LLMOutput(
                has_interaction=False,
                interactions=[],
                answer="No interaction.",
            ),
        )
    )
    args_j_lim = parser.parse_args(
        [
            "judge-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--out",
            str(judge_file),
            "--provider",
            "mock",
            "--limit",
            "2",
            "--no-manifest",
        ]
    )
    assert args_j_lim.func(args_j_lim) == 0

    # Combining --with-judge and --judge-results is rejected with exit code 2
    args_conflict = parser.parse_args(
        [
            "evaluate-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--with-judge",
            "--judge-results",
            str(judge_file),
            "--out",
            str(tmp_path / "rep.json"),
        ]
    )
    assert args_conflict.func(args_conflict) == 2

    # Partial --judge-results fails unless --allow-partial-judge is set
    args_partial_fail = parser.parse_args(
        [
            "evaluate-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--judge-results",
            str(judge_file),
            "--out",
            str(tmp_path / "rep_fail.json"),
        ]
    )
    assert args_partial_fail.func(args_partial_fail) == 1

    args_partial_ok = parser.parse_args(
        [
            "evaluate-qa",
            "--benchmark",
            str(bench_path),
            "--systems",
            f"no_rag={partial_pred}",
            "--judge-results",
            str(judge_file),
            "--allow-partial-judge",
            "--out",
            str(tmp_path / "rep_ok.json"),
        ]
    )
    assert args_partial_ok.func(args_partial_ok) == 0


def test_split_shell_scripts_readonly_status(tmp_path: Path) -> None:
    """Verify read-only `status` action on split shell scripts without running any live stages."""
    repo_root = Path(__file__).resolve().parents[1]
    items = _make_sample_items(3)
    bench_path = tmp_path / "bench.jsonl"
    write_qa_benchmark(items, bench_path)

    out_dir = tmp_path / "out"
    rep_dir = tmp_path / "rep"
    out_dir.mkdir()
    rep_dir.mkdir()

    env = {
        **os.environ,
        "BENCHMARK": str(bench_path),
        "OUT_DIR": str(out_dir),
        "REPORT_DIR": str(rep_dir),
        "SYSTEMS": "hybrid_k2_5_3 no_rag",
    }

    p_pred = subprocess.run(
        ["bash", str(repo_root / "scripts" / "run_predict.sh"), "status"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pred.returncode == 0
    assert "3 unique queries" in p_pred.stdout
    assert "Deterministic Preview Report ($0)" in p_pred.stdout

    p_judge = subprocess.run(
        ["bash", str(repo_root / "scripts" / "run_judge.sh"), "status"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_judge.returncode == 0
    assert "3 queries x 2 arms = 6 tasks" in p_judge.stdout
    assert "0 unique (0 fallbacks, 0 legacy)" in p_judge.stdout

