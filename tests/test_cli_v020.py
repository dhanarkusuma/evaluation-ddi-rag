from __future__ import annotations

import json
from pathlib import Path

from evaluation_ddi_rag.cli import build_parser
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import (
    GroundTruthInteraction,
    QABenchmarkItem,
    write_qa_benchmark,
)
from evaluation_ddi_rag.runners import (
    JSONLCheckpoint,
)


def test_cli_parser_v020_subcommands() -> None:
    parser = build_parser()

    # Test build-qa-benchmark parsing
    args_build = parser.parse_args(["build-qa-benchmark", "--out", "test.jsonl", "--seed", "123"])
    assert args_build.subcommand == "build-qa-benchmark"
    assert args_build.out == "test.jsonl"
    assert args_build.seed == 123

    # Test run-qa parsing
    args_run = parser.parse_args([
        "run-qa",
        "--system", "no_rag",
        "--benchmark", "test.jsonl",
        "--provider", "mock",
    ])
    assert args_run.subcommand == "run-qa"
    assert args_run.system == "no_rag"
    assert args_run.provider == "mock"

    # Test evaluate-qa parsing (deterministic & offline --judge-results)
    args_eval = parser.parse_args([
        "evaluate-qa",
        "--benchmark", "test.jsonl",
        "--systems", "no_rag=outputs/no_rag.jsonl",
        "--judge-results", "outputs/judge_eval.jsonl",
        "--out", "reports/comp.json",
    ])
    assert args_eval.subcommand == "evaluate-qa"
    assert args_eval.systems == ["no_rag=outputs/no_rag.jsonl"]
    assert args_eval.judge_results == "outputs/judge_eval.jsonl"

    # Test verify-predictions parsing
    args_verify = parser.parse_args([
        "verify-predictions",
        "--benchmark", "test.jsonl",
        "--systems", "no_rag=outputs/no_rag.jsonl",
        "--json",
    ])
    assert args_verify.subcommand == "verify-predictions"
    assert args_verify.json is True

    # Test judge-qa parsing
    args_judge = parser.parse_args([
        "judge-qa",
        "--benchmark", "test.jsonl",
        "--systems", "no_rag=outputs/no_rag.jsonl",
        "--out", "outputs/judge_eval.jsonl",
        "--provider", "mock",
        "--stale-policy", "error",
        "--dry-run",
    ])
    assert args_judge.subcommand == "judge-qa"
    assert args_judge.provider == "mock"
    assert args_judge.stale_policy == "error"
    assert args_judge.dry_run is True

    # Test export-human-audit parsing
    args_audit = parser.parse_args([
        "export-human-audit",
        "--benchmark", "test.jsonl",
        "--systems", "no_rag=outputs/no_rag.jsonl",
        "--n", "20",
    ])
    assert args_audit.subcommand == "export-human-audit"
    assert args_audit.n == 20


def test_cli_end_to_end_mock_cycle(tmp_path: Path) -> None:
    # 1. Create a 5-item test benchmark
    gt = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=("Metabolism",),
        resolution_type="IN-IN",
    )
    items: list[QABenchmarkItem] = []
    for i in range(1, 6):
        items.append(
            QABenchmarkItem(
                query_id=f"q_{i:04d}",
                base_group_id=f"bg_{i:04d}",
                sampling_type="one_interaction",
                topology="pair",
                is_negative=(i % 2 == 0),
                user_query=f"Can drug A and drug B be combined ({i})?",
                entities=(
                    EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
                    EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
                ),
                ground_truth_interactions=() if i % 2 == 0 else (gt,),
            )
        )

    benchmark_file = tmp_path / "test_benchmark.jsonl"
    write_qa_benchmark(items, benchmark_file)
    assert benchmark_file.exists()

    # 2. Run run-qa subcommand with no_rag system and mock provider
    output_run_file = tmp_path / "qa_no_rag.jsonl"
    run_argv = [
        "run-qa",
        "--system", "no_rag",
        "--benchmark", str(benchmark_file),
        "--out", str(output_run_file),
        "--provider", "mock",
    ]
    parser = build_parser()
    args_run = parser.parse_args(run_argv)
    exit_code = args_run.func(args_run)
    assert exit_code == 0
    assert output_run_file.exists()

    ckpt = JSONLCheckpoint(output_run_file)
    outputs = ckpt.load_qa_outputs()
    assert len(outputs) == 5

    # 3. Run evaluate-qa subcommand
    report_file = tmp_path / "comparative_report.json"
    eval_argv = [
        "evaluate-qa",
        "--benchmark", str(benchmark_file),
        "--systems", f"no_rag={output_run_file}",
        "--out", str(report_file),
    ]
    args_eval = parser.parse_args(eval_argv)
    exit_eval = args_eval.func(args_eval)
    assert exit_eval == 0
    assert report_file.exists()
    assert report_file.with_suffix(".md").exists()

    with open(report_file, "r", encoding="utf-8") as f:
        rep_data = json.load(f)
    assert "overall" in rep_data
    assert "no_rag" in rep_data["overall"]

    # 4. Run export-human-audit subcommand
    audit_csv = tmp_path / "human_audit.csv"
    audit_key = tmp_path / "human_audit.key.json"
    audit_argv = [
        "export-human-audit",
        "--benchmark", str(benchmark_file),
        "--systems", f"no_rag={output_run_file}",
        "--n", "3",
        "--out", str(audit_csv),
        "--key-file", str(audit_key),
    ]
    args_audit = parser.parse_args(audit_argv)
    exit_audit = args_audit.func(args_audit)
    assert exit_audit == 0
    assert audit_csv.exists()
    assert audit_key.exists()
