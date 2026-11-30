from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from evaluation_ddi_rag.cli import build_parser, cmd_generate, cmd_summary, main


def test_cli_parser_structure() -> None:
    """Verify CLI parser has version, summary, and generate subcommands with options."""
    parser = build_parser()
    assert isinstance(parser, argparse.ArgumentParser)
    assert parser.prog == "evaluation-ddi-rag"

    args = parser.parse_args(["summary", "--json", "--env-file", "custom.env"])
    assert args.subcommand == "summary"
    assert args.json is True
    assert args.env_file == "custom.env"

    gen_args = parser.parse_args(
        ["generate", "--output", "out.json", "--seed", "99", "--env-file", "custom.env"]
    )
    assert gen_args.subcommand == "generate"
    assert gen_args.output == "out.json"
    assert gen_args.seed == 99
    assert gen_args.env_file == "custom.env"


def test_cli_root_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify root --help prints usage and exits cleanly."""
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "usage: evaluation-ddi-rag" in captured.out
    assert "summary" in captured.out
    assert "generate" in captured.out


def test_cli_no_args_shows_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify running with no arguments prints help and exits with code 0."""
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "usage: evaluation-ddi-rag" in captured.out


def test_cli_summary_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify summary --help prints options and exits cleanly."""
    with pytest.raises(SystemExit) as exc:
        main(["summary", "--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "usage: evaluation-ddi-rag summary" in captured.out
    assert "--env-file" in captured.out
    assert "--json" in captured.out


def test_cli_summary_json(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify summary --json outputs valid JSON with expected summary metrics."""
    with pytest.raises(SystemExit) as exc:
        main(["summary", "--json"])
    assert exc.value.code == 0
    captured = capsys.readouterr()

    payload = json.loads(captured.out)
    assert "summary" in payload
    assert "elapsed_seconds" in payload
    summary = payload["summary"]
    assert summary["in_substances"] == 14718
    assert summary["pin_substances"] == 3688
    assert summary["total_substances"] == 18406
    assert summary["homogeneous_brands"] == 5104
    assert summary["unique_ddi_pairs"] == 133455
    assert summary["unresolved_ddi_rows"] == 38137
    assert summary["unique_unresolved_ddi_pairs"] == 26780
    assert summary["total_raw_ddi_rows"] == 222383


def test_cli_summary_ascii(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify summary command outputs ASCII report table with unresolved metrics."""
    with pytest.raises(SystemExit) as exc:
        main(["summary"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "KnowledgeBuffer Summary Statistics" in captured.out
    assert "Homogeneous Brands" in captured.out
    assert "DDInter Unresolved Rows" in captured.out
    assert "DDInter Unresolved Unique Pairs" in captured.out


def test_cli_summary_missing_env(tmp_path: Path) -> None:
    """Verify summary returns error exit code 1 when pointing to non-existent config paths."""
    parser = build_parser()
    fake_env = tmp_path / "fake.env"
    fake_env.write_text("DDI_INTER_DATASET=/non_existent_dir_12345\n", encoding="utf-8")
    args_fake = parser.parse_args(["summary", "--env-file", str(fake_env)])
    assert cmd_summary(args_fake) == 1


def test_cli_generate_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify generate subcommand writes deduplicated Stage 1-4 groups to JSON."""
    out_file = tmp_path / "sampled_groups.json"
    with pytest.raises(SystemExit) as exc:
        main(["generate", "--output", str(out_file), "--seed", "42"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "Generated Evaluation Dataset Summary" in captured.out
    assert out_file.exists()

    data = json.loads(out_file.read_text(encoding="utf-8"))
    # Default SamplingConfig: 150 + 100 + 125 + 125 = 500 groups
    assert len(data) == 500


def test_cli_generate_missing_env(tmp_path: Path) -> None:
    """Verify generate returns error exit code 1 when pointing to non-existent config paths."""
    parser = build_parser()
    fake_env = tmp_path / "fake.env"
    fake_env.write_text("DDI_INTER_DATASET=/non_existent_dir_12345\n", encoding="utf-8")
    args_fake = parser.parse_args(
        [
            "generate",
            "--env-file",
            str(fake_env),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )
    assert cmd_generate(args_fake) == 1
