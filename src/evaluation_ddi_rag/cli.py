from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.stages import (
    SamplingConfig,
    SurfaceAssigner,
    generate_sampled_groups,
)

__version__ = "0.1.0"


def _format_table(title: str, rows: list[tuple[str, str | int]]) -> str:
    """Format key-value rows as a clean ASCII report table."""
    col1_width = max(len(label) for label, _ in rows) + 2
    col2_width = (
        max(len(f"{val:,}" if isinstance(val, int) else str(val)) for _, val in rows)
        + 2
    )
    total_width = col1_width + col2_width + 5

    divider = "=" * total_width
    sub_divider = "-" * total_width

    lines = [
        divider,
        f" {title}".ljust(total_width - 1),
        divider,
    ]
    for label, val in rows:
        val_str = f"{val:,}" if isinstance(val, int) else str(val)
        lines.append(f"  {label.ljust(col1_width)} : {val_str.rjust(col2_width - 2)}")
    lines.append(sub_divider)
    return "\n".join(lines)


def cmd_summary(args: argparse.Namespace) -> int:
    """Execute the 'summary' subcommand to load and report KnowledgeBuffer statistics."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")

    if not args.json:
        print(f"[INFO] Initializing DatasetConfig from: {env_file.resolve()}")
        print("[INFO] Loading KnowledgeBuffer (Stage 1 Loader)...")

    t0 = time.perf_counter()
    try:
        config = DatasetConfig.from_env(env_path=env_file)
        buffer = KnowledgeBuffer.from_config(config)
    except FileNotFoundError as e:
        print(f"[ERROR] Failed to load configuration: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(
            f"[ERROR] Unexpected error while loading KnowledgeBuffer: {e}",
            file=sys.stderr,
        )
        return 1
    t1 = time.perf_counter()

    summary_data = buffer.summary()

    if args.json:
        payload = {
            "elapsed_seconds": round(t1 - t0, 3),
            "summary": summary_data,
        }
        print(json.dumps(payload, indent=2))
        return 0

    rows: list[tuple[str, str | int]] = [
        ("Canonical Ingredients (IN)", summary_data["in_substances"]),
        ("Precise Ingredients (PIN)", summary_data["pin_substances"]),
        ("Total Active Substances (IN + PIN)", summary_data["total_substances"]),
        ("Homogeneous Brands", summary_data["homogeneous_brands"]),
        ("Single-Ingredient Brands (IN)", summary_data["single_in_brands"]),
        ("Single-Ingredient Brands (PIN)", summary_data["single_pin_brands"]),
        ("DDInter Resolved Rows", summary_data["resolved_ddi_rows"]),
        ("DDInter Unique Substance Pairs", summary_data["unique_ddi_pairs"]),
        ("  - IN ↔ IN Pairs", summary_data["in_in_pairs"]),
        ("  - IN ↔ PIN Pairs", summary_data["in_pin_pairs"]),
        ("  - PIN ↔ PIN Pairs", summary_data["pin_pin_pairs"]),
        ("DDInter Unresolved Rows", summary_data["unresolved_ddi_rows"]),
        (
            "DDInter Unresolved Unique Pairs",
            summary_data["unique_unresolved_ddi_pairs"],
        ),
        ("DDInter Total Raw Rows", summary_data["total_raw_ddi_rows"]),
        ("Load Time (seconds)", f"{t1 - t0:.2f}s"),
    ]

    print("\n" + _format_table("KnowledgeBuffer Summary Statistics", rows) + "\n")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Execute the 'generate' subcommand to sample Stages 1-4 and write JSON output."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")
    output_path = Path(args.output)

    t0 = time.perf_counter()
    try:
        dataset_cfg = DatasetConfig.from_env(env_path=env_file)
        buffer = KnowledgeBuffer.from_config(dataset_cfg)
        ddi_fetcher = DDIFetcher.from_buffer(buffer)
        surface_assigner = SurfaceAssigner(buffer)
        sampling_cfg = SamplingConfig(seed=args.seed)
        groups = generate_sampled_groups(ddi_fetcher, surface_assigner, sampling_cfg)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps([g.to_dict() for g in groups], indent=2),
            encoding="utf-8",
        )
    except FileNotFoundError as e:
        print(f"[ERROR] Failed to load configuration: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(
            f"[ERROR] Unexpected error while generating dataset: {e}",
            file=sys.stderr,
        )
        return 1
    t1 = time.perf_counter()

    counts_by_stage: dict[str, int] = {}
    for g in groups:
        counts_by_stage[g.sampling_type] = counts_by_stage.get(g.sampling_type, 0) + 1

    rows: list[tuple[str, str | int]] = [
        ("Random Seed", args.seed),
        ("Stage 1: one_interaction", counts_by_stage.get("one_interaction", 0)),
        ("Stage 2: chained_interaction", counts_by_stage.get("chained_interaction", 0)),
        ("Stage 3: mixed_complexity", counts_by_stage.get("mixed_complexity", 0)),
        (
            "Stage 4: high_level_full_brand_alias",
            counts_by_stage.get("high_level_full_brand_alias", 0),
        ),
        ("Total Sampled Groups", len(groups)),
        ("Output File", str(output_path)),
        ("Elapsed Time (seconds)", f"{t1 - t0:.2f}s"),
    ]
    print("\n" + _format_table("Generated Evaluation Dataset Summary", rows) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="evaluation-ddi-rag",
        description="Hybrid RAG Evaluation & Dataset Generation Toolkit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit",
    )

    subparsers = parser.add_subparsers(
        title="Available Subcommands",
        dest="subcommand",
        metavar="<command>",
    )

    # Subcommand: summary
    summary_parser = subparsers.add_parser(
        "summary",
        help="Load knowledge buffer and display dataset summary statistics",
        description="Load all RxNorm concept references and DDInter 2.0 interaction records into KnowledgeBuffer and print summary statistics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    summary_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    summary_parser.add_argument(
        "--json",
        action="store_true",
        help="Output summary statistics as formatted JSON",
    )
    summary_parser.set_defaults(func=cmd_summary)

    # Subcommand: generate
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate deduplicated Stage 1-4 evaluation groups as JSON",
        description="Run Stages 1-4 with shared cross-stage deduplication and export sampled groups to JSON for K0/K1/K2 retrieval evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    generate_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    generate_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="sampled_groups.json",
        help="Output JSON file path",
    )
    generate_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    generate_parser.set_defaults(func=cmd_generate)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.subcommand:
        parser.print_help()
        sys.exit(0)

    exit_code = args.func(args)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
