from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer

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
