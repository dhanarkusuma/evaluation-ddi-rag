from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.document_linker import (
    DocumentLinker,
    DocumentLinkerConfig,
    JsonlDocumentBuffer,
    SurfaceLinkingIndex,
    load_sampled_groups,
    write_linked_groups,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.stages import (
    SamplingConfig,
    SurfaceAssigner,
    generate_sampled_groups,
)

__version__ = "0.2.0"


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


def cmd_link_docs(args: argparse.Namespace) -> int:
    """Execute the 'link-docs' subcommand to link sampled groups to expected corpus documents."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")

    if not args.json:
        print(f"[INFO] Initializing configurations from: {env_file.resolve()}")

    t0 = time.perf_counter()
    try:
        dataset_cfg = DatasetConfig.from_env(env_path=env_file)
        linker_cfg = DocumentLinkerConfig.from_env(
            env_path=env_file,
            knowledge_level=args.knowledge_level,
            document_dir=args.document_dir,
            sample_group_path=args.input,
            strict_validation=not args.no_strict,
            include_distractor_bridges=args.include_distractors,
        )

        if not args.json:
            print("[INFO] Loading KnowledgeBuffer (Stage 1)...")
        buffer = KnowledgeBuffer.from_config(dataset_cfg)

        if not args.json:
            print("[INFO] Initializing DDIFetcher and SurfaceLinkingIndex...")
        ddi_fetcher = DDIFetcher.from_buffer(buffer)
        surface_index = SurfaceLinkingIndex.from_config(dataset_cfg, buffer)

        if not args.json:
            print(
                f"[INFO] Loading {linker_cfg.knowledge_level} JsonlDocumentBuffer from: {linker_cfg.document_file.resolve()}"
            )
        doc_store = JsonlDocumentBuffer.from_config(linker_cfg)

        if not args.json:
            print(
                f"[INFO] Reading sampled groups from: {linker_cfg.sample_group_path.resolve()}"
            )
        raw_groups = load_sampled_groups(linker_cfg.sample_group_path)

        linker = DocumentLinker(
            knowledge_level=linker_cfg.knowledge_level,
            fetcher=ddi_fetcher,
            surface_index=surface_index,
            doc_store=doc_store,
            strict_validation=linker_cfg.strict_validation,
            include_distractor_bridges=linker_cfg.include_distractor_bridges,
        )

        if not args.json:
            print(f"[INFO] Linking {len(raw_groups)} evaluation groups...")
        linked_records = linker.link_raw_groups(raw_groups)
        summary = linker.summarize(linked_records)

        output_path = (
            Path(args.output)
            if args.output
            else Path(f"sampled_groups_{linker_cfg.knowledge_level.lower()}.jsonl")
        )
        write_linked_groups(linked_records, output_path, fmt=args.format)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(
            f"[ERROR] Unexpected error while linking documents: {e}",
            file=sys.stderr,
        )
        return 1
    t1 = time.perf_counter()

    if args.json:
        payload = {
            "elapsed_seconds": round(t1 - t0, 3),
            "output_file": str(output_path),
            "summary": summary.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    rows: list[tuple[str, str | int]] = [
        ("Knowledge Level", summary.knowledge_level),
        ("Corpus Documents Loaded", summary.corpus_doc_count),
        ("Total Groups Linked", summary.total_groups),
        ("Total Expected Documents", summary.total_expected_docs),
        ("  - DDI Documents", summary.counts_by_doc_type.get("DDI", 0)),
        ("  - INGREDIENT Documents", summary.counts_by_doc_type.get("INGREDIENT", 0)),
        ("  - PRODUCT Documents", summary.counts_by_doc_type.get("PRODUCT", 0)),
        ("  - IN-IN Pairs", summary.counts_by_resolution_type.get("IN-IN", 0)),
        (
            "  - IN-PIN-EXPLICIT Pairs",
            summary.counts_by_resolution_type.get("IN-PIN-EXPLICIT", 0),
        ),
        (
            "  - IN-PIN-INHERITED Pairs",
            summary.counts_by_resolution_type.get("IN-PIN-INHERITED", 0),
        ),
        (
            "  - PIN-PIN-EXPLICIT Pairs",
            summary.counts_by_resolution_type.get("PIN-PIN-EXPLICIT", 0),
        ),
        (
            "  - PIN-PIN-INHERITED-PARTIAL",
            summary.counts_by_resolution_type.get("PIN-PIN-INHERITED-PARTIAL", 0),
        ),
        (
            "  - PIN-PIN-INHERITED",
            summary.counts_by_resolution_type.get("PIN-PIN-INHERITED", 0),
        ),
        ("Surface-Narrowed Entities", summary.surface_narrowed_entity_count),
        ("Retargeted Interactions", summary.retargeted_interaction_count),
        ("Ambiguous Multi-PIN Surfaces", summary.ambiguous_pin_surface_count),
        ("Dual-Branch Inherited Ties", summary.dual_branch_inherited_count),
        ("Validation Errors", summary.validation_error_count),
        ("Output File", str(output_path)),
        ("Elapsed Time (seconds)", f"{t1 - t0:.2f}s"),
    ]
    print(
        "\n"
        + _format_table(
            f"DocumentLinker Summary Statistics ({summary.knowledge_level})", rows
        )
        + "\n"
    )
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

    # Subcommand: link-docs
    link_parser = subparsers.add_parser(
        "link-docs",
        help="Link sampled groups to corpus documents across K0, K1, or K2",
        description="Enrich Stage 3 sampled groups with validated ground-truth corpus expected_docs for K0/K1/K2 retrieval evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    link_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    link_parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=None,
        help="Input sampled groups file path (overrides SAMPLE_GROUP_PATH)",
    )
    link_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output file path (default: sampled_groups_<level>.jsonl)",
    )
    link_parser.add_argument(
        "--knowledge-level",
        type=str,
        default=None,
        help="Target knowledge level: K0, K1, or K2 (overrides KNOWLEDGE_LEVEL)",
    )
    link_parser.add_argument(
        "--document-dir",
        type=str,
        default=None,
        help="Base corpus directory (overrides DOCUMENT_DIR)",
    )
    link_parser.add_argument(
        "--format",
        type=str,
        choices=["auto", "jsonl", "json"],
        default="auto",
        help="Output format: auto, jsonl, or json",
    )
    link_parser.add_argument(
        "--include-distractors",
        action="store_true",
        default=False,
        help="Include bridge documents for non-interacting distractor entities",
    )
    link_parser.add_argument(
        "--no-strict",
        action="store_true",
        default=False,
        help="Collect validation errors instead of raising immediately",
    )
    link_parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output summary statistics as formatted JSON",
    )
    link_parser.set_defaults(func=cmd_link_docs)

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
