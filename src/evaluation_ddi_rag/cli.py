from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.config import (
    AdapterConfig,
    DatasetConfig,
    JudgeConfig,
    QAConfig,
)
from evaluation_ddi_rag.document_linker import (
    DocumentLinker,
    DocumentLinkerConfig,
    JsonlDocumentBuffer,
    SurfaceLinkingIndex,
    load_sampled_groups,
    write_linked_groups,
)
from evaluation_ddi_rag.evaluators import (
    DrugNormalizer,
    LLMJudge,
    compute_human_audit_agreement,
    export_human_audit_csv,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.qa_builder import (
    ClinicalQueryBuilder,
    QAEnricher,
    load_qa_benchmark,
    write_qa_benchmark,
)
from evaluation_ddi_rag.reporters import ComparativeReporter
from evaluation_ddi_rag.runners import (
    BaseRAGAdapter,
    HybridK2Adapter,
    JSONLCheckpoint,
    JudgeOutput,
    KGDDIAdapter,
    NoRAGAdapter,
    QARunOutput,
    SharedLLMGenerator,
    run_hybrid_batch_retrieval,
    run_kg_batch_retrieval,
)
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


def cmd_build_qa_benchmark(args: argparse.Namespace) -> int:
    """Build the unified 600-query QA benchmark with polarity-neutral queries."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")
    out_path = Path(args.out) if args.out else Path("qa_benchmark.jsonl")

    print(f"[INFO] Initializing knowledge buffer from: {env_file.resolve()}")
    try:
        dataset_cfg = DatasetConfig.from_env(env_path=env_file)
        buffer = KnowledgeBuffer.from_config(dataset_cfg)
        ddi_fetcher = DDIFetcher.from_buffer(buffer)
        surface_assigner = SurfaceAssigner(buffer)
        surface_index = SurfaceLinkingIndex.from_config(dataset_cfg, buffer)
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] Failed to initialize knowledge dependencies: {e}", file=sys.stderr)
        return 1

    sampling_cfg = SamplingConfig.for_qa_benchmark(
        seed=args.seed,
        n_negative=args.n_negative,
    )

    print(
        f"[INFO] Sampling 500 positive + {args.n_negative} negative groups (seed={args.seed})..."
    )
    t0 = time.perf_counter()
    groups = generate_sampled_groups(
        ddi_fetcher=ddi_fetcher,
        surface_assigner=surface_assigner,
        config=sampling_cfg,
        include_negatives=True,
    )

    enricher = QAEnricher(ddi_fetcher=ddi_fetcher, surface_index=surface_index)
    builder = ClinicalQueryBuilder(seed=args.seed)

    print(f"[INFO] Hydrating {len(groups)} items and synthesizing polarity-neutral queries...")
    items = enricher.enrich_groups(groups, query_fn=builder)
    t1 = time.perf_counter()

    write_qa_benchmark(items, out_path)
    print(
        f"[INFO] Successfully created {len(items)} benchmark queries in {round(t1 - t0, 3)}s -> {out_path.resolve()}"
    )
    return 0


def cmd_retrieve_qa(args: argparse.Namespace) -> int:
    """Execute zero-cold-start batch retrieval into a cached JSONL file."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")
    benchmark_path = Path(args.benchmark)
    out_path = (
        Path(args.out)
        if args.out
        else Path(f"outputs/retrieved_{args.system}.jsonl")
    )

    if not benchmark_path.exists():
        print(f"[ERROR] Benchmark file not found: {benchmark_path.resolve()}", file=sys.stderr)
        return 1

    adapter_cfg = AdapterConfig.from_env(env_path=env_file)
    limit = args.limit if args.limit and args.limit > 0 else None

    t0 = time.perf_counter()
    if args.system == "hybrid_k2_5_3":
        print(f"[INFO] Running batch retrieval for hybrid_k2_5_3 -> {out_path.resolve()}...")
        run_hybrid_batch_retrieval(
            benchmark_path=benchmark_path,
            output_path=out_path,
            repo_dir=adapter_cfg.hybrid_repo_dir,
            knowledge_level=adapter_cfg.hybrid_knowledge_level,
            dense_top_k=5,
            bm25_top_k=5,
            rerank_top_n=3,
            limit=limit,
        )
    elif args.system == "hybrid_k2_8_6":
        print(f"[INFO] Running batch retrieval for hybrid_k2_8_6 -> {out_path.resolve()}...")
        run_hybrid_batch_retrieval(
            benchmark_path=benchmark_path,
            output_path=out_path,
            repo_dir=adapter_cfg.hybrid_repo_dir,
            knowledge_level=adapter_cfg.hybrid_knowledge_level,
            dense_top_k=8,
            bm25_top_k=8,
            rerank_top_n=6,
            limit=limit,
        )
    elif args.system == "kg_ddi":
        print(f"[INFO] Running batch retrieval for kg_ddi -> {out_path.resolve()}...")
        run_kg_batch_retrieval(
            benchmark_path=benchmark_path,
            output_path=out_path,
            repo_dir=adapter_cfg.kg_repo_dir,
            limit=limit,
            config=adapter_cfg,
        )
    else:
        print(f"[ERROR] Unsupported batch retrieval system: {args.system}", file=sys.stderr)
        return 1
    t1 = time.perf_counter()
    print(f"[INFO] Completed batch retrieval in {round(t1 - t0, 3)}s -> {out_path.resolve()}")
    return 0


def cmd_run_qa(args: argparse.Namespace) -> int:
    """Execute controlled inference with checkpointing for a single RAG arm."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")
    benchmark_path = Path(args.benchmark)
    out_path = Path(args.out) if args.out else Path(f"outputs/qa_{args.system}.jsonl")

    if not benchmark_path.exists():
        print(f"[ERROR] Benchmark file not found: {benchmark_path.resolve()}", file=sys.stderr)
        return 1

    print(f"[INFO] Loading QA benchmark from: {benchmark_path.resolve()}")
    items = load_qa_benchmark(benchmark_path)
    if args.limit and args.limit > 0:
        items = items[: args.limit]

    # Initialize Adapter
    adapter_cfg = AdapterConfig.from_env(env_path=env_file)
    mode_override = getattr(args, "mode", None)
    cache_override = Path(args.cache_path) if getattr(args, "cache_path", None) else None
    adapter: BaseRAGAdapter
    if args.system == "hybrid_k2_5_3":
        adapter = HybridK2Adapter.k2_best_value(
            adapter_cfg, cache_path=cache_override, mode=mode_override
        )
    elif args.system == "hybrid_k2_8_6":
        adapter = HybridK2Adapter.k2_clinical_safety(
            adapter_cfg, cache_path=cache_override, mode=mode_override
        )
    elif args.system == "kg_ddi":
        dataset_cfg = DatasetConfig.from_env(env_path=env_file)
        kb = KnowledgeBuffer.from_config(dataset_cfg)
        adapter = KGDDIAdapter(
            config=adapter_cfg,
            buffer=kb,
            mode=mode_override,
            cache_path=cache_override,
        )
    elif args.system == "no_rag":
        adapter = NoRAGAdapter()
    else:
        print(f"[ERROR] Unknown system: {args.system}", file=sys.stderr)
        return 1

    # Initialize Generator
    qa_cfg = QAConfig.from_env(env_path=env_file)
    if args.provider:
        qa_cfg = replace(qa_cfg, provider=args.provider)
    if args.model:
        qa_cfg = replace(qa_cfg, model=args.model)
    if args.seed is not None:
        qa_cfg = replace(qa_cfg, seed=args.seed)

    generator = SharedLLMGenerator(qa_cfg)
    print(
        f"[INFO] Running {args.system} arm with {qa_cfg.provider} ({qa_cfg.model}) on {len(items)} queries..."
    )
    workers = max(1, int(getattr(args, "workers", 1) or 1))
    t0 = time.perf_counter()
    outputs = generator.run_benchmark(
        adapter=adapter,
        items=items,
        checkpoint_path=out_path,
        max_workers=workers,
        show_progress=True,
    )
    t1 = time.perf_counter()

    parse_errors = sum(1 for o in outputs if o.parse_error)
    print(
        f"[INFO] Completed {len(outputs)} queries ({parse_errors} parse errors) in {round(t1 - t0, 3)}s -> {out_path.resolve()}"
    )
    return 0


def cmd_evaluate_qa(args: argparse.Namespace) -> int:
    """Evaluate runs, compute statistics, execute blind judge, and render comparative report."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")
    benchmark_path = Path(args.benchmark)
    out_json = Path(args.out) if args.out else Path("reports/comparative_report.json")

    if not benchmark_path.exists():
        print(f"[ERROR] Benchmark file not found: {benchmark_path.resolve()}", file=sys.stderr)
        return 1

    items = load_qa_benchmark(benchmark_path)
    system_runs: dict[str, list[QARunOutput]] = {}

    for sys_entry in args.systems:
        name, sep, path_str = sys_entry.partition("=")
        if not sep:
            print(f"[ERROR] Invalid system entry '{sys_entry}', expected 'name=path'", file=sys.stderr)
            return 1
        ckpt = JSONLCheckpoint(path_str.strip())
        system_runs[name.strip()] = ckpt.load_qa_outputs()

    print(
        f"[INFO] Evaluating {len(items)} queries across systems: {list(system_runs.keys())}"
    )

    judge_records: dict[str, dict[str, Any]] | None = None
    if args.with_judge:
        judge_ckpt = Path(args.judge_checkpoint)
        judge_cfg = JudgeConfig.from_env(env_path=env_file)
        judge = LLMJudge(judge_cfg)
        judge_workers = max(1, int(getattr(args, "workers", 1) or 1))
        print(f"[INFO] Executing blind LLM Judge auditing -> {judge_ckpt.resolve()}...")
        judge_records = judge.evaluate_runs(
            items=items,
            system_runs=system_runs,
            checkpoint_path=judge_ckpt,
            max_workers=judge_workers,
            show_progress=True,
        )

    dataset_cfg = DatasetConfig.from_env(env_path=env_file)
    buffer = KnowledgeBuffer.from_config(dataset_cfg)
    ddi_fetcher = DDIFetcher.from_buffer(buffer)
    normalizer = DrugNormalizer(ddi_fetcher)

    reporter = ComparativeReporter(normalizer)
    report = reporter.generate_report(
        items=items,
        system_runs=system_runs,
        judge_records=judge_records,  # type: ignore[arg-type]
    )
    reporter.save_report(report, out_json)

    md_text = reporter.render_markdown(report)
    print("\n" + md_text)
    print(f"[INFO] Report saved to: {out_json.resolve()} (and {out_json.with_suffix('.md').resolve()})")
    return 0


def cmd_export_human_audit(args: argparse.Namespace) -> int:
    """Export a stratified blinded CSV for expert clinical audit."""
    env_file = Path(args.env_file) if args.env_file else Path(".env")
    benchmark_path = Path(args.benchmark)
    out_csv = Path(args.out) if args.out else Path("reports/human_audit.csv")
    key_file = Path(args.key_file) if args.key_file else out_csv.with_suffix(".key.json")

    items = load_qa_benchmark(benchmark_path)
    system_runs: dict[str, list[QARunOutput]] = {}

    for sys_entry in args.systems:
        name, sep, path_str = sys_entry.partition("=")
        if not sep:
            continue
        ckpt = JSONLCheckpoint(path_str.strip())
        system_runs[name.strip()] = ckpt.load_qa_outputs()

    normalizer: DrugNormalizer | None = None
    try:
        dataset_cfg = DatasetConfig.from_env(env_path=env_file)
        buffer = KnowledgeBuffer.from_config(dataset_cfg)
        normalizer = DrugNormalizer(DDIFetcher.from_buffer(buffer))
    except Exception:  # noqa: BLE001
        normalizer = None

    n = args.n_samples if hasattr(args, "n_samples") and args.n_samples else args.n

    export_human_audit_csv(
        items=items,
        system_runs=system_runs,
        out_csv_path=out_csv,
        key_file_path=key_file,
        normalizer=normalizer,
        n_samples=n,
        seed=args.seed,
    )
    print(f"[INFO] Exported {n} blinded samples -> {out_csv.resolve()}")
    print(f"[INFO] Unblinding key saved to -> {key_file.resolve()}")
    return 0


def cmd_score_human_audit(args: argparse.Namespace) -> int:
    """Compute Cohen's kappa and % agreement between completed human_audit.csv and Judge."""
    human_csv = Path(args.csv)
    key_file = Path(args.key_file) if args.key_file else human_csv.with_suffix(".key.json")
    judge_ckpt = JSONLCheckpoint(args.judge_checkpoint)

    judge_records: dict[str, dict[str, JudgeOutput]] = {}
    for r in judge_ckpt.load_all():
        q_id = str(r.get("query_id", ""))
        s_name = str(r.get("system_name", ""))
        if q_id and s_name:
            try:
                judge_records.setdefault(s_name, {})[q_id] = JudgeOutput(
                    extrinsic_hallucination=r["extrinsic_hallucination"],
                    json_consistency=r["json_consistency"],
                    rationale=r.get("rationale", ""),
                )
            except Exception:  # noqa: BLE001, S112
                continue

    metrics = compute_human_audit_agreement(
        human_csv_path=human_csv,
        judge_records=judge_records,
        key_file_path=key_file,
    )
    print(json.dumps(metrics, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build root ArgumentParser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="evaluation-ddi-rag",
        description="Unified Drug-Drug Interaction RAG Evaluation Platform (v0.2.0)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        title="subcommands",
        dest="subcommand",
        help="Target operation to execute",
    )

    # Subcommand: summary
    summary_parser = subparsers.add_parser(
        "summary",
        help="Print summary statistics of the KnowledgeBuffer",
        description="Load Stage 1 datasets into KnowledgeBuffer and output descriptive statistics.",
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
        default=False,
        help="Output summary statistics as formatted JSON",
    )
    summary_parser.set_defaults(func=cmd_summary)

    # Subcommand: generate
    generate_parser = subparsers.add_parser(
        "generate",
        help="Run 4 sampling stages to generate evaluation entity groups",
        description="Sample multi-entity clinical groups across single, chained, mixed, and full alias stages.",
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
        help="Input sampled groups file path",
    )
    link_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output file path",
    )
    link_parser.add_argument(
        "--knowledge-level",
        type=str,
        default=None,
        help="Target knowledge level: K0, K1, or K2",
    )
    link_parser.add_argument(
        "--document-dir",
        type=str,
        default=None,
        help="Base corpus directory",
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

    # Subcommand: build-qa-benchmark
    build_benchmark_parser = subparsers.add_parser(
        "build-qa-benchmark",
        help="Build unified 600-query QA benchmark with polarity-neutral queries",
        description="Sample 500 positive and stratified negative queries with clinical grounding facts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    build_benchmark_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    build_benchmark_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default="qa_benchmark.jsonl",
        help="Output benchmark JSONL path",
    )
    build_benchmark_parser.add_argument(
        "--n-negative",
        type=int,
        default=100,
        help="Number of stratified negative queries",
    )
    build_benchmark_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed",
    )
    build_benchmark_parser.set_defaults(func=cmd_build_qa_benchmark)

    # Subcommand: retrieve-qa
    retrieve_qa_parser = subparsers.add_parser(
        "retrieve-qa",
        help="Execute zero-cold-start batch retrieval into a cached JSONL file",
        description="Initialize target retriever once inside its isolated uv environment and stream benchmark queries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    retrieve_qa_parser.add_argument(
        "--system",
        type=str,
        required=True,
        choices=["hybrid_k2_5_3", "hybrid_k2_8_6", "kg_ddi"],
        help="Target RAG system to execute batch retrieval for",
    )
    retrieve_qa_parser.add_argument(
        "--benchmark",
        type=str,
        default="qa_benchmark.jsonl",
        help="Path to input benchmark JSONL",
    )
    retrieve_qa_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output retrieval JSONL cache path",
    )
    retrieve_qa_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of queries to retrieve",
    )
    retrieve_qa_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    retrieve_qa_parser.set_defaults(func=cmd_retrieve_qa)

    # Subcommand: run-qa
    run_qa_parser = subparsers.add_parser(
        "run-qa",
        help="Execute controlled inference with checkpointing for a RAG arm",
        description="Run retrieval and locked LLM generation on the QA benchmark with resumable JSONL caching.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run_qa_parser.add_argument(
        "--system",
        type=str,
        required=True,
        choices=["hybrid_k2_5_3", "hybrid_k2_8_6", "kg_ddi", "no_rag"],
        help="Target RAG system or control ablation to execute",
    )
    run_qa_parser.add_argument(
        "--benchmark",
        type=str,
        default="qa_benchmark.jsonl",
        help="Path to input benchmark JSONL",
    )
    run_qa_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Output JSONL checkpoint path",
    )
    run_qa_parser.add_argument(
        "--mode",
        type=str,
        choices=["jsonl", "cli", "http"],
        default=None,
        help="Optional retrieval adapter mode override",
    )
    run_qa_parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Optional pre-retrieved JSONL cache file path override",
    )
    run_qa_parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "gemini", "openai_compatible", "mock"],
        default=None,
        help="Generator provider override",
    )
    run_qa_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Generator model override",
    )
    run_qa_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Generator seed override",
    )
    run_qa_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of queries to evaluate",
    )
    run_qa_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent LLM generation workers",
    )
    run_qa_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    run_qa_parser.set_defaults(func=cmd_run_qa)

    # Subcommand: evaluate-qa
    evaluate_qa_parser = subparsers.add_parser(
        "evaluate-qa",
        help="Score system runs and generate comparative report",
        description="Compute Layer 1–3 metrics, statistical significance, error taxonomy, and Markdown report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    evaluate_qa_parser.add_argument(
        "--benchmark",
        type=str,
        default="qa_benchmark.jsonl",
        help="Path to input benchmark JSONL",
    )
    evaluate_qa_parser.add_argument(
        "--systems",
        nargs="+",
        required=True,
        help="System name=path mappings (e.g., hybrid_k2_5_3=outputs/qa_hybrid_5_3.jsonl kg_ddi=outputs/qa_kg_ddi.jsonl)",
    )
    evaluate_qa_parser.add_argument(
        "--with-judge",
        action="store_true",
        default=False,
        help="Run blind LLM-as-a-Judge audit",
    )
    evaluate_qa_parser.add_argument(
        "--judge-checkpoint",
        type=str,
        default="outputs/judge_eval.jsonl",
        help="Judge checkpoint JSONL path",
    )
    evaluate_qa_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent Blind Judge workers",
    )
    evaluate_qa_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default="reports/comparative_report.json",
        help="Comparative report JSON output path",
    )
    evaluate_qa_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    evaluate_qa_parser.set_defaults(func=cmd_evaluate_qa)

    # Subcommand: export-human-audit
    audit_parser = subparsers.add_parser(
        "export-human-audit",
        help="Export stratified blinded CSV for expert human audit",
        description="Sample stratified queries across systems and error strata for clinical blinded review.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    audit_parser.add_argument(
        "--benchmark",
        type=str,
        default="qa_benchmark.jsonl",
        help="Path to input benchmark JSONL",
    )
    audit_parser.add_argument(
        "--systems",
        nargs="+",
        required=True,
        help="System name=path mappings",
    )
    audit_parser.add_argument(
        "--n",
        "--n-samples",
        type=int,
        dest="n",
        default=50,
        help="Number of queries to sample",
    )
    audit_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default="reports/human_audit.csv",
        help="Output CSV path",
    )
    audit_parser.add_argument(
        "--key-file",
        type=str,
        default=None,
        help="Output unblinding key JSON path",
    )
    audit_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for blinded sampling",
    )
    audit_parser.add_argument(
        "--env-file",
        type=str,
        default=".env",
        help="Path to custom .env file",
    )
    audit_parser.set_defaults(func=cmd_export_human_audit)

    # Subcommand: score-human-audit
    score_audit_parser = subparsers.add_parser(
        "score-human-audit",
        help="Compute Cohen's kappa between completed human_audit.csv and Blind Judge",
        description="Unblind completed human annotations and compute inter-annotator agreement.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    score_audit_parser.add_argument(
        "--csv",
        type=str,
        default="reports/human_audit.csv",
        help="Completed human audit CSV path",
    )
    score_audit_parser.add_argument(
        "--key-file",
        type=str,
        default=None,
        help="Unblinding key JSON path",
    )
    score_audit_parser.add_argument(
        "--judge-checkpoint",
        type=str,
        default="outputs/judge_eval.jsonl",
        help="Blind LLM Judge checkpoint JSONL path",
    )
    score_audit_parser.add_argument(
        "--out",
        "-o",
        type=str,
        default=None,
        help="Optional output JSON path for agreement metrics",
    )
    score_audit_parser.set_defaults(func=cmd_score_human_audit)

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
