from __future__ import annotations

import csv
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.evaluators.normalizer import DrugNormalizer
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.reporters.error_taxonomy import ErrorTaxonomyClassifier
from evaluation_ddi_rag.runners.base import JudgeOutput, QARunOutput


def export_human_audit_csv(
    items: Sequence[QABenchmarkItem],
    system_runs: Mapping[str, Sequence[QARunOutput]],
    out_csv_path: Path | str,
    key_file_path: Path | str | None = None,
    *,
    normalizer: DrugNormalizer | None = None,
    n_samples: int = 50,
    seed: int = 42,
) -> Path:
    """Export a stratified blinded CSV across systems, categories, and error buckets."""
    out_csv = Path(out_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_key = Path(key_file_path) if key_file_path else out_csv.with_suffix(".key.json")

    items_by_id = {it.query_id: it for it in items}
    rng = random.Random(seed)
    classifier = ErrorTaxonomyClassifier(normalizer) if normalizer is not None else None

    # Collect eligible (system, query_id, item, run_output, error_bucket) tuples
    candidates_by_stratum: dict[
        tuple[str, str, str], list[tuple[str, str, QABenchmarkItem, QARunOutput, str]]
    ] = {}
    for sys_name, runs in sorted(system_runs.items()):
        for out in runs:
            it = items_by_id.get(out.query_id)
            if it is None:
                continue
            cat = str(it.sampling_type)
            err_bucket = "CLEAN"
            if classifier is not None:
                attr = classifier.classify_query(it, out)
                if attr.errors:
                    err_bucket = attr.errors[0].bucket
                elif attr.lucky_negative_on_linking_miss:
                    err_bucket = "LUCKY_NEGATIVE"
            elif out.parse_error:
                err_bucket = "SCHEMA_OR_PARSE_ERROR"
            elif out.llm_output is not None and bool(out.llm_output.has_interaction) == it.is_negative:
                err_bucket = "POLARITY_ERROR"

            stratum_key = (sys_name, cat, "ERROR" if err_bucket != "CLEAN" else "CLEAN")
            candidates_by_stratum.setdefault(stratum_key, []).append(
                (sys_name, out.query_id, it, out, err_bucket)
            )

    # Round-robin stratified selection across (system, category, error_status) strata
    strata_keys = sorted(candidates_by_stratum.keys())
    pools: dict[tuple[str, str, str], list[tuple[str, str, QABenchmarkItem, QARunOutput, str]]] = {}
    for sk in strata_keys:
        pool = list(candidates_by_stratum[sk])
        rng.shuffle(pool)
        pools[sk] = pool

    sampled_tuples: list[tuple[str, str, QABenchmarkItem, QARunOutput, str]] = []
    made_progress = True
    while len(sampled_tuples) < n_samples and made_progress:
        made_progress = False
        for sk in strata_keys:
            if len(sampled_tuples) >= n_samples:
                break
            if pools[sk]:
                sampled_tuples.append(pools[sk].pop(0))
                made_progress = True

    # Shuffle selected samples to blind system, category, and error order
    rng.shuffle(sampled_tuples)
    selected = sampled_tuples[:n_samples]

    key_map: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for idx, (sys_name, q_id, it, out, err_bucket) in enumerate(selected, 1):
        audit_id = f"AUDIT_{idx:03d}"
        key_map[audit_id] = {
            "query_id": q_id,
            "system_name": sys_name,
            "sampling_type": it.sampling_type,
            "topology": it.topology,
            "is_negative": it.is_negative,
            "negative_subtype": it.negative_subtype,
            "error_bucket": err_bucket,
            "base_group_id": it.base_group_id,
        }

        has_inter = bool(out.llm_output.has_interaction) if out.llm_output else False
        answer = out.llm_output.answer if out.llm_output else ""
        inter_summary = (
            "; ".join(
                f"{i.drug_a} + {i.drug_b} ({i.severity})"
                for i in (out.llm_output.interactions if out.llm_output else [])
            )
            if out.llm_output
            else ""
        )

        csv_rows.append({
            "audit_id": audit_id,
            "user_query": it.user_query,
            "retrieved_context": out.retrieved_context,
            "llm_answer": answer,
            "has_interaction_predicted": 1 if has_inter else 0,
            "interactions_predicted": inter_summary,
            "human_extrinsic_hallucination": "",
            "human_json_consistency": "",
            "human_notes": "",
        })

    fieldnames = [
        "audit_id",
        "user_query",
        "retrieved_context",
        "llm_answer",
        "has_interaction_predicted",
        "interactions_predicted",
        "human_extrinsic_hallucination",
        "human_json_consistency",
        "human_notes",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(out_key, "w", encoding="utf-8") as f:
        json.dump(key_map, f, indent=2)

    return out_csv


def _binary_cohen_kappa(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Calculate Cohen's kappa for binary 0/1 labels."""
    n = len(y_true)
    if n == 0:
        return 1.0

    tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == 1 and b == 0)

    po = (tp + tn) / n

    p_yes_true = (tp + fn) / n
    p_yes_pred = (tp + fp) / n
    p_no_true = (tn + fp) / n
    p_no_pred = (tn + fn) / n

    pe = (p_yes_true * p_yes_pred) + (p_no_true * p_no_pred)

    if (1.0 - pe) == 0:
        return 1.0 if po == 1.0 else 0.0

    return (po - pe) / (1.0 - pe)


def compute_human_audit_agreement(
    human_csv_path: Path | str,
    judge_records: Mapping[str, Mapping[str, JudgeOutput]],
    key_file_path: Path | str,
) -> dict[str, Any]:
    """Compute Cohen's kappa and % agreement between human annotations and automated Judge labels."""
    with open(key_file_path, "r", encoding="utf-8") as f:
        key_map = json.load(f)

    human_hallucinations: list[int] = []
    judge_hallucinations: list[int] = []
    human_consistencies: list[int] = []
    judge_consistencies: list[int] = []

    with open(human_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            audit_id = row.get("audit_id")
            if not audit_id or audit_id not in key_map:
                continue

            h_halluc_raw = row.get("human_extrinsic_hallucination", "").strip()
            h_consist_raw = row.get("human_json_consistency", "").strip()

            if h_halluc_raw == "" or h_consist_raw == "":
                continue

            try:
                h_halluc = int(h_halluc_raw)
                h_consist = int(h_consist_raw)
            except ValueError:
                continue

            meta = key_map[audit_id]
            sys_name = meta["system_name"]
            q_id = meta["query_id"]

            judge_out = judge_records.get(sys_name, {}).get(q_id)
            if judge_out is None:
                continue

            human_hallucinations.append(h_halluc)
            judge_hallucinations.append(judge_out.extrinsic_hallucination)
            human_consistencies.append(h_consist)
            judge_consistencies.append(judge_out.json_consistency)

    n_evaluated = len(human_hallucinations)
    if n_evaluated == 0:
        return {
            "n_annotated": 0,
            "hallucination_agreement_pct": 0.0,
            "hallucination_cohen_kappa": 0.0,
            "consistency_agreement_pct": 0.0,
            "consistency_cohen_kappa": 0.0,
        }

    halluc_agree_pct = sum(
        1 for h, j in zip(human_hallucinations, judge_hallucinations, strict=True) if h == j
    ) / n_evaluated
    consist_agree_pct = sum(
        1 for h, j in zip(human_consistencies, judge_consistencies, strict=True) if h == j
    ) / n_evaluated

    halluc_kappa = _binary_cohen_kappa(human_hallucinations, judge_hallucinations)
    consist_kappa = _binary_cohen_kappa(human_consistencies, judge_consistencies)

    return {
        "n_annotated": n_evaluated,
        "hallucination_agreement_pct": round(halluc_agree_pct * 100.0, 2),
        "hallucination_cohen_kappa": round(halluc_kappa, 4),
        "consistency_agreement_pct": round(consist_agree_pct * 100.0, 2),
        "consistency_cohen_kappa": round(consist_kappa, 4),
    }
