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

_CandidateTuple = tuple[str, str, QABenchmarkItem, QARunOutput, str]


def _round_robin_sample(
    candidates: Sequence[_CandidateTuple],
    limit: int,
    rng: random.Random,
) -> list[_CandidateTuple]:
    """Select up to `limit` items balanced across systems first, then `(category, error_status)`."""
    if limit <= 0 or not candidates:
        return []

    by_sys: dict[str, dict[tuple[str, str], list[_CandidateTuple]]] = {}
    for tup in candidates:
        sys_name, _q_id, it, _out, err_bucket = tup
        sub_key = (str(it.sampling_type), "ERROR" if err_bucket != "CLEAN" else "CLEAN")
        by_sys.setdefault(sys_name, {}).setdefault(sub_key, []).append(tup)

    sys_order = sorted(by_sys.keys())
    sys_sub_keys: dict[str, list[tuple[str, str]]] = {}
    sys_cursor: dict[str, int] = {}
    for sys_name in sys_order:
        sub_keys = sorted(by_sys[sys_name].keys())
        for sk in sub_keys:
            rng.shuffle(by_sys[sys_name][sk])
        sys_sub_keys[sys_name] = sub_keys
        sys_cursor[sys_name] = 0

    selected: list[_CandidateTuple] = []
    made_progress = True
    while len(selected) < limit and made_progress:
        made_progress = False
        for sys_name in sys_order:
            if len(selected) >= limit:
                break
            sub_keys = sys_sub_keys[sys_name]
            n_sub = len(sub_keys)
            start = sys_cursor[sys_name]
            for offset in range(n_sub):
                idx = (start + offset) % n_sub
                pool = by_sys[sys_name][sub_keys[idx]]
                if pool:
                    selected.append(pool.pop(0))
                    sys_cursor[sys_name] = (idx + 1) % n_sub
                    made_progress = True
                    break

    return selected


def export_human_audit_csv(
    items: Sequence[QABenchmarkItem],
    system_runs: Mapping[str, Sequence[QARunOutput]],
    out_csv_path: Path | str,
    key_file_path: Path | str | None = None,
    *,
    normalizer: DrugNormalizer | None = None,
    n_samples: int = 50,
    seed: int = 42,
    judge_records: Mapping[str, Mapping[str, JudgeOutput]] | None = None,
    min_judge_hallucination: int = 20,
    min_judge_consistency_fail: int = 12,
    exclude_pairs: set[tuple[str, str]] | None = None,
) -> Path:
    """Export a stratified blinded CSV across systems, categories, and error buckets.

    When `judge_records` is supplied, performs outcome-stratified sampling that guarantees
    coverage of rare Judge verdicts (`json_consistency == 0` and `extrinsic_hallucination == 1`)
    and stores inverse-probability `sampling_weight` metadata in the unblinding key file.
    """
    out_csv = Path(out_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_key = Path(key_file_path) if key_file_path else out_csv.with_suffix(".key.json")

    items_by_id = {it.query_id: it for it in items}
    rng = random.Random(seed)
    classifier = ErrorTaxonomyClassifier(normalizer) if normalizer is not None else None
    excluded = exclude_pairs or set()

    all_candidates: list[_CandidateTuple] = []
    for sys_name, runs in sorted(system_runs.items()):
        for out in runs:
            if (sys_name, out.query_id) in excluded:
                continue
            it = items_by_id.get(out.query_id)
            if it is None:
                continue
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

            all_candidates.append((sys_name, out.query_id, it, out, err_bucket))

    stratum_meta_by_pair: dict[tuple[str, str], dict[str, Any]] = {}

    if judge_records is not None:
        outcome_pools: dict[str, list[_CandidateTuple]] = {
            "JUDGE_CONSISTENCY_FAIL": [],
            "JUDGE_HALLUCINATION_ONLY": [],
            "JUDGE_CLEAN": [],
        }
        for tup in all_candidates:
            sys_name, q_id = tup[0], tup[1]
            jo = judge_records.get(sys_name, {}).get(q_id)
            if jo is None:
                continue
            if jo.json_consistency == 0:
                outcome_pools["JUDGE_CONSISTENCY_FAIL"].append(tup)
            elif jo.extrinsic_hallucination == 1:
                outcome_pools["JUDGE_HALLUCINATION_ONLY"].append(tup)
            else:
                outcome_pools["JUDGE_CLEAN"].append(tup)

        pop_sizes = {k: len(v) for k, v in outcome_pools.items()}

        con_quota = min(max(0, min_judge_consistency_fail), n_samples, pop_sizes["JUDGE_CONSISTENCY_FAIL"])
        sel_con = _round_robin_sample(outcome_pools["JUDGE_CONSISTENCY_FAIL"], con_quota, rng)

        rem_after_con = max(0, n_samples - len(sel_con))
        hal_quota = min(max(0, min_judge_hallucination), rem_after_con, pop_sizes["JUDGE_HALLUCINATION_ONLY"])
        sel_hal = _round_robin_sample(outcome_pools["JUDGE_HALLUCINATION_ONLY"], hal_quota, rng)

        rem_after_hal = max(0, n_samples - len(sel_con) - len(sel_hal))
        clean_quota = min(rem_after_hal, pop_sizes["JUDGE_CLEAN"])
        sel_clean = _round_robin_sample(outcome_pools["JUDGE_CLEAN"], clean_quota, rng)

        picked_ids = {(t[0], t[1]) for t in (*sel_con, *sel_hal, *sel_clean)}
        sampled_by_stratum: dict[str, list[_CandidateTuple]] = {
            "JUDGE_CONSISTENCY_FAIL": list(sel_con),
            "JUDGE_HALLUCINATION_ONLY": list(sel_hal),
            "JUDGE_CLEAN": list(sel_clean),
        }

        # Top up if n_samples not yet reached (e.g. small test fixtures)
        total_picked = sum(len(v) for v in sampled_by_stratum.values())
        if total_picked < n_samples:
            for s_name in ("JUDGE_HALLUCINATION_ONLY", "JUDGE_CONSISTENCY_FAIL", "JUDGE_CLEAN"):
                if total_picked >= n_samples:
                    break
                leftover = [t for t in outcome_pools[s_name] if (t[0], t[1]) not in picked_ids]
                extra = _round_robin_sample(leftover, n_samples - total_picked, rng)
                sampled_by_stratum[s_name].extend(extra)
                for t in extra:
                    picked_ids.add((t[0], t[1]))
                total_picked += len(extra)

        selected: list[_CandidateTuple] = []
        for s_name, tups in sampled_by_stratum.items():
            n_samp = len(tups)
            pop = pop_sizes[s_name]
            weight = round(pop / n_samp, 6) if n_samp > 0 else 1.0
            for t in tups:
                stratum_meta_by_pair[(t[0], t[1])] = {
                    "judge_stratum": s_name,
                    "stratum_population": pop,
                    "stratum_sampled": n_samp,
                    "sampling_weight": weight,
                }
                selected.append(t)
    else:
        selected = _round_robin_sample(all_candidates, n_samples, rng)

    # Shuffle selected samples to blind system, category, error, and judge stratum order
    rng.shuffle(selected)
    selected = selected[:n_samples]

    key_map: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for idx, (sys_name, q_id, it, out, err_bucket) in enumerate(selected, 1):
        audit_id = f"AUDIT_{idx:03d}"
        entry: dict[str, Any] = {
            "query_id": q_id,
            "system_name": sys_name,
            "sampling_type": it.sampling_type,
            "topology": it.topology,
            "is_negative": it.is_negative,
            "negative_subtype": it.negative_subtype,
            "error_bucket": err_bucket,
            "base_group_id": it.base_group_id,
        }
        if (sys_name, q_id) in stratum_meta_by_pair:
            entry.update(stratum_meta_by_pair[(sys_name, q_id)])
        key_map[audit_id] = entry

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


def _binary_cohen_kappa(y_true: Sequence[int], y_pred: Sequence[int]) -> float | None:
    """Calculate Cohen's kappa for binary 0/1 labels; returns None when variance is zero."""
    stats = _binary_agreement_stats(y_true, y_pred)
    return stats["cohen_kappa"]


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    return round(num / den, 4)


def _binary_agreement_stats(
    y_human: Sequence[int],
    y_judge: Sequence[int],
    *,
    weights: Sequence[float] | None = None,
    positive_label: int = 1,
) -> dict[str, Any]:
    """Compute agreement, Cohen's kappa, Gwet's AC1, PABAK, confusion matrix, and Judge P/R."""
    n = len(y_human)
    if n == 0:
        return {
            "n": 0,
            "agreement_pct": 0.0,
            "cohen_kappa": None,
            "degenerate_zero_variance": True,
            "gwet_ac1": None,
            "pabak": None,
            "prevalence_index": None,
            "bias_index": None,
            "confusion": {"tp": 0, "tn": 0, "fp": 0, "fn": 0},
            "positive_class": positive_label,
            "judge_precision": None,
            "judge_recall": None,
            "judge_specificity": None,
            "judge_f1": None,
            "human_positive_rate_pct": 0.0,
            "judge_positive_rate_pct": 0.0,
        }

    w_seq = list(weights) if weights is not None else [1.0] * n
    total_w = float(sum(w_seq))
    if total_w <= 0.0:
        total_w = float(n)
        w_seq = [1.0] * n

    tp_w = 0.0
    tn_w = 0.0
    fp_w = 0.0
    fn_w = 0.0
    tp_c = tn_c = fp_c = fn_c = 0

    for h, j, w in zip(y_human, y_judge, w_seq, strict=True):
        h_pos = h == positive_label
        j_pos = j == positive_label
        if h_pos and j_pos:
            tp_w += w
            tp_c += 1
        elif not h_pos and not j_pos:
            tn_w += w
            tn_c += 1
        elif not h_pos and j_pos:
            fp_w += w
            fp_c += 1
        else:
            fn_w += w
            fn_c += 1

    po = (tp_w + tn_w) / total_w

    p_pos_h = (tp_w + fn_w) / total_w
    p_pos_j = (tp_w + fp_w) / total_w
    p_neg_h = (tn_w + fp_w) / total_w
    p_neg_j = (tn_w + fn_w) / total_w

    pe_kappa = (p_pos_h * p_pos_j) + (p_neg_h * p_neg_j)
    degenerate = abs(1.0 - pe_kappa) < 1e-12
    cohen_kappa: float | None = None if degenerate else round((po - pe_kappa) / (1.0 - pe_kappa), 4)

    # PABAK = 2 * Po - 1 (Byrt et al., 1993)
    pabak = round((2.0 * po) - 1.0, 4)

    # Gwet's AC1 (Gwet, 2008): robust under prevalence paradox
    pi_pos = 0.5 * (p_pos_h + p_pos_j)
    pi_neg = 1.0 - pi_pos
    pe_ac1 = 2.0 * pi_pos * pi_neg
    gwet_ac1 = (
        1.0
        if abs(1.0 - pe_ac1) < 1e-12 and abs(po - 1.0) < 1e-12
        else round((po - pe_ac1) / (1.0 - pe_ac1), 4)
    )

    prevalence_index = round(abs(tp_w - tn_w) / total_w, 4)
    bias_index = round(abs(fp_w - fn_w) / total_w, 4)

    precision = _safe_div(tp_w, tp_w + fp_w)
    recall = _safe_div(tp_w, tp_w + fn_w)
    specificity = _safe_div(tn_w, tn_w + fp_w)
    f1: float | None = None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1 = round(2.0 * precision * recall / (precision + recall), 4)

    return {
        "n": n,
        "agreement_pct": round(po * 100.0, 2),
        "cohen_kappa": cohen_kappa,
        "degenerate_zero_variance": degenerate,
        "gwet_ac1": gwet_ac1,
        "pabak": pabak,
        "prevalence_index": prevalence_index,
        "bias_index": bias_index,
        "confusion": {"tp": tp_c, "tn": tn_c, "fp": fp_c, "fn": fn_c},
        "positive_class": positive_label,
        "judge_precision": precision,
        "judge_recall": recall,
        "judge_specificity": specificity,
        "judge_f1": f1,
        "human_positive_rate_pct": round(p_pos_h * 100.0, 2),
        "judge_positive_rate_pct": round(p_pos_j * 100.0, 2),
    }


def compute_human_audit_agreement(
    human_csv_path: Path | str,
    judge_records: Mapping[str, Mapping[str, JudgeOutput]],
    key_file_path: Path | str,
) -> dict[str, Any]:
    """Compute agreement metrics (Cohen's kappa, Gwet's AC1, PABAK, P/R, confusion matrix)
    between completed human annotations and automated Judge labels.
    """
    with open(key_file_path, "r", encoding="utf-8") as f:
        key_map = json.load(f)

    human_hallucinations: list[int] = []
    judge_hallucinations: list[int] = []
    human_consistencies: list[int] = []
    judge_consistencies: list[int] = []
    row_systems: list[str] = []
    row_weights: list[float] = []
    all_have_weights = True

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
            row_systems.append(sys_name)

            w_val = meta.get("sampling_weight")
            if isinstance(w_val, (int, float)) and w_val > 0:
                row_weights.append(float(w_val))
            else:
                all_have_weights = False

    n_evaluated = len(human_hallucinations)
    if n_evaluated == 0:
        return {
            "n_annotated": 0,
            "hallucination_agreement_pct": 0.0,
            "hallucination_cohen_kappa": None,
            "hallucination_gwet_ac1": None,
            "hallucination_pabak": None,
            "consistency_agreement_pct": 0.0,
            "consistency_cohen_kappa": None,
            "consistency_gwet_ac1": None,
            "consistency_pabak": None,
        }

    # Hallucination: positive class is 1 (hallucinated)
    hal_stats = _binary_agreement_stats(
        human_hallucinations, judge_hallucinations, positive_label=1
    )
    # Consistency: positive/failure detection class is 0 (inconsistent)
    con_stats = _binary_agreement_stats(
        human_consistencies, judge_consistencies, positive_label=0
    )

    per_system: dict[str, Any] = {}
    for sys_name in sorted(set(row_systems)):
        idxs = [i for i, s in enumerate(row_systems) if s == sys_name]
        s_hal = _binary_agreement_stats(
            [human_hallucinations[i] for i in idxs],
            [judge_hallucinations[i] for i in idxs],
            positive_label=1,
        )
        s_con = _binary_agreement_stats(
            [human_consistencies[i] for i in idxs],
            [judge_consistencies[i] for i in idxs],
            positive_label=0,
        )
        per_system[sys_name] = {
            "n_annotated": len(idxs),
            "hallucination": s_hal,
            "consistency": s_con,
        }

    result: dict[str, Any] = {
        "n_annotated": n_evaluated,
        "hallucination_agreement_pct": hal_stats["agreement_pct"],
        "hallucination_cohen_kappa": hal_stats["cohen_kappa"],
        "hallucination_gwet_ac1": hal_stats["gwet_ac1"],
        "hallucination_pabak": hal_stats["pabak"],
        "consistency_agreement_pct": con_stats["agreement_pct"],
        "consistency_cohen_kappa": con_stats["cohen_kappa"],
        "consistency_gwet_ac1": con_stats["gwet_ac1"],
        "consistency_pabak": con_stats["pabak"],
        "hallucination_details": hal_stats,
        "consistency_details": con_stats,
        "per_system": per_system,
    }

    if all_have_weights and len(row_weights) == n_evaluated:
        w_hal = _binary_agreement_stats(
            human_hallucinations,
            judge_hallucinations,
            weights=row_weights,
            positive_label=1,
        )
        w_con = _binary_agreement_stats(
            human_consistencies,
            judge_consistencies,
            weights=row_weights,
            positive_label=0,
        )
        result["population_weighted"] = {
            "method": "inverse_probability_weighting",
            "hallucination": w_hal,
            "consistency": w_con,
        }

    return result
