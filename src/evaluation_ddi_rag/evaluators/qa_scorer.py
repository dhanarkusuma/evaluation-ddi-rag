from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from evaluation_ddi_rag.evaluators.normalizer import DrugNormalizer
from evaluation_ddi_rag.models import SeverityLevel
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners.base import QARunOutput

_SEVERITY_CLASSES_4: tuple[SeverityLevel, ...] = (
    "Major",
    "Moderate",
    "Minor",
    "Unknown",
)
_SEVERITY_CLASSES_3: tuple[SeverityLevel, ...] = (
    "Major",
    "Moderate",
    "Minor",
)
_SEVERITY_ORDER: dict[SeverityLevel, int] = {
    "Unknown": 0,
    "Minor": 1,
    "Moderate": 2,
    "Major": 3,
}


def _normalize_atc_category(raw: str) -> str:
    """Normalize DDInter ATC category strings by stripping boilerplate wrapper phrases."""
    s = " ".join(raw.strip().lower().split()).rstrip(".")
    if s.startswith("interaction involving "):
        s = s.removeprefix("interaction involving ").strip()
    if s.endswith(" drugs"):
        s = s.removesuffix(" drugs").strip()
    return s


def compute_ordinal_weighted_kappa(
    actual: Sequence[SeverityLevel],
    pred: Sequence[SeverityLevel],
) -> float:
    """Compute quadratic weighted Cohen's Kappa for ordinal severity levels."""
    n = len(actual)
    if n == 0:
        return 1.0
    if len(actual) != len(pred):
        raise ValueError("actual and pred must have identical length.")

    k = len(_SEVERITY_ORDER)
    weights: list[list[float]] = [
        [1.0 - ((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)
    ]

    observed: list[list[float]] = [[0.0] * k for _ in range(k)]
    row_sums = [0.0] * k
    col_sums = [0.0] * k

    for a, p in zip(actual, pred, strict=True):
        i = _SEVERITY_ORDER[a]
        j = _SEVERITY_ORDER[p]
        observed[i][j] += 1.0
        row_sums[i] += 1.0
        col_sums[j] += 1.0

    po = sum(weights[i][j] * (observed[i][j] / n) for i in range(k) for j in range(k))

    pe = sum(
        weights[i][j] * (row_sums[i] / n) * (col_sums[j] / n)
        for i in range(k)
        for j in range(k)
    )

    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-9):
        return 1.0 if math.isclose(po, 1.0, abs_tol=1e-9) else 0.0

    return (po - pe) / (1.0 - pe)


def compute_macro_f1(
    actual: Sequence[SeverityLevel],
    pred: Sequence[SeverityLevel],
    classes: Sequence[SeverityLevel],
) -> float:
    """Compute unweighted Macro-F1 across a specified set of severity classes."""
    if not actual and not pred:
        return 1.0

    f1_scores: list[float] = []
    for cls in classes:
        tp = sum(1 for a, p in zip(actual, pred, strict=True) if a == cls and p == cls)
        fp = sum(1 for a, p in zip(actual, pred, strict=True) if a != cls and p == cls)
        fn = sum(1 for a, p in zip(actual, pred, strict=True) if a == cls and p != cls)

        denom = 2 * tp + fp + fn
        if denom == 0:
            # If the class was neither expected nor predicted, score is 1.0
            f1_scores.append(1.0)
        else:
            f1_scores.append((2.0 * tp) / denom)

    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


@dataclass(frozen=True, slots=True)
class QAMetrics:
    """Standardized multi-layer clinical evaluation metrics."""

    system_name: str
    total_queries: int
    positive_queries: int
    negative_queries: int

    # Layer 2: Clinical Safety (Query-Level)
    major_severity_fnr: float
    overall_fnr: float
    sensitivity: float
    specificity: float
    fpr: float
    balanced_accuracy: float
    mcc: float

    # Layer 2: Pairwise Extraction (Pair-Level)
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    exact_pair_set_match_em: float
    intra_query_fpr: float

    # Layer 2: Attribute Fidelity
    severity_exact_match: float
    severity_macro_f1_4class: float
    severity_macro_f1_3class: float
    ordinal_weighted_kappa: float
    atc_category_recall: float

    # Raw counts
    tp_queries: int = 0
    fn_queries: int = 0
    tn_queries: int = 0
    fp_queries: int = 0
    tp_major: int = 0
    fn_major: int = 0
    intra_query_fp_count: int = 0
    total_intra_query_pairs: int = 0
    total_gt_pairs: int = 0
    total_pred_pairs: int = 0
    matched_pairs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "total_queries": self.total_queries,
            "positive_queries": self.positive_queries,
            "negative_queries": self.negative_queries,
            "major_severity_fnr": round(self.major_severity_fnr, 4),
            "overall_fnr": round(self.overall_fnr, 4),
            "sensitivity": round(self.sensitivity, 4),
            "specificity": round(self.specificity, 4),
            "fpr": round(self.fpr, 4),
            "balanced_accuracy": round(self.balanced_accuracy, 4),
            "mcc": round(self.mcc, 4),
            "pairwise_precision": round(self.pairwise_precision, 4),
            "pairwise_recall": round(self.pairwise_recall, 4),
            "pairwise_f1": round(self.pairwise_f1, 4),
            "exact_pair_set_match_em": round(self.exact_pair_set_match_em, 4),
            "intra_query_fpr": round(self.intra_query_fpr, 4),
            "severity_exact_match": round(self.severity_exact_match, 4),
            "severity_macro_f1_4class": round(self.severity_macro_f1_4class, 4),
            "severity_macro_f1_3class": round(self.severity_macro_f1_3class, 4),
            "ordinal_weighted_kappa": round(self.ordinal_weighted_kappa, 4),
            "atc_category_recall": round(self.atc_category_recall, 4),
            "tp_queries": self.tp_queries,
            "fn_queries": self.fn_queries,
            "tn_queries": self.tn_queries,
            "fp_queries": self.fp_queries,
            "tp_major": self.tp_major,
            "fn_major": self.fn_major,
            "intra_query_fp_count": self.intra_query_fp_count,
            "total_intra_query_pairs": self.total_intra_query_pairs,
            "total_gt_pairs": self.total_gt_pairs,
            "total_pred_pairs": self.total_pred_pairs,
            "matched_pairs": self.matched_pairs,
        }


class QAScorer:
    """Clinical QA Evaluator computing query-level safety, pair extraction, and attribute fidelity."""

    def __init__(self, normalizer: DrugNormalizer) -> None:
        self.normalizer = normalizer

    def score_run(
        self,
        items: Sequence[QABenchmarkItem],
        run_outputs: Sequence[QARunOutput],
    ) -> QAMetrics:
        """Score an entire RAG arm across all evaluation dimensions."""
        output_by_id = {out.query_id: out for out in run_outputs}
        system_name = run_outputs[0].system_name if run_outputs else "unknown"

        tp_q, fn_q, tn_q, fp_q = 0, 0, 0, 0
        tp_major, fn_major = 0, 0
        total_intra_pairs, intra_fp_count = 0, 0

        total_gt_pairs, total_pred_pairs, total_matched = 0, 0, 0
        exact_match_queries = 0

        actual_severities: list[SeverityLevel] = []
        pred_severities: list[SeverityLevel] = []
        atc_gt_total = 0
        atc_pred_hit = 0

        for item in items:
            out = output_by_id.get(item.query_id)
            has_llm_out = out is not None and out.llm_output is not None
            pred_has_interaction = (
                has_llm_out and bool(out.llm_output.has_interaction)  # type: ignore[union-attr]
            )

            # 1. Query-level classification
            is_gt_positive = (
                not item.is_negative and len(item.ground_truth_interactions) > 0
            )
            if is_gt_positive:
                if pred_has_interaction:
                    tp_q += 1
                else:
                    fn_q += 1
            else:
                if pred_has_interaction:
                    fp_q += 1
                else:
                    tn_q += 1

            # 2. Pairwise extraction (deduplicating normalized pairs consistently with ErrorTaxonomyClassifier)
            pred_items = (
                out.llm_output.interactions  # type: ignore[union-attr]
                if has_llm_out and out.llm_output  # type: ignore[union-attr]
                else []
            )
            total_gt_pairs += len(item.ground_truth_interactions)

            # dedup_preds_by_pair = {key: pair drug, value: LLMInteractionItem}
            dedup_preds_by_pair: dict[tuple[str, str], Any] = {}
            for pi in pred_items:
                np = self.normalizer.normalize_pair(pi.drug_a, pi.drug_b)
                if np is None:
                    a = (
                        self.normalizer.resolve_drug(pi.drug_a)
                        or str(pi.drug_a).strip().lower()
                    )
                    b = (
                        self.normalizer.resolve_drug(pi.drug_b)
                        or str(pi.drug_b).strip().lower()
                    )
                    if a and b and a != b:
                        np = (min(a, b), max(a, b))
                if np is None:
                    continue
                existing = dedup_preds_by_pair.get(np)
                if (
                    existing is None
                    or _SEVERITY_ORDER[pi.severity] > _SEVERITY_ORDER[existing.severity]
                ):
                    dedup_preds_by_pair[np] = pi

            normalized_preds = list(dedup_preds_by_pair.keys())
            valid_pred_items = list(dedup_preds_by_pair.values())
            total_pred_pairs += len(valid_pred_items)

            alignment = self.normalizer.align_pairs(
                normalized_preds, item.ground_truth_interactions
            )

            q_matched = len(alignment.matched_pairs)
            total_matched += q_matched

            # Exact Pair-Set Match (EM)
            # q_fp = total miss predict from predicted pairs
            q_fp = len(valid_pred_items) - q_matched

            # q_fn = total unrevealed pair from ground truth
            q_fn = len(item.ground_truth_interactions) - q_matched
            if q_fp == 0 and q_fn == 0:
                exact_match_queries += 1

            # Major FNR accounting
            for g_idx, gt in enumerate(item.ground_truth_interactions):
                if gt.severity == "Major":
                    # alignment.matched_pairs is tuple datatype (p_idx <predicted_index>, g_idx <ground_truth_index>)
                    # The code below should check if the major ground truth pairs exist in the predicted pairs
                    was_matched = any(
                        gt_i == g_idx for _, gt_i in alignment.matched_pairs
                    )
                    if was_matched:
                        tp_major += 1
                    else:
                        # total unrevealed major ground truth pairs increases
                        fn_major += 1

            # Attribute fidelity on aligned pairs
            for p_idx, g_idx in alignment.matched_pairs:
                pred_rec = valid_pred_items[p_idx]
                gt_rec = item.ground_truth_interactions[g_idx]

                actual_severities.append(gt_rec.severity)
                pred_severities.append(pred_rec.severity)

                if gt_rec.interaction_categories:
                    atc_gt_total += len(gt_rec.interaction_categories)
                    pred_cats_norm = {
                        _normalize_atc_category(c)
                        for c in pred_rec.interaction_categories
                        if _normalize_atc_category(c)
                    }
                    for c_gt in gt_rec.interaction_categories:
                        if _normalize_atc_category(c_gt) in pred_cats_norm:
                            atc_pred_hit += 1

            # 3. Intra-query non-interacting pairs FPR
            if item.non_interacting_pairs:
                total_intra_pairs += len(item.non_interacting_pairs)
                for np in normalized_preds:
                    if self.normalizer.matches_non_interacting_pair(
                        np, item.non_interacting_pairs
                    ):
                        intra_fp_count += 1

        total_queries = len(items)
        positive_queries = tp_q + fn_q
        negative_queries = tn_q + fp_q

        # Query-level rates
        sens = (tp_q / positive_queries) if positive_queries > 0 else 0.0
        overall_fnr = 1.0 - sens
        spec = (tn_q / negative_queries) if negative_queries > 0 else 0.0
        fpr = 1.0 - spec
        bal_acc = (sens + spec) / 2.0

        # MCC
        mcc_denom = math.sqrt(
            float((tp_q + fp_q) * (tp_q + fn_q) * (tn_q + fp_q) * (tn_q + fn_q))
        )
        mcc = float((tp_q * tn_q) - (fp_q * fn_q)) / mcc_denom if mcc_denom > 0 else 0.0

        # Major FNR
        total_major = tp_major + fn_major
        major_fnr = (fn_major / total_major) if total_major > 0 else 0.0

        # Pairwise P, R, F1
        p_prec = (total_matched / total_pred_pairs) if total_pred_pairs > 0 else 0.0
        p_rec = (total_matched / total_gt_pairs) if total_gt_pairs > 0 else 0.0
        p_f1 = (
            (2.0 * p_prec * p_rec) / (p_prec + p_rec) if (p_prec + p_rec) > 0 else 0.0
        )
        exact_match_em = (
            (exact_match_queries / total_queries) if total_queries > 0 else 0.0
        )
        intra_fpr = (
            (intra_fp_count / total_intra_pairs) if total_intra_pairs > 0 else 0.0
        )

        # Attribute fidelity (evaluated on matched pairs; 0.0 if positive GT pairs existed but none matched)
        if actual_severities:
            sev_exact_match = sum(
                1
                for a, p in zip(actual_severities, pred_severities, strict=True)
                if a == p
            ) / len(actual_severities)
            f1_4 = compute_macro_f1(
                actual_severities, pred_severities, _SEVERITY_CLASSES_4
            )
            f1_3 = compute_macro_f1(
                actual_severities, pred_severities, _SEVERITY_CLASSES_3
            )
            kappa = compute_ordinal_weighted_kappa(actual_severities, pred_severities)
        elif total_gt_pairs > 0:
            sev_exact_match = 0.0
            f1_4 = 0.0
            f1_3 = 0.0
            kappa = 0.0
        else:
            sev_exact_match = 1.0
            f1_4 = 1.0
            f1_3 = 1.0
            kappa = 1.0

        if atc_gt_total > 0:
            atc_recall = atc_pred_hit / atc_gt_total
        elif total_gt_pairs > 0:
            atc_recall = 0.0
        else:
            atc_recall = 1.0

        return QAMetrics(
            system_name=system_name,
            total_queries=total_queries,
            positive_queries=positive_queries,
            negative_queries=negative_queries,
            major_severity_fnr=major_fnr,
            overall_fnr=overall_fnr,
            sensitivity=sens,
            specificity=spec,
            fpr=fpr,
            balanced_accuracy=bal_acc,
            mcc=mcc,
            pairwise_precision=p_prec,
            pairwise_recall=p_rec,
            pairwise_f1=p_f1,
            exact_pair_set_match_em=exact_match_em,
            intra_query_fpr=intra_fpr,
            severity_exact_match=sev_exact_match,
            severity_macro_f1_4class=f1_4,
            severity_macro_f1_3class=f1_3,
            ordinal_weighted_kappa=kappa,
            atc_category_recall=atc_recall,
            tp_queries=tp_q,
            fn_queries=fn_q,
            tn_queries=tn_q,
            fp_queries=fp_q,
            tp_major=tp_major,
            fn_major=fn_major,
            intra_query_fp_count=intra_fp_count,
            total_intra_query_pairs=total_intra_pairs,
            total_gt_pairs=total_gt_pairs,
            total_pred_pairs=total_pred_pairs,
            matched_pairs=total_matched,
        )
