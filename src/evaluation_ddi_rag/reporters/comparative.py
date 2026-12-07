from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.evaluators.evidence_scorer import EvidenceScorer
from evaluation_ddi_rag.evaluators.normalizer import DrugNormalizer
from evaluation_ddi_rag.evaluators.qa_scorer import QAScorer
from evaluation_ddi_rag.evaluators.stats import (
    mcnemar_test,
    paired_bootstrap_mean_diff,
    paired_bootstrap_test,
)
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.reporters.error_taxonomy import ErrorTaxonomyClassifier
from evaluation_ddi_rag.runners.base import JudgeOutput, LLMOutput, QARunOutput


def _percentile(data: Sequence[float], p: float) -> float:
    """Calculate the p-th percentile (0.0 to 100.0) from a float sequence."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    n = len(sorted_data)
    if n == 1:
        return sorted_data[0]
    rank = (p / 100.0) * (n - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    weight = rank - low
    return sorted_data[low] * (1.0 - weight) + sorted_data[high] * weight


@dataclass(frozen=True, slots=True)
class TelemetryStats:
    """Statistical summary of query latency and token consumption."""

    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_tokens: float
    p50_tokens: float
    p95_tokens: float
    p50_retrieval_latency_ms: float = 0.0
    p95_retrieval_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p50_retrieval_latency_ms": round(self.p50_retrieval_latency_ms, 2),
            "p95_retrieval_latency_ms": round(self.p95_retrieval_latency_ms, 2),
            "avg_tokens": round(self.avg_tokens, 1),
            "p50_tokens": round(self.p50_tokens, 1),
            "p95_tokens": round(self.p95_tokens, 1),
        }


def compute_telemetry_stats(runs: Sequence[QARunOutput]) -> TelemetryStats:
    """Compute Avg, P50, and P95 for end-to-end latency, retrieval latency, and prompt tokens."""
    if not runs:
        return TelemetryStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    latencies = [r.telemetry.end_to_end_latency_ms for r in runs]
    ret_latencies = [r.telemetry.retrieval_latency_ms for r in runs]
    tokens = [float(r.telemetry.prompt_tokens) for r in runs]

    return TelemetryStats(
        avg_latency_ms=sum(latencies) / len(latencies),
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        avg_tokens=sum(tokens) / len(tokens),
        p50_tokens=_percentile(tokens, 50.0),
        p95_tokens=_percentile(tokens, 95.0),
        p50_retrieval_latency_ms=_percentile(ret_latencies, 50.0),
        p95_retrieval_latency_ms=_percentile(ret_latencies, 95.0),
    )


class ComparativeReporter:
    """Generates comparative JSON reports and publication-ready Markdown tables."""

    def __init__(
        self,
        normalizer: DrugNormalizer,
        *,
        bootstrap_resamples: int = 10_000,
    ) -> None:
        self.normalizer = normalizer
        self.bootstrap_resamples = bootstrap_resamples
        self.evidence_scorer = EvidenceScorer(normalizer)
        self.qa_scorer = QAScorer(normalizer)
        self.error_classifier = ErrorTaxonomyClassifier(normalizer)

    def _filter_slice_for_resolution_type(
        self,
        items: Sequence[QABenchmarkItem],
        runs_by_sys_id: Mapping[str, Mapping[str, QARunOutput]],
        target_predicate: Any,
    ) -> tuple[list[QABenchmarkItem], dict[str, list[QARunOutput]]]:
        """Project multi-drug positive items onto a specific resolution_type cleanly."""
        filtered_items: list[QABenchmarkItem] = []
        filtered_runs: dict[str, list[QARunOutput]] = {sys: [] for sys in runs_by_sys_id}

        for it in items:
            if it.is_negative or not it.ground_truth_interactions:
                continue
            target_gts = tuple(
                gt for gt in it.ground_truth_interactions if target_predicate(str(gt.resolution_type))
            )
            if not target_gts:
                continue
            other_gts = tuple(
                gt for gt in it.ground_truth_interactions if not target_predicate(str(gt.resolution_type))
            )

            sub_item = QABenchmarkItem(
                query_id=it.query_id,
                base_group_id=it.base_group_id,
                sampling_type=it.sampling_type,
                topology=it.topology,
                is_negative=False,
                negative_subtype=it.negative_subtype,
                user_query=it.user_query,
                entities=it.entities,
                ground_truth_interactions=target_gts,
                non_interacting_pairs=it.non_interacting_pairs,
                k2_expected_doc_ids=it.k2_expected_doc_ids,
            )
            filtered_items.append(sub_item)

            for sys_name, sys_map in runs_by_sys_id.items():
                run = sys_map.get(it.query_id)
                if run is None:
                    continue
                if not other_gts or run.llm_output is None or not run.llm_output.interactions:
                    filtered_runs[sys_name].append(run)
                    continue

                # Exclude predicted pairs that match valid non-target GT edges of the same query
                kept_interactions = []
                for pi in run.llm_output.interactions:
                    np = self.normalizer.normalize_pair(pi.drug_a, pi.drug_b)
                    cand = np if np is not None else (pi.drug_a, pi.drug_b)
                    matches_target = any(
                        self.normalizer.matches_ground_truth(cand, tgt) for tgt in target_gts
                    )
                    matches_other = any(
                        self.normalizer.matches_ground_truth(cand, ogt) for ogt in other_gts
                    )
                    if matches_target or not matches_other:
                        kept_interactions.append(pi)

                projected_llm = LLMOutput(
                    has_interaction=run.llm_output.has_interaction,
                    interactions=kept_interactions,
                    answer=run.llm_output.answer,
                )
                filtered_runs[sys_name].append(
                    run.model_copy(update={"llm_output": projected_llm})
                )

        return filtered_items, filtered_runs

    def _score_slice(
        self,
        slice_items: Sequence[QABenchmarkItem],
        slice_runs_by_sys: Mapping[str, Sequence[QARunOutput]],
        judge_records: Mapping[str, Mapping[str, JudgeOutput]] | None = None,
    ) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for sys_name, runs in slice_runs_by_sys.items():
            ev_metrics = self.evidence_scorer.score_run(slice_items, runs)
            qa_metrics = self.qa_scorer.score_run(slice_items, runs)
            _, err_summary = self.error_classifier.summarize_run(slice_items, runs)
            telemetry = compute_telemetry_stats(runs)

            sys_dict: dict[str, Any] = {
                "evidence": ev_metrics.to_dict(),
                "qa": qa_metrics.to_dict(),
                "error_taxonomy": err_summary.to_dict(),
                "telemetry": telemetry.to_dict(),
            }

            if judge_records and sys_name in judge_records:
                j_sys = judge_records[sys_name]
                q_ids = {it.query_id for it in slice_items}
                matched_judge = [j_sys[qid] for qid in q_ids if qid in j_sys]
                if matched_judge:
                    halluc_rate = sum(
                        j.extrinsic_hallucination for j in matched_judge
                    ) / len(matched_judge)
                    consist_rate = sum(
                        j.json_consistency for j in matched_judge
                    ) / len(matched_judge)
                    sys_dict["judge"] = {
                        "evaluated_queries": len(matched_judge),
                        "extrinsic_hallucination_rate": round(halluc_rate, 4),
                        "json_consistency_rate": round(consist_rate, 4),
                    }

            results[sys_name] = sys_dict
        return results

    def generate_report(
        self,
        items: Sequence[QABenchmarkItem],
        system_runs: Mapping[str, Sequence[QARunOutput]],
        judge_records: Mapping[str, Mapping[str, JudgeOutput]] | None = None,
        *,
        judge_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Aggregate Layer 1–3 metrics, telemetry, error taxonomy, and statistical tests."""
        meta_block: dict[str, Any] = {
            "total_queries": len(items),
            "systems": list(system_runs.keys()),
        }
        if judge_metadata is not None:
            meta_block["judge"] = dict(judge_metadata)

        report: dict[str, Any] = {
            "metadata": meta_block,
        }

        # Index runs by system and query_id
        runs_by_sys_id: dict[str, dict[str, QARunOutput]] = {
            sys_name: {r.query_id: r for r in runs}
            for sys_name, runs in system_runs.items()
        }

        # 1. Overall slice
        report["overall"] = self._score_slice(items, system_runs, judge_records)

        # 2. Slices by sampling_type (Categories)
        by_cat: dict[str, list[QABenchmarkItem]] = {}
        for it in items:
            by_cat.setdefault(str(it.sampling_type), []).append(it)

        report["by_category"] = {}
        for cat, cat_items in sorted(by_cat.items()):
            sub_runs = {
                sys: [runs_by_sys_id[sys][it.query_id] for it in cat_items if it.query_id in runs_by_sys_id[sys]]
                for sys in system_runs
            }
            report["by_category"][cat] = self._score_slice(cat_items, sub_runs, judge_records)

        # 3. Slices by topology
        by_topo: dict[str, list[QABenchmarkItem]] = {}
        for it in items:
            by_topo.setdefault(str(it.topology), []).append(it)

        report["by_topology"] = {}
        for topo, topo_items in sorted(by_topo.items()):
            sub_runs = {
                sys: [runs_by_sys_id[sys][it.query_id] for it in topo_items if it.query_id in runs_by_sys_id[sys]]
                for sys in system_runs
            }
            report["by_topology"][topo] = self._score_slice(topo_items, sub_runs, judge_records)

        # 4. Slices by negative_subtype
        by_neg: dict[str, list[QABenchmarkItem]] = {}
        for it in items:
            if it.is_negative and it.negative_subtype:
                by_neg.setdefault(str(it.negative_subtype), []).append(it)

        report["by_negative_subtype"] = {}
        for neg_st, neg_items in sorted(by_neg.items()):
            sub_runs = {
                sys: [runs_by_sys_id[sys][it.query_id] for it in neg_items if it.query_id in runs_by_sys_id[sys]]
                for sys in system_runs
            }
            report["by_negative_subtype"][neg_st] = self._score_slice(neg_items, sub_runs, judge_records)

        # 5. Slices by resolution_type (granular + rolled-up PIN-PIN group)
        observed_res_types = sorted(
            {
                str(gt.resolution_type)
                for it in items
                if not it.is_negative
                for gt in it.ground_truth_interactions
            }
        )
        report["by_resolution_type"] = {}
        for res_type in observed_res_types:
            res_items, res_runs = self._filter_slice_for_resolution_type(
                items,
                runs_by_sys_id,
                lambda rt, target=res_type: rt == target,
            )
            if res_items:
                report["by_resolution_type"][res_type] = self._score_slice(
                    res_items, res_runs, judge_records
                )

        if any(rt.startswith("PIN-PIN") for rt in observed_res_types) and "PIN-PIN" not in report["by_resolution_type"]:
            pin_items, pin_runs = self._filter_slice_for_resolution_type(
                items,
                runs_by_sys_id,
                lambda rt: rt.startswith("PIN-PIN"),
            )
            if pin_items:
                report["by_resolution_type"]["PIN-PIN"] = self._score_slice(
                    pin_items, pin_runs, judge_records
                )

        # 6. Statistical Significance comparisons between all pairs of systems
        sys_list = list(system_runs.keys())
        stat_comparisons: list[dict[str, Any]] = []

        for i in range(len(sys_list)):
            for j in range(i + 1, len(sys_list)):
                sys_a, sys_b = sys_list[i], sys_list[j]
                outcomes_em_a: list[bool] = []
                outcomes_em_b: list[bool] = []
                outcomes_det_a: list[bool] = []
                outcomes_det_b: list[bool] = []
                outcomes_ev_a: list[bool] = []
                outcomes_ev_b: list[bool] = []

                f1_scores_a: list[float] = []
                f1_scores_b: list[float] = []
                counts_a: list[tuple[int, int, int, int, int]] = []
                counts_b: list[tuple[int, int, int, int, int]] = []
                latencies_a: list[float] = []
                latencies_b: list[float] = []
                tokens_a: list[float] = []
                tokens_b: list[float] = []

                for it in items:
                    out_a = runs_by_sys_id[sys_a].get(it.query_id)
                    out_b = runs_by_sys_id[sys_b].get(it.query_id)
                    if not out_a or not out_b:
                        continue

                    score_a = self.qa_scorer.score_run([it], [out_a])
                    score_b = self.qa_scorer.score_run([it], [out_b])
                    ev_a = self.evidence_scorer.score_query(it, out_a)
                    ev_b = self.evidence_scorer.score_query(it, out_b)

                    outcomes_em_a.append(score_a.exact_pair_set_match_em == 1.0)
                    outcomes_em_b.append(score_b.exact_pair_set_match_em == 1.0)

                    det_ok_a = (score_a.tp_queries + score_a.tn_queries) == 1
                    det_ok_b = (score_b.tp_queries + score_b.tn_queries) == 1
                    outcomes_det_a.append(det_ok_a)
                    outcomes_det_b.append(det_ok_b)

                    if not it.is_negative:
                        outcomes_ev_a.append(bool(ev_a["full_hit"]))
                        outcomes_ev_b.append(bool(ev_b["full_hit"]))

                    f1_scores_a.append(score_a.pairwise_f1)
                    f1_scores_b.append(score_b.pairwise_f1)
                    counts_a.append(
                        (
                            score_a.matched_pairs,
                            score_a.total_pred_pairs,
                            score_a.total_gt_pairs,
                            score_a.fn_major,
                            score_a.tp_major + score_a.fn_major,
                        )
                    )
                    counts_b.append(
                        (
                            score_b.matched_pairs,
                            score_b.total_pred_pairs,
                            score_b.total_gt_pairs,
                            score_b.fn_major,
                            score_b.tp_major + score_b.fn_major,
                        )
                    )
                    latencies_a.append(out_a.telemetry.end_to_end_latency_ms)
                    latencies_b.append(out_b.telemetry.end_to_end_latency_ms)
                    tokens_a.append(float(out_a.telemetry.prompt_tokens))
                    tokens_b.append(float(out_b.telemetry.prompt_tokens))

                if outcomes_em_a:
                    mcn_em = mcnemar_test(outcomes_em_a, outcomes_em_b)
                    mcn_det = mcnemar_test(outcomes_det_a, outcomes_det_b)
                    mcn_ev = (
                        mcnemar_test(outcomes_ev_a, outcomes_ev_b)
                        if outcomes_ev_a
                        else None
                    )

                    def _corpus_f1(rows: Sequence[tuple[int, int, int, int, int]]) -> float:
                        m = sum(r[0] for r in rows)
                        denom = sum(r[1] + r[2] for r in rows)
                        return (2.0 * m / denom) if denom > 0 else 0.0

                    def _corpus_major_fnr(rows: Sequence[tuple[int, int, int, int, int]]) -> float:
                        fn_m = sum(r[3] for r in rows)
                        tot_m = sum(r[4] for r in rows)
                        return (fn_m / tot_m) if tot_m > 0 else 0.0

                    boot_corpus_f1 = paired_bootstrap_test(
                        counts_a,
                        counts_b,
                        _corpus_f1,
                        n_resamples=self.bootstrap_resamples,
                        seed=42,
                    )
                    boot_major_fnr = paired_bootstrap_test(
                        counts_a,
                        counts_b,
                        _corpus_major_fnr,
                        n_resamples=self.bootstrap_resamples,
                        seed=42,
                    )
                    boot_macro_f1 = paired_bootstrap_mean_diff(
                        f1_scores_a,
                        f1_scores_b,
                        n_resamples=self.bootstrap_resamples,
                        seed=42,
                    )
                    boot_latency = paired_bootstrap_mean_diff(
                        latencies_a,
                        latencies_b,
                        n_resamples=self.bootstrap_resamples,
                        seed=42,
                    )
                    boot_tokens = paired_bootstrap_mean_diff(
                        tokens_a,
                        tokens_b,
                        n_resamples=self.bootstrap_resamples,
                        seed=42,
                    )

                    stat_comparisons.append({
                        "system_a": sys_a,
                        "system_b": sys_b,
                        "mcnemar_b": mcn_em.n_a_only_correct,
                        "mcnemar_c": mcn_em.n_b_only_correct,
                        "mcnemar_p_value": round(mcn_em.p_value, 6),
                        "mcnemar_significant": mcn_em.significant,
                        "mcnemar_detection": mcn_det.to_dict(),
                        "mcnemar_evidence_full_hit": mcn_ev.to_dict() if mcn_ev else None,
                        "bootstrap_f1_diff": round(boot_corpus_f1.observed_delta, 4),
                        "bootstrap_f1_ci_lower": round(boot_corpus_f1.ci_lower, 4),
                        "bootstrap_f1_ci_upper": round(boot_corpus_f1.ci_upper, 4),
                        "bootstrap_f1_p_value": round(boot_corpus_f1.p_value, 6),
                        "bootstrap_significant": boot_corpus_f1.significant,
                        "bootstrap_query_f1_mean": boot_macro_f1.to_dict(),
                        "bootstrap_major_fnr": boot_major_fnr.to_dict(),
                        "bootstrap_latency_ms": boot_latency.to_dict(),
                        "bootstrap_prompt_tokens": boot_tokens.to_dict(),
                    })

        report["statistical_tests"] = stat_comparisons
        return report

    def render_markdown(self, report: Mapping[str, Any]) -> str:
        """Render publication-ready Markdown tables summarizing benchmark results."""
        lines: list[str] = [
            "# DDI-RAG Benchmark v0.2.0: Comparative Evaluation Report",
            "",
            f"**Total Benchmark Queries:** {report.get('metadata', {}).get('total_queries', 0)}",
            "",
            "## 1. Overall Performance (Layers 1–3 Headline KPIs)",
            "",
            "| System | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Bal. Acc ↑ | MCC ↑ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Sev. F1 (3c) ↑ | ATC Recall ↑ | Evidence Recall ↑ | Avg Tokens | P95 Latency (ms) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]

        overall = report.get("overall", {})
        for sys_name, data in overall.items():
            qa = data.get("qa", {})
            ev = data.get("evidence", {})
            telem = data.get("telemetry", {})

            lines.append(
                f"| **{sys_name}** "
                f"| {qa.get('major_severity_fnr', 0.0) * 100:.1f}% "
                f"| {qa.get('sensitivity', 0.0) * 100:.1f}% "
                f"| {qa.get('specificity', 0.0) * 100:.1f}% "
                f"| {qa.get('balanced_accuracy', 0.0) * 100:.1f}% "
                f"| {qa.get('mcc', 0.0):.4f} "
                f"| {qa.get('pairwise_f1', 0.0):.4f} "
                f"| {qa.get('exact_pair_set_match_em', 0.0) * 100:.1f}% "
                f"| {qa.get('intra_query_fpr', 0.0) * 100:.1f}% "
                f"| {qa.get('severity_macro_f1_3class', 0.0):.4f} "
                f"| {qa.get('atc_category_recall', 0.0) * 100:.1f}% "
                f"| {ev.get('evidence_ddi_recall', 0.0) * 100:.1f}% "
                f"| {telem.get('avg_tokens', 0.0):.1f} "
                f"| {telem.get('p95_latency_ms', 0.0):.1f} |"
            )

        # Layer 1 Pure Pre-LLM Retrieval Quality (Signal-to-Noise & Coverage)
        if overall:
            lines.extend([
                "",
                "### 1a. Pure Retrieval Quality (Pre-LLM Signal-to-Noise & Coverage)",
                "",
                "| System | Evidence Recall ↑ | Full-Query Hit@All ↑ | Evidence Precision ↑ | Evidence F1 ↑ | Context Noise Ratio ↓ | Neg. Clean Context ↑ | Avg Tokens | Ret. P50 (ms) | Ret. P95 (ms) |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ])
            for sys_name, data in overall.items():
                ev = data.get("evidence", {})
                telem = data.get("telemetry", {})
                neg_clean = ev.get("negative_clean_context_rate")
                neg_clean_str = f"{neg_clean * 100:.1f}%" if neg_clean is not None else "N/A"
                lines.append(
                    f"| **{sys_name}** "
                    f"| {ev.get('evidence_ddi_recall', 0.0) * 100:.2f}% "
                    f"| {ev.get('evidence_full_hit_rate', 0.0) * 100:.2f}% "
                    f"| {ev.get('evidence_ddi_precision', 0.0) * 100:.2f}% "
                    f"| {ev.get('evidence_ddi_f1', 0.0):.4f} "
                    f"| {ev.get('context_noise_ratio', 0.0) * 100:.2f}% "
                    f"| {neg_clean_str} "
                    f"| {telem.get('avg_tokens', 0.0):.1f} "
                    f"| {telem.get('p50_retrieval_latency_ms', 0.0):.1f} "
                    f"| {telem.get('p95_retrieval_latency_ms', 0.0):.1f} |"
                )

        # Layer 3 Blind Judge & KG Pre-LLM Diagnostics
        any_judge = any("judge" in d for d in overall.values())
        any_kg_diag = any(
            d.get("evidence", {}).get("entity_linking_rate") is not None
            for d in overall.values()
        )
        if any_judge or any_kg_diag:
            lines.extend([
                "",
                "### 1b. Groundedness Audit (Blind Judge) & Pre-LLM KG Diagnostics",
                "",
                "| System | Extrinsic Hallucination ↓ | JSON Consistency ↑ | KG Entity Linking ↑ | KG Unresolved Rate ↓ | KG True Verified Neg. ↑ |",
                "|---|---|---|---|---|---|",
            ])
            for sys_name, data in overall.items():
                jdg = data.get("judge", {})
                ev = data.get("evidence", {})
                h_str = (
                    f"{jdg['extrinsic_hallucination_rate'] * 100:.1f}%"
                    if "extrinsic_hallucination_rate" in jdg
                    else "N/A"
                )
                c_str = (
                    f"{jdg['json_consistency_rate'] * 100:.1f}%"
                    if "json_consistency_rate" in jdg
                    else "N/A"
                )
                link_str = (
                    f"{ev['entity_linking_rate'] * 100:.1f}%"
                    if ev.get("entity_linking_rate") is not None
                    else "N/A"
                )
                unres_str = (
                    f"{ev['unresolved_entity_rate'] * 100:.1f}%"
                    if ev.get("unresolved_entity_rate") is not None
                    else "N/A"
                )
                vneg_str = (
                    f"{ev['true_verified_negative_rate'] * 100:.1f}%"
                    if ev.get("true_verified_negative_rate") is not None
                    else "N/A"
                )
                lines.append(
                    f"| **{sys_name}** | {h_str} | {c_str} | {link_str} | {unres_str} | {vneg_str} |"
                )

        # Statistical tests table
        stats = report.get("statistical_tests", [])
        if stats:
            lines.extend([
                "",
                "## 2. Statistical Significance (Exact McNemar & Paired Bootstrap B=10,000)",
                "",
                "| Comparison (System A vs System B) | McNemar EM p-value | McNemar Sig. | Pairwise F1 Δ | Bootstrap 95% CI (F1) | Major FNR Δ | Bootstrap 95% CI (Major FNR) |",
                "|---|---|---|---|---|---|---|",
            ])
            for st in stats:
                ci_f1 = f"[{st.get('bootstrap_f1_ci_lower'):.4f}, {st.get('bootstrap_f1_ci_upper'):.4f}]"
                mfnr = st.get("bootstrap_major_fnr", {})
                mfnr_d = mfnr.get("observed_delta", 0.0)
                ci_mfnr = (
                    f"[{mfnr.get('ci_lower', 0.0):.4f}, {mfnr.get('ci_upper', 0.0):.4f}]"
                    if mfnr
                    else "N/A"
                )
                lines.append(
                    f"| **{st.get('system_a')}** vs **{st.get('system_b')}** "
                    f"| {st.get('mcnemar_p_value'):.4f} "
                    f"| {'Yes' if st.get('mcnemar_significant') else 'No'} "
                    f"| {st.get('bootstrap_f1_diff'):+.4f} "
                    f"| {ci_f1} "
                    f"| {mfnr_d:+.4f} "
                    f"| {ci_mfnr} |"
                )

        # Error Taxonomy breakdown (using fixed 'counts_by_bucket' key)
        lines.extend([
            "",
            "## 3. Root Cause Error Taxonomy (Pair-Level Buckets)",
            "",
            "| System | Queries w/ Error | Total Pair Errors | Parse Error | Linking Miss | Retrieval Miss | Noise Distraction | Severity Mismatch | Hallucination (Neg / Intra) | Lucky Negative |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ])
        for sys_name, data in overall.items():
            err = data.get("error_taxonomy", {})
            buckets = err.get("counts_by_bucket") or err.get("bucket_counts") or {}
            h_sub = err.get("hallucination_subtypes", {})
            h_tot = buckets.get("HALLUCINATION", 0)
            h_neg = h_sub.get("negative_query_fp", 0)
            h_intra = h_sub.get("intra_query_fp", 0)
            lines.append(
                f"| **{sys_name}** "
                f"| {err.get('queries_with_errors', 0)} "
                f"| {err.get('total_pair_errors', 0)} "
                f"| {buckets.get('SCHEMA_OR_PARSE_ERROR', 0)} "
                f"| {buckets.get('ENTITY_LINKING_MISS', 0)} "
                f"| {buckets.get('RETRIEVAL_OR_TRAVERSAL_MISS', 0)} "
                f"| {buckets.get('CONTEXT_NOISE_DISTRACTION', 0)} "
                f"| {buckets.get('SEVERITY_MISMATCH', 0)} "
                f"| {h_tot} ({h_neg} / {h_intra}) "
                f"| {err.get('lucky_negative_on_linking_miss_count', 0)} |"
            )

        # 4. Performance by category
        by_cat = report.get("by_category", {})
        if by_cat:
            lines.extend([
                "",
                "## 4. Performance Sliced by Clinical Query Category",
                "",
                "| Category | System | Queries | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Pairwise F1 ↑ | Exact Match ↑ | Evidence Recall ↑ |",
                "|---|---|---|---|---|---|---|---|---|",
            ])
            for cat, systems in by_cat.items():
                for s_name, d in systems.items():
                    qa = d.get("qa", {})
                    ev = d.get("evidence", {})
                    lines.append(
                        f"| `{cat}` | **{s_name}** "
                        f"| {qa.get('total_queries', 0)} "
                        f"| {qa.get('major_severity_fnr', 0.0) * 100:.1f}% "
                        f"| {qa.get('sensitivity', 0.0) * 100:.1f}% "
                        f"| {qa.get('specificity', 0.0) * 100:.1f}% "
                        f"| {qa.get('pairwise_f1', 0.0):.4f} "
                        f"| {qa.get('exact_pair_set_match_em', 0.0) * 100:.1f}% "
                        f"| {ev.get('evidence_ddi_recall', 0.0) * 100:.1f}% |"
                    )

        # 5. Performance by topology
        by_topo = report.get("by_topology", {})
        if by_topo:
            lines.extend([
                "",
                "## 5. Performance Sliced by Graph Topology",
                "",
                "| Topology | System | Queries | Major FNR ↓ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Evidence Recall ↑ |",
                "|---|---|---|---|---|---|---|---|",
            ])
            for topo, systems in by_topo.items():
                for s_name, d in systems.items():
                    qa = d.get("qa", {})
                    ev = d.get("evidence", {})
                    lines.append(
                        f"| `{topo}` | **{s_name}** "
                        f"| {qa.get('total_queries', 0)} "
                        f"| {qa.get('major_severity_fnr', 0.0) * 100:.1f}% "
                        f"| {qa.get('pairwise_f1', 0.0):.4f} "
                        f"| {qa.get('exact_pair_set_match_em', 0.0) * 100:.1f}% "
                        f"| {qa.get('intra_query_fpr', 0.0) * 100:.1f}% "
                        f"| {ev.get('evidence_ddi_recall', 0.0) * 100:.1f}% |"
                    )

        # 6. Performance by negative_subtype
        by_neg = report.get("by_negative_subtype", {})
        if by_neg:
            lines.extend([
                "",
                "## 6. Negative Rejection Sliced by Negative Subtype",
                "",
                "| Negative Subtype | System | Queries | Specificity (NRR) ↑ | FPR ↓ | Exact Match ↑ | Lucky Negatives |",
                "|---|---|---|---|---|---|---|",
            ])
            for neg_st, systems in by_neg.items():
                for s_name, d in systems.items():
                    qa = d.get("qa", {})
                    err = d.get("error_taxonomy", {})
                    lines.append(
                        f"| `{neg_st}` | **{s_name}** "
                        f"| {qa.get('total_queries', 0)} "
                        f"| {qa.get('specificity', 0.0) * 100:.1f}% "
                        f"| {qa.get('fpr', 0.0) * 100:.1f}% "
                        f"| {qa.get('exact_pair_set_match_em', 0.0) * 100:.1f}% "
                        f"| {err.get('lucky_negative_on_linking_miss_count', 0)} |"
                    )

        # 7. Performance by resolution_type
        by_res = report.get("by_resolution_type", {})
        if by_res:
            lines.extend([
                "",
                "## 7. Pairwise & Evidence Recall Sliced by RxNorm Resolution Type (`IN -> PIN`)",
                "",
                "| Resolution Type | System | GT Pairs | Major FNR ↓ | Pairwise Recall ↑ | Pairwise F1 ↑ | Severity Exact ↑ | Evidence Recall ↑ |",
                "|---|---|---|---|---|---|---|---|",
            ])
            for res_type, systems in by_res.items():
                for s_name, d in systems.items():
                    qa = d.get("qa", {})
                    ev = d.get("evidence", {})
                    lines.append(
                        f"| `{res_type}` | **{s_name}** "
                        f"| {qa.get('total_gt_pairs', 0)} "
                        f"| {qa.get('major_severity_fnr', 0.0) * 100:.1f}% "
                        f"| {qa.get('pairwise_recall', 0.0) * 100:.1f}% "
                        f"| {qa.get('pairwise_f1', 0.0):.4f} "
                        f"| {qa.get('severity_exact_match', 0.0) * 100:.1f}% "
                        f"| {ev.get('evidence_ddi_recall', 0.0) * 100:.1f}% |"
                    )

        lines.append("")
        return "\n".join(lines)

    def save_report(
        self,
        report: Mapping[str, Any],
        out_json_path: Path | str,
        out_md_path: Path | str | None = None,
    ) -> None:
        """Write report to JSON and optional Markdown files."""
        json_path = Path(out_json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        md_path = (
            Path(out_md_path)
            if out_md_path is not None
            else json_path.with_suffix(".md")
        )
        md_text = self.render_markdown(report)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
