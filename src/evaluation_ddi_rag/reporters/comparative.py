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
)
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.reporters.error_taxonomy import ErrorTaxonomyClassifier
from evaluation_ddi_rag.runners.base import JudgeOutput, QARunOutput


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "avg_tokens": round(self.avg_tokens, 1),
            "p50_tokens": round(self.p50_tokens, 1),
            "p95_tokens": round(self.p95_tokens, 1),
        }


def compute_telemetry_stats(runs: Sequence[QARunOutput]) -> TelemetryStats:
    """Compute Avg, P50, and P95 for end-to-end latency and prompt tokens."""
    if not runs:
        return TelemetryStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    latencies = [r.telemetry.end_to_end_latency_ms for r in runs]
    tokens = [float(r.telemetry.prompt_tokens) for r in runs]

    return TelemetryStats(
        avg_latency_ms=sum(latencies) / len(latencies),
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        avg_tokens=sum(tokens) / len(tokens),
        p50_tokens=_percentile(tokens, 50.0),
        p95_tokens=_percentile(tokens, 95.0),
    )


class ComparativeReporter:
    """Generates comparative JSON reports and publication-ready Markdown tables."""

    def __init__(self, normalizer: DrugNormalizer) -> None:
        self.normalizer = normalizer
        self.evidence_scorer = EvidenceScorer(normalizer)
        self.qa_scorer = QAScorer(normalizer)
        self.error_classifier = ErrorTaxonomyClassifier(normalizer)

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
    ) -> dict[str, Any]:
        """Aggregate Layer 1–3 metrics, telemetry, error taxonomy, and statistical tests."""
        report: dict[str, Any] = {
            "metadata": {
                "total_queries": len(items),
                "systems": list(system_runs.keys()),
            }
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

        # 5. Slices by resolution_type (for positive items)
        by_res: dict[str, list[QABenchmarkItem]] = {}
        for it in items:
            if not it.is_negative:
                for gt in it.ground_truth_interactions:
                    by_res.setdefault(str(gt.resolution_type), []).append(it)

        report["by_resolution_type"] = {}
        for res_type, res_items in sorted(by_res.items()):
            unique_items = list({it.query_id: it for it in res_items}.values())
            sub_runs = {
                sys: [runs_by_sys_id[sys][it.query_id] for it in unique_items if it.query_id in runs_by_sys_id[sys]]
                for sys in system_runs
            }
            report["by_resolution_type"][res_type] = self._score_slice(unique_items, sub_runs, judge_records)

        # 6. Statistical Significance comparisons between all pairs of systems
        sys_list = list(system_runs.keys())
        stat_comparisons: list[dict[str, Any]] = []

        for i in range(len(sys_list)):
            for j in range(i + 1, len(sys_list)):
                sys_a, sys_b = sys_list[i], sys_list[j]
                outcomes_a: list[bool] = []
                outcomes_b: list[bool] = []
                f1_scores_a: list[float] = []
                f1_scores_b: list[float] = []

                for it in items:
                    out_a = runs_by_sys_id[sys_a].get(it.query_id)
                    out_b = runs_by_sys_id[sys_b].get(it.query_id)
                    if not out_a or not out_b:
                        continue

                    score_a = self.qa_scorer.score_run([it], [out_a])
                    score_b = self.qa_scorer.score_run([it], [out_b])

                    outcomes_a.append(score_a.exact_pair_set_match_em == 1.0)
                    outcomes_b.append(score_b.exact_pair_set_match_em == 1.0)

                    f1_scores_a.append(score_a.pairwise_f1)
                    f1_scores_b.append(score_b.pairwise_f1)

                if outcomes_a:
                    mcn_res = mcnemar_test(outcomes_a, outcomes_b)
                    boot_ci = paired_bootstrap_mean_diff(f1_scores_a, f1_scores_b, n_resamples=2000, seed=42)

                    stat_comparisons.append({
                        "system_a": sys_a,
                        "system_b": sys_b,
                        "mcnemar_b": mcn_res.n_a_only_correct,
                        "mcnemar_c": mcn_res.n_b_only_correct,
                        "mcnemar_p_value": round(mcn_res.p_value, 6),
                        "mcnemar_significant": mcn_res.significant,
                        "bootstrap_f1_diff": round(boot_ci.observed_delta, 4),
                        "bootstrap_f1_ci_lower": round(boot_ci.ci_lower, 4),
                        "bootstrap_f1_ci_upper": round(boot_ci.ci_upper, 4),
                        "bootstrap_f1_p_value": round(boot_ci.p_value, 6),
                        "bootstrap_significant": boot_ci.significant,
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
            "| System | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Bal. Acc ↑ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Evidence Recall ↑ | Avg Latency (ms) | P95 Latency (ms) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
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
                f"| {qa.get('pairwise_f1', 0.0):.4f} "
                f"| {qa.get('exact_pair_set_match_em', 0.0) * 100:.1f}% "
                f"| {qa.get('intra_query_fpr', 0.0) * 100:.1f}% "
                f"| {ev.get('evidence_ddi_recall', 0.0) * 100:.1f}% "
                f"| {telem.get('avg_latency_ms', 0.0):.1f} "
                f"| {telem.get('p95_latency_ms', 0.0):.1f} |"
            )

        # Statistical tests table
        stats = report.get("statistical_tests", [])
        if stats:
            lines.extend([
                "",
                "## 2. Statistical Significance (Exact McNemar & Paired Bootstrap)",
                "",
                "| Comparison (System A vs System B) | McNemar p-value | McNemar Sig. (α=0.05) | F1 Mean Diff | Bootstrap 95% CI | Bootstrap p-value |",
                "|---|---|---|---|---|---|",
            ])
            for st in stats:
                ci = f"[{st.get('bootstrap_f1_ci_lower')}, {st.get('bootstrap_f1_ci_upper')}]"
                lines.append(
                    f"| **{st.get('system_a')}** vs **{st.get('system_b')}** "
                    f"| {st.get('mcnemar_p_value'):.4f} "
                    f"| {'Yes' if st.get('mcnemar_significant') else 'No'} "
                    f"| {st.get('bootstrap_f1_diff'):.4f} "
                    f"| {ci} "
                    f"| {st.get('bootstrap_f1_p_value'):.4f} |"
                )

        # Error Taxonomy breakdown
        lines.extend([
            "",
            "## 3. Root Cause Error Taxonomy (Pair-Level Buckets)",
            "",
            "| System | Total Queries w/ Error | Parse Error | Linking Miss | Retrieval Miss | Noise Distraction | Severity Mismatch | Hallucination | Lucky Negative |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for sys_name, data in overall.items():
            err = data.get("error_taxonomy", {})
            buckets = err.get("bucket_counts", {})
            lines.append(
                f"| **{sys_name}** "
                f"| {err.get('queries_with_errors', 0)} "
                f"| {buckets.get('SCHEMA_OR_PARSE_ERROR', 0)} "
                f"| {buckets.get('ENTITY_LINKING_MISS', 0)} "
                f"| {buckets.get('RETRIEVAL_OR_TRAVERSAL_MISS', 0)} "
                f"| {buckets.get('CONTEXT_NOISE_DISTRACTION', 0)} "
                f"| {buckets.get('SEVERITY_MISMATCH', 0)} "
                f"| {buckets.get('HALLUCINATION', 0)} "
                f"| {err.get('lucky_negative_on_linking_miss_count', 0)} |"
            )

        # Performance by category
        by_cat = report.get("by_category", {})
        if by_cat:
            lines.extend([
                "",
                "## 4. Performance Sliced by Clinical Query Category",
                "",
                "| Category | System | Sensitivity ↑ | Specificity ↑ | Pairwise F1 ↑ | Exact Match ↑ |",
                "|---|---|---|---|---|---|",
            ])
            for cat, systems in by_cat.items():
                for s_name, d in systems.items():
                    qa = d.get("qa", {})
                    lines.append(
                        f"| {cat} | {s_name} "
                        f"| {qa.get('sensitivity', 0.0) * 100:.1f}% "
                        f"| {qa.get('specificity', 0.0) * 100:.1f}% "
                        f"| {qa.get('pairwise_f1', 0.0):.4f} "
                        f"| {qa.get('exact_pair_set_match_em', 0.0) * 100:.1f}% |"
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
