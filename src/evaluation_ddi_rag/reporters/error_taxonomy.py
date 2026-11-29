from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from evaluation_ddi_rag.evaluators.normalizer import DrugNormalizer
from evaluation_ddi_rag.models import SeverityLevel
from evaluation_ddi_rag.qa_builder.models import GroundTruthInteraction, QABenchmarkItem
from evaluation_ddi_rag.runners.base import QARunOutput

ErrorBucket = Literal[
    "SCHEMA_OR_PARSE_ERROR",
    "ENTITY_LINKING_MISS",
    "RETRIEVAL_OR_TRAVERSAL_MISS",
    "CONTEXT_NOISE_DISTRACTION",
    "SEVERITY_MISMATCH",
    "HALLUCINATION",
]

ALL_ERROR_BUCKETS: tuple[ErrorBucket, ...] = (
    "SCHEMA_OR_PARSE_ERROR",
    "ENTITY_LINKING_MISS",
    "RETRIEVAL_OR_TRAVERSAL_MISS",
    "CONTEXT_NOISE_DISTRACTION",
    "SEVERITY_MISMATCH",
    "HALLUCINATION",
)

HallucinationSubtype = Literal["negative_query_fp", "intra_query_fp"]


@dataclass(frozen=True, slots=True)
class PairErrorRecord:
    """Single pair-level root-cause error attribution record."""

    query_id: str
    system_name: str
    bucket: ErrorBucket
    pair: tuple[str, str] | None = None
    expected_severity: SeverityLevel | None = None
    predicted_severity: SeverityLevel | None = None
    hallucination_subtype: HallucinationSubtype | None = None
    is_verified_intra_non_interacting: bool = False
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query_id": self.query_id,
            "system_name": self.system_name,
            "bucket": self.bucket,
            "pair": list(self.pair) if self.pair is not None else None,
        }
        if self.expected_severity is not None:
            payload["expected_severity"] = self.expected_severity
        if self.predicted_severity is not None:
            payload["predicted_severity"] = self.predicted_severity
        if self.hallucination_subtype is not None:
            payload["hallucination_subtype"] = self.hallucination_subtype
            payload["is_verified_intra_non_interacting"] = (
                self.is_verified_intra_non_interacting
            )
        if self.detail:
            payload["detail"] = self.detail
        return payload


@dataclass(frozen=True, slots=True)
class QueryErrorAttribution:
    """Pair-level errors and silent-bias audit flags for a single benchmark query."""

    query_id: str
    system_name: str
    is_negative: bool
    errors: tuple[PairErrorRecord, ...]
    lucky_negative_on_linking_miss: bool = False

    @property
    def has_error(self) -> bool:
        return len(self.errors) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "system_name": self.system_name,
            "is_negative": self.is_negative,
            "has_error": self.has_error,
            "lucky_negative_on_linking_miss": self.lucky_negative_on_linking_miss,
            "errors": [e.to_dict() for e in self.errors],
        }


@dataclass(frozen=True, slots=True)
class ErrorTaxonomySummary:
    """Aggregate root-cause error counts and KG silent-bias diagnostics across a run."""

    system_name: str
    total_queries: int
    queries_with_errors: int
    total_pair_errors: int
    counts_by_bucket: dict[ErrorBucket, int]
    hallucination_subtypes: dict[HallucinationSubtype, int]
    lucky_negative_on_linking_miss_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "total_queries": self.total_queries,
            "queries_with_errors": self.queries_with_errors,
            "total_pair_errors": self.total_pair_errors,
            "counts_by_bucket": {
                b: self.counts_by_bucket.get(b, 0) for b in ALL_ERROR_BUCKETS
            },
            "hallucination_subtypes": {
                "negative_query_fp": self.hallucination_subtypes.get(
                    "negative_query_fp", 0
                ),
                "intra_query_fp": self.hallucination_subtypes.get("intra_query_fp", 0),
            },
            "lucky_negative_on_linking_miss_count": self.lucky_negative_on_linking_miss_count,
        }


class ErrorTaxonomyClassifier:
    """Classifies QA errors at the pair level across 5+1 mutually exclusive root-cause buckets.

    Buckets:
        1. `SCHEMA_OR_PARSE_ERROR`: Invalid JSON or Pydantic validation failure.
        2. `ENTITY_LINKING_MISS`: Queried drug(s) failed entity linking in KG telemetry.
        3. `RETRIEVAL_OR_TRAVERSAL_MISS`: Ground-truth pair missing from `retrieved_pairs`.
        4. `CONTEXT_NOISE_DISTRACTION`: Ground-truth pair present in `retrieved_pairs`, yet missed by LLM.
        5. `SEVERITY_MISMATCH`: Pair matched, yet predicted `severity != expected_severity`.
        6. `HALLUCINATION`: Predicted interaction unsupported by ground truth
           (`negative_query_fp` vs. `intra_query_fp`).

    Also flags `LUCKY_NEGATIVE_ON_LINKING_MISS` on negative queries when `has_interaction == False`
    coincides with unresolved KG entity mentions (`UNRESOLVED_ENTITY`).
    """

    def __init__(self, normalizer: DrugNormalizer) -> None:
        self.normalizer = normalizer
        self.fetcher = normalizer.fetcher

    def _has_kg_linking_telemetry(self, run: QARunOutput) -> bool:
        return bool(
            run.system_name.startswith("kg")
            or run.linked_rxcuis
            or run.unresolved_mentions
            or run.pairwise_statuses
        )

    def _is_gt_pair_entity_linking_miss(
        self,
        item: QABenchmarkItem,
        gt: GroundTruthInteraction,
        run: QARunOutput,
    ) -> bool:
        if not self._has_kg_linking_telemetry(run):
            return False

        decoded_statuses = run.decoded_pairwise_statuses()
        gt_exact = frozenset(gt.sampled_rxcuis)
        for pair_key, status in decoded_statuses.items():
            if status == "UNRESOLVED_ENTITY":
                resolved_key = {
                    self.normalizer.resolve_drug(pair_key[0]) or pair_key[0],
                    self.normalizer.resolve_drug(pair_key[1]) or pair_key[1],
                }
                if resolved_key == gt_exact:
                    return True

        ent_by_cui = {e.rxcui: e for e in item.entities}
        unres_lower = {u.strip().lower() for u in run.unresolved_mentions if u.strip()}
        linked_roots = {self.fetcher.root_in(c) for c in run.linked_rxcuis}
        linked_exact = set(run.linked_rxcuis)

        for cui in gt.sampled_rxcuis:
            ent = ent_by_cui.get(cui)
            if ent is not None and (
                ent.surface_form.lower() in unres_lower
                or ent.canonical_name.lower() in unres_lower
            ):
                return True
            if cui not in linked_exact and self.fetcher.root_in(cui) not in linked_roots:
                return True

        return False

    def _is_lucky_negative(self, item: QABenchmarkItem, run: QARunOutput) -> bool:
        if not item.is_negative or run.llm_output is None or run.parse_error:
            return False
        if run.llm_output.has_interaction:
            return False
        if not self._has_kg_linking_telemetry(run):
            return False
        if run.unresolved_mentions:
            return True
        if any(s == "UNRESOLVED_ENTITY" for s in run.pairwise_statuses.values()):
            return True
        linked_roots = {self.fetcher.root_in(c) for c in run.linked_rxcuis}
        linked_exact = set(run.linked_rxcuis)
        return any(
            ent.rxcui not in linked_exact
            and self.fetcher.root_in(ent.rxcui) not in linked_roots
            for ent in item.entities
        )

    def classify_query(
        self,
        item: QABenchmarkItem,
        run: QARunOutput,
    ) -> QueryErrorAttribution:
        """Attribute all pair-level errors and audit flags for a single `(item, run)` pair."""
        if item.query_id != run.query_id:
            raise ValueError(
                f"Mismatched query_id: benchmark={item.query_id!r} vs run={run.query_id!r}"
            )

        # Bucket 1: Schema or JSON parse error
        if run.parse_error or run.llm_output is None:
            if item.ground_truth_interactions:
                parse_errs = tuple(
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="SCHEMA_OR_PARSE_ERROR",
                        pair=gt.sampled_rxcuis,
                        expected_severity=gt.severity,
                        detail=run.error_message or "Malformed or missing LLM JSON output.",
                    )
                    for gt in item.ground_truth_interactions
                )
            else:
                parse_errs = (
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="SCHEMA_OR_PARSE_ERROR",
                        pair=None,
                        detail=run.error_message or "Malformed or missing LLM JSON output.",
                    ),
                )
            return QueryErrorAttribution(
                query_id=item.query_id,
                system_name=run.system_name,
                is_negative=item.is_negative,
                errors=parse_errs,
                lucky_negative_on_linking_miss=False,
            )

        llm_out = run.llm_output
        errors: list[PairErrorRecord] = []

        # Deduplicate normalized predicted pairs while retaining raw items for unresolvable FPs
        normalized_preds: list[tuple[str, str]] = []
        pred_severities: list[SeverityLevel] = []
        seen_pred_pairs: set[tuple[str, str]] = set()
        unresolvable_preds: list[tuple[tuple[str, str], SeverityLevel]] = []

        # Only treat predicted interactions as active claims if `interactions` is populated
        for pred in llm_out.interactions:
            norm_pair = self.normalizer.normalize_pair(pred.drug_a, pred.drug_b)
            if norm_pair is None:
                raw_pair = tuple(sorted((pred.drug_a.strip(), pred.drug_b.strip())))
                unresolvable_preds.append(((raw_pair[0], raw_pair[1]), pred.severity))
                continue
            if norm_pair not in seen_pred_pairs:
                seen_pred_pairs.add(norm_pair)
                normalized_preds.append(norm_pair)
                pred_severities.append(pred.severity)

        alignment = self.normalizer.align_pairs(
            normalized_preds, item.ground_truth_interactions
        )

        # Evaluate matched ground-truth interactions for SEVERITY_MISMATCH (or polarity contradiction)
        for p_idx, g_idx in alignment.matched_pairs:
            gt = item.ground_truth_interactions[g_idx]
            pred_sev = pred_severities[p_idx]
            if not llm_out.has_interaction:
                errors.append(
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="CONTEXT_NOISE_DISTRACTION",
                        pair=gt.sampled_rxcuis,
                        expected_severity=gt.severity,
                        predicted_severity=pred_sev,
                        detail="LLM listed interaction pair but set has_interaction=false.",
                    )
                )
            elif pred_sev != gt.severity:
                errors.append(
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="SEVERITY_MISMATCH",
                        pair=gt.sampled_rxcuis,
                        expected_severity=gt.severity,
                        predicted_severity=pred_sev,
                        detail=f"Expected severity {gt.severity}, got {pred_sev}.",
                    )
                )

        # Evaluate missed ground-truth interactions (False Negatives)
        retrieved_tuples = [
            (str(p[0]).strip(), str(p[1]).strip()) for p in run.retrieved_pairs if len(p) >= 2
        ]
        for g_idx in alignment.unmatched_gt_indices:
            gt = item.ground_truth_interactions[g_idx]
            in_retrieved = any(
                self.normalizer.matches_ground_truth(ret_pair, gt)
                for ret_pair in retrieved_tuples
            )
            if in_retrieved:
                errors.append(
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="CONTEXT_NOISE_DISTRACTION",
                        pair=gt.sampled_rxcuis,
                        expected_severity=gt.severity,
                        detail="Evidence pair was present in retrieved context, but omitted by LLM.",
                    )
                )
            elif self._is_gt_pair_entity_linking_miss(item, gt, run):
                errors.append(
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="ENTITY_LINKING_MISS",
                        pair=gt.sampled_rxcuis,
                        expected_severity=gt.severity,
                        detail="KG failed to link one or both queried drug mentions.",
                    )
                )
            else:
                errors.append(
                    PairErrorRecord(
                        query_id=item.query_id,
                        system_name=run.system_name,
                        bucket="RETRIEVAL_OR_TRAVERSAL_MISS",
                        pair=gt.sampled_rxcuis,
                        expected_severity=gt.severity,
                        detail="Ground-truth DDI pair absent from retrieved_pairs.",
                    )
                )

        # Evaluate unmatched predicted interactions (False Positives -> HALLUCINATION)
        fp_subtype: HallucinationSubtype = (
            "negative_query_fp" if item.is_negative else "intra_query_fp"
        )
        for p_idx in alignment.unmatched_pred_indices:
            fp_pair = normalized_preds[p_idx]
            is_verified_intra = (
                not item.is_negative
                and self.normalizer.matches_non_interacting_pair(
                    fp_pair, item.non_interacting_pairs
                )
            )
            errors.append(
                PairErrorRecord(
                    query_id=item.query_id,
                    system_name=run.system_name,
                    bucket="HALLUCINATION",
                    pair=fp_pair,
                    predicted_severity=pred_severities[p_idx],
                    hallucination_subtype=fp_subtype,
                    is_verified_intra_non_interacting=is_verified_intra,
                    detail="Predicted DDI pair is not in ground truth.",
                )
            )

        for raw_fp_pair, raw_sev in unresolvable_preds:
            errors.append(
                PairErrorRecord(
                    query_id=item.query_id,
                    system_name=run.system_name,
                    bucket="HALLUCINATION",
                    pair=raw_fp_pair,
                    predicted_severity=raw_sev,
                    hallucination_subtype=fp_subtype,
                    is_verified_intra_non_interacting=False,
                    detail="Predicted drug name(s) could not resolve to any valid ground-truth pair.",
                )
            )

        # Edge case: negative query where LLM set `has_interaction=True` with an empty `interactions=[]`
        if (
            item.is_negative
            and llm_out.has_interaction
            and not llm_out.interactions
        ):
            default_pair = (
                item.non_interacting_pairs[0]
                if item.non_interacting_pairs
                else None
            )
            errors.append(
                PairErrorRecord(
                    query_id=item.query_id,
                    system_name=run.system_name,
                    bucket="HALLUCINATION",
                    pair=default_pair,
                    hallucination_subtype="negative_query_fp",
                    is_verified_intra_non_interacting=False,
                    detail="Negative query answered with has_interaction=true despite empty interactions list.",
                )
            )

        lucky_neg = self._is_lucky_negative(item, run)
        return QueryErrorAttribution(
            query_id=item.query_id,
            system_name=run.system_name,
            is_negative=item.is_negative,
            errors=tuple(errors),
            lucky_negative_on_linking_miss=lucky_neg,
        )

    def summarize_run(
        self,
        benchmark_items: Sequence[QABenchmarkItem],
        run_outputs: Sequence[QARunOutput] | Mapping[str, QARunOutput],
        *,
        system_name: str | None = None,
    ) -> tuple[list[QueryErrorAttribution], ErrorTaxonomySummary]:
        """Classify all benchmark queries for a system run and build an aggregate summary."""
        if isinstance(run_outputs, Mapping):
            by_qid = run_outputs
        else:
            by_qid = {r.query_id: r for r in run_outputs}

        attributions: list[QueryErrorAttribution] = []
        bucket_counts: Counter[ErrorBucket] = Counter()
        subtype_counts: Counter[HallucinationSubtype] = Counter()
        lucky_count = 0
        inferred_sys = system_name or ""

        for item in benchmark_items:
            run = by_qid.get(item.query_id)
            if run is None:
                run = QARunOutput(
                    query_id=item.query_id,
                    system_name=inferred_sys or "unknown",
                    retrieved_context="",
                    parse_error=True,
                    error_message="Missing QARunOutput for query_id.",
                )
            if not inferred_sys:
                inferred_sys = run.system_name

            attr = self.classify_query(item, run)
            attributions.append(attr)
            if attr.lucky_negative_on_linking_miss:
                lucky_count += 1
            for err in attr.errors:
                bucket_counts[err.bucket] += 1
                if err.hallucination_subtype is not None:
                    subtype_counts[err.hallucination_subtype] += 1

        summary = ErrorTaxonomySummary(
            system_name=inferred_sys,
            total_queries=len(benchmark_items),
            queries_with_errors=sum(1 for a in attributions if a.has_error),
            total_pair_errors=sum(len(a.errors) for a in attributions),
            counts_by_bucket={b: bucket_counts.get(b, 0) for b in ALL_ERROR_BUCKETS},
            hallucination_subtypes={
                "negative_query_fp": subtype_counts.get("negative_query_fp", 0),
                "intra_query_fp": subtype_counts.get("intra_query_fp", 0),
            },
            lucky_negative_on_linking_miss_count=lucky_count,
        )
        return attributions, summary
