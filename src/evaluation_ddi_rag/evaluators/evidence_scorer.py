from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from evaluation_ddi_rag.evaluators.normalizer import DrugNormalizer
from evaluation_ddi_rag.qa_builder.models import QABenchmarkItem
from evaluation_ddi_rag.runners.base import QARunOutput


@dataclass(frozen=True, slots=True)
class EvidenceMetrics:
    """Representation-agnostic evidence retrieval metrics and pre-LLM diagnostics."""

    system_name: str
    total_queries: int
    positive_queries: int
    negative_queries: int

    evidence_ddi_recall: float
    evidence_full_hit_rate: float
    evidence_zero_hit_rate: float

    # Pure retrieval precision, F1, and signal-to-noise diagnostics
    evidence_ddi_precision: float = 0.0
    evidence_ddi_f1: float = 0.0
    context_noise_ratio: float = 0.0
    negative_clean_context_rate: float | None = None

    # KG-specific pre-LLM diagnostics (None when not applicable / metadata absent)
    entity_linking_rate: float | None = None
    unresolved_entity_rate: float | None = None
    true_verified_negative_rate: float | None = None

    # Raw counts
    total_gt_pairs: int = 0
    retrieved_gt_pairs: int = 0
    total_retrieved_pairs: int = 0
    distractor_retrieved_pairs: int = 0
    full_hit_queries: int = 0
    zero_hit_queries: int = 0
    clean_negative_queries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "total_queries": self.total_queries,
            "positive_queries": self.positive_queries,
            "negative_queries": self.negative_queries,
            "evidence_ddi_recall": round(self.evidence_ddi_recall, 4),
            "evidence_ddi_precision": round(self.evidence_ddi_precision, 4),
            "evidence_ddi_f1": round(self.evidence_ddi_f1, 4),
            "context_noise_ratio": round(self.context_noise_ratio, 4),
            "evidence_full_hit_rate": round(self.evidence_full_hit_rate, 4),
            "evidence_zero_hit_rate": round(self.evidence_zero_hit_rate, 4),
            "negative_clean_context_rate": (
                round(self.negative_clean_context_rate, 4)
                if self.negative_clean_context_rate is not None
                else None
            ),
            "entity_linking_rate": (
                round(self.entity_linking_rate, 4)
                if self.entity_linking_rate is not None
                else None
            ),
            "unresolved_entity_rate": (
                round(self.unresolved_entity_rate, 4)
                if self.unresolved_entity_rate is not None
                else None
            ),
            "true_verified_negative_rate": (
                round(self.true_verified_negative_rate, 4)
                if self.true_verified_negative_rate is not None
                else None
            ),
            "total_gt_pairs": self.total_gt_pairs,
            "retrieved_gt_pairs": self.retrieved_gt_pairs,
            "total_retrieved_pairs": self.total_retrieved_pairs,
            "distractor_retrieved_pairs": self.distractor_retrieved_pairs,
            "full_hit_queries": self.full_hit_queries,
            "zero_hit_queries": self.zero_hit_queries,
            "clean_negative_queries": self.clean_negative_queries,
        }


class EvidenceScorer:
    """Representation-agnostic evidence retrieval evaluator using DrugNormalizer."""

    def __init__(self, normalizer: DrugNormalizer) -> None:
        self.normalizer = normalizer

    def score_query(
        self,
        item: QABenchmarkItem,
        run_output: QARunOutput,
    ) -> dict[str, Any]:
        """Score evidence retrieval for a single benchmark query."""
        gt_interactions = item.ground_truth_interactions
        retrieved_pairs = run_output.retrieved_pairs

        # Normalize and deduplicate retrieved pairs
        norm_retrieved: list[tuple[str, str]] = []
        seen_retrieved: set[tuple[str, str]] = set()
        for pair in retrieved_pairs:
            if len(pair) >= 2:
                norm = self.normalizer.normalize_pair(pair[0], pair[1])
                if norm is not None:
                    cand = norm
                else:
                    a = self.normalizer.resolve_drug(pair[0]) or str(pair[0]).strip()
                    b = self.normalizer.resolve_drug(pair[1]) or str(pair[1]).strip()
                    if not (a and b and a != b):
                        continue
                    cand = (min(a, b), max(a, b))
                if cand not in seen_retrieved:
                    seen_retrieved.add(cand)
                    norm_retrieved.append(cand)

        alignment = self.normalizer.align_pairs(norm_retrieved, gt_interactions)
        matched_gt_count = len(alignment.matched_pairs)
        total_gt_count = len(gt_interactions)
        retrieved_pair_count = len(norm_retrieved)
        distractor_pair_count = max(0, retrieved_pair_count - matched_gt_count)
        is_clean_negative_context = item.is_negative and retrieved_pair_count == 0

        full_hit = (matched_gt_count == total_gt_count) if total_gt_count > 0 else True
        zero_hit = (matched_gt_count == 0) if total_gt_count > 0 else False

        # KG metadata checks (bounded to actual queried entities via PIN-aware root_in matching)
        has_kg_metadata = bool(
            run_output.system_name.startswith("kg")
            or run_output.linked_rxcuis
            or run_output.unresolved_mentions
            or run_output.pairwise_statuses
        )
        total_entities = len(item.entities)
        linked_exact = set(run_output.linked_rxcuis)
        linked_roots = {
            self.normalizer.fetcher.root_in(c) for c in run_output.linked_rxcuis
        }
        unres_lower = {
            u.strip().lower() for u in run_output.unresolved_mentions if u.strip()
        }

        linked_entities = 0
        for ent in item.entities:
            if (
                ent.surface_form.strip().lower() in unres_lower
                or ent.canonical_name.strip().lower() in unres_lower
            ):
                continue
            if (
                ent.rxcui in linked_exact
                or self.normalizer.fetcher.root_in(ent.rxcui) in linked_roots
            ):
                linked_entities += 1

        ner_dropped_entity = bool(
            (run_output.linked_rxcuis or (run_output.system_name.startswith("kg") and not run_output.pairwise_statuses))
            and linked_entities < total_entities
        )
        has_unresolved = (
            len(run_output.unresolved_mentions) > 0
            or any(s == "UNRESOLVED_ENTITY" for s in run_output.pairwise_statuses.values())
            or ner_dropped_entity
        )
        is_verified_neg = (
            item.is_negative
            and not has_unresolved
            and len(run_output.pairwise_statuses) > 0
            and all(s == "NO_DDI_FOUND_IN_RETRIEVAL" for s in run_output.pairwise_statuses.values())
        )

        return {
            "total_gt_count": total_gt_count,
            "matched_gt_count": matched_gt_count,
            "retrieved_pair_count": retrieved_pair_count,
            "distractor_pair_count": distractor_pair_count,
            "is_clean_negative_context": is_clean_negative_context,
            "full_hit": full_hit,
            "zero_hit": zero_hit,
            "total_entities": total_entities,
            "linked_entities": linked_entities,
            "has_unresolved": has_unresolved,
            "is_verified_neg": is_verified_neg,
            "has_kg_metadata": has_kg_metadata,
        }

    def score_run(
        self,
        items: Sequence[QABenchmarkItem],
        run_outputs: Sequence[QARunOutput],
    ) -> EvidenceMetrics:
        """Aggregate evidence retrieval metrics across an entire RAG arm run."""
        output_by_id = {out.query_id: out for out in run_outputs}
        system_name = run_outputs[0].system_name if run_outputs else "unknown"

        total_queries = len(items)
        positive_queries = sum(1 for it in items if not it.is_negative)
        negative_queries = total_queries - positive_queries

        total_gt_pairs = 0
        retrieved_gt_pairs = 0
        total_retrieved_pairs = 0
        distractor_retrieved_pairs = 0
        full_hit_count = 0
        zero_hit_count = 0
        clean_negative_queries = 0

        # KG diagnostics counters
        total_entities_sum = 0
        linked_entities_sum = 0
        unresolved_queries_count = 0
        verified_negatives_count = 0
        neg_with_kg_metadata_count = 0
        any_kg_metadata = False

        for item in items:
            out = output_by_id.get(item.query_id)
            if out is None:
                continue

            q_score = self.score_query(item, out)
            if q_score["has_kg_metadata"]:
                any_kg_metadata = True

            total_retrieved_pairs += q_score["retrieved_pair_count"]
            distractor_retrieved_pairs += q_score["distractor_pair_count"]

            if not item.is_negative:
                total_gt_pairs += q_score["total_gt_count"]
                retrieved_gt_pairs += q_score["matched_gt_count"]
                if q_score["full_hit"]:
                    full_hit_count += 1
                if q_score["zero_hit"]:
                    zero_hit_count += 1
            else:
                if q_score["is_clean_negative_context"]:
                    clean_negative_queries += 1
                if q_score["has_kg_metadata"]:
                    neg_with_kg_metadata_count += 1
                    if q_score["is_verified_neg"]:
                        verified_negatives_count += 1

            total_entities_sum += q_score["total_entities"]
            linked_entities_sum += q_score["linked_entities"]
            if q_score["has_unresolved"]:
                unresolved_queries_count += 1

        evidence_ddi_recall = (
            (retrieved_gt_pairs / total_gt_pairs) if total_gt_pairs > 0 else 0.0
        )
        evidence_ddi_precision = (
            (retrieved_gt_pairs / total_retrieved_pairs)
            if total_retrieved_pairs > 0
            else 0.0
        )
        evidence_ddi_f1 = (
            (2.0 * evidence_ddi_precision * evidence_ddi_recall)
            / (evidence_ddi_precision + evidence_ddi_recall)
            if (evidence_ddi_precision + evidence_ddi_recall) > 0.0
            else 0.0
        )
        context_noise_ratio = (
            (distractor_retrieved_pairs / total_retrieved_pairs)
            if total_retrieved_pairs > 0
            else 0.0
        )
        evidence_full_hit_rate = (
            (full_hit_count / positive_queries) if positive_queries > 0 else 0.0
        )
        evidence_zero_hit_rate = (
            (zero_hit_count / positive_queries) if positive_queries > 0 else 0.0
        )
        negative_clean_context_rate = (
            (clean_negative_queries / negative_queries)
            if negative_queries > 0
            else None
        )

        linking_rate: float | None = None
        unresolved_rate: float | None = None
        true_verified_neg_rate: float | None = None

        if any_kg_metadata:
            linking_rate = (
                (linked_entities_sum / total_entities_sum)
                if total_entities_sum > 0
                else 0.0
            )
            unresolved_rate = (
                (unresolved_queries_count / total_queries)
                if total_queries > 0
                else 0.0
            )
            true_verified_neg_rate = (
                (verified_negatives_count / neg_with_kg_metadata_count)
                if neg_with_kg_metadata_count > 0
                else 0.0
            )

        return EvidenceMetrics(
            system_name=system_name,
            total_queries=total_queries,
            positive_queries=positive_queries,
            negative_queries=negative_queries,
            evidence_ddi_recall=evidence_ddi_recall,
            evidence_full_hit_rate=evidence_full_hit_rate,
            evidence_zero_hit_rate=evidence_zero_hit_rate,
            evidence_ddi_precision=evidence_ddi_precision,
            evidence_ddi_f1=evidence_ddi_f1,
            context_noise_ratio=context_noise_ratio,
            negative_clean_context_rate=negative_clean_context_rate,
            entity_linking_rate=linking_rate,
            unresolved_entity_rate=unresolved_rate,
            true_verified_negative_rate=true_verified_neg_rate,
            total_gt_pairs=total_gt_pairs,
            retrieved_gt_pairs=retrieved_gt_pairs,
            total_retrieved_pairs=total_retrieved_pairs,
            distractor_retrieved_pairs=distractor_retrieved_pairs,
            full_hit_queries=full_hit_count,
            zero_hit_queries=zero_hit_count,
            clean_negative_queries=clean_negative_queries,
        )
