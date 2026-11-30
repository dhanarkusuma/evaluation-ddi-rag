from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from evaluation_ddi_rag.document_linker.doc_id import generate_doc_id
from evaluation_ddi_rag.document_linker.models import ResolutionType, ResolvedEntity
from evaluation_ddi_rag.document_linker.surface_index import SurfaceLinkingIndex
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity, SeverityLevel, SubstanceTTY
from evaluation_ddi_rag.qa_builder.models import GroundTruthInteraction, QABenchmarkItem
from evaluation_ddi_rag.stages.models import SampledGroup

_SEVERITY_RANK: dict[SeverityLevel, int] = {
    "Major": 4,
    "Moderate": 3,
    "Minor": 2,
    "Unknown": 1,
}


def resolve_ddi_pair_keys(
    fetcher: DDIFetcher,
    rxcui_a: str,
    rxcui_b: str,
) -> tuple[tuple[tuple[str, str], ...], ResolutionType] | None:
    """Resolve `(rxcui_a, rxcui_b)` to `ddi_loader` key(s) and `ResolutionType`.

    Shared Rule 1 / Rule 2A / Rule 2B implementation identical to `DocumentLinker`:
        - Rule 1: Exact `(a, b)` match (`IN-IN`, `IN-PIN-EXPLICIT`, `PIN-PIN-EXPLICIT`).
        - Rule 2A: Single-side parent `IN` fallback (`IN-PIN-INHERITED`,
          `PIN-PIN-INHERITED-PARTIAL` preserving both branches on ties).
        - Rule 2B: Both-sides parent `IN` fallback (`PIN-PIN-INHERITED`).
        - Strictly zero upward `PIN -> IN` projection.
    """
    if rxcui_a == rxcui_b:
        return None

    a, b = (rxcui_a, rxcui_b) if rxcui_a < rxcui_b else (rxcui_b, rxcui_a)
    ddi_loader = fetcher.buffer.ddi_loader

    if (a, b) in ddi_loader:
        pair_tty = fetcher.get_pair_type(a, b)
        if pair_tty == "IN-IN":
            return (((a, b),), "IN-IN")
        if pair_tty == "PIN-PIN":
            return (((a, b),), "PIN-PIN-EXPLICIT")
        return (((a, b),), "IN-PIN-EXPLICIT")

    root_a = fetcher.root_in(a)
    root_b = fetcher.root_in(b)
    if root_a == root_b:
        return None

    single_candidates: list[tuple[str, str]] = []
    if root_b != b:
        single_candidates.append((min(a, root_b), max(a, root_b)))
    if root_a != a:
        single_candidates.append((min(root_a, b), max(root_a, b)))

    matched_single = sorted({key for key in single_candidates if key in ddi_loader})
    if matched_single:
        pair_tty = fetcher.get_pair_type(a, b)
        res_type: ResolutionType = (
            "PIN-PIN-INHERITED-PARTIAL"
            if pair_tty == "PIN-PIN"
            else "IN-PIN-INHERITED"
        )
        return (tuple(matched_single), res_type)

    if root_a != a and root_b != b:
        both_key = (min(root_a, root_b), max(root_a, root_b))
        if both_key in ddi_loader:
            return ((both_key,), "PIN-PIN-INHERITED")

    return None


class QAEnricher:
    """Hydrates `SampledGroup` records into representation-agnostic `QABenchmarkItem`s.

    Pulls `severity`, deduplicated ATC `interaction_categories`, `sampled_rxcuis`,
    `resolved_ddi_rxcuis`, and `resolution_type` from `KnowledgeBuffer` / `DDIFetcher`
    without inventing non-existent free-text descriptions.
    """

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_index: SurfaceLinkingIndex | None = None,
    ) -> None:
        self.fetcher = ddi_fetcher
        self.buffer = ddi_fetcher.buffer
        self.surface_index = surface_index

    def _resolve_entity(self, ent: EvalEntity) -> ResolvedEntity:
        concept = self.buffer.rxcui_to_substance_concept.get(ent.rxcui)
        sampled_tty: SubstanceTTY = concept.tty if concept is not None else "IN"

        if (
            self.surface_index is None
            or sampled_tty == "PIN"
            or ent.entity_type in ("Canonical", "Synonym")
        ):
            return ResolvedEntity(
                rxcui=ent.rxcui,
                canonical_name=ent.canonical_name,
                surface_form=ent.surface_form,
                entity_type=ent.entity_type,
                sampled_tty=sampled_tty,
                effective_rxcui=ent.rxcui,
                effective_tty=sampled_tty,
                narrowed_by_surface=False,
                ambiguous_pin_surface=False,
            )

        if ent.entity_type in ("Brand", "Product"):
            child_pins = set(self.fetcher.get_child_pins(ent.rxcui))
            surface_pins = self.surface_index.get_pins_for_surface(
                ent.entity_type, ent.surface_form
            )
            candidate_pins = tuple(sorted({p for p in surface_pins if p in child_pins}))
            if len(candidate_pins) == 1:
                pin_cui = candidate_pins[0]
                pin_concept = self.buffer.rxcui_to_substance_concept.get(pin_cui)
                eff_tty: SubstanceTTY = (
                    pin_concept.tty if pin_concept is not None else "PIN"
                )
                return ResolvedEntity(
                    rxcui=ent.rxcui,
                    canonical_name=ent.canonical_name,
                    surface_form=ent.surface_form,
                    entity_type=ent.entity_type,
                    sampled_tty=sampled_tty,
                    effective_rxcui=pin_cui,
                    effective_tty=eff_tty,
                    narrowed_by_surface=True,
                    ambiguous_pin_surface=False,
                )
            if len(candidate_pins) > 1:
                return ResolvedEntity(
                    rxcui=ent.rxcui,
                    canonical_name=ent.canonical_name,
                    surface_form=ent.surface_form,
                    entity_type=ent.entity_type,
                    sampled_tty=sampled_tty,
                    effective_rxcui=ent.rxcui,
                    effective_tty=sampled_tty,
                    narrowed_by_surface=False,
                    ambiguous_pin_surface=True,
                )

        return ResolvedEntity(
            rxcui=ent.rxcui,
            canonical_name=ent.canonical_name,
            surface_form=ent.surface_form,
            entity_type=ent.entity_type,
            sampled_tty=sampled_tty,
            effective_rxcui=ent.rxcui,
            effective_tty=sampled_tty,
            narrowed_by_surface=False,
            ambiguous_pin_surface=False,
        )

    def _canonical_substance_name(self, rxcui: str, fallback: str = "") -> str:
        concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
        return concept.name if concept is not None else fallback

    def enrich_group(
        self,
        group: SampledGroup | Mapping[str, Any],
        *,
        query_id: str,
        user_query: str = "",
    ) -> QABenchmarkItem:
        """Transform a single `SampledGroup` (or raw group dict) into a `QABenchmarkItem`."""
        if isinstance(group, SampledGroup):
            base_group_id = group.base_group_id
            sampling_type = group.sampling_type
            topology = group.topology
            entities = group.entities
            raw_inter = group.interacting_pairs
            raw_non_inter = group.non_interacting_pairs
            neg_subtype = group.negative_subtype
        else:
            base_group_id = str(group["base_group_id"]).strip()
            sampling_type = group["sampling_type"]
            topology = group["topology"]
            entities = tuple(
                EvalEntity(
                    canonical_name=str(e["canonical_name"]).strip(),
                    rxcui=str(e["rxcui"]).strip(),
                    surface_form=str(e["surface_form"]).strip(),
                    entity_type=str(e["entity_type"]).strip(),
                )
                for e in group.get("entities", ())
            )
            raw_inter = tuple(
                (str(p[0]).strip(), str(p[1]).strip())
                for p in group.get("interacting_pairs", ())
            )
            raw_non_inter = tuple(
                (str(p[0]).strip(), str(p[1]).strip())
                for p in group.get("non_interacting_pairs", ())
            )
            neg_subtype = group.get("negative_subtype")

        resolved_entities = tuple(self._resolve_entity(ent) for ent in entities)
        resolved_by_rxcui = {ent.rxcui: ent for ent in resolved_entities}

        gt_interactions: list[GroundTruthInteraction] = []
        k2_doc_ids: list[str] = []
        seen_k2_docs: set[str] = set()

        for raw_a, raw_b in raw_inter:
            sampled_sorted = (raw_a, raw_b) if raw_a < raw_b else (raw_b, raw_a)
            ent_a = resolved_by_rxcui.get(sampled_sorted[0])
            ent_b = resolved_by_rxcui.get(sampled_sorted[1])
            eff_a = ent_a.effective_rxcui if ent_a is not None else sampled_sorted[0]
            eff_b = ent_b.effective_rxcui if ent_b is not None else sampled_sorted[1]
            effective_sorted = (eff_a, eff_b) if eff_a < eff_b else (eff_b, eff_a)

            resolved = resolve_ddi_pair_keys(self.fetcher, eff_a, eff_b)
            if resolved is None:
                raise ValueError(
                    f"Interacting pair {sampled_sorted} -> effective ({eff_a}, {eff_b}) "
                    f"failed to resolve in DDInter (group={base_group_id})."
                )

            doc_pairs, resolution_type = resolved
            baseline = resolve_ddi_pair_keys(
                self.fetcher, sampled_sorted[0], sampled_sorted[1]
            )
            baseline_pairs = baseline[0] if baseline is not None else ()
            was_retargeted = frozenset(doc_pairs) != frozenset(baseline_pairs)

            categories_seen: list[str] = []
            severities: list[SeverityLevel] = []
            for doc_a, doc_b in doc_pairs:
                for cs in self.buffer.ddi_loader[(doc_a, doc_b)]:
                    severities.append(cs.severity)
                    if cs.category not in categories_seen:
                        categories_seen.append(cs.category)

                if self.surface_index is not None:
                    ddinter_ids = self.surface_index.get_ddinter_ids(doc_a, doc_b)
                    if ddinter_ids is not None:
                        doc_id = generate_doc_id("DDI", ddinter_ids, part="0")
                        if doc_id not in seen_k2_docs:
                            seen_k2_docs.add(doc_id)
                            k2_doc_ids.append(doc_id)

            severity = max(severities, key=lambda s: _SEVERITY_RANK[s])
            name_a = self._canonical_substance_name(
                sampled_sorted[0], ent_a.canonical_name if ent_a else ""
            )
            name_b = self._canonical_substance_name(
                sampled_sorted[1], ent_b.canonical_name if ent_b else ""
            )
            canonical_names = (
                (name_a, name_b)
                if name_a.lower() <= name_b.lower()
                else (name_b, name_a)
            )

            gt_interactions.append(
                GroundTruthInteraction(
                    sampled_rxcuis=sampled_sorted,
                    resolved_ddi_rxcuis=doc_pairs,
                    canonical_names=canonical_names,
                    severity=severity,
                    interaction_categories=tuple(categories_seen),
                    resolution_type=resolution_type,
                    was_retargeted=was_retargeted,
                    effective_rxcuis=effective_sorted,
                )
            )

        # Verify topology safety on all non_interacting_pairs after surface narrowing
        normalized_non_inter: list[tuple[str, str]] = []
        for u, v in raw_non_inter:
            u_s, v_s = (u, v) if u < v else (v, u)
            eff_u = resolved_by_rxcui[u_s].effective_rxcui if u_s in resolved_by_rxcui else u_s
            eff_v = resolved_by_rxcui[v_s].effective_rxcui if v_s in resolved_by_rxcui else v_s
            if resolve_ddi_pair_keys(self.fetcher, eff_u, eff_v) is not None:
                raise ValueError(
                    f"Topology safety violation: non_interacting_pair ({u_s}, {v_s}) "
                    f"narrowed to interacting effective pair ({eff_u}, {eff_v}) "
                    f"(group={base_group_id})."
                )
            normalized_non_inter.append((u_s, v_s))

        is_negative = sampling_type == "negative_interaction" or len(gt_interactions) == 0

        return QABenchmarkItem(
            query_id=query_id,
            base_group_id=base_group_id,
            sampling_type=sampling_type,
            topology=topology,
            is_negative=is_negative,
            negative_subtype=neg_subtype,
            user_query=user_query,
            entities=entities,
            ground_truth_interactions=tuple(gt_interactions),
            non_interacting_pairs=tuple(sorted(set(normalized_non_inter))),
            k2_expected_doc_ids=tuple(k2_doc_ids),
        )

    def enrich_groups(
        self,
        groups: Sequence[SampledGroup | Mapping[str, Any]],
        *,
        query_fn: Callable[[QABenchmarkItem], str] | None = None,
    ) -> list[QABenchmarkItem]:
        """Batch-enrich sampled groups into sequential `q_0001..q_NNNN` benchmark items."""
        items: list[QABenchmarkItem] = []
        for idx, grp in enumerate(groups, 1):
            item = self.enrich_group(grp, query_id=f"q_{idx:04d}", user_query="")
            if query_fn is not None:
                rendered_query = query_fn(item)
                item = QABenchmarkItem(
                    query_id=item.query_id,
                    base_group_id=item.base_group_id,
                    sampling_type=item.sampling_type,
                    topology=item.topology,
                    is_negative=item.is_negative,
                    negative_subtype=item.negative_subtype,
                    user_query=rendered_query,
                    entities=item.entities,
                    ground_truth_interactions=item.ground_truth_interactions,
                    non_interacting_pairs=item.non_interacting_pairs,
                    k2_expected_doc_ids=item.k2_expected_doc_ids,
                )
            items.append(item)
        return items
