from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from evaluation_ddi_rag.document_linker.doc_id import generate_doc_id
from evaluation_ddi_rag.document_linker.models import (
    VALID_KNOWLEDGE_LEVELS,
    DocRole,
    DocType,
    DocumentLinkingSummary,
    ExpectedDoc,
    KnowledgeLevel,
    LinkedGroupRecord,
    ResolutionType,
    ResolvedEntity,
)
from evaluation_ddi_rag.document_linker.store import DocumentStore, IndexedDocument
from evaluation_ddi_rag.document_linker.surface_index import SurfaceLinkingIndex
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import SubstanceTTY


class DocumentLinker:
    """Core Stage 3.5 ground-truth document linking engine for K0 / K1 / K2 corpora.

    Links Stage 3 sampled evaluation groups (`sampled_groups.jsonl` / `.json`) to
    corpus-verified `expected_docs` while preserving all original group attributes.

    Resolution Guarantees:
        1. Surface-Aware IN -> PIN Narrowing: Single-ingredient Brand/Product surface
           forms that uniquely specify one child PIN narrow `effective_rxcui` to that
           PIN. Multi-PIN brands (>1 child PIN) are never guessed (`ambiguous_pin_surface`).
        2. Strict DDI Priority:
           - Rule 1 (`DDI-PIN-EXPLICIT` / exact `(eff_a, eff_b)` match) takes precedence
             over parent `IN-IN` records.
           - Rule 2A (single-side parent `IN` fallback) preserves explicit `IN-PIN`
             records and keeps both branches on dual-branch `PIN-PIN` ties.
           - Rule 2B (both-sides parent `IN` fallback) resolves `PIN-PIN-INHERITED`.
           - Zero upward `PIN -> IN` projection.
        3. Knowledge-Level Bridge Strategy:
           - `K0`: `DDI` + `INGREDIENT` (synonyms & inherited PINs) + `PRODUCT` (Brand/Product).
           - `K1`: `DDI` + `PRODUCT` (Brand/Product via `effective_rxcui` or `root_in` fallback).
           - `K2`: `DDI` only.
        4. Dual Verification & Topology Invariance:
           Every computed `doc_id` is verified against `DocumentStore`, and every
           `non_interacting_pair` is asserted to remain non-interacting after narrowing.
    """

    def __init__(
        self,
        knowledge_level: KnowledgeLevel,
        fetcher: DDIFetcher,
        surface_index: SurfaceLinkingIndex,
        doc_store: DocumentStore,
        *,
        strict_validation: bool = True,
        include_distractor_bridges: bool = False,
    ) -> None:
        if knowledge_level not in VALID_KNOWLEDGE_LEVELS:
            raise ValueError(
                f"Invalid knowledge_level '{knowledge_level}'. "
                f"Expected one of: {sorted(VALID_KNOWLEDGE_LEVELS)}."
            )
        if doc_store.knowledge_level != knowledge_level:
            raise ValueError(
                f"DocumentStore knowledge_level='{doc_store.knowledge_level}' does not "
                f"match DocumentLinker knowledge_level='{knowledge_level}'."
            )

        self.knowledge_level: KnowledgeLevel = knowledge_level
        self.fetcher: DDIFetcher = fetcher
        self.buffer: KnowledgeBuffer = fetcher.buffer
        self.surface_index: SurfaceLinkingIndex = surface_index
        self.doc_store: DocumentStore = doc_store
        self.strict_validation: bool = strict_validation
        self.include_distractor_bridges: bool = include_distractor_bridges

    # --- Step 1: Surface-Aware Entity Narrowing ---

    def resolve_entity(self, raw_entity: Mapping[str, Any]) -> ResolvedEntity:
        """Resolve an entity's clinically effective RxCUI from its assigned surface form."""
        rxcui = str(raw_entity["rxcui"]).strip()
        canonical_name = str(raw_entity.get("canonical_name", "")).strip()
        surface_form = str(raw_entity.get("surface_form", canonical_name)).strip()
        entity_type = str(raw_entity.get("entity_type", "Canonical")).strip()

        concept = self.buffer.rxcui_to_substance_concept.get(rxcui)
        sampled_tty: SubstanceTTY = concept.tty if concept is not None else "IN"

        if sampled_tty == "PIN" or entity_type in ("Canonical", "Synonym"):
            return ResolvedEntity(
                rxcui=rxcui,
                canonical_name=canonical_name,
                surface_form=surface_form,
                entity_type=entity_type,
                sampled_tty=sampled_tty,
                effective_rxcui=rxcui,
                effective_tty=sampled_tty,
                narrowed_by_surface=False,
                ambiguous_pin_surface=False,
            )

        if entity_type in ("Brand", "Product"):
            child_pins = set(self.fetcher.get_child_pins(rxcui))
            surface_pins = self.surface_index.get_pins_for_surface(
                entity_type, surface_form
            )
            candidate_pins = tuple(sorted({p for p in surface_pins if p in child_pins}))

            if len(candidate_pins) == 1:
                pin_cui = candidate_pins[0]
                pin_concept = self.buffer.rxcui_to_substance_concept.get(pin_cui)
                eff_tty: SubstanceTTY = (
                    pin_concept.tty if pin_concept is not None else "PIN"
                )
                return ResolvedEntity(
                    rxcui=rxcui,
                    canonical_name=canonical_name,
                    surface_form=surface_form,
                    entity_type=entity_type,
                    sampled_tty=sampled_tty,
                    effective_rxcui=pin_cui,
                    effective_tty=eff_tty,
                    narrowed_by_surface=True,
                    ambiguous_pin_surface=False,
                )

            if len(candidate_pins) > 1:
                return ResolvedEntity(
                    rxcui=rxcui,
                    canonical_name=canonical_name,
                    surface_form=surface_form,
                    entity_type=entity_type,
                    sampled_tty=sampled_tty,
                    effective_rxcui=rxcui,
                    effective_tty=sampled_tty,
                    narrowed_by_surface=False,
                    ambiguous_pin_surface=True,
                )

        return ResolvedEntity(
            rxcui=rxcui,
            canonical_name=canonical_name,
            surface_form=surface_form,
            entity_type=entity_type,
            sampled_tty=sampled_tty,
            effective_rxcui=rxcui,
            effective_tty=sampled_tty,
            narrowed_by_surface=False,
            ambiguous_pin_surface=False,
        )

    # --- Step 2: DDI Pair Resolution Priority ---

    def _resolve_pair_keys(
        self, rxcui_a: str, rxcui_b: str
    ) -> tuple[tuple[tuple[str, str], ...], ResolutionType] | None:
        """Resolve `(rxcui_a, rxcui_b)` to concrete `ddi_loader` key(s) and ResolutionType.

        Enforces:
            - Rule 1: Exact explicit pair match (`IN-IN`, `IN-PIN-EXPLICIT`, `PIN-PIN-EXPLICIT`).
            - Rule 2A: Single-side parent `IN` fallback (`IN-PIN-INHERITED`,
              `PIN-PIN-INHERITED-PARTIAL` — preserves both branches on dual-branch ties).
            - Rule 2B: Both-sides parent `IN` fallback (`PIN-PIN-INHERITED`).
            - Zero upward `PIN -> IN` projection.
        """
        if rxcui_a == rxcui_b:
            return None

        a, b = (rxcui_a, rxcui_b) if rxcui_a < rxcui_b else (rxcui_b, rxcui_a)
        ddi_loader = self.buffer.ddi_loader

        # Rule 1: Exact Explicit Match (highest precedence)
        if (a, b) in ddi_loader:
            pair_tty = self.fetcher.get_pair_type(a, b)
            if pair_tty == "IN-IN":
                return (((a, b),), "IN-IN")
            if pair_tty == "PIN-PIN":
                return (((a, b),), "PIN-PIN-EXPLICIT")
            return (((a, b),), "IN-PIN-EXPLICIT")

        root_a = self.fetcher.root_in(a)
        root_b = self.fetcher.root_in(b)
        if root_a == root_b:
            return None

        # Rule 2A: Single-side IN fallback (preserves explicit IN-PIN over generic IN-IN)
        single_side_candidates: list[tuple[str, str]] = []
        if root_b != b:
            single_side_candidates.append((min(a, root_b), max(a, root_b)))
        if root_a != a:
            single_side_candidates.append((min(root_a, b), max(root_a, b)))

        matched_single = sorted(
            {key for key in single_side_candidates if key in ddi_loader}
        )
        if matched_single:
            pair_tty = self.fetcher.get_pair_type(a, b)
            res_type: ResolutionType = (
                "PIN-PIN-INHERITED-PARTIAL"
                if pair_tty == "PIN-PIN"
                else "IN-PIN-INHERITED"
            )
            return (tuple(matched_single), res_type)

        # Rule 2B: Both-sides IN fallback
        if root_a != a and root_b != b:
            both_key = (min(root_a, root_b), max(root_a, root_b))
            if both_key in ddi_loader:
                return ((both_key,), "PIN-PIN-INHERITED")

        return None

    # --- Validation & Helper Utilities ---

    def _record_or_raise(self, errors: list[str], message: str) -> None:
        errors.append(message)
        if self.strict_validation:
            raise ValueError(message)

    def _validate_doc_in_store(
        self,
        doc_id: str,
        expected_doc_type: DocType,
        errors: list[str],
        *,
        expected_ddi_rxcuis: tuple[str, str] | None = None,
        context: str = "",
    ) -> IndexedDocument | None:
        indexed = self.doc_store.get(doc_id)
        if indexed is None:
            self._record_or_raise(
                errors,
                f"Document '{doc_id}' ({expected_doc_type}) not found in "
                f"{self.knowledge_level} DocumentStore ({context}).",
            )
            return None

        if indexed.doc_type != expected_doc_type:
            self._record_or_raise(
                errors,
                f"Document '{doc_id}' has doc_type='{indexed.doc_type}', "
                f"expected '{expected_doc_type}' ({context}).",
            )
            return None

        if expected_ddi_rxcuis is not None and set(indexed.resolved_rxcuis) != set(
            expected_ddi_rxcuis
        ):
            self._record_or_raise(
                errors,
                f"DDI document '{doc_id}' resolved_rxcuis={list(indexed.resolved_rxcuis)} "
                f"does not match expected pair {list(expected_ddi_rxcuis)} ({context}).",
            )
            return None

        return indexed

    def _effective_canonical_name(self, entity: ResolvedEntity) -> str:
        concept = self.buffer.rxcui_to_substance_concept.get(entity.effective_rxcui)
        if concept is not None:
            return concept.name
        return entity.canonical_name

    # --- Step 3: Knowledge-Level Bridge Builders ---

    def _build_k0_ingredient_docs(
        self,
        entities: Sequence[ResolvedEntity],
        participating_rxcuis: set[str],
        inherited_pin_sampled_rxcuis: set[str],
        errors: list[str],
        group_id: str,
    ) -> list[ExpectedDoc]:
        docs: list[ExpectedDoc] = []
        for entity in entities:
            if entity.rxcui not in participating_rxcuis:
                continue

            needs_synonym = entity.entity_type == "Synonym"
            needs_pin_bridge = entity.rxcui in inherited_pin_sampled_rxcuis
            if not (needs_synonym or needs_pin_bridge):
                continue

            eff_cui = entity.effective_rxcui
            doc_id = generate_doc_id("INGREDIENT", [eff_cui], part="0")
            indexed = self._validate_doc_in_store(
                doc_id,
                "INGREDIENT",
                errors,
                context=f"group={group_id}, rxcui={eff_cui}",
            )
            if indexed is None:
                continue

            role: DocRole = "synonym_bridge" if needs_synonym else "pin_to_in_bridge"
            surface = (
                entity.surface_form
                if needs_synonym
                else self._effective_canonical_name(entity)
            )
            docs.append(
                ExpectedDoc(
                    doc_id=doc_id,
                    doc_type="INGREDIENT",
                    role=role,
                    match_group=f"ing:{eff_cui}",
                    match_mode="all",
                    entity_ids=(eff_cui,),
                    rxcuis=(eff_cui,),
                    resolution_type=None,
                    sampled_pair=None,
                    was_retargeted=False,
                    surface_form=surface,
                )
            )
        return docs

    def _build_k0_product_docs(
        self,
        entities: Sequence[ResolvedEntity],
        participating_rxcuis: set[str],
        errors: list[str],
        group_id: str,
    ) -> list[ExpectedDoc]:
        docs: list[ExpectedDoc] = []
        for entity in entities:
            if entity.rxcui not in participating_rxcuis:
                continue
            if entity.entity_type not in ("Brand", "Product"):
                continue

            product_rxcuis = self.surface_index.get_k0_product_rxcuis(
                entity.entity_type, entity.surface_form
            )

            # Secondary lookup via DocumentStore if SurfaceLinkingIndex did not carry the SKU map
            if not product_rxcuis:
                if entity.entity_type == "Product":
                    store_doc = self.doc_store.get_k0_product_by_name(
                        entity.surface_form
                    )
                    if store_doc is not None and store_doc.entity_ids:
                        product_rxcuis = (store_doc.entity_ids[0],)
                else:
                    store_docs = self.doc_store.get_k0_products_by_brand(
                        entity.surface_form
                    )
                    product_rxcuis = tuple(
                        d.entity_ids[0] for d in store_docs if d.entity_ids
                    )

            if not product_rxcuis:
                self._record_or_raise(
                    errors,
                    f"No K0 PRODUCT document found for {entity.entity_type} "
                    f"'{entity.surface_form}' (group={group_id}, rxcui={entity.rxcui}).",
                )
                continue

            is_brand = entity.entity_type == "Brand"
            role: DocRole = "brand_bridge" if is_brand else "product_bridge"
            match_mode = "any" if is_brand else "all"
            match_group = (
                f"brand:{entity.effective_rxcui}:{entity.surface_form}"
                if is_brand
                else f"prod:{entity.effective_rxcui}"
            )

            candidates: list[ExpectedDoc] = []
            for prod_cui in product_rxcuis:
                doc_id = generate_doc_id("PRODUCT", [prod_cui], part="0")
                indexed = self._validate_doc_in_store(
                    doc_id,
                    "PRODUCT",
                    errors,
                    context=f"group={group_id}, surface={entity.surface_form!r}, product_rxcui={prod_cui}",
                )
                if indexed is None:
                    continue
                candidates.append(
                    ExpectedDoc(
                        doc_id=doc_id,
                        doc_type="PRODUCT",
                        role=role,
                        match_group=match_group,
                        match_mode=match_mode,
                        entity_ids=(prod_cui,),
                        rxcuis=(entity.effective_rxcui,),
                        resolution_type=None,
                        sampled_pair=None,
                        was_retargeted=False,
                        surface_form=entity.surface_form,
                    )
                )

            candidates.sort(key=lambda d: d.doc_id)
            docs.extend(candidates)

        return docs

    def _build_k1_product_docs(
        self,
        entities: Sequence[ResolvedEntity],
        participating_rxcuis: set[str],
        errors: list[str],
        group_id: str,
    ) -> list[ExpectedDoc]:
        docs: list[ExpectedDoc] = []
        for entity in entities:
            if entity.rxcui not in participating_rxcuis:
                continue
            if entity.entity_type not in ("Brand", "Product"):
                continue

            target_cui = entity.effective_rxcui
            doc_id = generate_doc_id("PRODUCT", [target_cui], part="0")
            if not self.doc_store.contains(doc_id):
                root_cui = self.fetcher.root_in(target_cui)
                if root_cui != target_cui:
                    fallback_id = generate_doc_id("PRODUCT", [root_cui], part="0")
                    if self.doc_store.contains(fallback_id):
                        target_cui = root_cui
                        doc_id = fallback_id

            indexed = self._validate_doc_in_store(
                doc_id,
                "PRODUCT",
                errors,
                context=f"group={group_id}, surface={entity.surface_form!r}, target_rxcui={target_cui}",
            )
            if indexed is None:
                continue

            role: DocRole = (
                "brand_bridge" if entity.entity_type == "Brand" else "product_bridge"
            )
            docs.append(
                ExpectedDoc(
                    doc_id=doc_id,
                    doc_type="PRODUCT",
                    role=role,
                    match_group=f"prod:{target_cui}",
                    match_mode="all",
                    entity_ids=(target_cui,),
                    rxcuis=(target_cui,),
                    resolution_type=None,
                    sampled_pair=None,
                    was_retargeted=False,
                    surface_form=entity.surface_form,
                )
            )
        return docs

    # --- Public Linking API ---

    def link_group(self, raw_group: Mapping[str, Any]) -> LinkedGroupRecord:
        """Link a single Stage 3 sampled group dictionary to validated corpus `expected_docs`."""
        group_copy: dict[str, Any] = copy.deepcopy(dict(raw_group))
        group_id = str(group_copy.get("base_group_id", ""))
        errors: list[str] = []

        raw_entities: Sequence[Mapping[str, Any]] = group_copy.get("entities", ())
        resolved_entities = tuple(self.resolve_entity(e) for e in raw_entities)
        resolved_by_rxcui: dict[str, ResolvedEntity] = {
            ent.rxcui: ent for ent in resolved_entities
        }

        raw_interacting_pairs: Sequence[Sequence[str]] = group_copy.get(
            "interacting_pairs", ()
        )
        raw_non_interacting_pairs: Sequence[Sequence[str]] = group_copy.get(
            "non_interacting_pairs", ()
        )

        # Step 2: Resolve all interacting pairs to DDI documents
        ddi_docs: list[ExpectedDoc] = []
        inherited_pin_sampled_rxcuis: set[str] = set()
        dual_branch_count = 0

        for raw_pair in raw_interacting_pairs:
            raw_a, raw_b = str(raw_pair[0]).strip(), str(raw_pair[1]).strip()
            ent_a = resolved_by_rxcui.get(raw_a)
            ent_b = resolved_by_rxcui.get(raw_b)
            eff_a = ent_a.effective_rxcui if ent_a is not None else raw_a
            eff_b = ent_b.effective_rxcui if ent_b is not None else raw_b

            resolved = self._resolve_pair_keys(eff_a, eff_b)
            if resolved is None:
                self._record_or_raise(
                    errors,
                    f"Positive interacting pair ({raw_a}, {raw_b}) -> effective "
                    f"({eff_a}, {eff_b}) could not resolve to any DDInter record "
                    f"(group={group_id}).",
                )
                continue

            doc_pairs, resolution_type = resolved
            if len(doc_pairs) > 1:
                dual_branch_count += 1

            baseline = self._resolve_pair_keys(raw_a, raw_b)
            baseline_pairs = baseline[0] if baseline is not None else ()
            was_retargeted = frozenset(doc_pairs) != frozenset(baseline_pairs)

            sampled_pair_sorted = (raw_a, raw_b) if raw_a < raw_b else (raw_b, raw_a)
            match_group = f"ddi:{sampled_pair_sorted[0]}:{sampled_pair_sorted[1]}"

            for doc_a, doc_b in doc_pairs:
                ddinter_ids = self.surface_index.get_ddinter_ids(doc_a, doc_b)
                if ddinter_ids is None:
                    self._record_or_raise(
                        errors,
                        f"Missing DDInter ID mapping for resolved pair "
                        f"({doc_a}, {doc_b}) (group={group_id}).",
                    )
                    continue

                doc_id = generate_doc_id("DDI", ddinter_ids, part="0")
                indexed = self._validate_doc_in_store(
                    doc_id,
                    "DDI",
                    errors,
                    expected_ddi_rxcuis=(doc_a, doc_b),
                    context=f"group={group_id}, sampled_pair={list(sampled_pair_sorted)}",
                )
                if indexed is None:
                    continue

                # Track PIN entities whose DDI resolved through parent IN inheritance
                if (
                    ent_a is not None
                    and ent_a.effective_tty == "PIN"
                    and ent_a.effective_rxcui not in (doc_a, doc_b)
                ):
                    inherited_pin_sampled_rxcuis.add(ent_a.rxcui)
                if (
                    ent_b is not None
                    and ent_b.effective_tty == "PIN"
                    and ent_b.effective_rxcui not in (doc_a, doc_b)
                ):
                    inherited_pin_sampled_rxcuis.add(ent_b.rxcui)

                ddi_docs.append(
                    ExpectedDoc(
                        doc_id=doc_id,
                        doc_type="DDI",
                        role="ddi_interaction",
                        match_group=match_group,
                        match_mode="all",
                        entity_ids=ddinter_ids,
                        rxcuis=(doc_a, doc_b),
                        resolution_type=resolution_type,
                        sampled_pair=sampled_pair_sorted,
                        was_retargeted=was_retargeted,
                        surface_form=None,
                    )
                )

        # Step 4 (Safety Guard): Verify topology invariance on non_interacting_pairs
        for raw_non_pair in raw_non_interacting_pairs:
            u, v = str(raw_non_pair[0]).strip(), str(raw_non_pair[1]).strip()
            eff_u = (
                resolved_by_rxcui[u].effective_rxcui if u in resolved_by_rxcui else u
            )
            eff_v = (
                resolved_by_rxcui[v].effective_rxcui if v in resolved_by_rxcui else v
            )
            if self._resolve_pair_keys(eff_u, eff_v) is not None:
                self._record_or_raise(
                    errors,
                    f"Topology safety violation: non_interacting_pair ({u}, {v}) "
                    f"narrowed to interacting effective pair ({eff_u}, {eff_v}) "
                    f"(group={group_id}).",
                )

        # Step 3: Build knowledge-level bridge documents
        if self.include_distractor_bridges:
            participating_rxcuis = {ent.rxcui for ent in resolved_entities}
        else:
            participating_rxcuis = {
                str(rxcui).strip() for pair in raw_interacting_pairs for rxcui in pair
            }

        ingredient_docs: list[ExpectedDoc] = []
        product_docs: list[ExpectedDoc] = []
        if self.knowledge_level == "K0":
            ingredient_docs = self._build_k0_ingredient_docs(
                resolved_entities,
                participating_rxcuis,
                inherited_pin_sampled_rxcuis,
                errors,
                group_id,
            )
            product_docs = self._build_k0_product_docs(
                resolved_entities,
                participating_rxcuis,
                errors,
                group_id,
            )
        elif self.knowledge_level == "K1":
            product_docs = self._build_k1_product_docs(
                resolved_entities,
                participating_rxcuis,
                errors,
                group_id,
            )
        # K2: DDI documents only (no INGREDIENT or PRODUCT bridge documents)

        # Deduplicate by doc_id while enforcing deterministic ordering: DDI -> INGREDIENT -> PRODUCT
        deduped_docs: list[ExpectedDoc] = []
        seen_doc_ids: set[str] = set()
        for doc in (*ddi_docs, *ingredient_docs, *product_docs):
            if doc.doc_id not in seen_doc_ids:
                seen_doc_ids.add(doc.doc_id)
                deduped_docs.append(doc)

        return LinkedGroupRecord(
            raw_group=group_copy,
            knowledge_level=self.knowledge_level,
            expected_docs=tuple(deduped_docs),
            resolved_entities=resolved_entities,
            dual_branch_inherited_count=dual_branch_count,
            validation_errors=tuple(errors),
        )

    def link_raw_groups(
        self, raw_groups: Sequence[Mapping[str, Any]]
    ) -> list[LinkedGroupRecord]:
        """Link a sequence of Stage 3 sampled group dictionaries."""
        return [self.link_group(group) for group in raw_groups]

    def summarize(self, records: Sequence[LinkedGroupRecord]) -> DocumentLinkingSummary:
        """Compute aggregate audit statistics across linked group records."""
        counts_by_doc_type: dict[DocType, int] = {
            "DDI": 0,
            "INGREDIENT": 0,
            "PRODUCT": 0,
        }
        counts_by_resolution_type: dict[ResolutionType, int] = {
            "IN-IN": 0,
            "IN-PIN-EXPLICIT": 0,
            "IN-PIN-INHERITED": 0,
            "PIN-PIN-EXPLICIT": 0,
            "PIN-PIN-INHERITED-PARTIAL": 0,
            "PIN-PIN-INHERITED": 0,
        }

        total_expected_docs = 0
        surface_narrowed_entity_count = 0
        retargeted_interaction_count = 0
        ambiguous_pin_surface_count = 0
        dual_branch_inherited_count = 0
        validation_error_count = 0

        for record in records:
            total_expected_docs += len(record.expected_docs)
            dual_branch_inherited_count += record.dual_branch_inherited_count
            validation_error_count += len(record.validation_errors)

            for ent in record.resolved_entities:
                if ent.narrowed_by_surface:
                    surface_narrowed_entity_count += 1
                if ent.ambiguous_pin_surface:
                    ambiguous_pin_surface_count += 1

            for doc in record.expected_docs:
                counts_by_doc_type[doc.doc_type] += 1
                if doc.resolution_type is not None:
                    counts_by_resolution_type[doc.resolution_type] += 1
                if doc.was_retargeted:
                    retargeted_interaction_count += 1

        return DocumentLinkingSummary(
            knowledge_level=self.knowledge_level,
            corpus_doc_count=len(self.doc_store),
            total_groups=len(records),
            total_expected_docs=total_expected_docs,
            counts_by_doc_type=counts_by_doc_type,
            counts_by_resolution_type=counts_by_resolution_type,
            surface_narrowed_entity_count=surface_narrowed_entity_count,
            retargeted_interaction_count=retargeted_interaction_count,
            ambiguous_pin_surface_count=ambiguous_pin_surface_count,
            dual_branch_inherited_count=dual_branch_inherited_count,
            validation_error_count=validation_error_count,
        )
