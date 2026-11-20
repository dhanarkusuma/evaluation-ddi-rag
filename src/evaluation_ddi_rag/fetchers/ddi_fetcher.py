from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import (
    CategorySeverity,
    EntitySurfaceProfile,
)


@dataclass(frozen=True, slots=True)
class DDIFetcher:
    """Unified Stage 2 DDI lookup and pair-relationship resolver.

    Backed by KnowledgeBuffer's ddi_loader (133,455 canonical pairs) and
    substance_loader (18,377 IN + PIN RxCUIs). Enforces strict PIN ground-truth
    semantics and provides O(1) lookup tables for Stage 3 sampling stages.
    """

    buffer: KnowledgeBuffer
    partner_lookup: dict[str, set[str]]
    surface_profiles: dict[str, EntitySurfaceProfile]
    ddi_participants: frozenset[str]
    potential_positive_root_pairs: frozenset[tuple[str, str]]
    potential_positive_parent_ins: frozenset[str]
    exclude_potential_positive_ins: bool = False

    @classmethod
    def from_buffer(
        cls,
        buffer: KnowledgeBuffer,
        exclude_potential_positive_ins: bool = False,
    ) -> DDIFetcher:
        """Initialize unified DDIFetcher lookup tables from loaded KnowledgeBuffer."""
        partner_lookup: dict[str, set[str]] = {}
        ddi_participants_set: set[str] = set()

        def _root_in(rxcui: str) -> str:
            return buffer.pin_to_in_rxcui.get(rxcui, rxcui)

        for rxcui_a, rxcui_b in buffer.ddi_loader.keys():
            ddi_participants_set.add(rxcui_a)
            ddi_participants_set.add(rxcui_b)
            partner_lookup.setdefault(rxcui_a, set()).add(rxcui_b)
            partner_lookup.setdefault(rxcui_b, set()).add(rxcui_a)

        ddi_participants = frozenset(ddi_participants_set)

        # 1. Base INs that have at least one participating PIN in the DDI lookup table
        potential_positive_parent_ins = frozenset(
            _root_in(rxcui)
            for rxcui in ddi_participants
            if (
                (concept := buffer.rxcui_to_substance_concept.get(rxcui)) is not None
                and concept.tty == "PIN"
                and _root_in(rxcui) != rxcui
            )
        )

        # 2. Build root-projected potential-positive pair lookup set (strictly for negative subtraction)
        potential_positive_root_pairs = frozenset(
            (min(root_a, root_b), max(root_a, root_b))
            for rxcui_a, rxcui_b in buffer.ddi_loader.keys()
            if (root_a := _root_in(rxcui_a)) != (root_b := _root_in(rxcui_b))
        )

        # 3. Build surface profile lookup table for every DDI participant
        surface_profiles: dict[str, EntitySurfaceProfile] = {}
        for rxcui in ddi_participants:
            substance_concept = buffer.rxcui_to_substance_concept.get(rxcui)

            tty = substance_concept.tty if substance_concept is not None else "IN"
            canonical_name = (
                substance_concept.name if substance_concept is not None else ""
            )
            root_cui = _root_in(rxcui)

            if tty == "IN":
                brands = tuple(buffer.brand_ref_concept.get(rxcui, []))
                products = tuple(buffer.product_ref_concept.get(rxcui, []))
                participant_pin_names = {
                    buffer.rxcui_to_substance_concept[p].name.lower()
                    for p in buffer.in_to_pin_rxcuis.get(rxcui, [])
                    if p in ddi_participants and p in buffer.rxcui_to_substance_concept
                }
                precise_ingredients = tuple(
                    p
                    for p in buffer.precise_ref_concept.get(rxcui, [])
                    if p.lower() not in participant_pin_names
                )
                synonyms = tuple(buffer.synonym_ref_concept.get(rxcui, []))
            else:  # PIN substance
                # PIN-specific brands only; no fallback to parent IN brands to prevent brand leakage
                brands = tuple(buffer.brand_ref_concept.get(rxcui, []))
                products = tuple(buffer.product_ref_concept.get(rxcui, []))
                precise_ingredients = ()
                synonyms = tuple(buffer.synonym_ref_concept.get(rxcui, []))

            surface_profiles[rxcui] = EntitySurfaceProfile(
                rxcui=rxcui,
                canonical_name=canonical_name,
                tty=tty,
                root_in_rxcui=root_cui,
                brands=brands,
                products=products,
                precise_ingredients=precise_ingredients,
                synonyms=synonyms,
            )

        return cls(
            buffer=buffer,
            partner_lookup=partner_lookup,
            surface_profiles=surface_profiles,
            ddi_participants=ddi_participants,
            potential_positive_root_pairs=potential_positive_root_pairs,
            potential_positive_parent_ins=potential_positive_parent_ins,
            exclude_potential_positive_ins=exclude_potential_positive_ins,
        )

    # --- Substance & Vocabulary Lookup Helpers ---

    def root_in(self, rxcui: str) -> str:
        """Return canonical root IN RxCUI for given substance."""
        return self.buffer.pin_to_in_rxcui.get(rxcui, rxcui)

    def is_in_vocabulary(self, rxcui: str) -> bool:
        """Return True iff rxcui exists in the substance vocabulary (IN + PIN)."""
        return rxcui in self.buffer.substance_loader

    def is_ddi_participant(self, rxcui: str) -> bool:
        """Return True iff rxcui participates in at least one resolved DDI pair."""
        return rxcui in self.ddi_participants

    def get_participant_substances(self) -> frozenset[str]:
        """Return active DDI participant substances, respecting exclude_potential_positive_ins."""
        if self.exclude_potential_positive_ins:
            return self.ddi_participants - self.potential_positive_parent_ins
        return self.ddi_participants

    def get_non_participant_substances(self) -> frozenset[str]:
        """Return substances from vocabulary that do not participate in any resolved DDI pair."""
        non_participants = self.buffer.substance_loader - self.ddi_participants
        if self.exclude_potential_positive_ins:
            non_participants = non_participants - self.potential_positive_parent_ins
        return frozenset(non_participants)

    @property
    def candidate_pool(self) -> tuple[str, ...]:
        """Deterministic tuple of participant candidates sorted by interaction count then RxCUI."""
        rxcuis = self.get_participant_substances()
        return tuple(
            sorted(
                rxcuis,
                key=lambda rxcui: (-self.interaction_count(rxcui), rxcui),
            )
        )

    @property
    def pure_negative_pool(self) -> tuple[str, ...]:
        """Deterministic tuple of non-participant substances sorted canonically by RxCUI."""
        return tuple(sorted(self.get_non_participant_substances()))

    # --- Positive Pair & Partner Lookups ---

    def _effective_lookup_cui(self, rxcui: str) -> str:
        """Return canonical lookup RxCUI for DDI pair resolution.

        Active DDI participants (all 1,554 INs and 52 PINs in DDInter 2.0)
        always resolve strictly to themselves (never projected to parent IN).
        Non-participant entities (Brands, Products, non-participating salt PINs)
        resolve to parent IN.
        """
        if rxcui in self.ddi_participants:
            return rxcui
        return self.root_in(rxcui)

    def get_ddi(self, rxcui_a: str, rxcui_b: str) -> list[CategorySeverity]:
        """Fetch interaction facts between substance rxcui_a and rxcui_b.

        1. Exact pair lookup first (IN-IN, IN-PIN, PIN-PIN).
        2. Non-participant entity resolution (e.g. Brand/Product or non-participating PIN)
           to parent IN. Participating PIN substances are strictly isolated and never projected.
        """
        if rxcui_a == rxcui_b:
            return []

        pair_key = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
        if pair_key in self.buffer.ddi_loader:
            return self.buffer.ddi_loader[pair_key]

        resolved_a = self._effective_lookup_cui(rxcui_a)
        resolved_b = self._effective_lookup_cui(rxcui_b)
        if resolved_a != resolved_b and (
            resolved_a != rxcui_a or resolved_b != rxcui_b
        ):
            resolved_pair = (min(resolved_a, resolved_b), max(resolved_a, resolved_b))
            if resolved_pair in self.buffer.ddi_loader:
                return self.buffer.ddi_loader[resolved_pair]

        return []

    def get_pair_type(
        self, rxcui_a: str, rxcui_b: str
    ) -> Literal["IN-IN", "IN-PIN", "PIN-PIN"]:
        """Return substance pair classification ('IN-IN', 'IN-PIN', or 'PIN-PIN')."""
        concept_a = self.buffer.rxcui_to_substance_concept.get(rxcui_a)
        concept_b = self.buffer.rxcui_to_substance_concept.get(rxcui_b)

        tty_a = concept_a.tty if concept_a is not None else "IN"
        tty_b = concept_b.tty if concept_b is not None else "IN"
        if tty_a == "IN" and tty_b == "IN":
            return "IN-IN"
        if tty_a == "PIN" and tty_b == "PIN":
            return "PIN-PIN"
        return "IN-PIN"

    def iter_ddi_pairs(
        self, require_rich_surface: bool = False
    ) -> list[tuple[str, str]]:
        """Iterate over all canonical DDI pairs, optionally filtering to rich surface forms."""
        pairs = sorted(self.buffer.ddi_loader.keys())
        if not require_rich_surface:
            return pairs

        rich_pairs: list[tuple[str, str]] = []
        for rxcui_a, rxcui_b in pairs:
            prof_a = self.surface_profiles.get(rxcui_a)
            prof_b = self.surface_profiles.get(rxcui_b)
            if (
                prof_a
                and prof_b
                and prof_a.has_non_canonical
                and prof_b.has_non_canonical
            ):
                rich_pairs.append((rxcui_a, rxcui_b))
        return rich_pairs

    def get_interacting_partners(self, rxcui: str) -> set[str]:
        """Return set of interacting partner RxCUIs from the partner lookup table."""
        return self.partner_lookup.get(rxcui, set())

    def interaction_count(self, rxcui: str) -> int:
        """Return number of distinct interacting partners for rxcui in the DDI lookup table."""
        return len(self.partner_lookup.get(rxcui, set()))

    def get_surface_profile(self, rxcui: str) -> EntitySurfaceProfile:
        """Return surface form profile for substance rxcui."""
        if rxcui in self.surface_profiles:
            return self.surface_profiles[rxcui]
        # Fallback profile for in-vocabulary substances not in the DDI lookup table
        concept = self.buffer.rxcui_to_substance_concept.get(rxcui)

        tty = concept.tty if concept is not None else "IN"
        canonical_name = concept.name if concept is not None else ""
        root_cui = self.root_in(rxcui)
        brands = tuple(self.buffer.brand_ref_concept.get(rxcui, []))
        products = tuple(self.buffer.product_ref_concept.get(rxcui, []))
        if tty == "IN":
            participant_pin_names = {
                self.buffer.rxcui_to_substance_concept[p].name.lower()
                for p in self.buffer.in_to_pin_rxcuis.get(rxcui, [])
                if p in self.ddi_participants
                and p in self.buffer.rxcui_to_substance_concept
            }
            pin_names = tuple(
                p
                for p in self.buffer.precise_ref_concept.get(rxcui, [])
                if p.lower() not in participant_pin_names
            )
        else:
            pin_names = ()
        syns = tuple(self.buffer.synonym_ref_concept.get(rxcui, []))
        return EntitySurfaceProfile(
            rxcui=rxcui,
            canonical_name=canonical_name,
            tty=tty,
            root_in_rxcui=root_cui,
            brands=brands,
            products=products,
            precise_ingredients=pin_names,
            synonyms=syns,
        )

    # --- Family-Safe Non-Interacting Pair Validation ---

    def is_non_interacting_pair(self, rxcui_a: str, rxcui_b: str) -> bool:
        """Check if (rxcui_a, rxcui_b) is guaranteed non-interacting under strict PIN ground truth.

        Executes in O(1) hash-table lookup time:
        1. Reject if rxcui_a == rxcui_b
        2. Reject if root_in(rxcui_a) == root_in(rxcui_b) (same-family pairing)
        3. Reject if substance-level exclusion is enabled and either substance is a parent IN of a participating PIN
        4. Reject if (rxcui_a, rxcui_b) in ddi_loader
        5. Reject if (root_in(rxcui_a), root_in(rxcui_b)) in potential_positive_root_pairs
        """
        if rxcui_a == rxcui_b:
            return False

        root_a = self.root_in(rxcui_a)
        root_b = self.root_in(rxcui_b)
        if root_a == root_b:
            return False

        if self.exclude_potential_positive_ins and (
            rxcui_a in self.potential_positive_parent_ins
            or rxcui_b in self.potential_positive_parent_ins
        ):
            return False

        pair_key = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
        if pair_key in self.buffer.ddi_loader:
            return False

        root_key = (min(root_a, root_b), max(root_a, root_b))
        if root_key in self.potential_positive_root_pairs:
            return False

        return True

    # Alias for backward compatibility and semantic clarity
    is_negative_pair = is_non_interacting_pair
