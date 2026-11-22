from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import CategorySeverity


@dataclass(frozen=True, slots=True)
class DDIFetcher:
    """Unified Stage 2 DDI lookup and pair-relationship resolver.

    Backed by KnowledgeBuffer's ddi_loader (133,455 canonical pairs) and
    substance_loader (18,377 IN + PIN RxCUIs). Enforces explicit PIN precedence
    with downward IN -> PIN fallback inheritance (Rule 1 & Rule 2) and zero
    upward PIN -> IN projection.
    """

    buffer: KnowledgeBuffer
    partner_lookup: dict[str, frozenset[str]]
    ddi_participants: frozenset[str]
    pin_projected_root_pairs: frozenset[tuple[str, str]]
    potential_positive_parent_ins: frozenset[str]
    exclude_potential_positive_ins: bool = False

    @classmethod
    def from_buffer(
        cls,
        buffer: KnowledgeBuffer,
        exclude_potential_positive_ins: bool = False,
    ) -> DDIFetcher:
        """Initialize unified DDIFetcher lookup tables from loaded KnowledgeBuffer."""
        partner_lookup_temp: dict[str, set[str]] = {}
        ddi_participants_set: set[str] = set()

        def _root_in(rxcui: str) -> str:
            return buffer.pin_to_in_rxcui.get(rxcui, rxcui)

        for rxcui_a, rxcui_b in buffer.ddi_loader:
            ddi_participants_set.add(rxcui_a)
            ddi_participants_set.add(rxcui_b)
            partner_lookup_temp.setdefault(rxcui_a, set()).add(rxcui_b)
            partner_lookup_temp.setdefault(rxcui_b, set()).add(rxcui_a)

        ddi_participants = frozenset(ddi_participants_set)
        partner_lookup = {k: frozenset(v) for k, v in partner_lookup_temp.items()}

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

        # 2. Build PIN-projected delta root pairs (only root pairs not already in ddi_loader)
        pin_projected_root_pairs = frozenset(
            (min(root_a, root_b), max(root_a, root_b))
            for rxcui_a, rxcui_b in buffer.ddi_loader
            for root_a, root_b in [(_root_in(rxcui_a), _root_in(rxcui_b))]
            if (root_a != rxcui_a or root_b != rxcui_b)
            and root_a != root_b
            and (min(root_a, root_b), max(root_a, root_b)) not in buffer.ddi_loader
        )

        return cls(
            buffer=buffer,
            partner_lookup=partner_lookup,
            ddi_participants=ddi_participants,
            pin_projected_root_pairs=pin_projected_root_pairs,
            potential_positive_parent_ins=potential_positive_parent_ins,
            exclude_potential_positive_ins=exclude_potential_positive_ins,
        )

    # --- Substance & Vocabulary Lookup Helpers ---

    def root_in(self, rxcui: str) -> str:
        """Return canonical root IN RxCUI for given substance."""
        return self.buffer.pin_to_in_rxcui.get(rxcui, rxcui)

    def get_child_pins(self, in_rxcui: str) -> tuple[str, ...]:
        """Return child PIN RxCUIs mapped to a parent IN RxCUI."""
        return self.buffer.in_to_pin_rxcuis.get(in_rxcui, ())

    def is_in_vocabulary(self, rxcui: str) -> bool:
        """Return True iff rxcui exists in the substance vocabulary (IN + PIN)."""
        return rxcui in self.buffer.substance_loader

    def is_ddi_participant(self, rxcui: str) -> bool:
        """Return True iff rxcui participates in at least one explicit DDI pair."""
        return rxcui in self.ddi_participants

    def get_participant_substances(self) -> frozenset[str]:
        """Return active DDI participant substances, respecting exclude_potential_positive_ins."""
        if self.exclude_potential_positive_ins:
            return self.ddi_participants - self.potential_positive_parent_ins
        return self.ddi_participants

    def get_non_participant_substances(self) -> frozenset[str]:
        """Return substances from vocabulary that do not participate in any explicit DDI pair."""
        non_participants = self.buffer.substance_loader - self.ddi_participants
        if self.exclude_potential_positive_ins:
            non_participants = non_participants - self.potential_positive_parent_ins
        return frozenset(non_participants)

    # --- Positive Pair & Partner Lookups ---

    def get_ddi(self, rxcui_a: str, rxcui_b: str) -> list[CategorySeverity]:
        """Fetch interaction facts between substance rxcui_a and rxcui_b.

        Rule 1 (Explicit Precedence): Exact pair lookup first (IN-IN, IN-PIN, PIN-PIN).
            Explicit PIN-level records never get overwritten by parent IN records.
        Rule 2 (Fallback Inheritance): When explicit PIN-level records are absent,
            inherit from parent IN (single-side IN fallback first, then both-sides IN fallback).
            Never projects upward from PIN to IN, and preserves original source & severity.
        """
        if rxcui_a == rxcui_b:
            return []

        a, b = (rxcui_a, rxcui_b) if rxcui_a < rxcui_b else (rxcui_b, rxcui_a)
        pair_key = (a, b)
        if pair_key in self.buffer.ddi_loader:
            return self.buffer.ddi_loader[pair_key]

        root_a = self.root_in(a)
        root_b = self.root_in(b)
        if root_a == root_b:
            return []

        # Single-side IN fallbacks first (preserves explicit IN-PIN over generic IN-IN),
        # then both-sides IN-IN fallback.
        fallbacks: list[tuple[str, str]] = []
        if root_b != b:
            fallbacks.append((min(a, root_b), max(a, root_b)))
        if root_a != a:
            fallbacks.append((min(root_a, b), max(root_a, b)))
        if root_a != a and root_b != b:
            fallbacks.append((min(root_a, root_b), max(root_a, root_b)))

        for fb_key in fallbacks:
            if fb_key in self.buffer.ddi_loader:
                return self.buffer.ddi_loader[fb_key]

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

    def iter_ddi_pairs(self) -> list[tuple[str, str]]:
        """Iterate over all explicit DDI pairs in deterministic order."""
        return sorted(self.buffer.ddi_loader.keys())

    def get_interacting_partners(self, rxcui: str) -> frozenset[str]:
        """Return immutable set of interacting partner RxCUIs from the partner lookup table."""
        return self.partner_lookup.get(rxcui, frozenset())

    def interaction_count(self, rxcui: str) -> int:
        """Return number of distinct interacting partners for rxcui in the DDI lookup table."""
        return len(self.partner_lookup.get(rxcui, ()))

    # --- Family-Safe Non-Interacting Pair Validation ---

    def is_non_interacting_pair(self, rxcui_a: str, rxcui_b: str) -> bool:
        """Check if (rxcui_a, rxcui_b) is guaranteed non-interacting under strict PIN ground truth.

        Executes in O(1) hash-table lookup time:
        1. Reject if rxcui_a == rxcui_b
        2. Reject if root_in(rxcui_a) == root_in(rxcui_b) (same-family pairing)
        3. Reject if substance-level exclusion is enabled and either substance is a parent IN of a participating PIN
        4. Reject if (rxcui_a, rxcui_b) in ddi_loader
        5. Reject if (root_in(rxcui_a), root_in(rxcui_b)) in ddi_loader or pin_projected_root_pairs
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
        return not (
            root_key in self.buffer.ddi_loader
            or root_key in self.pin_projected_root_pairs
        )
