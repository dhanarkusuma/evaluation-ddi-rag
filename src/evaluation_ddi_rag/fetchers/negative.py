from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

from evaluation_ddi_rag.fetchers.positive import PositiveDDIFetcher


@dataclass(frozen=True, slots=True)
class NegativeDDIFetcher:
    pos_fetcher: PositiveDDIFetcher
    candidate_pool: tuple[str, ...]
    pure_negative_pool: tuple[str, ...]
    potential_positive_root_pairs: frozenset[tuple[str, str]]
    potential_positive_parent_ins: frozenset[str]
    exclude_potential_positive_ins: bool = False

    @classmethod
    def from_positive_fetcher(
        cls,
        pos_fetcher: PositiveDDIFetcher,
        exclude_potential_positive_ins: bool = False,
    ) -> NegativeDDIFetcher:
        """Initialize NegativeDDIFetcher from PositiveDDIFetcher with two disjoint negative candidate pools."""
        buffer = pos_fetcher.buffer

        # 1. Base INs that have at least one participating PIN in the DDI lookup table
        potential_positive_parent_ins = frozenset(
            pos_fetcher.root_in(rxcui)
            for rxcui in pos_fetcher.ddi_participants
            if (
                (concept := buffer.rxcui_to_substance_concept.get(rxcui)) is not None
                and concept.tty == "PIN"
                and pos_fetcher.root_in(rxcui) != rxcui
            )
        )

        # 2. Build root-projected potential-positive pair lookup set (strictly for negative subtraction)
        potential_positive_root_pairs = frozenset(
            (min(root_a, root_b), max(root_a, root_b))
            for rxcui_a, rxcui_b in buffer.ddi_loader.keys()
            if (root_a := pos_fetcher.root_in(rxcui_a))
            != (root_b := pos_fetcher.root_in(rxcui_b))
        )

        # 3. Build Category 1 pool: Negative Participant (DDI participants, sorted by interaction count)
        participant_rxcuis = pos_fetcher.ddi_participants
        if exclude_potential_positive_ins:
            participant_rxcuis = participant_rxcuis - potential_positive_parent_ins

        # Sort deterministically: highest interaction count first, then RxCUI
        sorted_candidates = sorted(
            participant_rxcuis,
            key=lambda rxcui: (-pos_fetcher.interaction_count(rxcui), rxcui),
        )

        # 4. Build Category 2 pool: Pure Negative (full IN + PIN vocab minus DDI participants)
        non_participant_rxcuis = buffer.substance_loader - pos_fetcher.ddi_participants
        if exclude_potential_positive_ins:
            non_participant_rxcuis = (
                non_participant_rxcuis - potential_positive_parent_ins
            )

        sorted_pure_candidates = sorted(non_participant_rxcuis)

        return cls(
            pos_fetcher=pos_fetcher,
            candidate_pool=tuple(sorted_candidates),
            pure_negative_pool=tuple(sorted_pure_candidates),
            potential_positive_root_pairs=potential_positive_root_pairs,
            potential_positive_parent_ins=potential_positive_parent_ins,
            exclude_potential_positive_ins=exclude_potential_positive_ins,
        )

    def root_in(self, rxcui: str) -> str:
        """Return canonical root IN RxCUI."""
        return self.pos_fetcher.root_in(rxcui)

    def is_negative_pair(self, rxcui_a: str, rxcui_b: str) -> bool:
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
        if pair_key in self.pos_fetcher.buffer.ddi_loader:
            return False

        root_key = (min(root_a, root_b), max(root_a, root_b))
        if root_key in self.potential_positive_root_pairs:
            return False

        return True

    def sample_shared_partner_negative_pairs(
        self,
        count: int,
        rng: random.Random,
        require_rich_surface: bool = True,
        max_attempts: int = 50_000,
    ) -> list[tuple[str, str]]:
        """Sample hard negative pairs whose members share a common interacting partner.

        Both rxcui_a and rxcui_b interact with shared_rxcui in the DDI pair lookup table,
        while (rxcui_a, rxcui_b) itself satisfies is_negative_pair().
        """
        shared_partners = [
            rxcui
            for rxcui in self.candidate_pool
            if self.pos_fetcher.interaction_count(rxcui) >= 2
        ]
        if not shared_partners:
            return []

        sampled: set[tuple[str, str]] = set()
        attempts = 0

        while len(sampled) < count and attempts < max_attempts:
            attempts += 1
            shared_rxcui = rng.choice(shared_partners)
            partners = sorted(self.pos_fetcher.get_interacting_partners(shared_rxcui))
            if len(partners) < 2:
                continue

            rxcui_a, rxcui_b = rng.sample(partners, 2)
            if not self.is_negative_pair(rxcui_a, rxcui_b):
                continue

            if require_rich_surface:
                prof_a = self.pos_fetcher.get_surface_profile(rxcui_a)
                prof_b = self.pos_fetcher.get_surface_profile(rxcui_b)
                if not (prof_a.has_non_canonical and prof_b.has_non_canonical):
                    continue

            pair = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
            sampled.add(pair)

        return sorted(sampled)

    def sample_safe_triplets(
        self,
        count: int,
        rng: random.Random,
        require_rich_surface: bool = True,
        max_attempts: int = 50_000,
    ) -> list[tuple[str, str, str]]:
        """Sample triplets (rxcui_a, rxcui_b, rxcui_c) from frequently interacting DDI participants where all 3 pairs are non-interacting."""
        candidates = self.candidate_pool
        if require_rich_surface:
            candidates = tuple(
                rxcui
                for rxcui in candidates
                if self.pos_fetcher.get_surface_profile(rxcui).has_non_canonical
            )

        if len(candidates) < 3:
            return []

        sampled: set[tuple[str, str, str]] = set()
        attempts = 0

        while len(sampled) < count and attempts < max_attempts:
            attempts += 1
            rxcui_a, rxcui_b, rxcui_c = rng.sample(candidates, 3)

            if not (
                self.is_negative_pair(rxcui_a, rxcui_b)
                and self.is_negative_pair(rxcui_b, rxcui_c)
                and self.is_negative_pair(rxcui_a, rxcui_c)
            ):
                continue

            triplet = cast(
                tuple[str, str, str], tuple(sorted((rxcui_a, rxcui_b, rxcui_c)))
            )
            sampled.add(triplet)
        return sorted(sampled)

    def sample_pure_negative_pairs(
        self,
        count: int,
        rng: random.Random,
        require_rich_surface: bool = True,
        max_attempts: int = 50_000,
    ) -> list[tuple[str, str]]:
        """Sample pure negative pairs exclusively from non-participating IN + PIN substances.

        Every sampled pair (rxcui_a, rxcui_b) satisfies:
        - rxcui_a, rxcui_b in self.pure_negative_pool (strictly disjoint from ddi_participants)
        - self.is_negative_pair(rxcui_a, rxcui_b) is True (same-family, exact DDI, and
          potential-positive root/parent-IN exclusion rules enforced)
        """
        candidates = self.pure_negative_pool
        if require_rich_surface:
            candidates = tuple(
                rxcui
                for rxcui in candidates
                if self.pos_fetcher.get_surface_profile(rxcui).has_non_canonical
            )

        if len(candidates) < 2:
            return []

        sampled: set[tuple[str, str]] = set()
        attempts = 0

        while len(sampled) < count and attempts < max_attempts:
            attempts += 1
            rxcui_a, rxcui_b = rng.sample(candidates, 2)

            if not self.is_negative_pair(rxcui_a, rxcui_b):
                continue

            pair = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
            sampled.add(pair)

        return sorted(sampled)

    def sample_pure_negative_triplets(
        self,
        count: int,
        rng: random.Random,
        require_rich_surface: bool = True,
        max_attempts: int = 50_000,
    ) -> list[tuple[str, str, str]]:
        """Sample pure negative triplets (rxcui_a, rxcui_b, rxcui_c) exclusively from non-participating IN + PIN substances.

        All 3 pairwise combinations are verified via is_negative_pair.
        """
        candidates = self.pure_negative_pool
        if require_rich_surface:
            candidates = tuple(
                rxcui
                for rxcui in candidates
                if self.pos_fetcher.get_surface_profile(rxcui).has_non_canonical
            )

        if len(candidates) < 3:
            return []

        sampled: set[tuple[str, str, str]] = set()
        attempts = 0

        while len(sampled) < count and attempts < max_attempts:
            attempts += 1
            rxcui_a, rxcui_b, rxcui_c = rng.sample(candidates, 3)

            if not (
                self.is_negative_pair(rxcui_a, rxcui_b)
                and self.is_negative_pair(rxcui_b, rxcui_c)
                and self.is_negative_pair(rxcui_a, rxcui_c)
            ):
                continue

            triplet = cast(
                tuple[str, str, str], tuple(sorted((rxcui_a, rxcui_b, rxcui_c)))
            )
            sampled.add(triplet)

        return sorted(sampled)
