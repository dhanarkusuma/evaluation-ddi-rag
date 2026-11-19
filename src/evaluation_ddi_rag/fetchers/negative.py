from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

from evaluation_ddi_rag.fetchers.positive import PositiveDDIFetcher


@dataclass(frozen=True, slots=True)
class NegativeDDIFetcher:
    pos_fetcher: PositiveDDIFetcher
    candidate_pool: tuple[str, ...]

    @classmethod
    def from_positive_fetcher(
        cls, pos_fetcher: PositiveDDIFetcher
    ) -> NegativeDDIFetcher:
        """Initialize NegativeDDIFetcher from PositiveDDIFetcher."""
        # Sort in-vocabulary DDI nodes deterministically: highest degree first, then RxCUI
        sorted_candidates = sorted(
            pos_fetcher.active_ddi_nodes,
            key=lambda cui: (-pos_fetcher.degree(cui), cui),
        )
        return cls(
            pos_fetcher=pos_fetcher,
            candidate_pool=tuple(sorted_candidates),
        )

    def root_in(self, cui: str) -> str:
        """Return canonical root IN RxCUI."""
        return self.pos_fetcher.root_in(cui)

    def is_negative_pair(self, u: str, w: str) -> bool:
        """Check if (u, w) is guaranteed non-interacting across all Cartesian family members.

        Executes in O(1) hash-table lookup time:
        1. Reject if u == w
        2. Reject if root_in(u) == root_in(w) (IN-PIN self-substance pairing)
        3. Reject if (u, w) in ddi_loader
        4. Reject if (root_in(u), root_in(w)) in projected_root_ddi_pairs
        """
        if u == w:
            return False

        root_u = self.root_in(u)
        root_w = self.root_in(w)
        if root_u == root_w:
            return False

        pair_key = (min(u, w), max(u, w))
        if pair_key in self.pos_fetcher.buffer.ddi_loader:
            return False

        root_key = (min(root_u, root_w), max(root_u, root_w))
        if root_key in self.pos_fetcher.projected_root_ddi_pairs:
            return False

        return True

    def sample_hard_negative_2hop_pairs(
        self,
        count: int,
        rng: random.Random,
        require_rich_surface: bool = True,
        max_attempts: int = 50_000,
    ) -> list[tuple[str, str]]:
        """Sample 2-hop hard negative pairs sharing a common interacting neighbor v.

        Both u and w interact with v, but (u, w) have zero interaction overlap.
        """
        anchors = [v for v in self.candidate_pool if self.pos_fetcher.degree(v) >= 2]
        if not anchors:
            return []

        sampled: set[tuple[str, str]] = set()
        attempts = 0

        while len(sampled) < count and attempts < max_attempts:
            attempts += 1
            v = rng.choice(anchors)
            neighbors = sorted(self.pos_fetcher.neighbors(v))
            if len(neighbors) < 2:
                continue

            u, w = rng.sample(neighbors, 2)
            if not self.is_negative_pair(u, w):
                continue

            if require_rich_surface:
                prof_u = self.pos_fetcher.get_surface_profile(u)
                prof_w = self.pos_fetcher.get_surface_profile(w)
                if not (prof_u.has_non_canonical and prof_w.has_non_canonical):
                    continue

            pair = (min(u, w), max(u, w))
            sampled.add(pair)

        return sorted(sampled)

    def sample_safe_triplets(
        self,
        count: int,
        rng: random.Random,
        require_rich_surface: bool = True,
        max_attempts: int = 50_000,
    ) -> list[tuple[str, str, str]]:
        """Sample triplets (u, v, w) from high-degree drugs where all 3 pairs are non-interacting."""
        candidates = self.candidate_pool
        if require_rich_surface:
            candidates = tuple(
                cui
                for cui in candidates
                if self.pos_fetcher.get_surface_profile(cui).has_non_canonical
            )

        if len(candidates) < 3:
            return []

        sampled: set[tuple[str, str, str]] = set()
        attempts = 0

        while len(sampled) < count and attempts < max_attempts:
            attempts += 1
            u, v, w = rng.sample(candidates, 3)

            if not (
                self.is_negative_pair(u, v)
                and self.is_negative_pair(v, w)
                and self.is_negative_pair(u, w)
            ):
                continue

            # triplet = tuple(sorted([u, v, w]))  # type: ignore[assignment]
            triplet = cast(tuple[str, str, str], tuple(sorted((u, v, w))))
            sampled.add(triplet)
        return sorted(sampled)
