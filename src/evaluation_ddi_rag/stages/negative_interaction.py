from __future__ import annotations

import random
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.stages._topology import derive_stage_rng
from evaluation_ddi_rag.stages.models import (
    NegativeSubtype,
    PairTopology,
    SampledGroup,
    SamplingConfig,
)
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner

ALIAS_PRIORITY_CYCLE: tuple[tuple[str, str, str], ...] = (
    ("Brand", "Synonym", "Product"),
    ("Synonym", "Brand", "Product"),
    ("Product", "Brand", "Synonym"),
)


def _all_pairs(rxcuis: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Return all canonical sorted `(min(u, v), max(u, v))` pairs for a group."""
    pairs: list[tuple[str, str]] = []
    n = len(rxcuis)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = rxcuis[i], rxcuis[j]
            pairs.append((u, v) if u < v else (v, u))
    pairs.sort()
    return tuple(pairs)


class NegativeInteractionSampler:
    """Stage 5 (v0.2.0): Stratified non-interacting group sampler (`100` groups default).

    Enforces `DDIFetcher.is_non_interacting_pair(u, v)` on every pair inside every
    negative group, zero overlap with previously sampled `exclude_group_keys`, a balanced
    50 / 50 split between Canonical and Brand/Synonym/Product surface forms, and
    3 difficulty strata:
        1. `hard_in_corpus` (`40` 2-drug `pair` + `20` 3-drug `negative_multi`)
        2. `two_hop_adversarial` (`20` 2-drug `pair` sharing a common interacting hub)
        3. `out_of_corpus` (`20` 2-drug `pair` involving at least one non-DDInter substance)
    """

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        self.ddi_fetcher = ddi_fetcher
        self.surface_assigner = surface_assigner
        self.config = config if config is not None else SamplingConfig.for_qa_benchmark()

    def _split_canonical_alias_counts(
        self, total: int, *, prefer_canonical_on_odd: bool
    ) -> tuple[int, int]:
        half = total // 2
        rem = total - 2 * half
        if rem == 0:
            return half, half
        return (half + 1, half) if prefer_canonical_on_odd else (half, half + 1)

    def _is_valid_negative_group(
        self,
        rxcuis: Sequence[str],
        seen_keys: set[frozenset[str]],
        exclude_group_keys: AbstractSet[frozenset[str]] | None,
    ) -> bool:
        n = len(rxcuis)
        if len(set(rxcuis)) != n:
            return False
        roots = {self.ddi_fetcher.root_in(c) for c in rxcuis}
        if len(roots) != n:
            return False
        key = frozenset(rxcuis)
        if key in seen_keys or (
            exclude_group_keys is not None and key in exclude_group_keys
        ):
            return False
        for u, v in _all_pairs(rxcuis):
            if not self.ddi_fetcher.is_non_interacting_pair(u, v):
                return False
        return True

    def _sample_random_groups(
        self,
        *,
        pool_primary: Sequence[str],
        pool_secondary: Sequence[str],
        group_size: int,
        target_count: int,
        rng: random.Random,
        seen_keys: set[frozenset[str]],
        exclude_group_keys: AbstractSet[frozenset[str]] | None,
    ) -> list[tuple[str, ...]]:
        if target_count <= 0:
            return []
        if not pool_primary or len(pool_secondary) < group_size - 1:
            raise RuntimeError(
                f"Insufficient candidate substances to sample {target_count} negative groups."
            )

        results: list[tuple[str, ...]] = []
        max_attempts = max(10_000, target_count * 2_000)
        attempts = 0

        while len(results) < target_count and attempts < max_attempts:
            attempts += 1
            first = rng.choice(pool_primary)
            chosen = [first]
            while len(chosen) < group_size:
                cand = rng.choice(pool_secondary)
                if cand not in chosen:
                    chosen.append(cand)
            group = tuple(sorted(chosen))
            if self._is_valid_negative_group(group, seen_keys, exclude_group_keys):
                seen_keys.add(frozenset(group))
                results.append(group)

        if len(results) < target_count:
            raise RuntimeError(
                f"Failed to sample {target_count} negative groups of size {group_size} "
                f"(got {len(results)})."
            )
        return results

    def _sample_two_hop_pairs(
        self,
        *,
        eligible_pool: AbstractSet[str],
        target_count: int,
        rng: random.Random,
        seen_keys: set[frozenset[str]],
        exclude_group_keys: AbstractSet[frozenset[str]] | None,
    ) -> list[tuple[str, ...]]:
        if target_count <= 0:
            return []

        hubs = [
            h
            for h in sorted(self.ddi_fetcher.ddi_participants)
            if self.ddi_fetcher.interaction_count(h) >= 2
        ]
        rng.shuffle(hubs)
        results: list[tuple[str, ...]] = []

        # Pass 1: At most 1 adversarial pair per hub X for broad pharmacological diversity
        for max_per_hub in (1, target_count):
            if len(results) >= target_count:
                break
            for hub in hubs:
                if len(results) >= target_count:
                    break
                partners = [
                    p
                    for p in sorted(self.ddi_fetcher.get_interacting_partners(hub))
                    if p in eligible_pool
                ]
                if len(partners) < 2:
                    continue
                rng.shuffle(partners)
                added_for_hub = 0
                for i in range(len(partners)):
                    for j in range(i + 1, len(partners)):
                        pair = tuple(sorted((partners[i], partners[j])))
                        if self._is_valid_negative_group(
                            pair, seen_keys, exclude_group_keys
                        ):
                            seen_keys.add(frozenset(pair))
                            results.append(pair)
                            added_for_hub += 1
                            if (
                                added_for_hub >= max_per_hub
                                or len(results) >= target_count
                            ):
                                break
                    if added_for_hub >= max_per_hub or len(results) >= target_count:
                        break

        if len(results) < target_count:
            raise RuntimeError(
                f"Failed to sample {target_count} two_hop_adversarial pairs (got {len(results)})."
            )
        return results

    def _assign_entities(
        self,
        rxcuis: Sequence[str],
        *,
        use_alias: bool,
        group_index: int,
        rng: random.Random,
    ) -> tuple[EvalEntity, ...]:
        sa = self.surface_assigner
        if not use_alias:
            assigned = [sa.assign_canonical(c) for c in rxcuis]
        else:
            assigned = [
                sa.assign_alias(
                    c,
                    rng=rng,
                    priority=ALIAS_PRIORITY_CYCLE[
                        (group_index + offset) % len(ALIAS_PRIORITY_CYCLE)
                    ],
                )
                for offset, c in enumerate(rxcuis)
            ]
        return tuple(sorted(assigned, key=lambda e: e.canonical_name))

    def sample(
        self,
        *,
        exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
    ) -> list[SampledGroup]:
        """Execute deterministic stratified negative group sampling."""
        if self.config.total_negative <= 0:
            return []

        rng = derive_stage_rng(self.config.seed, "negative_interaction")
        sa = self.surface_assigner

        all_participants = sorted(self.ddi_fetcher.ddi_participants)
        all_non_participants = sorted(self.ddi_fetcher.get_non_participant_substances())

        alias_rxcuis = frozenset(
            cui
            for cui in self.ddi_fetcher.buffer.substance_loader
            if sa.has_alias(cui)
        )
        alias_participants = [c for c in all_participants if c in alias_rxcuis]
        alias_non_participants = [c for c in all_non_participants if c in alias_rxcuis]
        participant_set = frozenset(all_participants)
        alias_participant_set = frozenset(alias_participants)

        seen_keys: set[frozenset[str]] = set()
        specs: list[tuple[tuple[str, ...], PairTopology, NegativeSubtype, bool]] = []
        odd_toggle = True

        def _next_split(n_total: int) -> tuple[int, int]:
            nonlocal odd_toggle
            c_cnt, a_cnt = self._split_canonical_alias_counts(
                n_total, prefer_canonical_on_odd=odd_toggle
            )
            if n_total % 2 == 1:
                odd_toggle = not odd_toggle
            return c_cnt, a_cnt

        # 1. Hard In-Corpus 2-drug pairs
        hp_canon, hp_alias = _next_split(self.config.n_negative_hard_pair)
        for grp in self._sample_random_groups(
            pool_primary=all_participants,
            pool_secondary=all_participants,
            group_size=2,
            target_count=hp_canon,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "pair", "hard_in_corpus", False))
        for grp in self._sample_random_groups(
            pool_primary=alias_participants,
            pool_secondary=alias_participants,
            group_size=2,
            target_count=hp_alias,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "pair", "hard_in_corpus", True))

        # 2. Hard In-Corpus 3-drug negative_multi groups
        hm_canon, hm_alias = _next_split(self.config.n_negative_hard_multi)
        for grp in self._sample_random_groups(
            pool_primary=all_participants,
            pool_secondary=all_participants,
            group_size=3,
            target_count=hm_canon,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "negative_multi", "hard_in_corpus", False))
        for grp in self._sample_random_groups(
            pool_primary=alias_participants,
            pool_secondary=alias_participants,
            group_size=3,
            target_count=hm_alias,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "negative_multi", "hard_in_corpus", True))

        # 3. Two-Hop Adversarial 2-drug pairs (share interacting hub X, yet A-B do not interact)
        th_canon, th_alias = _next_split(self.config.n_negative_two_hop)
        for grp in self._sample_two_hop_pairs(
            eligible_pool=participant_set,
            target_count=th_canon,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "pair", "two_hop_adversarial", False))
        for grp in self._sample_two_hop_pairs(
            eligible_pool=alias_participant_set,
            target_count=th_alias,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "pair", "two_hop_adversarial", True))

        # 4. Out-of-Corpus 2-drug pairs (1 non-DDInter drug + 1 active DDI participant)
        oc_canon, oc_alias = _next_split(self.config.n_negative_out_of_corpus)
        for grp in self._sample_random_groups(
            pool_primary=all_non_participants,
            pool_secondary=all_participants,
            group_size=2,
            target_count=oc_canon,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "pair", "out_of_corpus", False))
        for grp in self._sample_random_groups(
            pool_primary=alias_non_participants,
            pool_secondary=alias_participants,
            group_size=2,
            target_count=oc_alias,
            rng=rng,
            seen_keys=seen_keys,
            exclude_group_keys=exclude_group_keys,
        ):
            specs.append((grp, "pair", "out_of_corpus", True))

        sampled_groups: list[SampledGroup] = []
        for idx, (rxcuis, topology, subtype, use_alias) in enumerate(specs, 1):
            entities = self._assign_entities(
                rxcuis, use_alias=use_alias, group_index=idx, rng=rng
            )
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"neg_{idx:04d}",
                    sampling_type="negative_interaction",
                    topology=topology,
                    entities=entities,
                    interacting_pairs=(),
                    non_interacting_pairs=_all_pairs(rxcuis),
                    negative_subtype=subtype,
                )
            )

        return sampled_groups
