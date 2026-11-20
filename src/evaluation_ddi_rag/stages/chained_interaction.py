from __future__ import annotations

import collections
import itertools
import random
from typing import Sequence

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


class ChainedInteractionSampler:
    """Stage 2: Sample chained multi-drug interaction groups (N = 3 and optional N = 4, Canonical).

    Constructs:
    1. Open chains (N = 3, topology='open_chain'): B is hub, interacts with A and C;
       (A, C) is verified non-interacting via ddi_fetcher.is_non_interacting_pair() (zero Exclusion Zone leakage).
    2. Closed triangles (N = 3, topology='triangle'): B is hub, interacts with A and C;
       (A, C) interacts (len(get_ddi(A, C)) > 0).
    3. Optional 4-drug chains (N = 4, topology='chain_4'): if config.n_chained_4 > 0.

    Enforces pairwise partition invariant: len(interacting) + len(non_interacting) == N*(N-1)//2.
    Enforces all substances in a group have distinct root INs (zero same-family pairing).
    """

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        self.ddi_fetcher = ddi_fetcher
        self.surface_assigner = surface_assigner
        self.config = config or SamplingConfig()

    def _is_eligible_substance(self, rxcui: str) -> bool:
        if not self.config.require_counterfactual_surface:
            return True
        return self.surface_assigner.can_support_high_level(rxcui)

    def sample(self) -> list[SampledGroup]:
        """Execute deterministic sampling of chained interaction groups."""
        rng = random.Random(self.config.seed)

        # 1. Filter and sort eligible hubs
        eligible_hubs = [
            r
            for r in sorted(self.ddi_fetcher.ddi_participants)
            if self.ddi_fetcher.interaction_count(r) >= 2
            and self._is_eligible_substance(r)
        ]
        rng.shuffle(eligible_hubs)

        entity_counts: dict[str, int] = collections.defaultdict(int)
        seen_groups: set[frozenset[str]] = set()
        sampled_groups: list[SampledGroup] = []
        group_idx = 1

        # --- Sub-stage: Open Chains (N = 3) ---
        open_chains_collected = 0
        attempts = 0
        hub_cycle = itertools.cycle(eligible_hubs)

        while (
            open_chains_collected < self.config.n_chained_open
            and attempts < self.config.max_attempts
        ):
            attempts += 1
            b = next(hub_cycle)
            if entity_counts[b] >= self.config.max_entity_appearances:
                continue

            partners = [
                p
                for p in sorted(self.ddi_fetcher.get_interacting_partners(b))
                if self._is_eligible_substance(p)
                and entity_counts[p] < self.config.max_entity_appearances
            ]
            if len(partners) < 2:
                continue

            rng.shuffle(partners)
            found = False
            for i in range(len(partners)):
                for j in range(i + 1, len(partners)):
                    a, c = partners[i], partners[j]
                    group_key = frozenset({a, b, c})
                    if group_key in seen_groups:
                        continue

                    root_b = self.ddi_fetcher.root_in(b)
                    root_a = self.ddi_fetcher.root_in(a)
                    root_c = self.ddi_fetcher.root_in(c)
                    if len({root_a, root_b, root_c}) != 3:
                        continue

                    # Verify (A, C) is non-interacting (strictly outside Exclusion Zone)
                    if not self.ddi_fetcher.is_non_interacting_pair(a, c):
                        continue

                    # Found valid open chain
                    seen_groups.add(group_key)
                    entity_counts[a] += 1
                    entity_counts[b] += 1
                    entity_counts[c] += 1

                    interacting_pairs = tuple(
                        sorted([(min(a, b), max(a, b)), (min(b, c), max(b, c))])
                    )
                    non_interacting_pairs = ((min(a, c), max(a, c)),)

                    entities = tuple(
                        sorted(
                            [
                                self.surface_assigner.assign_canonical(a),
                                self.surface_assigner.assign_canonical(b),
                                self.surface_assigner.assign_canonical(c),
                            ],
                            key=lambda e: e.canonical_name,
                        )
                    )

                    sampled_groups.append(
                        SampledGroup(
                            base_group_id=f"chain_{group_idx:04d}",
                            sampling_type="chained_interaction",
                            topology="open_chain",
                            entities=entities,
                            interacting_pairs=interacting_pairs,
                            non_interacting_pairs=non_interacting_pairs,
                        )
                    )
                    group_idx += 1
                    open_chains_collected += 1
                    found = True
                    break
                if found:
                    break

        if open_chains_collected < self.config.n_chained_open:
            raise RuntimeError(
                f"Failed to sample required {self.config.n_chained_open} open chains "
                f"(collected {open_chains_collected} after {attempts} attempts)."
            )

        # --- Sub-stage: Closed Triangles (N = 3) ---
        triangles_collected = 0
        attempts = 0
        rng.shuffle(eligible_hubs)
        hub_cycle = itertools.cycle(eligible_hubs)

        while (
            triangles_collected < self.config.n_chained_triangle
            and attempts < self.config.max_attempts
        ):
            attempts += 1
            b = next(hub_cycle)
            if entity_counts[b] >= self.config.max_entity_appearances:
                continue

            partners = [
                p
                for p in sorted(self.ddi_fetcher.get_interacting_partners(b))
                if self._is_eligible_substance(p)
                and entity_counts[p] < self.config.max_entity_appearances
            ]
            if len(partners) < 2:
                continue

            rng.shuffle(partners)
            found = False
            for i in range(len(partners)):
                for j in range(i + 1, len(partners)):
                    a, c = partners[i], partners[j]
                    group_key = frozenset({a, b, c})
                    if group_key in seen_groups:
                        continue

                    root_b = self.ddi_fetcher.root_in(b)
                    root_a = self.ddi_fetcher.root_in(a)
                    root_c = self.ddi_fetcher.root_in(c)
                    if len({root_a, root_b, root_c}) != 3:
                        continue

                    # Verify (A, C) interacts
                    if not self.ddi_fetcher.get_ddi(a, c):
                        continue

                    # Found valid triangle
                    seen_groups.add(group_key)
                    entity_counts[a] += 1
                    entity_counts[b] += 1
                    entity_counts[c] += 1

                    interacting_pairs = tuple(
                        sorted(
                            [
                                (min(a, b), max(a, b)),
                                (min(b, c), max(b, c)),
                                (min(a, c), max(a, c)),
                            ]
                        )
                    )
                    non_interacting_pairs = ()

                    entities = tuple(
                        sorted(
                            [
                                self.surface_assigner.assign_canonical(a),
                                self.surface_assigner.assign_canonical(b),
                                self.surface_assigner.assign_canonical(c),
                            ],
                            key=lambda e: e.canonical_name,
                        )
                    )

                    sampled_groups.append(
                        SampledGroup(
                            base_group_id=f"chain_{group_idx:04d}",
                            sampling_type="chained_interaction",
                            topology="triangle",
                            entities=entities,
                            interacting_pairs=interacting_pairs,
                            non_interacting_pairs=non_interacting_pairs,
                        )
                    )
                    group_idx += 1
                    triangles_collected += 1
                    found = True
                    break
                if found:
                    break

        if triangles_collected < self.config.n_chained_triangle:
            raise RuntimeError(
                f"Failed to sample required {self.config.n_chained_triangle} triangles "
                f"(collected {triangles_collected} after {attempts} attempts)."
            )

        # --- Sub-stage: 4-Drug Chains (N = 4, optional) ---
        if self.config.n_chained_4 > 0:
            chains_4_collected = 0
            attempts = 0
            rng.shuffle(eligible_hubs)
            hub_cycle = itertools.cycle(eligible_hubs)

            while (
                chains_4_collected < self.config.n_chained_4
                and attempts < self.config.max_attempts
            ):
                attempts += 1
                b = next(hub_cycle)
                partners_b = [
                    p
                    for p in sorted(self.ddi_fetcher.get_interacting_partners(b))
                    if self._is_eligible_substance(p)
                    and entity_counts[p] < self.config.max_entity_appearances
                ]
                if len(partners_b) < 2:
                    continue

                rng.shuffle(partners_b)
                found = False
                for a in partners_b:
                    for c in partners_b:
                        if a == c:
                            continue
                        partners_c = [
                            p
                            for p in sorted(
                                self.ddi_fetcher.get_interacting_partners(c)
                            )
                            if p not in (a, b)
                            and self._is_eligible_substance(p)
                            and entity_counts[p]
                            < self.config.max_entity_appearances
                        ]
                        if not partners_c:
                            continue
                        rng.shuffle(partners_c)
                        for d in partners_c:
                            quad = {a, b, c, d}
                            if len(quad) != 4:
                                continue
                            group_key = frozenset(quad)
                            if group_key in seen_groups:
                                continue

                            roots = {self.ddi_fetcher.root_in(x) for x in quad}
                            if len(roots) != 4:
                                continue

                            # Classify all 6 pairs
                            quad_list = sorted(quad)
                            interacting_list: list[tuple[str, str]] = []
                            non_interacting_list: list[tuple[str, str]] = []
                            ambiguous = False

                            for x_idx in range(4):
                                for y_idx in range(x_idx + 1, 4):
                                    x, y = quad_list[x_idx], quad_list[y_idx]
                                    pair = (min(x, y), max(x, y))
                                    if self.ddi_fetcher.get_ddi(x, y):
                                        interacting_list.append(pair)
                                    elif self.ddi_fetcher.is_non_interacting_pair(
                                        x, y
                                    ):
                                        non_interacting_list.append(pair)
                                    else:
                                        ambiguous = True
                                        break
                                if ambiguous:
                                    break

                            if ambiguous:
                                continue

                            # Must satisfy partition invariant (6 pairs total)
                            if (
                                len(interacting_list) + len(non_interacting_list)
                                != 6
                            ):
                                continue

                            # Must have at least 3 interacting pairs forming a connected structure
                            if len(interacting_list) < 3:
                                continue

                            seen_groups.add(group_key)
                            for x in quad:
                                entity_counts[x] += 1

                            entities = tuple(
                                sorted(
                                    [
                                        self.surface_assigner.assign_canonical(
                                            x
                                        )
                                        for x in quad_list
                                    ],
                                    key=lambda e: e.canonical_name,
                                )
                            )

                            sampled_groups.append(
                                SampledGroup(
                                    base_group_id=f"chain_{group_idx:04d}",
                                    sampling_type="chained_interaction",
                                    topology="chain_4",
                                    entities=entities,
                                    interacting_pairs=tuple(
                                        sorted(interacting_list)
                                    ),
                                    non_interacting_pairs=tuple(
                                        sorted(non_interacting_list)
                                    ),
                                )
                            )
                            group_idx += 1
                            chains_4_collected += 1
                            found = True
                            break
                        if found:
                            break
                    if found:
                        break

            if chains_4_collected < self.config.n_chained_4:
                raise RuntimeError(
                    f"Failed to sample required {self.config.n_chained_4} 4-drug chains "
                    f"(collected {chains_4_collected} after {attempts} attempts)."
                )

        return sampled_groups
