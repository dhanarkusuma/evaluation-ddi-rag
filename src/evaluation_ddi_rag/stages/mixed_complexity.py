from __future__ import annotations

from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages._topology import (
    derive_stage_rng,
    sample_chained_topologies,
    sample_one_interaction_multi,
    sample_stratified_pairs,
)
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


class MixedComplexitySampler:
    """Stage 3: Sample mixed-complexity groups (N = 2 and N > 2, Mixed).

    Constructs:
    1. Sub-Stage 3A (N = 2, topology='pair'): 1 Canonical + 1 non-canonical (Brand, Product, Synonym).
    2. Sub-Stage 3B (N > 2):
       - one_interaction_multi (N > 2)
       - open_chain (N = 3)
       - triangle (N = 3)
       - chained_multi (N >= 4, if config.n_mixed_chained_multi > 0)
       Each group has 1 Canonical + (N - 1) non-canonical Phase-1 forms.

    Uses DDIFetcher + SurfaceAssigner.
    Explicit Phase 1 Constraint: ZERO PreciseIngredient entities.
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

    def sample(
        self,
        *,
        exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
    ) -> list[SampledGroup]:
        """Execute deterministic sampling of mixed complexity groups."""
        rng = derive_stage_rng(self.config.seed, "mixed_complexity")
        sa = self.surface_assigner

        raw_pairs = sample_stratified_pairs(
            self.ddi_fetcher,
            self.config.n_mixed_pairs,
            severity_ratios=self.config.severity_ratios,
            min_pin_pair_ratio=self.config.min_pin_pair_ratio,
            max_entity_appearances=self.config.max_entity_appearances,
            rng=rng,
            pair_filter=lambda a, b: (
                sa.can_support_mixed_non_canonical(a)
                or sa.can_support_mixed_non_canonical(b)
            ),
            exclude_group_keys=exclude_group_keys,
        )

        raw_multi_1 = sample_one_interaction_multi(
            self.ddi_fetcher,
            self.config.n_mixed_one_interaction_multi,
            drug_sizes=self.config.multi_drug_sizes,
            severity_ratios=self.config.severity_ratios,
            min_pin_pair_ratio=self.config.min_pin_pair_ratio,
            max_entity_appearances=self.config.max_entity_appearances,
            max_attempts=self.config.max_attempts,
            rng=rng,
            pair_filter=None,
            distractor_filter=None,
            group_filter=lambda cuis: (
                sum(sa.can_support_mixed_non_canonical(c) for c in cuis)
                >= len(cuis) - 1
            ),
            exclude_group_keys=exclude_group_keys,
        )

        chained_multi_sizes = tuple(k for k in self.config.multi_drug_sizes if k >= 4)
        raw_chained = sample_chained_topologies(
            self.ddi_fetcher,
            n_open=self.config.n_mixed_open,
            n_triangle=self.config.n_mixed_triangle,
            max_entity_appearances=self.config.max_entity_appearances,
            max_attempts=self.config.max_attempts,
            rng=rng,
            n_chained_multi=self.config.n_mixed_chained_multi,
            chained_multi_sizes=chained_multi_sizes,
            substance_filter=None,
            group_filter=lambda cuis: (
                sum(sa.can_support_mixed_non_canonical(c) for c in cuis)
                >= len(cuis) - 1
            ),
            exclude_group_keys=exclude_group_keys,
        )

        pref_cycle = [
            ("Brand", "Product", "Synonym"),
            ("Product", "Brand", "Synonym"),
            ("Synonym", "Brand", "Product"),
        ]

        sampled_groups: list[SampledGroup] = []
        for idx, raw in enumerate(raw_pairs + raw_multi_1 + raw_chained, 1):
            rxcuis = list(raw.rxcuis)
            n = len(rxcuis)

            # Smart canonical slot pinning: if exactly 1 drug lacks non-canonical REF, pin Canonical to it
            non_ref_indices = [
                i
                for i, c in enumerate(rxcuis)
                if not sa.can_support_mixed_non_canonical(c)
            ]
            if len(non_ref_indices) == 1:
                canonical_idx = non_ref_indices[0]
            else:
                canonical_idx = rng.randrange(n)

            assigned = []
            for i, rxcui in enumerate(rxcuis):
                if i == canonical_idx:
                    assigned.append(sa.assign_canonical(rxcui))
                else:
                    pref = pref_cycle[(idx + i) % len(pref_cycle)]
                    assigned.append(
                        sa.assign_mixed_non_canonical(
                            rxcui, rng=rng, preferred_order=pref
                        )
                    )

            entities = tuple(sorted(assigned, key=lambda e: e.canonical_name))
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"mixed_{idx:04d}",
                    sampling_type="mixed_complexity",
                    topology=raw.topology,
                    entities=entities,
                    interacting_pairs=raw.interacting_pairs,
                    non_interacting_pairs=raw.non_interacting_pairs,
                )
            )

        return sampled_groups
