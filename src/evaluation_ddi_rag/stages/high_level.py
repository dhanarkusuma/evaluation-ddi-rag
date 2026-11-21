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


class HighLevelSampler:
    """Stage 4: Sample high-level full brand/alias groups (N = 2 and N > 2, High-Level).

    Constructs:
    1. Sub-Stage 4A (N = 2, topology='pair'): 100% non-canonical Phase-1 surface forms.
    2. Sub-Stage 4B (N > 2):
       - one_interaction_multi (N > 2)
       - open_chain (N = 3)
       - triangle (N = 3)
       - chained_multi (N >= 4, if config.n_high_level_chained_multi > 0)

    Exclusively owns require_counterfactual_surface:
    - If True (default): assigns 100% lexically distinct surface forms
      (enforces canonical_name.lower() not in surface_form.lower()).
    - If False: assigns 100% non-canonical Phase-1 surface forms without substring restriction.

    Zero Canonical entities and zero PreciseIngredient entities.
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
        """Execute deterministic sampling of high-level full brand/alias groups."""
        rng = derive_stage_rng(self.config.seed, "high_level")
        sa = self.surface_assigner

        if self.config.require_counterfactual_surface:
            is_eligible = sa.can_support_high_level
        else:
            is_eligible = sa.can_support_mixed_non_canonical

        raw_pairs = sample_stratified_pairs(
            self.ddi_fetcher,
            self.config.n_high_level_pairs,
            severity_ratios=self.config.severity_ratios,
            min_pin_pair_ratio=self.config.min_pin_pair_ratio,
            max_entity_appearances=self.config.max_entity_appearances,
            rng=rng,
            pair_filter=lambda a, b: is_eligible(a) and is_eligible(b),
            exclude_group_keys=exclude_group_keys,
        )

        raw_multi_1 = sample_one_interaction_multi(
            self.ddi_fetcher,
            self.config.n_high_level_one_interaction_multi,
            drug_sizes=self.config.multi_drug_sizes,
            severity_ratios=self.config.severity_ratios,
            min_pin_pair_ratio=self.config.min_pin_pair_ratio,
            max_entity_appearances=self.config.max_entity_appearances,
            max_attempts=self.config.max_attempts,
            rng=rng,
            pair_filter=lambda a, b: is_eligible(a) and is_eligible(b),
            distractor_filter=is_eligible,
            group_filter=None,
            exclude_group_keys=exclude_group_keys,
        )

        chained_multi_sizes = tuple(k for k in self.config.multi_drug_sizes if k >= 4)
        raw_chained = sample_chained_topologies(
            self.ddi_fetcher,
            n_open=self.config.n_high_level_open,
            n_triangle=self.config.n_high_level_triangle,
            max_entity_appearances=self.config.max_entity_appearances,
            max_attempts=self.config.max_attempts,
            rng=rng,
            n_chained_multi=self.config.n_high_level_chained_multi,
            chained_multi_sizes=chained_multi_sizes,
            substance_filter=is_eligible,
            group_filter=None,
            exclude_group_keys=exclude_group_keys,
        )

        sampled_groups: list[SampledGroup] = []
        for idx, raw in enumerate(raw_pairs + raw_multi_1 + raw_chained, 1):
            assigned = []
            for rxcui in raw.rxcuis:
                if self.config.require_counterfactual_surface:
                    assigned.append(sa.assign_high_level(rxcui, rng=rng))
                else:
                    assigned.append(
                        sa.assign_mixed_non_canonical(
                            rxcui,
                            rng=rng,
                            preferred_order=("Brand", "Synonym", "Product"),
                        )
                    )

            entities = tuple(sorted(assigned, key=lambda e: e.canonical_name))
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"high_{idx:04d}",
                    sampling_type="high_level_full_brand_alias",
                    topology=raw.topology,
                    entities=entities,
                    interacting_pairs=raw.interacting_pairs,
                    non_interacting_pairs=raw.non_interacting_pairs,
                )
            )

        return sampled_groups
