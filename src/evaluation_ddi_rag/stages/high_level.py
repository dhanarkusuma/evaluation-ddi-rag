from __future__ import annotations

from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages._topology import (
    derive_stage_rng,
    sample_chains,
    sample_pair_with_distractor,
    sample_pairs,
)
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


class HighLevelSampler:
    """Stage 4: Sample full brand/alias groups (N = 2 and N = 3, 100% Brand/Synonym/Product)."""

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        surface_assigner: SurfaceAssigner,
        config: SamplingConfig | None = None,
    ) -> None:
        """Initialize Stage 4 sampler.

        Args:
            ddi_fetcher: Stage 2 DDI lookup engine.
            surface_assigner: Reference-concept surface assigner for Brand/Synonym/Product lookup.
            config: Optional SamplingConfig controlling seed and sample counts.
        """
        self.ddi_fetcher = ddi_fetcher
        self.surface_assigner = surface_assigner
        self.config = config or SamplingConfig()

    def sample(
        self,
        *,
        exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
    ) -> list[SampledGroup]:
        """Execute deterministic sampling of full brand/alias groups.

        Args:
            exclude_group_keys: Optional set of frozenset[str] RxCUI combinations
                already sampled by Stages 1-3 (passed by `generate_sampled_groups`
                in `pipeline.py` to guarantee zero duplicate drug sets across stages).
                Leave None when running Stage 4 standalone.

        Returns:
            List of SampledGroup objects where 100% of entities use non-canonical
            Alias surface forms (prioritizing Brand -> Synonym -> Product).
        """
        rng = derive_stage_rng(self.config.seed, "high_level")
        sa = self.surface_assigner

        # Precompute set of all substances that have at least one Brand, Synonym, or Product
        alias_rxcuis = frozenset(
            cui for cui in self.ddi_fetcher.buffer.substance_loader if sa.has_alias(cui)
        )

        # allow_one_canonical=False means ALL drugs in every group must be in alias_rxcuis
        raw_pairs = sample_pairs(
            self.ddi_fetcher,
            self.config.n_high_level_pairs,
            rng=rng,
            alias_rxcuis=alias_rxcuis,
            allow_one_canonical=False,
            exclude_group_keys=exclude_group_keys,
        )

        raw_multi = sample_pair_with_distractor(
            self.ddi_fetcher,
            self.config.n_high_level_one_interaction_multi,
            rng=rng,
            alias_rxcuis=alias_rxcuis,
            allow_one_canonical=False,
            exclude_group_keys=exclude_group_keys,
        )

        raw_chained = sample_chains(
            self.ddi_fetcher,
            n_open=self.config.n_high_level_open,
            n_triangle=self.config.n_high_level_triangle,
            rng=rng,
            alias_rxcuis=alias_rxcuis,
            allow_one_canonical=False,
            exclude_group_keys=exclude_group_keys,
        )

        sampled_groups: list[SampledGroup] = []
        for idx, raw in enumerate(raw_pairs + raw_multi + raw_chained, 1):
            assigned = [
                sa.assign_alias(
                    rxcui,
                    rng=rng,
                    priority=("Brand", "Synonym", "Product"),
                )
                for rxcui in raw.rxcuis
            ]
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
