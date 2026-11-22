from __future__ import annotations

from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages._topology import (
    build_canonical_entity,
    derive_stage_rng,
    sample_pair_with_distractor,
    sample_pairs,
)
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig


class OneInteractionSampler:
    """Stage 1: Sample N = 2 pairwise and N = 3 pair+distractor one-interaction groups (Canonical)."""

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        config: SamplingConfig | None = None,
    ) -> None:
        """Initialize Stage 1 sampler.

        Args:
            ddi_fetcher: Stage 2 DDI lookup engine (Stage 1 does not use SurfaceAssigner).
            config: Optional SamplingConfig controlling seed and sample counts.
        """
        self.ddi_fetcher = ddi_fetcher
        self.config = config or SamplingConfig()

    def sample(
        self,
        *,
        exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
    ) -> list[SampledGroup]:
        """Execute deterministic sampling of canonical one-interaction groups.

        Args:
            exclude_group_keys: Optional set of frozenset[str] RxCUI combinations
                already sampled by other stages (passed by `generate_sampled_groups`
                in `pipeline.py` to prevent duplicate drug groups across stages).
                Leave None when running Stage 1 standalone.

        Returns:
            List of SampledGroup objects with 100% Canonical entities.
        """
        rng = derive_stage_rng(self.config.seed, "one_interaction")

        # Sub-Stage 1A: N = 2 interacting pairs (alias_rxcuis=None -> all drugs eligible)
        raw_pairs = sample_pairs(
            self.ddi_fetcher,
            self.config.n_one_interaction,
            rng=rng,
            exclude_group_keys=exclude_group_keys,
        )

        # Sub-Stage 1B: N = 3 (1 interacting pair + 1 verified non-interacting distractor)
        raw_multi = sample_pair_with_distractor(
            self.ddi_fetcher,
            self.config.n_one_interaction_multi,
            rng=rng,
            exclude_group_keys=exclude_group_keys,
        )

        sampled_groups: list[SampledGroup] = []

        # merge result
        for idx, raw in enumerate(raw_pairs + raw_multi, 1):
            entities = tuple(
                sorted(
                    [build_canonical_entity(self.ddi_fetcher, x) for x in raw.rxcuis],
                    key=lambda e: e.canonical_name,
                )
            )
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"pair_{idx:04d}",
                    sampling_type="one_interaction",
                    topology=raw.topology,
                    entities=entities,
                    interacting_pairs=raw.interacting_pairs,
                    non_interacting_pairs=raw.non_interacting_pairs,
                )
            )

        return sampled_groups
