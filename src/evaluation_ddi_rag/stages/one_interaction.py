from __future__ import annotations

from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages._topology import (
    build_canonical_entity,
    derive_stage_rng,
    sample_one_interaction_multi,
    sample_stratified_pairs,
)
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig


class OneInteractionSampler:
    """Stage 1: Sample pairwise and multi-drug one-interaction groups (Canonical).

    Constructs:
    1. Sub-Stage 1A (N = 2, topology='pair'): 1 interacting pair, 0 non-interacting.
    2. Sub-Stage 1B (N > 2, topology='one_interaction_multi'): 1 interacting pair +
       (N*(N-1)//2 - 1) verified non-interacting hard in-corpus distractors.

    Pure DDIFetcher dependency (zero surface assignment or REF table coupling).
    Covers 100% of ddi_loader (133,455 pairs across all 1,606 participants).
    """

    def __init__(
        self,
        ddi_fetcher: DDIFetcher,
        config: SamplingConfig | None = None,
    ) -> None:
        self.ddi_fetcher = ddi_fetcher
        self.config = config or SamplingConfig()

    def sample(
        self,
        *,
        exclude_group_keys: AbstractSet[frozenset[str]] | None = None,
    ) -> list[SampledGroup]:
        """Execute deterministic sampling of one-interaction groups."""
        rng = derive_stage_rng(self.config.seed, "one_interaction")

        raw_pairs = sample_stratified_pairs(
            self.ddi_fetcher,
            self.config.n_one_interaction,
            severity_ratios=self.config.severity_ratios,
            min_pin_pair_ratio=self.config.min_pin_pair_ratio,
            max_entity_appearances=self.config.max_entity_appearances,
            rng=rng,
            pair_filter=None,
            exclude_group_keys=exclude_group_keys,
        )

        raw_multi = sample_one_interaction_multi(
            self.ddi_fetcher,
            self.config.n_one_interaction_multi,
            drug_sizes=self.config.multi_drug_sizes,
            severity_ratios=self.config.severity_ratios,
            min_pin_pair_ratio=self.config.min_pin_pair_ratio,
            max_entity_appearances=self.config.max_entity_appearances,
            max_attempts=self.config.max_attempts,
            rng=rng,
            pair_filter=None,
            distractor_filter=None,
            group_filter=None,
            exclude_group_keys=exclude_group_keys,
        )

        sampled_groups: list[SampledGroup] = []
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
