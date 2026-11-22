from __future__ import annotations

from collections.abc import Set as AbstractSet

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages._topology import (
    build_canonical_entity,
    derive_stage_rng,
    sample_chains,
)
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig


class ChainedInteractionSampler:
    """Stage 2: Sample N = 3 open-chain and closed-triangle interaction groups (Canonical)."""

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
        """Execute deterministic sampling of chained interaction groups (N = 3)."""
        rng = derive_stage_rng(self.config.seed, "chained_interaction")

        raw_chained = sample_chains(
            self.ddi_fetcher,
            n_open=self.config.n_chained_open,
            n_triangle=self.config.n_chained_triangle,
            rng=rng,
            exclude_group_keys=exclude_group_keys,
        )

        sampled_groups: list[SampledGroup] = []
        for idx, raw in enumerate(raw_chained, 1):
            entities = tuple(
                sorted(
                    [build_canonical_entity(self.ddi_fetcher, x) for x in raw.rxcuis],
                    key=lambda e: e.canonical_name,
                )
            )
            sampled_groups.append(
                SampledGroup(
                    base_group_id=f"chain_{idx:04d}",
                    sampling_type="chained_interaction",
                    topology=raw.topology,
                    entities=entities,
                    interacting_pairs=raw.interacting_pairs,
                    non_interacting_pairs=raw.non_interacting_pairs,
                )
            )

        return sampled_groups
