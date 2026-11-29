from __future__ import annotations

from dataclasses import replace

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages.chained_interaction import ChainedInteractionSampler
from evaluation_ddi_rag.stages.high_level import HighLevelSampler
from evaluation_ddi_rag.stages.mixed_complexity import MixedComplexitySampler
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.negative_interaction import NegativeInteractionSampler
from evaluation_ddi_rag.stages.one_interaction import OneInteractionSampler
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


def generate_sampled_groups(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    config: SamplingConfig | None = None,
    *,
    include_negatives: bool = False,
) -> list[SampledGroup]:
    """Run Stages 1 to 4 (plus Stage 5 negatives when configured) with shared deduplication.

    How cross-stage deduplication works:
        - `used_groups` stores `frozenset(e.rxcui for e in group.entities)` after each stage.
        - It is passed as `exclude_group_keys=used_groups` to the next stage's `.sample()`,
          ensuring no drug combination sampled in an earlier stage is repeated later.
        - When `include_negatives=True` or `config.total_negative > 0`, Stage 5
          (`NegativeInteractionSampler`) runs after Stage 4 using the same `used_groups` set.
    """
    cfg = config or SamplingConfig()
    used_groups: set[frozenset[str]] = set()
    all_groups: list[SampledGroup] = []

    positive_samplers = (
        OneInteractionSampler(ddi_fetcher, cfg),
        ChainedInteractionSampler(ddi_fetcher, cfg),
        MixedComplexitySampler(ddi_fetcher, surface_assigner, cfg),
        HighLevelSampler(ddi_fetcher, surface_assigner, cfg),
    )

    for sampler in positive_samplers:
        stage_groups = sampler.sample(exclude_group_keys=used_groups)
        for group in stage_groups:
            used_groups.add(frozenset(e.rxcui for e in group.entities))
        all_groups.extend(stage_groups)

    if include_negatives or cfg.total_negative > 0:
        if cfg.total_negative > 0:
            neg_cfg = cfg
        else:
            defaults = SamplingConfig.for_qa_benchmark(seed=cfg.seed)
            neg_cfg = replace(
                cfg,
                n_negative_hard_pair=defaults.n_negative_hard_pair,
                n_negative_hard_multi=defaults.n_negative_hard_multi,
                n_negative_two_hop=defaults.n_negative_two_hop,
                n_negative_out_of_corpus=defaults.n_negative_out_of_corpus,
            )
        neg_groups = NegativeInteractionSampler(
            ddi_fetcher, surface_assigner, neg_cfg
        ).sample(exclude_group_keys=used_groups)
        for group in neg_groups:
            used_groups.add(frozenset(e.rxcui for e in group.entities))
        all_groups.extend(neg_groups)

    return all_groups
