from __future__ import annotations

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages.chained_interaction import ChainedInteractionSampler
from evaluation_ddi_rag.stages.high_level import HighLevelSampler
from evaluation_ddi_rag.stages.mixed_complexity import MixedComplexitySampler
from evaluation_ddi_rag.stages.models import SampledGroup, SamplingConfig
from evaluation_ddi_rag.stages.one_interaction import OneInteractionSampler
from evaluation_ddi_rag.stages.surface_assigner import SurfaceAssigner


def generate_sampled_groups(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    config: SamplingConfig | None = None,
) -> list[SampledGroup]:
    """Run Stages 1 to 4 sequentially with shared cross-stage group deduplication.

    How cross-stage deduplication works:
        - `used_groups` stores `frozenset(e.rxcui for e in group.entities)` after each stage.
        - It is passed as `exclude_group_keys=used_groups` to the next stage's `.sample()`,
          ensuring no drug combination sampled in Stage 1 or 2 is ever repeated in Stage 3 or 4.

    Args:
        ddi_fetcher: Stage 2 DDI lookup engine (used by all 4 stages).
        surface_assigner: Reference-concept surface assigner (used by Stages 3 and 4).
        config: Optional SamplingConfig controlling the deterministic seed and per-stage counts.

    Returns:
        Combined flat list of SampledGroup objects across Stages 1, 2, 3, and 4.
    """
    cfg = config or SamplingConfig()
    used_groups: set[frozenset[str]] = set()
    all_groups: list[SampledGroup] = []

    samplers = (
        OneInteractionSampler(ddi_fetcher, cfg),
        ChainedInteractionSampler(ddi_fetcher, cfg),
        MixedComplexitySampler(ddi_fetcher, surface_assigner, cfg),
        HighLevelSampler(ddi_fetcher, surface_assigner, cfg),
    )

    for sampler in samplers:
        stage_groups = sampler.sample(exclude_group_keys=used_groups)
        for group in stage_groups:
            used_groups.add(frozenset(e.rxcui for e in group.entities))
        all_groups.extend(stage_groups)

    return all_groups
