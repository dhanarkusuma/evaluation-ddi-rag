from __future__ import annotations

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.stages import (
    NegativeInteractionSampler,
    SamplingConfig,
    SurfaceAssigner,
    generate_sampled_groups,
)


def test_negative_sampler_zero_ddi_overlap_and_stratification(
    ddi_fetcher: DDIFetcher,
) -> None:
    surface_assigner = SurfaceAssigner(ddi_fetcher.buffer)
    # Config without negatives: produces 500 positive groups
    cfg_positive = SamplingConfig(seed=42)

    # 1. Generate positive groups first
    pos_groups = generate_sampled_groups(
        ddi_fetcher=ddi_fetcher,
        surface_assigner=surface_assigner,
        config=cfg_positive,
        include_negatives=False,
    )
    assert len(pos_groups) == 500
    used_positive_keys = {
        frozenset(e.rxcui for e in grp.entities) for grp in pos_groups
    }

    # 2. Sample negative groups
    cfg_qa = SamplingConfig.for_qa_benchmark(seed=42)
    sampler = NegativeInteractionSampler(
        ddi_fetcher=ddi_fetcher,
        surface_assigner=surface_assigner,
        config=cfg_qa,
    )
    neg_groups = sampler.sample(exclude_group_keys=used_positive_keys)

    assert len(neg_groups) == 100

    # Stratification counts:
    # hard_in_corpus: 40 pair + 20 negative_multi = 60
    # two_hop_adversarial: 20 pair
    # out_of_corpus: 20 pair
    hard_in_corpus = [g for g in neg_groups if g.negative_subtype == "hard_in_corpus"]
    two_hop = [g for g in neg_groups if g.negative_subtype == "two_hop_adversarial"]
    out_of_corpus = [g for g in neg_groups if g.negative_subtype == "out_of_corpus"]

    assert len(hard_in_corpus) == 60
    assert len(two_hop) == 20
    assert len(out_of_corpus) == 20

    hard_pairs = [g for g in hard_in_corpus if g.topology == "pair"]
    hard_multi = [g for g in hard_in_corpus if g.topology == "negative_multi"]
    assert len(hard_pairs) == 40
    assert len(hard_multi) == 20

    # Assert zero overlap with positive groups
    for g in neg_groups:
        neg_key = frozenset(e.rxcui for e in g.entities)
        assert neg_key not in used_positive_keys

    # Assert zero DDI overlap on all pairs inside negative groups via is_non_interacting_pair
    for g in neg_groups:
        assert len(g.interacting_pairs) == 0
        rxcuis = [e.rxcui for e in g.entities]
        n = len(rxcuis)
        for i in range(n):
            for j in range(i + 1, n):
                u, v = rxcuis[i], rxcuis[j]
                assert ddi_fetcher.is_non_interacting_pair(u, v), (
                    f"Found interacting pair ({u}, {v}) in negative group {g.base_group_id}"
                )

    # 50 / 50 Canonical vs. Brand/Alias/Product split across the 100 negative groups
    total_canonical = sum(
        1 for g in neg_groups if all(e.entity_type == "Canonical" for e in g.entities)
    )
    total_alias = sum(
        1 for g in neg_groups if any(e.entity_type in ("Brand", "Synonym", "Product") for e in g.entities)
    )
    assert total_canonical == 50
    assert total_alias == 50


def test_negative_sampler_seed_repeatability(ddi_fetcher: DDIFetcher) -> None:
    surface_assigner = SurfaceAssigner(ddi_fetcher.buffer)
    cfg_a = SamplingConfig.for_qa_benchmark(seed=42)
    cfg_b = SamplingConfig.for_qa_benchmark(seed=42)

    sampler_a = NegativeInteractionSampler(ddi_fetcher, surface_assigner, cfg_a)
    sampler_b = NegativeInteractionSampler(ddi_fetcher, surface_assigner, cfg_b)

    neg_a = sampler_a.sample()
    neg_b = sampler_b.sample()

    assert len(neg_a) == len(neg_b) == 100
    for g_a, g_b in zip(neg_a, neg_b, strict=True):
        assert g_a.base_group_id == g_b.base_group_id
        assert g_a.negative_subtype == g_b.negative_subtype
        assert g_a.topology == g_b.topology
        assert [e.rxcui for e in g_a.entities] == [e.rxcui for e in g_b.entities]
        assert [e.surface_form for e in g_a.entities] == [e.surface_form for e in g_b.entities]
