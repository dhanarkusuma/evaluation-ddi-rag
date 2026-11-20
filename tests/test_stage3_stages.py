from __future__ import annotations

import pathlib
import pytest
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.stages import (
    ChainedInteractionSampler,
    HighLevelSampler,
    MixedComplexitySampler,
    OneInteractionSampler,
    SampledGroup,
    SamplingConfig,
    SurfaceAssigner,
)


@pytest.fixture(scope="session")
def surface_assigner(knowledge_buffer: KnowledgeBuffer) -> SurfaceAssigner:
    return SurfaceAssigner(knowledge_buffer)


def test_surface_assigner_single_ingredient_guards(
    surface_assigner: SurfaceAssigner, knowledge_buffer: KnowledgeBuffer
) -> None:
    """Verify SurfaceAssigner restricts Brand to single-ingredient brands and Product to single-substance."""
    # Test across all DDI participants
    for rxcui in list(knowledge_buffer.ddi_loader.keys())[:100]:
        a, b = rxcui
        for cui in (a, b):
            brands = surface_assigner.get_single_brands(cui)
            for br in brands:
                assert knowledge_buffer.is_single_ingredient_brand(br)
            prods = surface_assigner.get_single_products(cui)
            for pr in prods:
                assert " / " not in pr


def test_surface_assigner_lexical_distinctness(
    surface_assigner: SurfaceAssigner,
) -> None:
    """Verify SurfaceAssigner lexically_distinct filters out canonical name substrings."""
    # Omeprazole (7646)
    cname = surface_assigner.canonical_name("7646").lower()
    brands = surface_assigner.get_single_brands("7646", lexically_distinct=True)
    for b in brands:
        assert cname not in b.lower()

    syns = surface_assigner.get_synonyms("7646", lexically_distinct=True)
    for s in syns:
        assert cname not in s.lower()

    prods = surface_assigner.get_single_products(
        "7646", lexically_distinct=True
    )
    for p in prods:
        assert cname not in p.lower()


def test_stage1_one_interaction_sampling(
    ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner
) -> None:
    """Verify OneInteractionSampler produces stratified, appearance-capped, canonical pairs."""
    config = SamplingConfig(seed=42, n_one_interaction=100)
    sampler = OneInteractionSampler(ddi_fetcher, surface_assigner, config)
    groups = sampler.sample()

    assert len(groups) == 100
    seen_pairs: set[tuple[str, str]] = set()
    severity_counts: dict[str, int] = {}
    pin_pair_count = 0
    entity_counts: dict[str, int] = {}

    for g in groups:
        assert g.sampling_type == "one_interaction"
        assert g.topology == "pair"
        assert len(g.entities) == 2
        assert len(g.interacting_pairs) == 1
        assert len(g.non_interacting_pairs) == 0

        # All entities must be Canonical
        for e in g.entities:
            assert e.entity_type == "Canonical"
            assert e.surface_form == e.canonical_name
            entity_counts[e.rxcui] = entity_counts.get(e.rxcui, 0) + 1

        pair = g.interacting_pairs[0]
        assert pair not in seen_pairs
        seen_pairs.add(pair)

        # Must have interaction in DDInter
        facts = ddi_fetcher.get_ddi(pair[0], pair[1])
        assert len(facts) > 0
        sev = facts[0].severity
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

        if ddi_fetcher.get_pair_type(pair[0], pair[1]) != "IN-IN":
            pin_pair_count += 1

    # Check quotas: Major (35), Moderate (35), Minor (15), Unknown (15)
    assert severity_counts.get("Major", 0) == 35
    assert severity_counts.get("Moderate", 0) == 35
    assert severity_counts.get("Minor", 0) == 15
    assert severity_counts.get("Unknown", 0) == 15

    # Check PIN pair ratio >= min_pin_pair_ratio (15%)
    assert pin_pair_count >= 15

    # Check entity appearances cap
    for rxcui, count in entity_counts.items():
        assert count <= config.max_entity_appearances


def test_stage2_chained_interaction_sampling(
    ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner
) -> None:
    """Verify ChainedInteractionSampler enforces partition invariants, zero Exclusion Zone leakage, and distinct root INs."""
    config = SamplingConfig(
        seed=42, n_chained_open=30, n_chained_triangle=30, n_chained_4=10
    )
    sampler = ChainedInteractionSampler(ddi_fetcher, surface_assigner, config)
    groups = sampler.sample()

    assert len(groups) == 70  # 30 open + 30 triangle + 10 chain_4

    open_chains = [g for g in groups if g.topology == "open_chain"]
    triangles = [g for g in groups if g.topology == "triangle"]
    chains_4 = [g for g in groups if g.topology == "chain_4"]

    assert len(open_chains) == 30
    assert len(triangles) == 30
    assert len(chains_4) == 10

    for g in groups:
        assert g.sampling_type == "chained_interaction"
        # All entities must be Canonical
        for e in g.entities:
            assert e.entity_type == "Canonical"

        n = len(g.entities)
        # Partition invariant: len(interacting) + len(non_interacting) == N*(N-1)//2
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs)
            == n * (n - 1) // 2
        )

        # Distinct root IN invariant
        roots = {ddi_fetcher.root_in(e.rxcui) for e in g.entities}
        assert len(roots) == n

        # Check interacting pairs
        for a, b in g.interacting_pairs:
            assert len(ddi_fetcher.get_ddi(a, b)) > 0

        # Check non-interacting pairs: strictly non-interacting (never in Exclusion Zone)
        for a, b in g.non_interacting_pairs:
            assert ddi_fetcher.is_non_interacting_pair(a, b)

    for g in open_chains:
        assert len(g.interacting_pairs) == 2
        assert len(g.non_interacting_pairs) == 1

    for g in triangles:
        assert len(g.interacting_pairs) == 3
        assert len(g.non_interacting_pairs) == 0


def test_stage3_mixed_complexity_mirroring(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify MixedComplexitySampler counterfactually mirrors base groups with zero PreciseIngredient."""
    config = SamplingConfig(seed=42, n_one_interaction=20, n_chained_open=10)
    stage1_groups = OneInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    stage2_groups = ChainedInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    base_groups = stage1_groups + stage2_groups

    mixed_sampler = MixedComplexitySampler(surface_assigner, config)
    mixed_groups = mixed_sampler.sample(base_groups)

    assert len(mixed_groups) == len(base_groups)

    for base, mixed in zip(base_groups, mixed_groups):
        # Exact mirroring of IDs, topology, and ground-truth pairs
        assert mixed.base_group_id == base.base_group_id
        assert mixed.topology == base.topology
        assert mixed.interacting_pairs == base.interacting_pairs
        assert mixed.non_interacting_pairs == base.non_interacting_pairs
        assert mixed.sampling_type == "mixed_complexity"

        entity_types = [e.entity_type for e in mixed.entities]
        # Invariant: At least 1 Canonical AND at least 1 non-canonical form
        assert "Canonical" in entity_types
        non_canon = [t for t in entity_types if t != "Canonical"]
        assert len(non_canon) >= 1

        # Phase 1 constraint: ZERO PreciseIngredient
        assert "PreciseIngredient" not in entity_types

        for e in mixed.entities:
            if e.entity_type == "Brand":
                assert knowledge_buffer.is_single_ingredient_brand(
                    e.surface_form
                )
            elif e.entity_type == "Product":
                assert " / " not in e.surface_form


def test_stage4_high_level_mirroring(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify HighLevelSampler counterfactually mirrors base groups with 100% lexically distinct surface forms."""
    config = SamplingConfig(seed=42, n_one_interaction=20, n_chained_open=10)
    stage1_groups = OneInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    stage2_groups = ChainedInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    base_groups = stage1_groups + stage2_groups

    high_sampler = HighLevelSampler(surface_assigner, config)
    high_groups = high_sampler.sample(base_groups)

    assert len(high_groups) == len(base_groups)

    for base, high in zip(base_groups, high_groups):
        assert high.base_group_id == base.base_group_id
        assert high.topology == base.topology
        assert high.interacting_pairs == base.interacting_pairs
        assert high.non_interacting_pairs == base.non_interacting_pairs
        assert high.sampling_type == "high_level_full_brand_alias"

        entity_types = [e.entity_type for e in high.entities]
        # Zero Canonical and zero PreciseIngredient
        assert "Canonical" not in entity_types
        assert "PreciseIngredient" not in entity_types

        # Strict lexical non-overlap for 100% of entities
        for e in high.entities:
            assert e.canonical_name.lower() not in e.surface_form.lower()
            if e.entity_type == "Brand":
                assert knowledge_buffer.is_single_ingredient_brand(
                    e.surface_form
                )
            elif e.entity_type == "Product":
                assert " / " not in e.surface_form


def test_determinism_across_stages(
    ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner
) -> None:
    """Verify running sampling pipeline twice with identical seed produces identical outputs."""
    config = SamplingConfig(
        seed=123, n_one_interaction=20, n_chained_open=10, n_chained_triangle=10
    )

    s1_a = OneInteractionSampler(ddi_fetcher, surface_assigner, config).sample()
    s2_a = ChainedInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    base_a = s1_a + s2_a
    s3_a = MixedComplexitySampler(surface_assigner, config).sample(base_a)
    s4_a = HighLevelSampler(surface_assigner, config).sample(base_a)

    s1_b = OneInteractionSampler(ddi_fetcher, surface_assigner, config).sample()
    s2_b = ChainedInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    base_b = s1_b + s2_b
    s3_b = MixedComplexitySampler(surface_assigner, config).sample(base_b)
    s4_b = HighLevelSampler(surface_assigner, config).sample(base_b)

    assert s1_a == s1_b
    assert s2_a == s2_b
    assert s3_a == s3_b
    assert s4_a == s4_b


def test_zero_precise_ref_concept_in_stages() -> None:
    """Verify that precise_ref_concept is NOT referenced anywhere in src/evaluation_ddi_rag/stages/."""
    stages_dir = pathlib.Path("src/evaluation_ddi_rag/stages")
    for py_file in stages_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert (
            "precise_ref_concept" not in content
        ), f"Found precise_ref_concept in {py_file}!"


def test_sampled_group_to_dict(
    ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner
) -> None:
    """Verify SampledGroup.to_dict serialization."""
    config = SamplingConfig(seed=42, n_one_interaction=1)
    groups = OneInteractionSampler(
        ddi_fetcher, surface_assigner, config
    ).sample()
    d = groups[0].to_dict()
    assert d["base_group_id"] == "pair_0001"
    assert d["sampling_type"] == "one_interaction"
    assert d["topology"] == "pair"
    assert len(d["entities"]) == 2
    assert len(d["interacting_pairs"]) == 1
    assert len(d["non_interacting_pairs"]) == 0
