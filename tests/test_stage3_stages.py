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

    prods = surface_assigner.get_single_products("7646", lexically_distinct=True)
    for p in prods:
        assert cname not in p.lower()


def test_sampling_config_validation() -> None:
    """Verify SamplingConfig enforces integer > 2 constraints and chained_multi requirements."""
    # Disallow sizes <= 2
    with pytest.raises(ValueError, match="strictly > 2"):
        SamplingConfig(multi_drug_sizes=(2, 3))

    with pytest.raises(ValueError, match="strictly > 2"):
        SamplingConfig(multi_drug_sizes=())

    # Disallow chained_multi > 0 when no size >= 4 is configured
    with pytest.raises(ValueError, match="require at least one size >= 4"):
        SamplingConfig(
            multi_drug_sizes=(3,),
            n_mixed_chained_multi=5,
            n_high_level_chained_multi=0,
        )

    with pytest.raises(ValueError, match="require at least one size >= 4"):
        SamplingConfig(
            multi_drug_sizes=(3,),
            n_mixed_chained_multi=0,
            n_high_level_chained_multi=5,
        )

    # Valid config
    cfg = SamplingConfig(
        multi_drug_sizes=(3, 4, 5),
        n_mixed_chained_multi=5,
        n_high_level_chained_multi=5,
    )
    assert cfg.multi_drug_sizes == (3, 4, 5)


def test_stage1_one_interaction_sampling(ddi_fetcher: DDIFetcher) -> None:
    """Verify OneInteractionSampler produces stratified, appearance-capped, canonical pairs and multi-drug groups."""
    config = SamplingConfig(
        seed=42,
        n_one_interaction=50,
        n_one_interaction_multi=25,
        multi_drug_sizes=(3, 4),
    )
    # Stage 1 decoupled: takes ONLY ddi_fetcher and config
    sampler = OneInteractionSampler(ddi_fetcher, config)
    groups = sampler.sample()

    assert len(groups) == 75

    pairs = [g for g in groups if g.topology == "pair"]
    multis = [g for g in groups if g.topology == "one_interaction_multi"]

    assert len(pairs) == 50
    assert len(multis) == 25

    seen_pairs: set[tuple[str, str]] = set()
    entity_counts: dict[str, int] = {}
    severity_counts: dict[str, int] = {}
    pin_pair_count = 0

    for g in groups:
        assert g.sampling_type == "one_interaction"
        n = len(g.entities)

        # All entities must be Canonical
        for e in g.entities:
            assert e.entity_type == "Canonical"
            assert e.surface_form == e.canonical_name
            entity_counts[e.rxcui] = entity_counts.get(e.rxcui, 0) + 1

        # Distinct root IN invariant
        roots = {ddi_fetcher.root_in(e.rxcui) for e in g.entities}
        assert len(roots) == n

        # Exactly 1 interacting pair
        assert len(g.interacting_pairs) == 1
        pair = g.interacting_pairs[0]
        assert len(ddi_fetcher.get_ddi(pair[0], pair[1])) > 0

        # Partition invariant: len(interacting) + len(non_interacting) == N*(N-1)//2
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs) == n * (n - 1) // 2
        )

        # Non-interacting pairs must be verified outside Exclusion Zone
        for a, b in g.non_interacting_pairs:
            assert ddi_fetcher.is_non_interacting_pair(a, b)

    for g in pairs:
        assert len(g.entities) == 2
        assert len(g.non_interacting_pairs) == 0
        pair = g.interacting_pairs[0]
        assert pair not in seen_pairs
        seen_pairs.add(pair)

        facts = ddi_fetcher.get_ddi(pair[0], pair[1])
        sev = facts[0].severity
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

        if ddi_fetcher.get_pair_type(pair[0], pair[1]) != "IN-IN":
            pin_pair_count += 1

    for g in multis:
        assert len(g.entities) in config.multi_drug_sizes
        assert (
            len(g.non_interacting_pairs)
            == len(g.entities) * (len(g.entities) - 1) // 2 - 1
        )

    # Check quotas: Major (18), Moderate (18), Minor (7), Unknown (7) summing to 50
    assert severity_counts.get("Major", 0) == 18
    assert severity_counts.get("Moderate", 0) == 18
    assert severity_counts.get("Minor", 0) == 7
    assert severity_counts.get("Unknown", 0) == 7

    # Check PIN pair ratio >= min_pin_pair_ratio (15% of 50 = 8)
    assert pin_pair_count >= 8

    # Check entity appearances cap
    for count in entity_counts.values():
        assert count <= config.max_entity_appearances


def test_stage2_chained_interaction_sampling(ddi_fetcher: DDIFetcher) -> None:
    """Verify ChainedInteractionSampler samples N = 3 open chains and triangles with zero chained_multi."""
    config = SamplingConfig(
        seed=42,
        n_chained_open=25,
        n_chained_triangle=25,
    )
    # Stage 2 decoupled: takes ONLY ddi_fetcher and config
    sampler = ChainedInteractionSampler(ddi_fetcher, config)
    groups = sampler.sample()

    assert len(groups) == 50

    open_chains = [g for g in groups if g.topology == "open_chain"]
    triangles = [g for g in groups if g.topology == "triangle"]
    chained_multi = [g for g in groups if g.topology == "chained_multi"]

    assert len(open_chains) == 25
    assert len(triangles) == 25
    # Strict invariant: Stage 2 has NO chained_multi
    assert len(chained_multi) == 0

    entity_counts: dict[str, int] = {}
    for g in groups:
        assert g.sampling_type == "chained_interaction"
        assert len(g.entities) == 3

        for e in g.entities:
            assert e.entity_type == "Canonical"
            assert e.surface_form == e.canonical_name
            entity_counts[e.rxcui] = entity_counts.get(e.rxcui, 0) + 1

        # Distinct root IN invariant
        roots = {ddi_fetcher.root_in(e.rxcui) for e in g.entities}
        assert len(roots) == 3

        # Partition invariant
        assert len(g.interacting_pairs) + len(g.non_interacting_pairs) == 3

        # Interacting pairs
        for a, b in g.interacting_pairs:
            assert len(ddi_fetcher.get_ddi(a, b)) > 0

        # Non-interacting pairs
        for a, b in g.non_interacting_pairs:
            assert ddi_fetcher.is_non_interacting_pair(a, b)

    for g in open_chains:
        assert len(g.interacting_pairs) == 2
        assert len(g.non_interacting_pairs) == 1

    for g in triangles:
        assert len(g.interacting_pairs) == 3
        assert len(g.non_interacting_pairs) == 0

    for count in entity_counts.values():
        assert count <= config.max_entity_appearances


def test_stage3_mixed_complexity_sampling(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify MixedComplexitySampler independently samples N = 2 and N > 2 with 1 Canonical and zero PreciseIngredient."""
    config = SamplingConfig(
        seed=42,
        n_mixed_pairs=20,
        n_mixed_one_interaction_multi=10,
        n_mixed_open=10,
        n_mixed_triangle=10,
        n_mixed_chained_multi=5,
        multi_drug_sizes=(3, 4),
    )
    sampler = MixedComplexitySampler(ddi_fetcher, surface_assigner, config)
    groups = sampler.sample()

    assert len(groups) == 55

    pairs = [g for g in groups if g.topology == "pair"]
    multis = [g for g in groups if g.topology == "one_interaction_multi"]
    opens = [g for g in groups if g.topology == "open_chain"]
    triangles = [g for g in groups if g.topology == "triangle"]
    chained_multis = [g for g in groups if g.topology == "chained_multi"]

    assert len(pairs) == 20
    assert len(multis) == 10
    assert len(opens) == 10
    assert len(triangles) == 10
    assert len(chained_multis) == 5

    for g in groups:
        assert g.sampling_type == "mixed_complexity"
        n = len(g.entities)

        # Partition invariant
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs) == n * (n - 1) // 2
        )

        entity_types = [e.entity_type for e in g.entities]
        # Invariant: EXACTLY 1 Canonical AND N-1 non-canonical Phase-1 forms
        assert entity_types.count("Canonical") == 1
        non_canon = [t for t in entity_types if t != "Canonical"]
        assert len(non_canon) == n - 1

        # Phase 1 constraint: ZERO PreciseIngredient
        assert "PreciseIngredient" not in entity_types

        # Single-ingredient brand and single-substance product invariants
        for e in g.entities:
            if e.entity_type == "Brand":
                assert knowledge_buffer.is_single_ingredient_brand(e.surface_form)
            elif e.entity_type == "Product":
                assert " / " not in e.surface_form

        # Smart canonical slot pinning verification:
        # If any substance lacked mixed non-canonical support, it must have received Canonical
        for e in g.entities:
            if not surface_assigner.can_support_mixed_non_canonical(e.rxcui):
                assert e.entity_type == "Canonical"


def test_stage4_high_level_sampling(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify HighLevelSampler independently samples N = 2 and N > 2 with 100% lexically distinct surface forms."""
    config = SamplingConfig(
        seed=42,
        n_high_level_pairs=20,
        n_high_level_one_interaction_multi=10,
        n_high_level_open=10,
        n_high_level_triangle=10,
        n_high_level_chained_multi=5,
        multi_drug_sizes=(3, 4),
        require_counterfactual_surface=True,
    )
    sampler = HighLevelSampler(ddi_fetcher, surface_assigner, config)
    groups = sampler.sample()

    assert len(groups) == 55

    pairs = [g for g in groups if g.topology == "pair"]
    multis = [g for g in groups if g.topology == "one_interaction_multi"]
    opens = [g for g in groups if g.topology == "open_chain"]
    triangles = [g for g in groups if g.topology == "triangle"]
    chained_multis = [g for g in groups if g.topology == "chained_multi"]

    assert len(pairs) == 20
    assert len(multis) == 10
    assert len(opens) == 10
    assert len(triangles) == 10
    assert len(chained_multis) == 5

    for g in groups:
        assert g.sampling_type == "high_level_full_brand_alias"
        n = len(g.entities)

        # Partition invariant
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs) == n * (n - 1) // 2
        )

        entity_types = [e.entity_type for e in g.entities]
        # Zero Canonical and zero PreciseIngredient
        assert "Canonical" not in entity_types
        assert "PreciseIngredient" not in entity_types

        # Strict lexical non-overlap for 100% of entities
        for e in g.entities:
            assert e.canonical_name.lower() not in e.surface_form.lower()
            if e.entity_type == "Brand":
                assert knowledge_buffer.is_single_ingredient_brand(e.surface_form)
            elif e.entity_type == "Product":
                assert " / " not in e.surface_form

    # Test fallback mode when require_counterfactual_surface=False
    fallback_config = SamplingConfig(
        seed=42,
        n_high_level_pairs=10,
        n_high_level_one_interaction_multi=0,
        n_high_level_open=0,
        n_high_level_triangle=0,
        n_high_level_chained_multi=0,
        require_counterfactual_surface=False,
    )
    fallback_groups = HighLevelSampler(
        ddi_fetcher, surface_assigner, fallback_config
    ).sample()
    assert len(fallback_groups) == 10
    for g in fallback_groups:
        entity_types = [e.entity_type for e in g.entities]
        assert "Canonical" not in entity_types
        assert "PreciseIngredient" not in entity_types


def test_exclude_group_keys_pipeline(
    ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner
) -> None:
    """Verify that passing exclude_group_keys guarantees no duplicate substance combinations across stages."""
    config = SamplingConfig(
        seed=42,
        n_one_interaction=10,
        n_one_interaction_multi=5,
        n_mixed_pairs=10,
        n_mixed_one_interaction_multi=5,
        n_mixed_open=0,
        n_mixed_triangle=0,
        n_mixed_chained_multi=0,
    )
    s1_groups = OneInteractionSampler(ddi_fetcher, config).sample()
    s1_keys = {frozenset(e.rxcui for e in g.entities) for g in s1_groups}

    s3_groups = MixedComplexitySampler(ddi_fetcher, surface_assigner, config).sample(
        exclude_group_keys=s1_keys
    )
    s3_keys = {frozenset(e.rxcui for e in g.entities) for g in s3_groups}

    assert s1_keys.isdisjoint(s3_keys)


def test_determinism_across_stages(
    ddi_fetcher: DDIFetcher, surface_assigner: SurfaceAssigner
) -> None:
    """Verify running sampling pipeline twice with identical seed produces identical outputs."""
    config = SamplingConfig(
        seed=123,
        n_one_interaction=10,
        n_one_interaction_multi=5,
        n_chained_open=5,
        n_chained_triangle=5,
        n_mixed_pairs=10,
        n_mixed_one_interaction_multi=5,
        n_mixed_open=5,
        n_mixed_triangle=5,
        n_mixed_chained_multi=3,
        n_high_level_pairs=10,
        n_high_level_one_interaction_multi=5,
        n_high_level_open=5,
        n_high_level_triangle=5,
        n_high_level_chained_multi=3,
        multi_drug_sizes=(3, 4),
    )

    s1_a = OneInteractionSampler(ddi_fetcher, config).sample()
    s2_a = ChainedInteractionSampler(ddi_fetcher, config).sample()
    s3_a = MixedComplexitySampler(ddi_fetcher, surface_assigner, config).sample()
    s4_a = HighLevelSampler(ddi_fetcher, surface_assigner, config).sample()

    s1_b = OneInteractionSampler(ddi_fetcher, config).sample()
    s2_b = ChainedInteractionSampler(ddi_fetcher, config).sample()
    s3_b = MixedComplexitySampler(ddi_fetcher, surface_assigner, config).sample()
    s4_b = HighLevelSampler(ddi_fetcher, surface_assigner, config).sample()

    assert s1_a == s1_b
    assert s2_a == s2_b
    assert s3_a == s3_b
    assert s4_a == s4_b


def test_zero_precise_ref_concept_in_stages() -> None:
    """Verify that precise_ref_concept is NOT referenced anywhere in src/evaluation_ddi_rag/stages/."""
    stages_dir = pathlib.Path("src/evaluation_ddi_rag/stages")
    for py_file in stages_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "precise_ref_concept" not in content, (
            f"Found precise_ref_concept in {py_file}!"
        )


def test_decoupled_static_boundaries() -> None:
    """Verify that stage 1, stage 2, and _topology have ZERO imports/references to SurfaceAssigner or REF concepts."""
    import ast

    stages_dir = pathlib.Path("src/evaluation_ddi_rag/stages")
    decoupled_files = [
        stages_dir / "one_interaction.py",
        stages_dir / "chained_interaction.py",
        stages_dir / "_topology.py",
    ]
    forbidden_tokens = [
        "SurfaceAssigner",
        "surface_assigner",
        "brand_ref_concept",
        "product_ref_concept",
        "synonym_ref_concept",
        "precise_ref_concept",
    ]

    for fpath in decoupled_files:
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for token in forbidden_tokens:
                        assert token not in alias.name, (
                            f"Forbidden import '{token}' found in {fpath}!"
                        )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for token in forbidden_tokens:
                    assert token not in module, (
                        f"Forbidden import from '{token}' in {fpath}!"
                    )
                for alias in node.names:
                    for token in forbidden_tokens:
                        assert token not in alias.name, (
                            f"Forbidden import '{token}' found in {fpath}!"
                        )
            elif isinstance(node, ast.Attribute):
                for token in forbidden_tokens:
                    assert token != node.attr, (
                        f"Forbidden attribute access '{token}' in {fpath}!"
                    )


def test_sampled_group_to_dict(ddi_fetcher: DDIFetcher) -> None:
    """Verify SampledGroup.to_dict serialization across topologies."""
    config = SamplingConfig(
        seed=42,
        n_one_interaction=1,
        n_one_interaction_multi=1,
        n_mixed_chained_multi=0,
        n_high_level_chained_multi=0,
        multi_drug_sizes=(3,),
    )
    groups = OneInteractionSampler(ddi_fetcher, config).sample()
    assert len(groups) == 2

    # Pair serialization
    d_pair = groups[0].to_dict()
    assert d_pair["base_group_id"] == "pair_0001"
    assert d_pair["sampling_type"] == "one_interaction"
    assert d_pair["topology"] == "pair"
    assert len(d_pair["entities"]) == 2
    assert len(d_pair["interacting_pairs"]) == 1
    assert len(d_pair["non_interacting_pairs"]) == 0

    # Multi serialization
    d_multi = groups[1].to_dict()
    assert d_multi["base_group_id"] == "pair_0002"
    assert d_multi["sampling_type"] == "one_interaction"
    assert d_multi["topology"] == "one_interaction_multi"
    assert len(d_multi["entities"]) == 3
    assert len(d_multi["interacting_pairs"]) == 1
    assert len(d_multi["non_interacting_pairs"]) == 2
