from __future__ import annotations

import ast
import inspect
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
    generate_sampled_groups,
)


@pytest.fixture(scope="session")
def surface_assigner(knowledge_buffer: KnowledgeBuffer) -> SurfaceAssigner:
    return SurfaceAssigner(knowledge_buffer)


def test_surface_assigner_simplified_api(
    surface_assigner: SurfaceAssigner, knowledge_buffer: KnowledgeBuffer
) -> None:
    """Verify SurfaceAssigner restricts Brand/Product to single-ingredient and has no lexically_distinct."""
    for method_name in ("get_single_brands", "get_single_products", "get_synonyms"):
        sig = inspect.signature(getattr(surface_assigner, method_name))
        assert "lexically_distinct" not in sig.parameters

    assert not hasattr(surface_assigner, "can_support_high_level")
    assert not hasattr(surface_assigner, "assign_high_level")

    for rxcui in list(knowledge_buffer.ddi_loader.keys())[:100]:
        a, b = rxcui
        for cui in (a, b):
            brands = surface_assigner.get_single_brands(cui)
            for br in brands:
                assert knowledge_buffer.is_single_ingredient_brand(br)
            prods = surface_assigner.get_single_products(cui)
            for pr in prods:
                assert " / " not in pr


def test_sampling_config_minimal_fields() -> None:
    """Verify SamplingConfig contains only seed and stage counts (no ablation or internal knobs)."""
    cfg = SamplingConfig()
    assert cfg.seed == 42
    for removed_field in (
        "require_counterfactual_surface",
        "multi_drug_sizes",
        "n_mixed_chained_multi",
        "n_high_level_chained_multi",
        "severity_ratios",
        "min_pin_pair_ratio",
        "max_entity_appearances",
        "max_attempts",
    ):
        assert not hasattr(cfg, removed_field)


def test_stage1_one_interaction_sampling(ddi_fetcher: DDIFetcher) -> None:
    """Verify OneInteractionSampler produces N=2 pairs and N=3 pair+distractor groups across IN-IN, IN-PIN (explicit+inherited), and PIN-PIN."""
    config = SamplingConfig(
        seed=42,
        n_one_interaction=50,
        n_one_interaction_multi=25,
    )
    sampler = OneInteractionSampler(ddi_fetcher, config)
    groups = sampler.sample()

    assert len(groups) == 75
    pairs = [g for g in groups if g.topology == "pair"]
    multis = [g for g in groups if g.topology == "one_interaction_multi"]
    assert len(pairs) == 50
    assert len(multis) == 25

    severity_counts: dict[str, int] = {}
    pair_types: dict[str, int] = {"IN-IN": 0, "IN-PIN": 0, "PIN-PIN": 0}
    explicit_in_pin = 0
    inherited_in_pin = 0

    for g in groups:
        assert g.sampling_type == "one_interaction"
        n = len(g.entities)
        assert n in (2, 3)

        for e in g.entities:
            assert e.entity_type == "Canonical"
            assert e.surface_form == e.canonical_name

        roots = {ddi_fetcher.root_in(e.rxcui) for e in g.entities}
        assert len(roots) == n

        assert len(g.interacting_pairs) == 1
        pair = g.interacting_pairs[0]
        assert len(ddi_fetcher.get_ddi(pair[0], pair[1])) > 0
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs) == n * (n - 1) // 2
        )

        for a, b in g.non_interacting_pairs:
            assert ddi_fetcher.is_non_interacting_pair(a, b)

    for g in pairs:
        assert len(g.entities) == 2
        pair = g.interacting_pairs[0]
        facts = ddi_fetcher.get_ddi(pair[0], pair[1])
        sev = facts[0].severity
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

        ptype = ddi_fetcher.get_pair_type(pair[0], pair[1])
        pair_types[ptype] += 1
        if ptype == "IN-PIN":
            if pair in ddi_fetcher.buffer.ddi_loader:
                explicit_in_pin += 1
            else:
                inherited_in_pin += 1

    for g in multis:
        assert len(g.entities) == 3
        assert len(g.non_interacting_pairs) == 2

    # Severity stratification: Major (18), Moderate (18), Minor (7), Unknown (7)
    assert severity_counts == {"Major": 18, "Moderate": 18, "Minor": 7, "Unknown": 7}

    # Pair-type distribution: IN-IN, explicit IN-PIN, inherited IN-PIN, and PIN-PIN all represented
    assert pair_types["IN-IN"] > 0
    assert pair_types["IN-PIN"] >= 4
    assert explicit_in_pin >= 2
    assert inherited_in_pin >= 2
    assert pair_types["PIN-PIN"] >= 1


def test_stage2_chained_interaction_sampling(ddi_fetcher: DDIFetcher) -> None:
    """Verify ChainedInteractionSampler samples N = 3 open chains and triangles."""
    config = SamplingConfig(
        seed=42,
        n_chained_open=25,
        n_chained_triangle=25,
    )
    sampler = ChainedInteractionSampler(ddi_fetcher, config)
    groups = sampler.sample()

    assert len(groups) == 50
    open_chains = [g for g in groups if g.topology == "open_chain"]
    triangles = [g for g in groups if g.topology == "triangle"]
    assert len(open_chains) == 25
    assert len(triangles) == 25

    for g in groups:
        assert g.sampling_type == "chained_interaction"
        assert len(g.entities) == 3
        for e in g.entities:
            assert e.entity_type == "Canonical"
            assert e.surface_form == e.canonical_name

        roots = {ddi_fetcher.root_in(e.rxcui) for e in g.entities}
        assert len(roots) == 3
        assert len(g.interacting_pairs) + len(g.non_interacting_pairs) == 3

        for a, b in g.interacting_pairs:
            assert len(ddi_fetcher.get_ddi(a, b)) > 0
        for a, b in g.non_interacting_pairs:
            assert ddi_fetcher.is_non_interacting_pair(a, b)

    for g in open_chains:
        assert len(g.interacting_pairs) == 2
        assert len(g.non_interacting_pairs) == 1

    for g in triangles:
        assert len(g.interacting_pairs) == 3
        assert len(g.non_interacting_pairs) == 0


def test_stage3_mixed_complexity_sampling(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify MixedComplexitySampler samples N = 2 and N = 3 with 1 Canonical + (N-1) Alias."""
    config = SamplingConfig(
        seed=42,
        n_mixed_pairs=20,
        n_mixed_one_interaction_multi=10,
        n_mixed_open=10,
        n_mixed_triangle=10,
    )
    sampler = MixedComplexitySampler(ddi_fetcher, surface_assigner, config)
    groups = sampler.sample()

    assert len(groups) == 50
    assert len([g for g in groups if g.topology == "pair"]) == 20
    assert len([g for g in groups if g.topology == "one_interaction_multi"]) == 10
    assert len([g for g in groups if g.topology == "open_chain"]) == 10
    assert len([g for g in groups if g.topology == "triangle"]) == 10

    for g in groups:
        assert g.sampling_type == "mixed_complexity"
        n = len(g.entities)
        assert n in (2, 3)
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs) == n * (n - 1) // 2
        )

        entity_types = [e.entity_type for e in g.entities]
        assert entity_types.count("Canonical") == 1
        assert "PreciseIngredient" not in entity_types

        for e in g.entities:
            if e.entity_type == "Brand":
                assert knowledge_buffer.is_single_ingredient_brand(e.surface_form)
            elif e.entity_type == "Product":
                assert " / " not in e.surface_form
            if not surface_assigner.has_alias(e.rxcui):
                assert e.entity_type == "Canonical"


def test_stage4_high_level_sampling(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify HighLevelSampler samples N = 2 and N = 3 with 100% Alias surface forms."""
    config = SamplingConfig(
        seed=42,
        n_high_level_pairs=20,
        n_high_level_one_interaction_multi=10,
        n_high_level_open=10,
        n_high_level_triangle=10,
    )
    sampler = HighLevelSampler(ddi_fetcher, surface_assigner, config)
    groups = sampler.sample()

    assert len(groups) == 50
    assert len([g for g in groups if g.topology == "pair"]) == 20
    assert len([g for g in groups if g.topology == "one_interaction_multi"]) == 10
    assert len([g for g in groups if g.topology == "open_chain"]) == 10
    assert len([g for g in groups if g.topology == "triangle"]) == 10

    for g in groups:
        assert g.sampling_type == "high_level_full_brand_alias"
        n = len(g.entities)
        assert n in (2, 3)
        assert (
            len(g.interacting_pairs) + len(g.non_interacting_pairs) == n * (n - 1) // 2
        )

        entity_types = [e.entity_type for e in g.entities]
        assert "Canonical" not in entity_types
        assert "PreciseIngredient" not in entity_types

        for e in g.entities:
            if e.entity_type == "Brand":
                assert knowledge_buffer.is_single_ingredient_brand(e.surface_form)
            elif e.entity_type == "Product":
                assert " / " not in e.surface_form


def test_pipeline_deduplication_and_determinism(
    ddi_fetcher: DDIFetcher,
    surface_assigner: SurfaceAssigner,
) -> None:
    """Verify generate_sampled_groups runs Stages 1-4 deterministically with zero duplicate drug sets."""
    config = SamplingConfig(
        seed=123,
        n_one_interaction=15,
        n_one_interaction_multi=10,
        n_chained_open=10,
        n_chained_triangle=10,
        n_mixed_pairs=15,
        n_mixed_one_interaction_multi=10,
        n_mixed_open=5,
        n_mixed_triangle=5,
        n_high_level_pairs=15,
        n_high_level_one_interaction_multi=10,
        n_high_level_open=5,
        n_high_level_triangle=5,
    )

    run_a = generate_sampled_groups(ddi_fetcher, surface_assigner, config)
    run_b = generate_sampled_groups(ddi_fetcher, surface_assigner, config)

    assert len(run_a) == 115
    assert run_a == run_b

    all_keys = [frozenset(e.rxcui for e in g.entities) for g in run_a]
    assert len(all_keys) == len(set(all_keys))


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
    )
    groups = OneInteractionSampler(ddi_fetcher, config).sample()
    assert len(groups) == 2

    d_pair = groups[0].to_dict()
    assert d_pair["base_group_id"] == "pair_0001"
    assert d_pair["sampling_type"] == "one_interaction"
    assert d_pair["topology"] == "pair"
    assert len(d_pair["entities"]) == 2
    assert len(d_pair["interacting_pairs"]) == 1
    assert len(d_pair["non_interacting_pairs"]) == 0

    d_multi = groups[1].to_dict()
    assert d_multi["base_group_id"] == "pair_0002"
    assert d_multi["sampling_type"] == "one_interaction"
    assert d_multi["topology"] == "one_interaction_multi"
    assert len(d_multi["entities"]) == 3
    assert len(d_multi["interacting_pairs"]) == 1
    assert len(d_multi["non_interacting_pairs"]) == 2
