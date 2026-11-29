from __future__ import annotations

import random

from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import (
    ClinicalQueryBuilder,
    QAEnricher,
    build_clinical_query,
    format_entity_surface,
)
from evaluation_ddi_rag.stages.models import SampledGroup


def test_query_generator_clean_product_surface() -> None:
    # Verbose Product with brackets and dosage
    e1 = EvalEntity(
        canonical_name="ketotifen",
        rxcui="6135",
        surface_form="ketotifen 0.25 MG/ML Ophthalmic Solution [Zaditor]",
        entity_type="Product",
    )
    e2 = EvalEntity(
        canonical_name="aspirin",
        rxcui="1191",
        surface_form="aspirin",
        entity_type="Canonical",
    )

    clean_1 = format_entity_surface(e1)
    clean_2 = format_entity_surface(e2)

    assert clean_1 == '"ketotifen 0.25 MG/ML Ophthalmic Solution [Zaditor]"'
    assert clean_2 == "aspirin"

    query = build_clinical_query([e1, e2], "pair", rng=random.Random(42))
    assert '"ketotifen 0.25 MG/ML Ophthalmic Solution [Zaditor]"' in query
    assert "aspirin" in query


def test_query_generator_polarity_neutrality() -> None:
    e_a = EvalEntity("DrugA", "101", "DrugA", "Canonical")
    e_b = EvalEntity("DrugB", "102", "DrugB", "Canonical")
    e_c = EvalEntity("DrugC", "103", "DrugC", "Canonical")

    # Generate 100 queries for positive pair and 100 for negative pair with identical seed
    rng_pos = random.Random(12345)
    rng_neg = random.Random(12345)

    pos_queries = [
        build_clinical_query([e_a, e_b], "pair", rng=rng_pos)
        for _ in range(100)
    ]
    neg_queries = [
        build_clinical_query([e_a, e_b], "pair", rng=rng_neg)
        for _ in range(100)
    ]
    assert pos_queries == neg_queries

    # For 3-drug positive (e.g. triangle, open_chain) vs negative_multi
    rng_pos3 = random.Random(54321)
    rng_neg3 = random.Random(54321)

    pos3 = [
        build_clinical_query([e_a, e_b, e_c], "triangle", rng=rng_pos3)
        for _ in range(100)
    ]
    neg3 = [
        build_clinical_query([e_a, e_b, e_c], "negative_multi", rng=rng_neg3)
        for _ in range(100)
    ]
    assert pos3 == neg3


def test_qa_enricher_severity_and_categories_hydration(
    ddi_fetcher: DDIFetcher,
) -> None:
    enricher = QAEnricher(ddi_fetcher)

    # Pick an interacting pair from ddi_loader
    first_key = next(iter(ddi_fetcher.buffer.ddi_loader.keys()))
    rxcui_a, rxcui_b = first_key
    name_a = enricher._canonical_substance_name(rxcui_a, "Drug A")
    name_b = enricher._canonical_substance_name(rxcui_b, "Drug B")

    group = SampledGroup(
        base_group_id="test_hydrated_01",
        sampling_type="one_interaction",
        topology="pair",
        entities=(
            EvalEntity(name_a, rxcui_a, name_a, "Canonical"),
            EvalEntity(name_b, rxcui_b, name_b, "Canonical"),
        ),
        interacting_pairs=((rxcui_a, rxcui_b),),
        non_interacting_pairs=(),
    )

    item = enricher.enrich_group(group, query_id="q_test_01", user_query="Test query?")

    assert item.query_id == "q_test_01"
    assert not item.is_negative
    assert len(item.ground_truth_interactions) == 1

    gt = item.ground_truth_interactions[0]
    assert gt.severity in ("Major", "Moderate", "Minor", "Unknown")
    assert isinstance(gt.interaction_categories, tuple)
    assert len(gt.interaction_categories) > 0
    # No description field on GroundTruthInteraction
    assert not hasattr(gt, "description")
    assert not hasattr(gt, "mechanism")
    assert hasattr(gt, "facts")


def test_qa_enricher_pin_inheritance_resolution(
    ddi_fetcher: DDIFetcher,
) -> None:
    enricher = QAEnricher(ddi_fetcher)

    # Find an inherited IN-PIN pair in DDInter
    found = None
    for (a, b) in ddi_fetcher.buffer.ddi_loader:
        concept_a = ddi_fetcher.buffer.rxcui_to_substance_concept.get(a)
        if concept_a is not None and concept_a.tty == "IN":
            pins_a = ddi_fetcher.get_child_pins(a)
            for p in pins_a:
                if (p, b) not in ddi_fetcher.buffer.ddi_loader and (b, p) not in ddi_fetcher.buffer.ddi_loader:
                    found = (p, b, (a, b))
                    break
        if found is not None:
            break

    if found is not None:
        pin_a, in_b, resolved_parent = found
        name_pin = enricher._canonical_substance_name(pin_a, "Pin A")
        name_in = enricher._canonical_substance_name(in_b, "In B")

        group = SampledGroup(
            base_group_id="test_inherited_pin",
            sampling_type="mixed_complexity",
            topology="pair",
            entities=(
                EvalEntity(name_pin, pin_a, name_pin, "Canonical"),
                EvalEntity(name_in, in_b, name_in, "Canonical"),
            ),
            interacting_pairs=((pin_a, in_b),),
            non_interacting_pairs=(),
        )

        item = enricher.enrich_group(group, query_id="q_pin_01")
        assert len(item.ground_truth_interactions) == 1
        gt = item.ground_truth_interactions[0]

        # Verify dual sampled_rxcuis vs resolved_ddi_rxcuis
        sampled_pair = (min(pin_a, in_b), max(pin_a, in_b))
        expected_resolved = (min(resolved_parent[0], resolved_parent[1]), max(resolved_parent[0], resolved_parent[1]))

        assert gt.sampled_rxcuis == sampled_pair
        assert expected_resolved in gt.resolved_ddi_rxcuis
        assert gt.resolution_type == "IN-PIN-INHERITED"


def test_qa_enricher_batch_enrich_with_query_builder(
    ddi_fetcher: DDIFetcher,
) -> None:
    enricher = QAEnricher(ddi_fetcher)
    builder = ClinicalQueryBuilder(seed=42)

    first_key = next(iter(ddi_fetcher.buffer.ddi_loader.keys()))
    rxcui_a, rxcui_b = first_key
    name_a = enricher._canonical_substance_name(rxcui_a, "Drug A")
    name_b = enricher._canonical_substance_name(rxcui_b, "Drug B")

    groups = [
        SampledGroup(
            base_group_id="batch_01",
            sampling_type="one_interaction",
            topology="pair",
            entities=(
                EvalEntity(name_a, rxcui_a, name_a, "Canonical"),
                EvalEntity(name_b, rxcui_b, name_b, "Canonical"),
            ),
            interacting_pairs=((rxcui_a, rxcui_b),),
            non_interacting_pairs=(),
        ),
    ]

    items = enricher.enrich_groups(groups, query_fn=builder)
    assert len(items) == 1
    assert items[0].query_id == "q_0001"
    assert len(items[0].user_query) > 10
    assert name_a in items[0].user_query or name_b in items[0].user_query
