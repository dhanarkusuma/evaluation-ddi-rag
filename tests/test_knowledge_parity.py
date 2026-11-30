from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.document_linker import SurfaceLinkingIndex
from evaluation_ddi_rag.evaluators import DrugNormalizer, QAScorer
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import (
    ClinicalQueryBuilder,
    GroundTruthInteraction,
    QAEnricher,
)
from evaluation_ddi_rag.reporters import ErrorTaxonomyClassifier
from evaluation_ddi_rag.runners import LLMInteractionItem, LLMOutput, QARunOutput
from evaluation_ddi_rag.stages import (
    SamplingConfig,
    SurfaceAssigner,
    generate_sampled_groups,
)
from evaluation_ddi_rag.stages.models import SampledGroup


def test_diff_a_rxnorm_synonym_filtering_and_alias_cap(
    dataset_config: DatasetConfig,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify Diff A: RXNORM-only synonym filtering + ALIAS_CAP=10 while keeping DDInter loader intact."""
    # 1. Exact K2 / Neo4j RXNORM synonym counts (1,836 IN + 122 PIN = 1,958 total)
    in_syn_count = 0
    pin_syn_count = 0
    for cui, syns in knowledge_buffer.synonym_ref_concept.items():
        assert len(syns) <= 10
        concept = knowledge_buffer.rxcui_to_substance_concept[cui]
        if concept.tty == "IN":
            in_syn_count += len(syns)
        else:
            pin_syn_count += len(syns)

    assert in_syn_count == 1_836
    assert pin_syn_count == 122
    assert in_syn_count + pin_syn_count == 1_958

    # 2. DRUGBANK-only aliases (e.g. Warfarin 11289, Acetaminophen 161) are excluded from sampling,
    #    while genuine RXNORM synonyms (e.g. 4-aminobenzoic acid 74 -> aminobenzoic acid) remain.
    assert "11289" not in knowledge_buffer.synonym_ref_concept
    assert "aminobenzoic acid" in knowledge_buffer.synonym_ref_concept.get("74", ())

    # 3. Unfiltered synonym_ref_loader preserves all 133,455 DDInter resolved DDI pairs
    assert len(knowledge_buffer.ddi_loader) == 133_455

    # 4. Ablation toggle: disabling only_rxnorm & alias_cap restores >20,000 raw aliases
    uncapped_cfg = replace(dataset_config, only_rxnorm=False, alias_cap=None)
    uncapped_buffer = KnowledgeBuffer.from_config(uncapped_cfg)
    total_uncapped_syns = sum(
        len(v) for v in uncapped_buffer.synonym_ref_concept.values()
    )
    assert total_uncapped_syns > 20_000
    assert "11289" in uncapped_buffer.synonym_ref_concept


def test_diff_b_k2_product_cap_window_parity(
    dataset_config: DatasetConfig,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify Diff B: SurfaceAssigner enforces exact K2 top-10 PRODUCT_CAP window without truncating Normalizer maps."""
    # 1. Uncapped reference maps remain 100% intact for DrugNormalizer / DocumentLinker
    assert len(knowledge_buffer.homogeneous_brands) == 5_104
    assert sum(len(v) for v in knowledge_buffer.product_ref_concept.values()) == 16_652
    assert "Sudafed" in knowledge_buffer.brand_ref_concept.get("8896", ())
    assert "Folacin" in knowledge_buffer.brand_ref_concept.get("4511", ())

    # 2. Crowded CUIs whose top-10 K2 slots are occupied by combination products (e.g. pseudoephedrine 8896,
    #    folic acid 4511) yield zero single-ingredient brands/products under product_cap=10.
    capped_assigner = SurfaceAssigner(knowledge_buffer)
    assert capped_assigner.get_single_brands("8896") == ()
    assert capped_assigner.get_single_products("8896") == ()
    assert capped_assigner.get_single_brands("4511") == ()
    assert capped_assigner.get_single_products("4511") == ()

    # 3. Disabling product_cap=None restores single-ingredient brands/products for crowded CUIs
    uncapped_cfg = replace(dataset_config, product_cap=None)
    uncapped_buffer = KnowledgeBuffer.from_config(uncapped_cfg)
    assert uncapped_buffer.capped_brand_ref_concept is None
    assert uncapped_buffer.capped_product_ref_concept is None
    uncapped_assigner = SurfaceAssigner(uncapped_buffer)
    assert "Sudafed" in uncapped_assigner.get_single_brands("8896")
    assert "Folacin" in uncapped_assigner.get_single_brands("4511")


def test_diff_c_surface_narrowed_inheritance_and_explicit_pin_guards(
    dataset_config: DatasetConfig,
    knowledge_buffer: KnowledgeBuffer,
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify Diff C: surface-narrowed IN->PIN inheritance lattice + strict Rule 1 explicit PIN guards."""
    surface_index = SurfaceLinkingIndex.from_config(dataset_config, knowledge_buffer)
    enricher = QAEnricher(ddi_fetcher=ddi_fetcher, surface_index=surface_index)
    normalizer = DrugNormalizer(ddi_fetcher=ddi_fetcher, surface_index=surface_index)
    scorer = QAScorer(normalizer)
    classifier = ErrorTaxonomyClassifier(normalizer)

    # 1. PIN-PIN-INHERITED via brand narrowing:
    #    Fluticare (Brand of fluticasone 41126 -> narrows to fluticasone propionate 50121)
    #    Diskets (Brand of methadone 6813 -> narrows to methadone hydrochloride 218337)
    grp_pin_pin = SampledGroup(
        base_group_id="test_q_0450",
        sampling_type="high_level_full_brand_alias",
        topology="pair",
        entities=(
            EvalEntity("fluticasone", "41126", "Fluticare", "Brand"),
            EvalEntity("methadone", "6813", "Diskets", "Brand"),
        ),
        interacting_pairs=(("41126", "6813"),),
        non_interacting_pairs=(),
    )
    item_pin_pin = enricher.enrich_group(
        grp_pin_pin,
        query_id="q_0450",
        user_query="Can Fluticare and Diskets be taken together?",
    )
    gt_pin_pin = item_pin_pin.ground_truth_interactions[0]
    assert gt_pin_pin.sampled_rxcuis == ("41126", "6813")
    assert gt_pin_pin.effective_rxcuis == ("218337", "50121")
    assert gt_pin_pin.resolved_ddi_rxcuis == (("41126", "6813"),)
    assert gt_pin_pin.resolution_type == "PIN-PIN-INHERITED"

    # Serialization round-trip preserves effective_rxcuis
    roundtrip_gt = GroundTruthInteraction.from_dict(gt_pin_pin.to_dict())
    assert roundtrip_gt.effective_rxcuis == ("218337", "50121")

    # Legacy JSONL compatibility (effective_rxcuis=None)
    legacy_dict = gt_pin_pin.to_dict()
    legacy_dict.pop("effective_rxcuis", None)
    legacy_gt = GroundTruthInteraction.from_dict(legacy_dict)
    assert legacy_gt.effective_rxcuis is None

    # All 4 (PIN/IN x PIN/IN) combinations are valid under both new and legacy modes
    for gt_variant in (gt_pin_pin, legacy_gt):
        assert normalizer.matches_ground_truth(("218337", "50121"), gt_variant)
        assert normalizer.matches_ground_truth(("50121", "6813"), gt_variant)
        assert normalizer.matches_ground_truth(("41126", "218337"), gt_variant)
        assert normalizer.matches_ground_truth(("41126", "6813"), gt_variant)
        # Unrelated drug pair rejected
        assert not normalizer.matches_ground_truth(("218337", "11289"), gt_variant)

    # End-to-end QAScorer + ErrorTaxonomyClassifier check for KG-style PIN canonical output
    kg_out = QARunOutput(
        query_id="q_0450",
        system_name="kg_ddi",
        retrieved_context="fluticasone propionate interacts with methadone hydrochloride",
        retrieved_pairs=[("218337", "50121")],
        linked_rxcuis=["218337", "50121"],
        pairwise_statuses={"218337|50121": "DDI_FOUND"},
        llm_output=LLMOutput(
            has_interaction=True,
            interactions=[
                LLMInteractionItem(
                    drug_a="fluticasone propionate",
                    drug_b="methadone hydrochloride",
                    severity=gt_pin_pin.severity,
                    interaction_categories=list(gt_pin_pin.interaction_categories),
                )
            ],
            answer="Fluticare and Diskets interact.",
        ),
    )
    metrics = scorer.score_run([item_pin_pin], [kg_out])
    assert metrics.pairwise_f1 == 1.0
    assert metrics.exact_pair_set_match_em == 1.0
    tax = classifier.classify_query(item_pin_pin, kg_out)
    assert not tax.has_error

    # 2. IN-PIN-INHERITED narrowed matching:
    #    omeprazole (7646) + warfarin (11289), where omeprazole narrows to omeprazole magnesium (236486)
    gt_in_pin_inh = GroundTruthInteraction(
        sampled_rxcuis=("11289", "7646"),
        effective_rxcuis=("11289", "236486"),
        resolved_ddi_rxcuis=(("11289", "7646"),),
        canonical_names=("omeprazole", "warfarin"),
        severity="Moderate",
        interaction_categories=("Metabolism",),
        resolution_type="IN-PIN-INHERITED",
    )
    assert normalizer.matches_ground_truth(("11289", "236486"), gt_in_pin_inh)
    assert normalizer.matches_ground_truth(("11289", "7646"), gt_in_pin_inh)

    # 3. PIN-PIN-INHERITED-PARTIAL guard:
    #    ado-trastuzumab emtansine (PIN 1371041, parent trastuzumab 224905) has explicit Major DDI with warfarin (IN 11289).
    #    Suppose warfarin side narrowed to warfarin sodium (PIN 114194):
    #    effective_rxcuis = (114194, 1371041), resolved_ddi_rxcuis = ((11289, 1371041),).
    #    Must accept (1371041, 114194) and (1371041, 11289), MUST REJECT upward projection to trastuzumab (224905)!
    gt_partial = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1371041"),
        effective_rxcuis=("114194", "1371041"),
        resolved_ddi_rxcuis=(("11289", "1371041"),),
        canonical_names=("ado-trastuzumab emtansine", "warfarin"),
        severity="Major",
        interaction_categories=("Others",),
        resolution_type="PIN-PIN-INHERITED-PARTIAL",
    )
    partial_legacy_dict = gt_partial.to_dict()
    partial_legacy_dict.pop("effective_rxcuis", None)
    gt_partial_legacy = GroundTruthInteraction.from_dict(partial_legacy_dict)

    for partial_variant in (gt_partial, gt_partial_legacy):
        assert normalizer.matches_ground_truth(("114194", "1371041"), partial_variant)
        assert normalizer.matches_ground_truth(("11289", "1371041"), partial_variant)
        # Upward projection of explicit PIN 1371041 -> parent IN 224905 MUST be rejected!
        assert not normalizer.matches_ground_truth(("11289", "224905"), partial_variant)
        assert not normalizer.matches_ground_truth(("114194", "224905"), partial_variant)

    # 4. Strict Rule 1 explicit PIN guard (IN-PIN-EXPLICIT / PIN-PIN-EXPLICIT):
    #    trastuzumab deruxtecan (PIN 2267582) vs paroxetine / CYP inhibitor -> parent trastuzumab (224905) MUST fail!
    gt_explicit = GroundTruthInteraction(
        sampled_rxcuis=("1371041", "32937"),
        effective_rxcuis=("1371041", "32937"),
        resolved_ddi_rxcuis=(("1371041", "32937"),),
        canonical_names=("ado-trastuzumab emtansine", "paroxetine"),
        severity="Moderate",
        interaction_categories=("Metabolism",),
        resolution_type="IN-PIN-EXPLICIT",
    )
    assert normalizer.matches_ground_truth(("1371041", "32937"), gt_explicit)
    assert not normalizer.matches_ground_truth(("224905", "32937"), gt_explicit)


def test_full_600_benchmark_parity_against_live_k2(
    dataset_config: DatasetConfig,
    knowledge_buffer: KnowledgeBuffer,
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify full 600-query benchmark (seed=42) has 100% K2 doc_id & interacting surface parity."""
    surface_assigner = SurfaceAssigner(knowledge_buffer)
    surface_index = SurfaceLinkingIndex.from_config(dataset_config, knowledge_buffer)
    sampling_cfg = SamplingConfig.for_qa_benchmark(seed=42, n_negative=100)

    groups = generate_sampled_groups(
        ddi_fetcher=ddi_fetcher,
        surface_assigner=surface_assigner,
        config=sampling_cfg,
        include_negatives=True,
    )
    assert len(groups) == 600

    enricher = QAEnricher(ddi_fetcher=ddi_fetcher, surface_index=surface_index)
    items = enricher.enrich_groups(groups, query_fn=ClinicalQueryBuilder(seed=42))
    assert len(items) == 600

    pos_items = [it for it in items if not it.is_negative]
    neg_items = [it for it in items if it.is_negative]
    assert len(pos_items) == 500
    assert len(neg_items) == 100

    # Every positive GT interaction populates effective_rxcuis & expected K2 doc_ids
    total_gt = 0
    for it in pos_items:
        assert len(it.k2_expected_doc_ids) >= 1
        for gt in it.ground_truth_interactions:
            total_gt += 1
            assert gt.effective_rxcuis is not None
            assert len(gt.effective_rxcuis) == 2
    assert total_gt >= 700

    # Every Synonym entity in the 600 queries must exist in RXNORM-filtered synonym_ref_concept
    for it in items:
        for ent in it.entities:
            if ent.entity_type == "Synonym":
                assert ent.surface_form in knowledge_buffer.synonym_ref_concept.get(
                    ent.rxcui, ()
                )

    # Live K2 corpus byte-level verification (if ../ddi-rag/output/K2/documents.jsonl is present)
    k2_docs_path = Path("../ddi-rag/output/K2/documents.jsonl")
    if k2_docs_path.exists():
        docs_by_id: dict[str, str] = {}
        with open(k2_docs_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    docs_by_id[row["doc_id"]] = row["text"].lower()

        missing_doc_ids: list[str] = []
        missing_surfaces: list[tuple[str, str, str]] = []
        for it in pos_items:
            for doc_id in it.k2_expected_doc_ids:
                if doc_id not in docs_by_id:
                    missing_doc_ids.append(doc_id)

            combined_text = "\n".join(
                docs_by_id[d] for d in it.k2_expected_doc_ids if d in docs_by_id
            )
            interacting_cuis = {
                cui
                for gt in it.ground_truth_interactions
                for cui in gt.sampled_rxcuis
            }
            for ent in it.entities:
                if (
                    ent.rxcui in interacting_cuis
                    and ent.surface_form.lower() not in combined_text
                ):
                    missing_surfaces.append(
                        (it.query_id, ent.entity_type, ent.surface_form)
                    )

        assert missing_doc_ids == []
        assert missing_surfaces == []
