from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation_ddi_rag.config import (
    AdapterConfig,
    DatasetConfig,
    JudgeConfig,
    QAConfig,
)
from evaluation_ddi_rag.document_linker.surface_index import SurfaceLinkingIndex
from evaluation_ddi_rag.evaluators import (
    DrugNormalizer,
    mcnemar_test,
    paired_bootstrap_mean_diff,
    paired_bootstrap_test,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import EvalEntity
from evaluation_ddi_rag.qa_builder import (
    GroundTruthInteraction,
    QABenchmarkItem,
    QAEnricher,
)
from evaluation_ddi_rag.reporters import ErrorTaxonomyClassifier
from evaluation_ddi_rag.runners import (
    HybridK2Adapter,
    JudgeOutput,
    KGDDIAdapter,
    LLMInteractionItem,
    LLMOutput,
    QARunOutput,
    RetrievalResult,
    build_judge_messages,
    build_qa_messages,
    encode_pair_key,
    parse_kg_traversal_payload,
)
from evaluation_ddi_rag.stages import (
    NegativeInteractionSampler,
    SamplingConfig,
    SurfaceAssigner,
    generate_sampled_groups,
)


def test_phase_s1_configs_and_pydantic_contracts(tmp_path: Path) -> None:
    """Verify v0.2.0 config loaders, strict Pydantic schemas, and prompt builders."""
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "HYBRID_RAG_MODE=jsonl\n"
        "KG_RAG_MODE=cli\n"
        "GENERATOR_PROVIDER=openai\n"
        "GENERATOR_MODEL=gpt-4o-mini\n"
        "GENERATOR_TEMPERATURE=0.0\n"
        "JUDGE_PROVIDER=gemini\n"
        "JUDGE_MODEL=gemini-2.5-pro\n",
        encoding="utf-8",
    )

    adapter_cfg = AdapterConfig.from_env(env_path=env_file, base_dir=tmp_path)
    qa_cfg = QAConfig.from_env(env_path=env_file, base_dir=tmp_path)
    judge_cfg = JudgeConfig.from_env(env_path=env_file, base_dir=tmp_path)

    assert adapter_cfg.hybrid_mode == "jsonl"
    assert adapter_cfg.kg_mode == "cli"
    assert qa_cfg.provider == "openai"
    assert qa_cfg.temperature == 0.0
    assert judge_cfg.provider == "gemini"
    assert judge_cfg.model == "gemini-2.5-pro"

    # Strict schema rejects phantom `mechanism_or_effect`
    with pytest.raises(ValidationError):
        LLMInteractionItem.model_validate(
            {
                "drug_a": "aspirin",
                "drug_b": "warfarin",
                "severity": "Major",
                "mechanism_or_effect": "Increases bleeding risk",
            }
        )

    valid_out = LLMOutput(
        has_interaction=True,
        interactions=[
            LLMInteractionItem(
                drug_a="aspirin",
                drug_b="warfarin",
                severity="Major",
                interaction_categories=[
                    "Interaction involving blood and blood forming organs drugs"
                ],
            )
        ],
        answer="Aspirin and warfarin have a documented Major interaction.",
    )
    qa_msgs = build_qa_messages("Can I take Coumadin and Ecotrin?", "Nodes: ...")
    assert len(qa_msgs) == 2
    assert "interaction_categories" in qa_msgs[0]["content"]
    assert "mechanism_or_effect" not in qa_msgs[0]["content"]

    judge_msgs = build_judge_messages(
        user_query="Can I take Coumadin and Ecotrin?",
        retrieved_context="Interactions:\n(aspirin, warfarin, Major, DDInter 2.0)",
        ground_truth_interactions=[],
        llm_output=valid_out,
    )
    assert len(judge_msgs) == 2
    verdict = JudgeOutput(
        extrinsic_hallucination=0,
        json_consistency=1,
        rationale="Answer strictly reflects retrieved interaction.",
    )
    assert verdict.extrinsic_hallucination == 0


def test_phase_s2_negative_sampler_and_full_600_qa_enrichment(
    ddi_fetcher: DDIFetcher,
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify 60/20/20 negative stratification, 50/50 alias split, 600-group pipeline, and QAEnricher."""
    sa = SurfaceAssigner(knowledge_buffer)
    neg_cfg = SamplingConfig.for_qa_benchmark(seed=42, n_negative=100)
    neg_groups_a = NegativeInteractionSampler(ddi_fetcher, sa, neg_cfg).sample()
    neg_groups_b = NegativeInteractionSampler(ddi_fetcher, sa, neg_cfg).sample()

    assert len(neg_groups_a) == 100
    assert neg_groups_a == neg_groups_b

    hard_pairs = [
        g
        for g in neg_groups_a
        if g.negative_subtype == "hard_in_corpus" and g.topology == "pair"
    ]
    hard_multi = [
        g
        for g in neg_groups_a
        if g.negative_subtype == "hard_in_corpus" and g.topology == "negative_multi"
    ]
    two_hop = [g for g in neg_groups_a if g.negative_subtype == "two_hop_adversarial"]
    out_corpus = [g for g in neg_groups_a if g.negative_subtype == "out_of_corpus"]

    assert len(hard_pairs) == 40
    assert len(hard_multi) == 20
    assert len(two_hop) == 20
    assert len(out_corpus) == 20

    canon_groups = [
        g
        for g in neg_groups_a
        if all(e.entity_type == "Canonical" for e in g.entities)
    ]
    alias_groups = [
        g
        for g in neg_groups_a
        if all(e.entity_type != "Canonical" for e in g.entities)
    ]
    assert len(canon_groups) == 50
    assert len(alias_groups) == 50

    # Verify two-hop pairs genuinely share a common interacting partner X
    for g in two_hop:
        a, b = g.entities[0].rxcui, g.entities[1].rxcui
        shared = ddi_fetcher.get_interacting_partners(
            a
        ) & ddi_fetcher.get_interacting_partners(b)
        assert len(shared) >= 1
        assert ddi_fetcher.is_non_interacting_pair(a, b)

    # Verify out-of-corpus pairs contain at least 1 non-DDInter substance
    non_part = ddi_fetcher.get_non_participant_substances()
    for g in out_corpus:
        cuis = {e.rxcui for e in g.entities}
        assert len(cuis & non_part) >= 1

    # Verify full 600-group pipeline deduplication and QAEnricher hydration
    all_600 = generate_sampled_groups(ddi_fetcher, sa, include_negatives=True)
    assert len(all_600) == 600
    all_keys = [frozenset(e.rxcui for e in g.entities) for g in all_600]
    assert len(all_keys) == len(set(all_keys))

    dataset_cfg = DatasetConfig.from_env()
    surface_index = SurfaceLinkingIndex.from_config(dataset_cfg, knowledge_buffer)
    enricher = QAEnricher(ddi_fetcher, surface_index=surface_index)
    benchmark_items = enricher.enrich_groups(
        all_600,
        query_fn=lambda item: f"Check DDI: {', '.join(e.surface_form for e in item.entities)}",
    )
    assert len(benchmark_items) == 600

    pos_items = [it for it in benchmark_items if not it.is_negative]
    neg_items = [it for it in benchmark_items if it.is_negative]
    assert len(pos_items) == 500
    assert len(neg_items) == 100
    assert sum(len(it.ground_truth_interactions) for it in pos_items) == 800
    assert sum(len(it.non_interacting_pairs) for it in pos_items) == 300

    # Verify round-trip dict serialization
    roundtrip = QABenchmarkItem.from_dict(pos_items[0].to_dict())
    assert roundtrip == pos_items[0]
    assert len(pos_items[0].k2_expected_doc_ids) >= 1


def test_phase_s3_hybrid_and_kg_adapters(
    knowledge_buffer: KnowledgeBuffer,
    tmp_path: Path,
) -> None:
    """Verify HybridK2Adapter corpus hydration and KGDDIAdapter native payload normalization."""
    # 1. HybridK2Adapter JSONL cache hydration
    k2_docs_file = tmp_path / "documents.jsonl"
    k2_docs_file.write_text(
        json.dumps(
            {
                "doc_id": "doc_test_1",
                "doc_type": "DDI",
                "text": "Drug-drug interaction.\nDrug A: Aspirin.\nDrug B: Warfarin.",
                "metadata": {
                    "doc_level": "D0",
                    "resolved_rxcuis": ["1191", "11289"],
                    "interaction_categories": [
                        {
                            "category": "Interaction involving blood and blood forming organs drugs",
                            "level": "Major",
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    hybrid_cache = tmp_path / "hybrid_5_3.jsonl"
    hybrid_cache.write_text(
        json.dumps(
            {
                "query_id": "q_0001",
                "base_group_id": "pair_0001",
                "query": "Does aspirin interact with warfarin?",
                "retrieved_docs": [
                    {
                        "doc_id": "doc_test_1",
                        "rank": 1,
                        "doc_type": "DDI",
                        "doc_level": "D0",
                        "score": 0.91,
                        "retrieval_sources": ["dense", "bm25"],
                    }
                ],
                "latency_ms": 845.2,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = AdapterConfig(
        hybrid_mode="jsonl",
        hybrid_k2_docs_path=k2_docs_file,
        hybrid_cache_5_3_path=hybrid_cache,
    )
    h_adapter = HybridK2Adapter.k2_best_value(cfg)
    h_res = h_adapter.retrieve("Does aspirin interact with warfarin?", query_id="q_0001")
    assert h_res.retrieved_pairs == (("11289", "1191"),)
    assert "[Document 1 | ID: doc_test_1 | Level: D0 | Type: DDI]" in h_res.context_text
    assert h_res.retrieval_latency_ms == pytest.approx(845.2)

    # 2. KGDDIAdapter native ScoredRetrievalResult + ContextBuilder parsing
    kg_payload = {
        "query_id": "q_0001",
        "query": "Can I take Coumadin with Ecotrin?",
        "context_text": "Nodes:\n(11289, Ingredient, warfarin)\nInteractions:\n(aspirin, warfarin, Major, DDInter 2.0)",
        "retrieval_latency_ms": 112.5,
        "retrieval_output": {
            "status": "valid_retrieved_paths",
            "traversal_result": {
                "entities": ["Coumadin", "Ecotrin"],
                "resolved_entities": [
                    {"identifier": "11289", "type": "Ingredient", "name": "warfarin"},
                    {"identifier": "1191", "type": "Ingredient", "name": "aspirin"},
                ],
                "unresolved_entities": [],
                "interactions": [
                    {
                        "found": True,
                        "level": "Major",
                        "ddi_identifier": "ddi_001",
                        "source": "DDInter 2.0",
                    }
                ],
                "reasoning_paths": [
                    {
                        "nodes": [
                            {"identifier": "1191", "type": "Ingredient", "name": "aspirin"},
                            {"identifier": "ddi_001", "type": "DDI"},
                            {"identifier": "11289", "type": "Ingredient", "name": "warfarin"},
                        ],
                        "relationships": [
                            {"type": "HAS_PARTICIPANT", "from": "1191", "to": "ddi_001"},
                            {"type": "HAS_PARTICIPANT", "from": "ddi_001", "to": "11289"},
                        ],
                    }
                ],
            },
        },
    }
    kg_cache = tmp_path / "kg.jsonl"
    kg_cache.write_text(json.dumps(kg_payload) + "\n", encoding="utf-8")

    kg_adapter = KGDDIAdapter(
        config=AdapterConfig(kg_mode="jsonl", kg_cache_path=kg_cache),
        buffer=knowledge_buffer,
    )
    kg_res = kg_adapter.retrieve("Can I take Coumadin with Ecotrin?", query_id="q_0001")
    assert kg_res.retrieved_pairs == (("11289", "1191"),)
    assert set(kg_res.linked_rxcuis) == {"11289", "1191"}
    assert kg_res.pairwise_statuses[("11289", "1191")] == "DDI_FOUND"
    assert RetrievalResult.from_dict(kg_res.to_dict()) == kg_res

    # Unresolved entity case -> UNRESOLVED_ENTITY status
    unres_payload = {
        "traversal_result": {
            "entities": ["UnknownBrandX", "warfarin"],
            "resolved_entities": [
                {"identifier": "11289", "type": "Ingredient", "name": "warfarin"}
            ],
            "unresolved_entities": ["UnknownBrandX"],
            "interactions": [],
            "reasoning_paths": [],
        }
    }
    unres_res = parse_kg_traversal_payload(
        unres_payload,
        context_text="Unresolved entities:\n- \"UnknownBrandX\"",
        retrieval_latency_ms=40.0,
        buffer=knowledge_buffer,
    )
    assert unres_res.unresolved_mentions == ("UnknownBrandX",)
    assert "UNRESOLVED_ENTITY" in unres_res.pairwise_statuses.values()


def test_phase_s4_normalizer_pin_inheritance_stats_and_error_taxonomy(
    ddi_fetcher: DDIFetcher,
) -> None:
    """Verify Rule 1/2 PIN inheritance, zero upward projection, McNemar/Bootstrap, and 5+1 error taxonomy."""
    normalizer = DrugNormalizer(ddi_fetcher)

    # Order invariance + parenthetical LLM string cleanup
    p1 = normalizer.normalize_pair("Coumadin (warfarin)", "aspirin")
    p2 = normalizer.normalize_pair("ASPIRIN", "warfarin [11289]")
    assert p1 is not None and p1 == p2 == ("11289", "1191")

    # Find a real PIN and its parent IN to verify downward inheritance vs upward projection
    pin_cui, parent_in = next(iter(ddi_fetcher.buffer.pin_to_in_rxcui.items()))
    other_in = "11289" if parent_in != "11289" else "1191"

    gt_inherited = GroundTruthInteraction(
        sampled_rxcuis=(min(pin_cui, other_in), max(pin_cui, other_in)),
        resolved_ddi_rxcuis=((min(parent_in, other_in), max(parent_in, other_in)),),
        canonical_names=("drug_a", "drug_b"),
        severity="Major",
        interaction_categories=("Interaction involving various drugs",),
        resolution_type="IN-PIN-INHERITED",
    )
    assert normalizer.matches_ground_truth((pin_cui, other_in), gt_inherited)
    assert normalizer.matches_ground_truth((parent_in, other_in), gt_inherited)

    gt_explicit_pin = GroundTruthInteraction(
        sampled_rxcuis=(min(pin_cui, other_in), max(pin_cui, other_in)),
        resolved_ddi_rxcuis=((min(pin_cui, other_in), max(pin_cui, other_in)),),
        canonical_names=("drug_a", "drug_b"),
        severity="Moderate",
        interaction_categories=("Interaction involving various drugs",),
        resolution_type="IN-PIN-EXPLICIT",
    )
    assert normalizer.matches_ground_truth((pin_cui, other_in), gt_explicit_pin)
    # Upward PIN -> IN projection MUST be rejected on explicit PIN records
    assert not normalizer.matches_ground_truth((parent_in, other_in), gt_explicit_pin)

    # Statistical tests: McNemar exact binomial & Paired Bootstrap
    outcomes_a = [True] * 10 + [True] * 5 + [False] * 5
    outcomes_b = [False] * 10 + [True] * 5 + [False] * 5
    mc = mcnemar_test(outcomes_a, outcomes_b)
    assert mc.n_a_only_correct == 10
    assert mc.n_b_only_correct == 0
    assert mc.exact_p_value == pytest.approx(2.0 / 1024.0)
    assert mc.significant is True

    vals_a = [1.0, 0.9, 0.8, 1.0, 0.95, 0.85, 0.9, 1.0]
    vals_b = [0.5, 0.4, 0.3, 0.5, 0.45, 0.35, 0.4, 0.5]
    boot_fast = paired_bootstrap_mean_diff(vals_a, vals_b, n_resamples=1000, seed=42)
    boot_gen = paired_bootstrap_test(
        vals_a, vals_b, lambda xs: sum(xs) / len(xs), n_resamples=1000, seed=42
    )
    assert boot_fast.observed_delta == pytest.approx(0.5)
    assert boot_fast.ci_lower > 0.4
    assert boot_fast.significant is True
    assert boot_gen.observed_delta == pytest.approx(boot_fast.observed_delta)

    # Error Taxonomy: test all 6 buckets + LUCKY_NEGATIVE_ON_LINKING_MISS
    classifier = ErrorTaxonomyClassifier(normalizer)

    pos_item = QABenchmarkItem(
        query_id="q_pos",
        base_group_id="chain_0001",
        sampling_type="chained_interaction",
        topology="open_chain",
        is_negative=False,
        user_query="Check warfarin, aspirin, and acetaminophen.",
        entities=(
            EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
            EvalEntity("acetaminophen", "161", "acetaminophen", "Canonical"),
        ),
        ground_truth_interactions=(
            GroundTruthInteraction(
                sampled_rxcuis=("11289", "1191"),
                resolved_ddi_rxcuis=(("11289", "1191"),),
                canonical_names=("aspirin", "warfarin"),
                severity="Major",
                interaction_categories=("Cat B",),
                resolution_type="IN-IN",
            ),
            GroundTruthInteraction(
                sampled_rxcuis=("11289", "161"),
                resolved_ddi_rxcuis=(("11289", "161"),),
                canonical_names=("acetaminophen", "warfarin"),
                severity="Moderate",
                interaction_categories=("Cat B",),
                resolution_type="IN-IN",
            ),
        ),
        non_interacting_pairs=(("1191", "161"),),
    )

    # 1) SEVERITY_MISMATCH on (11289, 1191) + CONTEXT_NOISE_DISTRACTION on (11289, 161) + intra_query_fp HALLUCINATION on (1191, 161)
    run_mixed_errors = QARunOutput(
        query_id="q_pos",
        system_name="hybrid_k2_5_3",
        retrieved_context="...",
        retrieved_pairs=[("11289", "1191"), ("11289", "161")],
        llm_output=LLMOutput(
            has_interaction=True,
            interactions=[
                LLMInteractionItem(
                    drug_a="warfarin",
                    drug_b="aspirin",
                    severity="Minor",
                    interaction_categories=[],
                ),
                LLMInteractionItem(
                    drug_a="aspirin",
                    drug_b="acetaminophen",
                    severity="Minor",
                    interaction_categories=[],
                ),
            ],
            answer="...",
        ),
    )
    attr_mixed = classifier.classify_query(pos_item, run_mixed_errors)
    buckets_mixed = {e.bucket for e in attr_mixed.errors}
    assert buckets_mixed == {
        "SEVERITY_MISMATCH",
        "CONTEXT_NOISE_DISTRACTION",
        "HALLUCINATION",
    }
    fp_rec = next(e for e in attr_mixed.errors if e.bucket == "HALLUCINATION")
    assert fp_rec.hallucination_subtype == "intra_query_fp"
    assert fp_rec.is_verified_intra_non_interacting is True

    # 2) ENTITY_LINKING_MISS vs RETRIEVAL_OR_TRAVERSAL_MISS on KG
    run_kg_misses = QARunOutput(
        query_id="q_pos",
        system_name="kg_ddi",
        retrieved_context="...",
        retrieved_pairs=[],
        linked_rxcuis=["11289", "1191"],
        unresolved_mentions=["acetaminophen"],
        llm_output=LLMOutput(has_interaction=False, interactions=[], answer="None."),
    )
    attr_kg = classifier.classify_query(pos_item, run_kg_misses)
    by_pair = {e.pair: e.bucket for e in attr_kg.errors}
    assert by_pair[("11289", "1191")] == "RETRIEVAL_OR_TRAVERSAL_MISS"
    assert by_pair[("11289", "161")] == "ENTITY_LINKING_MISS"

    # 3) SCHEMA_OR_PARSE_ERROR
    run_parse_err = QARunOutput(
        query_id="q_pos",
        system_name="hybrid_k2_5_3",
        retrieved_context="...",
        parse_error=True,
        error_message="JSONDecodeError",
    )
    attr_parse = classifier.classify_query(pos_item, run_parse_err)
    assert all(e.bucket == "SCHEMA_OR_PARSE_ERROR" for e in attr_parse.errors)

    # 4) Negative query: LUCKY_NEGATIVE_ON_LINKING_MISS
    neg_item = QABenchmarkItem(
        query_id="q_neg",
        base_group_id="neg_0001",
        sampling_type="negative_interaction",
        topology="pair",
        is_negative=True,
        negative_subtype="hard_in_corpus",
        user_query="Check BrandX and warfarin.",
        entities=(
            EvalEntity("acetaminophen", "161", "BrandX", "Brand"),
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
        ),
        ground_truth_interactions=(),
        non_interacting_pairs=(("11289", "161"),),
    )
    run_lucky_neg = QARunOutput(
        query_id="q_neg",
        system_name="kg_ddi",
        retrieved_context="Unresolved entities:\n- \"BrandX\"",
        linked_rxcuis=["11289"],
        unresolved_mentions=["BrandX"],
        pairwise_statuses={
            encode_pair_key(("BrandX", "warfarin")): "UNRESOLVED_ENTITY"
        },
        llm_output=LLMOutput(
            has_interaction=False,
            interactions=[],
            answer="No documented interaction found.",
        ),
    )
    _, summary = classifier.summarize_run([neg_item], [run_lucky_neg])
    assert summary.total_pair_errors == 0
    assert summary.lucky_negative_on_linking_miss_count == 1
