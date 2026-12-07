from __future__ import annotations

from evaluation_ddi_rag.evaluators import (
    DrugNormalizer,
    EvidenceScorer,
    QAScorer,
    compute_macro_f1,
    compute_ordinal_weighted_kappa,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.models import EvalEntity, SeverityLevel
from evaluation_ddi_rag.qa_builder import GroundTruthInteraction, QABenchmarkItem
from evaluation_ddi_rag.runners import (
    LLMInteractionItem,
    LLMOutput,
    QARunOutput,
)


def test_kappa_and_macro_f1() -> None:
    # Perfect agreement
    acts: list[SeverityLevel] = ["Major", "Moderate", "Minor", "Unknown"]
    preds: list[SeverityLevel] = ["Major", "Moderate", "Minor", "Unknown"]
    assert compute_ordinal_weighted_kappa(acts, preds) == 1.0
    assert compute_macro_f1(acts, preds, ("Major", "Moderate", "Minor", "Unknown")) == 1.0

    # Confusions: Major vs Minor
    acts2: list[SeverityLevel] = ["Major", "Major", "Minor", "Minor"]
    preds2: list[SeverityLevel] = ["Minor", "Minor", "Major", "Major"]
    kappa2 = compute_ordinal_weighted_kappa(acts2, preds2)
    # Severe disagreement results in negative or very low kappa
    assert kappa2 < 0.0


def test_qa_scorer_swapped_order_and_pin_inheritance(
    ddi_fetcher: DDIFetcher,
) -> None:
    normalizer = DrugNormalizer(ddi_fetcher)
    scorer = QAScorer(normalizer)

    # 1. Swapped pair order test
    # Ground truth: (aspirin: 1191, warfarin: 11289)
    gt_item = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=("Metabolism",),
        resolution_type="IN-IN",
    )

    item = QABenchmarkItem(
        query_id="q_0001",
        base_group_id="group_0001",
        sampling_type="one_interaction",
        topology="pair",
        is_negative=False,
        user_query="Can aspirin and warfarin be taken together?",
        entities=(
            EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
        ),
        ground_truth_interactions=(gt_item,),
    )

    # Output with reversed order: drug_a=aspirin, drug_b=warfarin
    out = QARunOutput(
        query_id="q_0001",
        system_name="test_sys",
        retrieved_context="aspirin interacts with warfarin",
        retrieved_pairs=[("1191", "11289")],
        llm_output=LLMOutput(
            has_interaction=True,
            interactions=[
                LLMInteractionItem(
                    drug_a="aspirin",
                    drug_b="warfarin",
                    severity="Major",
                    interaction_categories=["Metabolism"],
                )
            ],
            answer="aspirin and warfarin interact.",
        ),
    )

    metrics = scorer.score_run([item], [out])
    assert metrics.tp_queries == 1
    assert metrics.sensitivity == 1.0
    assert metrics.major_severity_fnr == 0.0
    assert metrics.pairwise_precision == 1.0
    assert metrics.pairwise_recall == 1.0
    assert metrics.pairwise_f1 == 1.0
    assert metrics.exact_pair_set_match_em == 1.0
    assert metrics.severity_exact_match == 1.0
    assert metrics.atc_category_recall == 1.0


def test_qa_scorer_open_chain_intra_query_fpr(
    ddi_fetcher: DDIFetcher,
) -> None:
    normalizer = DrugNormalizer(ddi_fetcher)
    scorer = QAScorer(normalizer)

    # 3-drug open chain with real RxCUIs: 1191 (aspirin), 11289 (warfarin), 5640 (ibuprofen)
    gt_ab = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=("Category1",),
        resolution_type="IN-IN",
    )
    gt_bc = GroundTruthInteraction(
        sampled_rxcuis=("1191", "5640"),
        resolved_ddi_rxcuis=(("1191", "5640"),),
        canonical_names=("aspirin", "ibuprofen"),
        severity="Moderate",
        interaction_categories=("Category2",),
        resolution_type="IN-IN",
    )

    item = QABenchmarkItem(
        query_id="q_open_01",
        base_group_id="group_open_01",
        sampling_type="chained_interaction",
        topology="open_chain",
        is_negative=False,
        user_query="Query for warfarin, aspirin, ibuprofen",
        entities=(
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
            EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
            EvalEntity("ibuprofen", "5640", "ibuprofen", "Canonical"),
        ),
        ground_truth_interactions=(gt_ab, gt_bc),
        non_interacting_pairs=(("11289", "5640"),),
    )

    # LLM hallucinates an interaction between non-interacting pair (11289, 5640)
    out = QARunOutput(
        query_id="q_open_01",
        system_name="test_sys",
        retrieved_context="Some context",
        retrieved_pairs=[("1191", "11289"), ("1191", "5640"), ("11289", "5640")],
        llm_output=LLMOutput(
            has_interaction=True,
            interactions=[
                LLMInteractionItem(
                    drug_a="warfarin", drug_b="aspirin", severity="Major"
                ),
                LLMInteractionItem(
                    drug_a="aspirin", drug_b="ibuprofen", severity="Moderate"
                ),
                LLMInteractionItem(
                    drug_a="warfarin", drug_b="ibuprofen", severity="Minor"
                ),
            ],
            answer="All three interact.",
        ),
    )

    metrics = scorer.score_run([item], [out])
    assert metrics.total_intra_query_pairs == 1
    assert metrics.intra_query_fp_count == 1
    assert metrics.intra_query_fpr == 1.0
    # EM should be 0 because of the hallucinated third pair
    assert metrics.exact_pair_set_match_em == 0.0


def test_evidence_scorer(ddi_fetcher: DDIFetcher) -> None:
    normalizer = DrugNormalizer(ddi_fetcher)
    evidence_scorer = EvidenceScorer(normalizer)

    gt = GroundTruthInteraction(
        sampled_rxcuis=("11289", "1191"),
        resolved_ddi_rxcuis=(("11289", "1191"),),
        canonical_names=("warfarin", "aspirin"),
        severity="Major",
        interaction_categories=(),
        resolution_type="IN-IN",
    )
    pos_item = QABenchmarkItem(
        query_id="q_ev_01",
        base_group_id="g_ev_01",
        sampling_type="one_interaction",
        topology="pair",
        is_negative=False,
        user_query="Can warfarin and aspirin be combined?",
        entities=(
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
            EvalEntity("aspirin", "1191", "aspirin", "Canonical"),
        ),
        ground_truth_interactions=(gt,),
    )

    # Retrieval retrieved the pair
    out = QARunOutput(
        query_id="q_ev_01",
        system_name="hybrid",
        retrieved_context="evidence text",
        retrieved_pairs=[("1191", "11289")],
    )

    metrics = evidence_scorer.score_run([pos_item], [out])
    assert metrics.evidence_ddi_recall == 1.0
    assert metrics.evidence_ddi_precision == 1.0
    assert metrics.evidence_ddi_f1 == 1.0
    assert metrics.context_noise_ratio == 0.0
    assert metrics.evidence_full_hit_rate == 1.0
    assert metrics.evidence_zero_hit_rate == 0.0

    # Distractor precision / noise ratio + negative clean context check
    neg_item = QABenchmarkItem(
        query_id="q_ev_neg",
        base_group_id="g_ev_neg",
        sampling_type="negative_interaction",
        topology="pair",
        is_negative=True,
        user_query="Can drugX and drugY be combined?",
        entities=(
            EvalEntity("warfarin", "11289", "warfarin", "Canonical"),
            EvalEntity("ibuprofen", "5640", "ibuprofen", "Canonical"),
        ),
        ground_truth_interactions=(),
    )
    noisy_pos_out = QARunOutput(
        query_id="q_ev_01",
        system_name="hybrid",
        retrieved_context="evidence + distractors",
        retrieved_pairs=[("1191", "11289"), ("1191", "5640"), ("11289", "5640")],
    )
    noisy_neg_out = QARunOutput(
        query_id="q_ev_neg",
        system_name="hybrid",
        retrieved_context="distractor doc",
        retrieved_pairs=[("1191", "5640")],
    )
    noisy_metrics = evidence_scorer.score_run(
        [pos_item, neg_item], [noisy_pos_out, noisy_neg_out]
    )
    assert noisy_metrics.evidence_ddi_recall == 1.0
    assert noisy_metrics.evidence_ddi_precision == 0.25
    assert noisy_metrics.context_noise_ratio == 0.75
    assert noisy_metrics.negative_clean_context_rate == 0.0
    assert noisy_metrics.total_retrieved_pairs == 4
    assert noisy_metrics.distractor_retrieved_pairs == 3

    # Regression test: extra intermediate KG nodes in linked_rxcuis must never push entity_linking_rate > 1.0
    kg_out = QARunOutput(
        query_id="q_ev_01",
        system_name="kg_ddi",
        retrieved_context="kg evidence",
        retrieved_pairs=[("1191", "11289")],
        linked_rxcuis=["1191", "11289", "5640"],
        pairwise_statuses={"11289|1191": "DDI_FOUND"},
    )
    kg_metrics = evidence_scorer.score_run([pos_item], [kg_out])
    assert kg_metrics.entity_linking_rate == 1.0
    assert kg_metrics.unresolved_entity_rate == 0.0

    # Regression test: duplicate predicted pairs in LLM JSON must be deduplicated cleanly
    scorer = QAScorer(normalizer)
    dup_out = QARunOutput(
        query_id="q_ev_01",
        system_name="hybrid",
        retrieved_context="evidence text",
        retrieved_pairs=[("1191", "11289")],
        llm_output=LLMOutput(
            has_interaction=True,
            interactions=[
                LLMInteractionItem(drug_a="warfarin", drug_b="aspirin", severity="Major"),
                LLMInteractionItem(drug_a="aspirin", drug_b="warfarin", severity="Major"),
            ],
            answer="Duplicate pair entry.",
        ),
    )
    dup_metrics = scorer.score_run([pos_item], [dup_out])
    assert dup_metrics.pairwise_precision == 1.0
    assert dup_metrics.exact_pair_set_match_em == 1.0
