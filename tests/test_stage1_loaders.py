from __future__ import annotations

from pathlib import Path

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer


def test_substance_loader_counts(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify len(buffer.substance_loader) == 18_406 (14,718 IN + 3,688 PIN)."""
    summary = knowledge_buffer.summary()
    assert summary["in_substances"] == 14_718
    assert summary["pin_substances"] == 3_688
    assert summary["total_substances"] == 18_406
    assert len(knowledge_buffer.substance_loader) == 18_406


def test_ddi_loader_counts_and_breakdown(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify len(buffer.ddi_loader) == 133_455 with exact breakdown:

    129,310 IN–IN, 4,121 IN–PIN, and 24 PIN–PIN.
    """
    summary = knowledge_buffer.summary()
    assert summary["unique_ddi_pairs"] == 133_455
    assert len(knowledge_buffer.ddi_loader) == 133_455
    assert summary["in_in_pairs"] == 129_310
    assert summary["in_pin_pairs"] == 4_121
    assert summary["pin_pin_pairs"] == 24
    assert summary["resolved_ddi_rows"] == 184_246


def test_brand_ref_concept_filters(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify homogeneous brands (5,104), single-IN brands (4,034), and single-PIN brands (1,204).

    Includes Coumadin (11289), Prilosec (7646), Tylenol (161), Advil (5640),
    and Edarbi (1091642). Also includes multi-ingredient homogeneous brands like Edarbyclor
    under each of its constituent substances while distinguishing 1-to-1 single ingredient brands.
    """
    summary = knowledge_buffer.summary()
    assert summary["homogeneous_brands"] == 5_104
    assert len(knowledge_buffer.homogeneous_brands) == 5_104
    assert summary["single_in_brands"] == 4_034
    assert summary["single_pin_brands"] == 1_204

    # Single-IN brands check
    assert "Coumadin" in knowledge_buffer.brand_ref_concept.get("11289", ())
    assert "Prilosec" in knowledge_buffer.brand_ref_concept.get("7646", ())
    assert "Tylenol" in knowledge_buffer.brand_ref_concept.get("161", ())
    assert "Advil" in knowledge_buffer.brand_ref_concept.get("5640", ())
    assert knowledge_buffer.is_single_ingredient_brand("Tylenol")
    assert knowledge_buffer.is_single_ingredient_brand("Coumadin")

    # Single-PIN brand check
    assert "Edarbi" in knowledge_buffer.brand_ref_concept.get("1091642", ())
    assert knowledge_buffer.is_single_ingredient_brand("Edarbi")

    # Multi-substance homogeneous brand (Edarbyclor: azilsartan + chlorthalidone)
    # Indexed under both constituent INs and constituent PIN
    assert "Edarbyclor" in knowledge_buffer.brand_ref_concept.get(
        "1091643", ()
    )  # azilsartan (IN)
    assert "Edarbyclor" in knowledge_buffer.brand_ref_concept.get(
        "2409", ()
    )  # chlorthalidone (IN)
    assert "Edarbyclor" in knowledge_buffer.brand_ref_concept.get(
        "1091642", ()
    )  # azilsartan medoxomil (PIN)
    # But NOT a single-ingredient brand
    assert "Edarbyclor" not in knowledge_buffer.single_in_brands
    assert "Edarbyclor" not in knowledge_buffer.single_pin_brands
    assert not knowledge_buffer.is_single_ingredient_brand("Edarbyclor")


def test_product_ref_concept_coverage(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify product_ref_concept indexes products under all constituent IN and PIN keys

    without single-substance restriction.
    """
    total_mappings = sum(len(v) for v in knowledge_buffer.product_ref_concept.values())
    assert total_mappings == 16_652

    # Edarbyclor tablet product appears under constituent ingredients
    edarbyclor_prods_in = [
        p
        for p in knowledge_buffer.product_ref_concept.get("1091643", ())
        if "Edarbyclor" in p
    ]
    assert len(edarbyclor_prods_in) > 0

    edarbyclor_prods_pin = [
        p
        for p in knowledge_buffer.product_ref_concept.get("1091642", ())
        if "Edarbyclor" in p
    ]
    assert len(edarbyclor_prods_pin) > 0


def test_unresolved_ddi_loader(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify unresolved_ddi_loader contains exact 26,780 pairs across 38,137 rows,

    preserving DDInterID, partial RxCUI resolution, and CategorySeverity facts.
    """
    summary = knowledge_buffer.summary()
    assert summary["unresolved_ddi_rows"] == 38_137
    assert summary["unique_unresolved_ddi_pairs"] == 26_780
    assert summary["total_raw_ddi_rows"] == 222_383
    assert len(knowledge_buffer.unresolved_ddi_loader) == 26_780
    assert knowledge_buffer.unresolved_ddi_rows == 38_137
    assert knowledge_buffer.total_raw_ddi_rows == 222_383
    assert knowledge_buffer.unique_unresolved_pairs == 26_780
    assert (
        knowledge_buffer.resolved_ddi_rows + knowledge_buffer.unresolved_ddi_rows
        == knowledge_buffer.total_raw_ddi_rows
    )

    # 1 Resolved + 1 Unresolved participant pair
    pair_key = ("DDInter274", "DDInter582")
    assert pair_key in knowledge_buffer.unresolved_ddi_loader
    record = knowledge_buffer.unresolved_ddi_loader[pair_key]
    assert record.participant_a.ddinter_id == "DDInter274"
    assert record.participant_a.drug_name == "Calcium glubionate anhydrous"
    assert record.participant_a.rxcui is None
    assert not record.participant_a.is_resolved

    assert record.participant_b.ddinter_id == "DDInter582"
    assert record.participant_b.drug_name == "Dolutegravir"
    assert record.participant_b.rxcui == "1433868"
    assert record.participant_b.is_resolved

    assert record.pair_key == ("DDInter274", "DDInter582")
    assert record.name_key == ("calcium glubionate anhydrous", "dolutegravir")
    assert len(record.category_severities) > 0

    record_dict = record.to_dict()
    assert record_dict["pair_key"] == ["DDInter274", "DDInter582"]
    assert record_dict["participant_a"]["ddinter_id"] == "DDInter274"
    assert record_dict["participant_b"]["rxcui"] == "1433868"

    # Both participants unresolved pair
    both_unres_key = ("DDInter887", "DDInter934")
    assert both_unres_key in knowledge_buffer.unresolved_ddi_loader
    record_both = knowledge_buffer.unresolved_ddi_loader[both_unres_key]
    assert not record_both.participant_a.is_resolved
    assert not record_both.participant_b.is_resolved
    assert record_both.participant_a.rxcui is None
    assert record_both.participant_b.rxcui is None


def test_unknown_severity_retained(knowledge_buffer: KnowledgeBuffer) -> None:
    """Verify 'Unknown' severity interactions (e.g.

    ('161', '7646') for acetaminophen–omeprazole in code_A.csv)
    are present in buffer.ddi_loader with severity == 'Unknown'.
    """
    pair = ("161", "7646")  # min, max
    assert pair in knowledge_buffer.ddi_loader
    severities = [fact.severity for fact in knowledge_buffer.ddi_loader[pair]]
    assert "Unknown" in severities


def test_knowledge_buffer_immutable_tuples_and_pure_rxnorm_ref(
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify REF tables store immutable tuples and precise_ref_concept preserves pure RxNorm fidelity."""
    assert isinstance(knowledge_buffer.brand_ref_concept["11289"], tuple)
    assert isinstance(knowledge_buffer.product_ref_concept["11289"], tuple)
    assert isinstance(knowledge_buffer.precise_ref_concept["7646"], tuple)
    assert isinstance(knowledge_buffer.synonym_ref_concept["74"], tuple)
    assert "11289" not in knowledge_buffer.synonym_ref_concept
    assert isinstance(knowledge_buffer.in_to_pin_rxcuis["7646"], tuple)

    # Pure untouched RxNorm: precise_ref_concept has all 2,496 keys
    assert len(knowledge_buffer.precise_ref_concept) == 2_496

    # Retains both participating and non-participating PINs in pure RxNorm reference table
    lower_om_pins = [
        p.lower() for p in knowledge_buffer.precise_ref_concept.get("7646", ())
    ]
    assert "omeprazole magnesium" in lower_om_pins

    lower_trast_pins = [
        p.lower() for p in knowledge_buffer.precise_ref_concept.get("224905", ())
    ]
    assert "ado-trastuzumab emtansine" in lower_trast_pins
    assert "trastuzumab deruxtecan" in lower_trast_pins


def test_knowledge_buffer_surface_profile_and_pin_brand_isolation(
    knowledge_buffer: KnowledgeBuffer,
) -> None:
    """Verify zero-copy get_surface_profile on KnowledgeBuffer with PIN brand isolation and no precise_ingredients."""
    # 1. Canonical IN surface profile
    prof_warfarin = knowledge_buffer.get_surface_profile("11289")
    assert prof_warfarin.canonical_name == "warfarin"
    assert prof_warfarin.tty == "IN"
    assert prof_warfarin.root_in_rxcui == "11289"
    assert "Coumadin" in prof_warfarin.brands
    assert prof_warfarin.has_non_canonical
    assert knowledge_buffer.has_non_canonical_surface("11289")

    # precise_ingredients attribute removed from EntitySurfaceProfile in Phase 1
    assert not hasattr(prof_warfarin, "precise_ingredients")

    # 2. PIN surface profile
    prof_pin = knowledge_buffer.get_surface_profile("1371041")
    assert prof_pin.canonical_name == "ado-trastuzumab emtansine"
    assert prof_pin.tty == "PIN"
    assert prof_pin.root_in_rxcui == "224905"

    # 3. PIN brand isolation: PIN 2468230 (Pfizer BNT162b2) must NOT inherit Moderna's Mnexspike from parent IN
    prof_bnt = knowledge_buffer.get_surface_profile("2468230")
    for b in prof_bnt.brands:
        assert "Mnexspike" not in b


def test_solid_loader_protocols_and_builder_di(tmp_path: Path) -> None:
    """Verify SOLID protocol conformance, CompositeDrugNameResolver, and KnowledgeBufferBuilder DI."""
    from evaluation_ddi_rag.config import DatasetConfig
    from evaluation_ddi_rag.loaders import (
        CompositeDrugNameResolver,
        DDIDatasetLoader,
        DDILoaderResult,
        DDInterDatasetLoader,
        DrugNameResolver,
        K2ProductCapWindowPolicy,
        KnowledgeBufferBuilder,
        KnowledgeBufferStats,
        ReferenceConceptsLoader,
        ReferenceConceptsResult,
        RxNormReferenceConceptsLoader,
        RxNormResolverLoader,
        RxNormSynonymPolicy,
        SubstanceConcept,
        SubstanceResolverLoader,
        SubstanceResolverResult,
        SurfaceWindowPolicy,
        SynonymSurfacePolicy,
    )
    from evaluation_ddi_rag.models import CategorySeverity

    # 1. Runtime protocol conformance checks
    assert isinstance(RxNormResolverLoader(), SubstanceResolverLoader)
    assert isinstance(RxNormReferenceConceptsLoader(), ReferenceConceptsLoader)
    assert isinstance(DDInterDatasetLoader(), DDIDatasetLoader)
    assert isinstance(RxNormSynonymPolicy(), SynonymSurfacePolicy)
    assert isinstance(K2ProductCapWindowPolicy(), SurfaceWindowPolicy)

    # 2. CompositeDrugNameResolver precedence (canonical concept wins over synonym)
    resolver = CompositeDrugNameResolver(
        rxcui_substance_resolver={"warfarin": "11289"},
        synonym_ref_loader={"warfarin": "99999", "coumadin-syn": "11289"},
    )
    assert isinstance(resolver, DrugNameResolver)
    assert resolver.resolve("warfarin") == "11289"
    assert resolver.resolve("coumadin-syn") == "11289"
    assert resolver.resolve("unknown") is None

    # 3. KnowledgeBufferBuilder dependency injection with stub loaders (zero disk I/O)
    class _StubResolverLoader:
        def load(self, config: DatasetConfig) -> SubstanceResolverResult:
            return SubstanceResolverResult(
                substance_loader={"11289", "1191"},
                rxcui_substance_resolver={"warfarin": "11289", "aspirin": "1191"},
                synonym_ref_loader={},
                synonym_ref_concept={"11289": ["warfarin sodium"]},
                rxcui_to_substance_concept={
                    "11289": SubstanceConcept("warfarin", "IN"),
                    "1191": SubstanceConcept("aspirin", "IN"),
                },
                pin_to_in_rxcui={},
                in_to_pin_rxcuis={},
            )

    class _StubConceptsLoader:
        def load(
            self,
            config: DatasetConfig,
            resolver_result: SubstanceResolverResult,
        ) -> ReferenceConceptsResult:
            return ReferenceConceptsResult(
                precise_ref_concept={},
                brand_ref_concept={"11289": ["Coumadin"]},
                product_ref_concept={"11289": ["Coumadin 5 MG Oral Tablet"]},
                single_in_brands={"Coumadin"},
                single_pin_brands=set(),
                brand_rxcui_to_in={"202421": "11289"},
                homogeneous_brands={"Coumadin"},
                capped_brand_ref_concept={"11289": ["Coumadin"]},
                capped_product_ref_concept={"11289": ["Coumadin 5 MG Oral Tablet"]},
            )

    class _StubDDILoader:
        def load(
            self,
            config: DatasetConfig,
            resolver: DrugNameResolver,
        ) -> DDILoaderResult:
            cui_a = resolver.resolve("warfarin")
            cui_b = resolver.resolve("aspirin")
            assert cui_a == "11289" and cui_b == "1191"
            return DDILoaderResult(
                ddi_loader={
                    ("1191", "11289"): [
                        CategorySeverity("A", "Alimentary", "Major")
                    ]
                },
                unresolved_ddi_loader={},
                total_raw_rows=1,
                resolved_rows=1,
                unresolved_rows=0,
            )

    for fname in ("in.csv", "pin.csv", "in_syn.csv", "pin_syn.csv", "bp.csv"):
        (tmp_path / fname).touch()

    cfg = DatasetConfig(
        rxnorm_ingredients=tmp_path / "in.csv",
        rxnorm_precise_ingredient=tmp_path / "pin.csv",
        rxnorm_ingredient_synonyms=tmp_path / "in_syn.csv",
        rxnorm_precise_ingredient_synonyms=tmp_path / "pin_syn.csv",
        rxnorm_brand_products=tmp_path / "bp.csv",
        ddi_inter_dataset=tmp_path,
        product_cap=10,
    )
    buf = KnowledgeBufferBuilder(
        resolver_loader=_StubResolverLoader(),
        concepts_loader=_StubConceptsLoader(),
        ddi_loader=_StubDDILoader(),
    ).build(cfg)

    assert buf.pin_to_in_rxcui["202421"] == "11289"
    assert buf.brand_ref_concept["11289"] == ("Coumadin",)
    assert buf.capped_brand_ref_concept == {"11289": ("Coumadin",)}
    stats = KnowledgeBufferStats.compute_summary(buf)
    assert stats == buf.summary()
    assert stats["in_substances"] == 2
    assert stats["in_in_pairs"] == 1

