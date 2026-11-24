from __future__ import annotations

import copy
from typing import Any

import pytest

from evaluation_ddi_rag.document_linker import (
    DocumentLinker,
    DocumentStore,
    IndexedDocument,
    JsonlDocumentBuffer,
    KnowledgeLevel,
    SurfaceLinkingIndex,
    generate_doc_id,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.loaders.resolver import SubstanceConcept
from evaluation_ddi_rag.models import CategorySeverity


def _make_synthetic_kb() -> tuple[KnowledgeBuffer, DDIFetcher, SurfaceLinkingIndex]:
    """Build a minimal, deterministic synthetic KnowledgeBuffer + DDIFetcher + SurfaceLinkingIndex."""
    concepts: dict[str, SubstanceConcept] = {
        "2551": SubstanceConcept("ciprofloxacin", "IN"),
        "5492": SubstanceConcept("hydrocortisone", "IN"),
        "103468": SubstanceConcept("hydrocortisone butyrate", "PIN"),
        "163524": SubstanceConcept("hydrocortisone cypionate", "PIN"),
        "10106": SubstanceConcept("streptokinase", "IN"),
        "11289": SubstanceConcept("warfarin", "IN"),
        "114194": SubstanceConcept("warfarin sodium", "PIN"),
        "32937": SubstanceConcept("paroxetine", "IN"),
        "436212": SubstanceConcept("paroxetine mesylate", "PIN"),
        "10689": SubstanceConcept("tramadol", "IN"),
        "7646": SubstanceConcept("omeprazole", "IN"),
        "236486": SubstanceConcept("omeprazole magnesium", "PIN"),
        "99900": SubstanceConcept("safe_distractor", "IN"),
    }

    pin_to_in = {
        "103468": "5492",
        "163524": "5492",
        "114194": "11289",
        "436212": "32937",
        "236486": "7646",
    }
    in_to_pins = {
        "5492": ("103468", "163524"),
        "11289": ("114194",),
        "32937": ("436212",),
        "7646": ("236486",),
    }

    major_fact = [CategorySeverity("A", "Alimentary", "Major")]
    unknown_fact = [CategorySeverity("D", "Dermatologicals", "Unknown")]
    moderate_fact = [CategorySeverity("B", "Blood", "Moderate")]

    ddi_loader: dict[tuple[str, str], list[CategorySeverity]] = {
        # Ciprofloxacin + Hydrocortisone (IN-IN, I1) AND explicit IN-PIN (I2)
        ("2551", "5492"): major_fact,
        ("103468", "2551"): unknown_fact,
        # Streptokinase + Warfarin (IN-IN only -> warfarin sodium inherits)
        ("10106", "11289"): major_fact,
        # Paroxetine + Tramadol (IN-IN only -> paroxetine mesylate inherits)
        ("10689", "32937"): major_fact,
        # Dual-branch PIN-PIN tie setup: (103468, 7646) AND (5492, 236486) both explicit!
        ("103468", "7646"): moderate_fact,
        ("236486", "5492"): moderate_fact,
        # Both-sides PIN-PIN inherited setup: (11289, 7646) IN-IN only
        ("11289", "7646"): moderate_fact,
        # Triangle edge to complete (10106, 11289, 7646)
        ("10106", "7646"): moderate_fact,
    }

    kb = KnowledgeBuffer(
        rxcui_substance_resolver={c.name.lower(): cui for cui, c in concepts.items()},
        synonym_ref_loader={"paroxetina": "32937"},
        ddi_loader=ddi_loader,
        unresolved_ddi_loader={},
        substance_loader=set(concepts.keys()),
        brand_ref_concept={},
        product_ref_concept={},
        precise_ref_concept={},
        rxcui_to_substance_concept=concepts,
        synonym_ref_concept={"32937": ("paroxetina",)},
        single_in_brands={
            "Locoid",
            "Brisdelle",
            "Coumadin",
            "MultiPinBrand",
            "SafeBrand",
        },
        single_pin_brands={"Locoid", "Brisdelle"},
        homogeneous_brands={
            "Locoid",
            "Brisdelle",
            "Coumadin",
            "MultiPinBrand",
            "SafeBrand",
        },
        pin_to_in_rxcui=pin_to_in,
        in_to_pin_rxcuis=in_to_pins,
        resolved_ddi_rows=len(ddi_loader),
        unresolved_ddi_rows=0,
        total_raw_ddi_rows=len(ddi_loader),
    )
    fetcher = DDIFetcher.from_buffer(kb)

    surface_index = SurfaceLinkingIndex(
        brand_to_pin_rxcuis={
            "locoid": ("103468",),
            "brisdelle": ("436212",),
            "multipinbrand": ("103468", "163524"),
        },
        product_to_pin_rxcuis={
            "warfarin sodium 6 mg oral tablet [jantoven]": ("114194",),
        },
        brand_to_product_rxcuis={
            "locoid": ("500001",),
            "brisdelle": ("500002",),
            "coumadin": ("500010", "500011", "500012"),
            "multipinbrand": ("500020",),
            "safebrand": ("500099",),
        },
        product_name_to_product_rxcui={
            "warfarin sodium 6 mg oral tablet [jantoven]": "500030",
        },
        rxcui_pair_to_ddinter_ids={
            ("2551", "5492"): ("DDInter1", "DDInter2"),
            ("103468", "2551"): ("DDInter1", "DDInter3"),
            ("10106", "11289"): ("DDInter4", "DDInter5"),
            ("10689", "32937"): ("DDInter6", "DDInter7"),
            ("103468", "7646"): ("DDInter3", "DDInter8"),
            ("236486", "5492"): ("DDInter2", "DDInter9"),
            ("11289", "7646"): ("DDInter5", "DDInter8"),
            ("10106", "7646"): ("DDInter4", "DDInter8"),
        },
    )
    return kb, fetcher, surface_index


def _make_store(
    level: KnowledgeLevel,
    kb: KnowledgeBuffer,
    surface_index: SurfaceLinkingIndex,
    *,
    omit_k1_pin_product: set[str] | None = None,
) -> JsonlDocumentBuffer:
    """Build a synthetic in-memory JsonlDocumentBuffer matching K0, K1, or K2."""
    docs: list[IndexedDocument] = []

    # DDI docs exist at all levels
    for pair_key, ddinter_ids in surface_index.rxcui_pair_to_ddinter_ids.items():
        docs.append(
            IndexedDocument(
                doc_id=generate_doc_id("DDI", ddinter_ids, part="0"),
                doc_type="DDI",
                doc_level="D0",
                knowledge_level=level,
                entity_ids=ddinter_ids,
                resolved_rxcuis=pair_key,
            )
        )

    if level == "K0":
        for cui in kb.substance_loader:
            docs.append(
                IndexedDocument(
                    doc_id=generate_doc_id("INGREDIENT", [cui], part="0"),
                    doc_type="INGREDIENT",
                    doc_level="D1",
                    knowledge_level="K0",
                    entity_ids=(cui,),
                    resolved_rxcuis=(cui,),
                )
            )
        all_prod_cuis = set(surface_index.product_name_to_product_rxcui.values())
        for cuis in surface_index.brand_to_product_rxcuis.values():
            all_prod_cuis.update(cuis)
        for p_cui in sorted(all_prod_cuis):
            docs.append(
                IndexedDocument(
                    doc_id=generate_doc_id("PRODUCT", [p_cui], part="0"),
                    doc_type="PRODUCT",
                    doc_level="D2",
                    knowledge_level="K0",
                    entity_ids=(p_cui, "BRAND_CUI"),
                    resolved_rxcuis=(),
                )
            )

    elif level == "K1":
        skip = omit_k1_pin_product or set()
        for cui in kb.substance_loader:
            if cui in skip:
                continue
            docs.append(
                IndexedDocument(
                    doc_id=generate_doc_id("PRODUCT", [cui], part="0"),
                    doc_type="PRODUCT",
                    doc_level="D1",
                    knowledge_level="K1",
                    entity_ids=(cui,),
                    resolved_rxcuis=(cui,),
                )
            )

    return JsonlDocumentBuffer.from_documents(level, docs)


def test_generate_doc_id_golden_hashes_and_validation() -> None:
    """Verify generate_doc_id matches verified live corpus hashes and rejects invalid inputs."""
    # Order invariance + golden hash from live output/K{0,1,2}/documents.jsonl
    assert (
        generate_doc_id("DDI", ["DDInter1", "DDInter1012"], part="0")
        == "doc_09645825c45e6388"
    )
    assert (
        generate_doc_id("DDI", ["DDInter1012", "DDInter1"], part="0")
        == "doc_09645825c45e6388"
    )
    assert (
        generate_doc_id("INGREDIENT", ["1000082"], part="0") == "doc_e59d224ef0fe7f75"
    )
    assert generate_doc_id("PRODUCT", ["1536549"], part="0") == "doc_23a7863e67bd168f"
    assert generate_doc_id("PRODUCT", ["1000082"], part="0") == "doc_82bcfa6852d8efc1"

    with pytest.raises(ValueError, match="doc_type"):
        generate_doc_id("   ", ["1000082"])
    with pytest.raises(ValueError, match="empty"):
        generate_doc_id("DDI", [])
    with pytest.raises(ValueError, match="blank"):
        generate_doc_id("DDI", ["DDInter1", "  "])


def test_jsonl_buffer_satisfies_document_store_protocol() -> None:
    """Verify JsonlDocumentBuffer satisfies the runtime-checkable DocumentStore Protocol."""
    kb, _, surface_index = _make_synthetic_kb()
    store = _make_store("K2", kb, surface_index)
    assert isinstance(store, DocumentStore)
    assert len(store) == len(surface_index.rxcui_pair_to_ddinter_ids)


def test_surface_induced_explicit_pin_override_retargeting() -> None:
    """Scenario 2: IN-IN (ciprofloxacin + hydrocortisone) with Brand 'Locoid' narrows
    to hydrocortisone butyrate (PIN: 103468) and retargets to explicit IN-PIN doc I2.
    """
    kb, fetcher, surface_index = _make_synthetic_kb()
    store = _make_store("K2", kb, surface_index)
    linker = DocumentLinker("K2", fetcher, surface_index, store)

    raw_group: dict[str, Any] = {
        "base_group_id": "mixed_retarget_01",
        "sampling_type": "mixed_complexity",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "ciprofloxacin",
                "rxcui": "2551",
                "surface_form": "ciprofloxacin",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "hydrocortisone",
                "rxcui": "5492",
                "surface_form": "Locoid",
                "entity_type": "Brand",
            },
        ],
        "interacting_pairs": [["2551", "5492"]],
        "non_interacting_pairs": [],
    }
    snapshot = copy.deepcopy(raw_group)

    linked = linker.link_group(raw_group)

    # Original caller dict must never be mutated
    assert raw_group == snapshot
    assert linked.has_retargeted_interaction is True
    assert len(linked.expected_docs) == 1

    ddi_doc = linked.expected_docs[0]
    assert ddi_doc.doc_id == generate_doc_id("DDI", ["DDInter1", "DDInter3"])
    assert ddi_doc.resolution_type == "IN-PIN-EXPLICIT"
    assert ddi_doc.rxcuis == ("103468", "2551")
    assert ddi_doc.sampled_pair == ("2551", "5492")
    assert ddi_doc.was_retargeted is True

    # Non-destructive output payload
    out = linked.to_dict()
    assert out["base_group_id"] == "mixed_retarget_01"
    assert out["interacting_pairs"] == [["2551", "5492"]]
    assert out["knowledge_level"] == "K2"
    assert len(out["expected_docs"]) == 1


def test_surface_induced_inherited_fallback_and_k0_bridges() -> None:
    """Scenario 3: paroxetine -> Brisdelle narrows to PIN 436212 with no explicit DDI,
    so it falls back to IN-IN (paroxetine + tramadol) as IN-PIN-INHERITED without retargeting,
    and in K0 links DDI + INGREDIENT (PIN->IN bridge) + PRODUCT (Brand bridge).
    """
    kb, fetcher, surface_index = _make_synthetic_kb()
    store_k0 = _make_store("K0", kb, surface_index)
    linker_k0 = DocumentLinker("K0", fetcher, surface_index, store_k0)

    raw_group = {
        "base_group_id": "mixed_inherit_01",
        "sampling_type": "mixed_complexity",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "paroxetine",
                "rxcui": "32937",
                "surface_form": "Brisdelle",
                "entity_type": "Brand",
            },
            {
                "canonical_name": "tramadol",
                "rxcui": "10689",
                "surface_form": "tramadol",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [["10689", "32937"]],
        "non_interacting_pairs": [],
    }

    linked = linker_k0.link_group(raw_group)
    assert linked.has_retargeted_interaction is False
    assert [d.doc_type for d in linked.expected_docs] == [
        "DDI",
        "INGREDIENT",
        "PRODUCT",
    ]

    ddi_doc, ing_doc, prod_doc = linked.expected_docs
    assert ddi_doc.doc_id == generate_doc_id("DDI", ["DDInter6", "DDInter7"])
    assert ddi_doc.resolution_type == "IN-PIN-INHERITED"
    assert ddi_doc.was_retargeted is False

    assert ing_doc.doc_id == generate_doc_id("INGREDIENT", ["436212"])
    assert ing_doc.role == "pin_to_in_bridge"

    assert prod_doc.doc_id == generate_doc_id("PRODUCT", ["500002"])
    assert prod_doc.role == "brand_bridge"
    assert prod_doc.match_mode == "any"


def test_same_group_across_k0_k1_k2_and_k1_pin_fallback() -> None:
    """Scenario 4: Sampled IN-PIN-INHERITED group linked across K0, K1 (with root_in fallback), and K2."""
    kb, fetcher, surface_index = _make_synthetic_kb()

    raw_group = {
        "base_group_id": "mixed_0009",
        "sampling_type": "mixed_complexity",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "streptokinase",
                "rxcui": "10106",
                "surface_form": "streptokinase",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "warfarin sodium",
                "rxcui": "114194",
                "surface_form": "warfarin sodium 6 MG Oral Tablet [Jantoven]",
                "entity_type": "Product",
            },
        ],
        "interacting_pairs": [["10106", "114194"]],
        "non_interacting_pairs": [],
    }

    # K0: DDI + INGREDIENT (PIN->IN) + PRODUCT (exact 1 SKU)
    linker_k0 = DocumentLinker(
        "K0", fetcher, surface_index, _make_store("K0", kb, surface_index)
    )
    res_k0 = linker_k0.link_group(raw_group)
    assert [d.doc_type for d in res_k0.expected_docs] == [
        "DDI",
        "INGREDIENT",
        "PRODUCT",
    ]
    assert res_k0.expected_docs[0].resolution_type == "IN-PIN-INHERITED"
    assert res_k0.expected_docs[1].doc_id == generate_doc_id("INGREDIENT", ["114194"])
    assert res_k0.expected_docs[2].doc_id == generate_doc_id("PRODUCT", ["500030"])
    assert res_k0.expected_docs[2].match_mode == "all"

    # K1 (direct PIN PRODUCT hit)
    linker_k1 = DocumentLinker(
        "K1", fetcher, surface_index, _make_store("K1", kb, surface_index)
    )
    res_k1 = linker_k1.link_group(raw_group)
    assert [d.doc_type for d in res_k1.expected_docs] == ["DDI", "PRODUCT"]
    assert res_k1.expected_docs[1].doc_id == generate_doc_id("PRODUCT", ["114194"])

    # K1 (fallback to parent IN 11289 when PIN 114194 lacks a dedicated K1 PRODUCT doc)
    linker_k1_fb = DocumentLinker(
        "K1",
        fetcher,
        surface_index,
        _make_store("K1", kb, surface_index, omit_k1_pin_product={"114194"}),
    )
    res_k1_fb = linker_k1_fb.link_group(raw_group)
    assert [d.doc_type for d in res_k1_fb.expected_docs] == ["DDI", "PRODUCT"]
    assert res_k1_fb.expected_docs[1].doc_id == generate_doc_id("PRODUCT", ["11289"])

    # K2: DDI only
    linker_k2 = DocumentLinker(
        "K2", fetcher, surface_index, _make_store("K2", kb, surface_index)
    )
    res_k2 = linker_k2.link_group(raw_group)
    assert [d.doc_type for d in res_k2.expected_docs] == ["DDI"]
    assert res_k2.expected_docs[0].doc_id == generate_doc_id(
        "DDI", ["DDInter4", "DDInter5"]
    )


def test_k0_multi_sku_brand_and_synonym_and_ambiguous_multi_pin() -> None:
    """Verify K0 multi-SKU Brand uses match_mode='any', Synonym uses INGREDIENT,
    and multi-PIN Brand flags ambiguous_pin_surface without guessing.
    """
    kb, fetcher, surface_index = _make_synthetic_kb()
    store_k0 = _make_store("K0", kb, surface_index)
    linker_k0 = DocumentLinker("K0", fetcher, surface_index, store_k0)

    # Multi-SKU Brand (Coumadin -> 3 SKU PRODUCT docs) + Synonym (paroxetina)
    group_brand = {
        "base_group_id": "multi_sku_01",
        "sampling_type": "high_level_full_brand_alias",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "warfarin",
                "rxcui": "11289",
                "surface_form": "Coumadin",
                "entity_type": "Brand",
            },
            {
                "canonical_name": "streptokinase",
                "rxcui": "10106",
                "surface_form": "streptokinase",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [["10106", "11289"]],
        "non_interacting_pairs": [],
    }
    res_brand = linker_k0.link_group(group_brand)
    prod_docs = [d for d in res_brand.expected_docs if d.doc_type == "PRODUCT"]
    assert len(prod_docs) == 3
    assert all(d.match_mode == "any" for d in prod_docs)
    assert len({d.match_group for d in prod_docs}) == 1
    assert [d.doc_id for d in prod_docs] == sorted(d.doc_id for d in prod_docs)

    # Synonym entity -> K0 INGREDIENT synonym_bridge
    group_syn = {
        "base_group_id": "syn_01",
        "sampling_type": "mixed_complexity",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "paroxetine",
                "rxcui": "32937",
                "surface_form": "paroxetina",
                "entity_type": "Synonym",
            },
            {
                "canonical_name": "tramadol",
                "rxcui": "10689",
                "surface_form": "tramadol",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [["10689", "32937"]],
        "non_interacting_pairs": [],
    }
    res_syn = linker_k0.link_group(group_syn)
    ing_docs = [d for d in res_syn.expected_docs if d.doc_type == "INGREDIENT"]
    assert len(ing_docs) == 1
    assert ing_docs[0].role == "synonym_bridge"
    assert ing_docs[0].surface_form == "paroxetina"

    # Ambiguous multi-PIN brand stays on parent IN (5492), never guesses PIN
    group_ambig = {
        "base_group_id": "ambig_01",
        "sampling_type": "mixed_complexity",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "ciprofloxacin",
                "rxcui": "2551",
                "surface_form": "ciprofloxacin",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "hydrocortisone",
                "rxcui": "5492",
                "surface_form": "MultiPinBrand",
                "entity_type": "Brand",
            },
        ],
        "interacting_pairs": [["2551", "5492"]],
        "non_interacting_pairs": [],
    }
    res_ambig = linker_k0.link_group(group_ambig)
    ambig_ent = next(e for e in res_ambig.resolved_entities if e.rxcui == "5492")
    assert ambig_ent.ambiguous_pin_surface is True
    assert ambig_ent.narrowed_by_surface is False
    assert ambig_ent.effective_rxcui == "5492"
    assert res_ambig.expected_docs[0].resolution_type == "IN-IN"
    assert res_ambig.expected_docs[0].was_retargeted is False


def test_dual_branch_pin_pin_partial_and_both_sides_inherited() -> None:
    """Verify dual-branch PIN-PIN partial inheritance preserves BOTH explicit IN-PIN docs,
    and both-sides PIN-PIN inheritance falls back to parent IN-IN with both K0 INGREDIENT bridges.
    """
    kb, fetcher, surface_index = _make_synthetic_kb()
    store_k0 = _make_store("K0", kb, surface_index)
    linker_k0 = DocumentLinker("K0", fetcher, surface_index, store_k0)

    # Dual-branch tie: (103468, 236486) -> both (103468, 7646) and (236486, 5492) exist!
    group_dual = {
        "base_group_id": "dual_pin_01",
        "sampling_type": "one_interaction",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "hydrocortisone butyrate",
                "rxcui": "103468",
                "surface_form": "hydrocortisone butyrate",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "omeprazole magnesium",
                "rxcui": "236486",
                "surface_form": "omeprazole magnesium",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [["103468", "236486"]],
        "non_interacting_pairs": [],
    }
    res_dual = linker_k0.link_group(group_dual)
    ddi_docs = [d for d in res_dual.expected_docs if d.doc_type == "DDI"]
    assert len(ddi_docs) == 2
    assert all(d.resolution_type == "PIN-PIN-INHERITED-PARTIAL" for d in ddi_docs)
    assert res_dual.dual_branch_inherited_count == 1

    # Both-sides PIN-PIN inherited: (114194, 236486) -> parent IN-IN (11289, 7646)
    group_both = {
        "base_group_id": "both_pin_01",
        "sampling_type": "one_interaction",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "warfarin sodium",
                "rxcui": "114194",
                "surface_form": "warfarin sodium",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "omeprazole magnesium",
                "rxcui": "236486",
                "surface_form": "omeprazole magnesium",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [["114194", "236486"]],
        "non_interacting_pairs": [],
    }
    res_both = linker_k0.link_group(group_both)
    assert res_both.expected_docs[0].resolution_type == "PIN-PIN-INHERITED"
    ing_ids = {d.doc_id for d in res_both.expected_docs if d.doc_type == "INGREDIENT"}
    assert ing_ids == {
        generate_doc_id("INGREDIENT", ["114194"]),
        generate_doc_id("INGREDIENT", ["236486"]),
    }


def test_triangle_deduplication_distractor_toggle_and_summarize() -> None:
    """Verify shared entity bridge docs are deduplicated in triangles, distractor
    bridge inclusion respects `include_distractor_bridges`, and `summarize()` aggregates accurately.
    """
    kb, fetcher, surface_index = _make_synthetic_kb()
    store_k1 = _make_store("K1", kb, surface_index)

    triangle_group = {
        "base_group_id": "tri_01",
        "sampling_type": "mixed_complexity",
        "topology": "triangle",
        "entities": [
            {
                "canonical_name": "streptokinase",
                "rxcui": "10106",
                "surface_form": "streptokinase",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "warfarin",
                "rxcui": "11289",
                "surface_form": "Coumadin",
                "entity_type": "Brand",
            },
            {
                "canonical_name": "omeprazole",
                "rxcui": "7646",
                "surface_form": "omeprazole",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [
            ["10106", "11289"],
            ["11289", "7646"],
            ["10106", "7646"],
        ],
        "non_interacting_pairs": [],
    }

    distractor_group = {
        "base_group_id": "multi_01",
        "sampling_type": "mixed_complexity",
        "topology": "one_interaction_multi",
        "entities": [
            {
                "canonical_name": "streptokinase",
                "rxcui": "10106",
                "surface_form": "streptokinase",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "warfarin",
                "rxcui": "11289",
                "surface_form": "warfarin",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "safe_distractor",
                "rxcui": "99900",
                "surface_form": "SafeBrand",
                "entity_type": "Brand",
            },
        ],
        "interacting_pairs": [["10106", "11289"]],
        "non_interacting_pairs": [["10106", "99900"], ["11289", "99900"]],
    }

    linker_default = DocumentLinker(
        "K1", fetcher, surface_index, store_k1, include_distractor_bridges=False
    )
    records = linker_default.link_raw_groups([triangle_group, distractor_group])

    # Triangle: 3 DDI docs + 1 deduplicated Coumadin K1 PRODUCT doc
    tri_res = records[0]
    assert [d.doc_type for d in tri_res.expected_docs] == [
        "DDI",
        "DDI",
        "DDI",
        "PRODUCT",
    ]
    assert len(set(tri_res.expected_doc_ids)) == len(tri_res.expected_doc_ids)

    # Distractor excluded by default
    dist_res = records[1]
    assert [d.doc_type for d in dist_res.expected_docs] == ["DDI"]

    # Distractor included when opted in
    linker_with_dist = DocumentLinker(
        "K1", fetcher, surface_index, store_k1, include_distractor_bridges=True
    )
    dist_res_inc = linker_with_dist.link_group(distractor_group)
    assert [d.doc_type for d in dist_res_inc.expected_docs] == ["DDI", "PRODUCT"]
    assert dist_res_inc.expected_docs[1].doc_id == generate_doc_id("PRODUCT", ["99900"])

    # Summary checks
    summary = linker_default.summarize(records)
    assert summary.knowledge_level == "K1"
    assert summary.total_groups == 2
    assert summary.total_expected_docs == 5
    assert summary.counts_by_doc_type == {"DDI": 4, "INGREDIENT": 0, "PRODUCT": 1}
    assert summary.counts_by_resolution_type["IN-IN"] == 4
    assert summary.validation_error_count == 0


def test_fail_fast_guards_and_non_strict_error_collection() -> None:
    """Verify level mismatch, missing corpus doc, and topology safety violations fail fast."""
    kb, fetcher, surface_index = _make_synthetic_kb()
    store_k0 = _make_store("K0", kb, surface_index)

    # Store/linker knowledge_level mismatch
    with pytest.raises(ValueError, match="does not match"):
        DocumentLinker("K2", fetcher, surface_index, store_k0)

    # Empty store -> strict raises ValueError, non-strict collects validation_errors
    empty_k2 = JsonlDocumentBuffer.from_documents("K2", ())
    group = {
        "base_group_id": "missing_01",
        "sampling_type": "one_interaction",
        "topology": "pair",
        "entities": [
            {
                "canonical_name": "streptokinase",
                "rxcui": "10106",
                "surface_form": "streptokinase",
                "entity_type": "Canonical",
            },
            {
                "canonical_name": "warfarin",
                "rxcui": "11289",
                "surface_form": "warfarin",
                "entity_type": "Canonical",
            },
        ],
        "interacting_pairs": [["10106", "11289"]],
        "non_interacting_pairs": [],
    }

    strict_linker = DocumentLinker(
        "K2", fetcher, surface_index, empty_k2, strict_validation=True
    )
    with pytest.raises(ValueError, match="not found"):
        strict_linker.link_group(group)

    lenient_linker = DocumentLinker(
        "K2", fetcher, surface_index, empty_k2, strict_validation=False
    )
    res = lenient_linker.link_group(group)
    assert len(res.expected_docs) == 0
    assert len(res.validation_errors) == 1

    # Topology safety guard: non_interacting_pair that actually interacts fails fast
    bad_topology_group = {
        **group,
        "non_interacting_pairs": [["10106", "11289"]],
    }
    valid_k2 = _make_store("K2", kb, surface_index)
    linker_k2 = DocumentLinker("K2", fetcher, surface_index, valid_k2)
    with pytest.raises(ValueError, match="Topology safety violation"):
        linker_k2.link_group(bad_topology_group)
