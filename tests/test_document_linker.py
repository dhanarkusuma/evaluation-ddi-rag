from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

from evaluation_ddi_rag.cli import main
from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.document_linker import (
    DocumentLinker,
    DocumentLinkerConfig,
    IndexedDocument,
    JsonlDocumentBuffer,
    KnowledgeLevel,
    LinkedGroupRecord,
    SurfaceLinkingIndex,
    generate_doc_id,
    load_sampled_groups,
    write_linked_groups,
)
from evaluation_ddi_rag.fetchers.ddi_fetcher import DDIFetcher
from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.loaders.resolver import SubstanceConcept
from evaluation_ddi_rag.models import CategorySeverity

# ==============================================================================
# 1. Config & Environment Unit Tests
# ==============================================================================


def test_config_from_env_valid(tmp_path: Path) -> None:
    doc_dir = tmp_path / "output"
    k0_dir = doc_dir / "K0"
    k0_dir.mkdir(parents=True)
    doc_file = k0_dir / "documents.jsonl"
    doc_file.write_text('{"doc_id": "doc_1", "doc_type": "DDI"}\n')
    sample_file = tmp_path / "samples.jsonl"
    sample_file.write_text('{"base_group_id": "g1"}\n')

    cfg = DocumentLinkerConfig.from_env(
        env_path=None,
        base_dir=tmp_path,
        knowledge_level="k0",
        document_dir=doc_dir,
        sample_group_path=sample_file,
    )
    assert cfg.knowledge_level == "K0"
    assert cfg.document_dir == doc_dir
    assert cfg.level_dir == k0_dir
    assert cfg.document_file == doc_file
    assert cfg.sample_group_path == sample_file
    assert cfg.manifest_file is None
    assert cfg.strict_validation is True


def test_config_from_env_invalid_knowledge_level(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid knowledge_level 'K9'"):
        DocumentLinkerConfig.from_env(
            env_path=None,
            base_dir=tmp_path,
            knowledge_level="K9",
            document_dir=tmp_path,
            sample_group_path=tmp_path / "dummy.jsonl",
        )

    with pytest.raises(
        ValueError, match="Missing required configuration 'KNOWLEDGE_LEVEL'"
    ):
        DocumentLinkerConfig.from_env(
            env_path=None,
            base_dir=tmp_path,
            knowledge_level=None,
            document_dir=tmp_path,
            sample_group_path=tmp_path / "dummy.jsonl",
        )


def test_config_from_env_missing_level_dir(tmp_path: Path) -> None:
    sample_file = tmp_path / "samples.jsonl"
    sample_file.write_text('{"base_group_id": "g1"}\n')
    with pytest.raises(
        FileNotFoundError, match="Corpus level directory does not exist"
    ):
        DocumentLinkerConfig.from_env(
            env_path=None,
            base_dir=tmp_path,
            knowledge_level="K1",
            document_dir=tmp_path / "nonexistent",
            sample_group_path=sample_file,
        )


def test_config_from_env_missing_sample_path(tmp_path: Path) -> None:
    k0_dir = tmp_path / "output" / "K0"
    k0_dir.mkdir(parents=True)
    (k0_dir / "documents.jsonl").write_text('{"doc_id": "doc_1"}\n')

    with pytest.raises(FileNotFoundError, match="Sampled groups file does not exist"):
        DocumentLinkerConfig.from_env(
            env_path=None,
            base_dir=tmp_path,
            knowledge_level="K0",
            document_dir=tmp_path / "output",
            sample_group_path=tmp_path / "nonexistent.jsonl",
        )


def test_config_from_env_fallback_to_bm25_and_manifest_check(tmp_path: Path) -> None:
    k1_dir = tmp_path / "output" / "K1"
    k1_dir.mkdir(parents=True)
    bm25_file = k1_dir / "bm25_index.jsonl"
    bm25_file.write_text('{"doc_id": "doc_1"}\n')
    manifest_file = k1_dir / "manifest.json"
    manifest_file.write_text(json.dumps({"knowledge_level": "K1"}))
    sample_file = tmp_path / "samples.jsonl"
    sample_file.write_text('{"base_group_id": "g1"}\n')

    cfg = DocumentLinkerConfig.from_env(
        env_path=None,
        base_dir=tmp_path,
        knowledge_level="K1",
        document_dir=tmp_path / "output",
        sample_group_path=sample_file,
    )
    assert cfg.document_file == bm25_file
    assert cfg.manifest_file == manifest_file

    # Manifest mismatch fail-fast check
    manifest_file.write_text(json.dumps({"knowledge_level": "K2"}))
    with pytest.raises(ValueError, match="Knowledge level mismatch"):
        DocumentLinkerConfig.from_env(
            env_path=None,
            base_dir=tmp_path,
            knowledge_level="K1",
            document_dir=tmp_path / "output",
            sample_group_path=sample_file,
        )


# ==============================================================================
# 2. Sampled Groups I/O Unit Tests
# ==============================================================================


def test_load_and_write_sampled_groups_jsonl_and_json(tmp_path: Path) -> None:
    # 1. JSONL load
    jsonl_file = tmp_path / "sample.jsonl"
    jsonl_file.write_text(
        '{"base_group_id": "g1", "val": 1}\n\n{"base_group_id": "g2", "val": 2}\n'
    )
    loaded_jsonl = load_sampled_groups(jsonl_file)
    assert len(loaded_jsonl) == 2
    assert loaded_jsonl[0]["base_group_id"] == "g1"

    # 2. JSON load
    json_file = tmp_path / "sample.json"
    json_file.write_text(json.dumps([{"base_group_id": "g3", "val": 3}]))
    loaded_json = load_sampled_groups(json_file)
    assert len(loaded_json) == 1
    assert loaded_json[0]["base_group_id"] == "g3"

    # 3. Missing file
    with pytest.raises(FileNotFoundError):
        load_sampled_groups(tmp_path / "missing.jsonl")

    # 4. Malformed JSON
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("invalid json\n")
    with pytest.raises(ValueError, match="Invalid JSON at line 1"):
        load_sampled_groups(bad_jsonl)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"not": "a list"}')
    with pytest.raises(TypeError, match="Expected top-level JSON list"):
        load_sampled_groups(bad_json)

    # 5. Write linked groups (jsonl vs json)
    rec = LinkedGroupRecord(
        raw_group={"base_group_id": "g1", "orig_attr": "safe"},
        knowledge_level="K0",
        expected_docs=(),
    )
    out_jsonl = tmp_path / "out.jsonl"
    write_linked_groups([rec], out_jsonl)
    written_data = json.loads(out_jsonl.read_text().strip())
    assert written_data["base_group_id"] == "g1"
    assert written_data["orig_attr"] == "safe"
    assert written_data["knowledge_level"] == "K0"
    assert written_data["expected_docs"] == []

    out_json = tmp_path / "nested" / "out.json"
    write_linked_groups([rec], out_json)
    written_json = json.loads(out_json.read_text().strip())
    assert len(written_json) == 1
    assert written_json[0]["orig_attr"] == "safe"


# ==============================================================================
# 3. Synthetic Fixture & Store Loader Unit Tests
# ==============================================================================


def test_jsonl_document_buffer_from_config_streaming(tmp_path: Path) -> None:
    k0_dir = tmp_path / "output" / "K0"
    k0_dir.mkdir(parents=True)
    doc_path = k0_dir / "documents.jsonl"
    doc_lines = [
        json.dumps(
            {
                "doc_id": "doc_ddi_1",
                "doc_type": "DDI",
                "text": "DDI text",
                "metadata": {
                    "doc_level": "D0",
                    "knowledge_level": "K0",
                    "entity_ids": ["DD1", "DD2"],
                    "resolved_rxcuis": ["100", "200"],
                },
            }
        ),
        json.dumps(
            {
                "doc_id": "doc_prod_1",
                "doc_type": "PRODUCT",
                "text": "Brand: Locoid.\nProduct: hydrocortisone butyrate 1 MG/ML [Locoid].\nActive ingredients: hydrocortisone.",
                "metadata": {
                    "doc_level": "D2",
                    "knowledge_level": "K0",
                    "entity_ids": ["P1", "B1"],
                    "resolved_rxcuis": ["100"],
                },
            }
        ),
    ]
    doc_path.write_text("\n".join(doc_lines) + "\n")
    sample_file = tmp_path / "samples.jsonl"
    sample_file.write_text('{"base_group_id": "g1"}\n')

    cfg = DocumentLinkerConfig.from_env(
        env_path=None,
        base_dir=tmp_path,
        knowledge_level="K0",
        document_dir=tmp_path / "output",
        sample_group_path=sample_file,
    )
    buffer = JsonlDocumentBuffer.from_config(cfg)

    assert len(buffer) == 2
    assert buffer.contains("doc_ddi_1")
    assert buffer.get_ddi_by_rxcui_pair("100", "200") is not None
    assert buffer.get_ddi_by_rxcui_pair("200", "100") is not None
    assert len(buffer.get_k0_products_by_brand("Locoid")) == 1
    assert (
        buffer.get_k0_product_by_name("hydrocortisone butyrate 1 MG/ML [Locoid]")
        is not None
    )


# ==============================================================================
# 4. Core DocumentLinker Synthetic Scenario Tests
# ==============================================================================


def _make_synthetic_kb() -> tuple[KnowledgeBuffer, DDIFetcher, SurfaceLinkingIndex]:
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

    ddi_loader = {
        ("2551", "5492"): major_fact,
        ("103468", "2551"): unknown_fact,
        ("10106", "11289"): major_fact,
        ("10689", "32937"): major_fact,
        ("103468", "7646"): moderate_fact,
        ("236486", "5492"): moderate_fact,
        ("11289", "7646"): moderate_fact,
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
) -> JsonlDocumentBuffer:
    docs: list[IndexedDocument] = []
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
        all_prods = set(surface_index.product_name_to_product_rxcui.values())
        for ps in surface_index.brand_to_product_rxcuis.values():
            all_prods.update(ps)
        for p in all_prods:
            docs.append(
                IndexedDocument(
                    doc_id=generate_doc_id("PRODUCT", [p], part="0"),
                    doc_type="PRODUCT",
                    doc_level="D2",
                    knowledge_level="K0",
                    entity_ids=(p, "B"),
                    resolved_rxcuis=(),
                )
            )
    elif level == "K1":
        for cui in kb.substance_loader:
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


def test_core_linking_scenarios_and_retargeting() -> None:
    kb, fetcher, surface_index = _make_synthetic_kb()
    store_k2 = _make_store("K2", kb, surface_index)
    linker_k2 = DocumentLinker("K2", fetcher, surface_index, store_k2)

    # 1. Pure IN-IN
    pure_group = {
        "base_group_id": "pure_1",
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
    res_pure = linker_k2.link_group(pure_group)
    assert res_pure.expected_docs[0].resolution_type == "IN-IN"
    assert res_pure.expected_docs[0].was_retargeted is False

    # 2. Surface-narrowed explicit override
    retarget_group = {
        "base_group_id": "retarget_1",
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
    res_retarget = linker_k2.link_group(retarget_group)
    assert res_retarget.expected_docs[0].resolution_type == "IN-PIN-EXPLICIT"
    assert res_retarget.expected_docs[0].was_retargeted is True
    assert res_retarget.has_retargeted_interaction is True


# ==============================================================================
# 5. CLI Unit Tests
# ==============================================================================


def test_cli_link_docs_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["link-docs", "--help"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert "Enrich Stage 3 sampled groups with validated ground-truth" in captured.out


def test_cli_link_docs_missing_config_returns_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["link-docs", "--env-file", str(tmp_path / "nonexistent.env")])
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "[ERROR]" in captured.err


# ==============================================================================
# 6. Live Corpus Smoke Test (Conditional on output/K* presence)
# ==============================================================================


@pytest.mark.skipif(
    not Path("output/K0/documents.jsonl").is_file()
    or not Path("sampled_groups.jsonl").is_file(),
    reason="Live output/K* corpora or sampled_groups.jsonl not present",
)
def test_live_corpus_linking_k0_k1_k2(tmp_path: Path) -> None:
    dataset_cfg = DatasetConfig.from_env()
    kb = KnowledgeBuffer.from_config(dataset_cfg)
    fetcher = DDIFetcher.from_buffer(kb)
    surface_index = SurfaceLinkingIndex.from_config(dataset_cfg, kb)
    raw_groups = load_sampled_groups(Path("sampled_groups.jsonl"))

    for kl in ("K0", "K1", "K2"):
        typed_kl = cast(KnowledgeLevel, kl)
        linker_cfg = DocumentLinkerConfig.from_env(
            knowledge_level=typed_kl,
            document_dir="output",
            sample_group_path="sampled_groups.jsonl",
            strict_validation=True,
        )
        store = JsonlDocumentBuffer.from_config(linker_cfg)
        linker = DocumentLinker(typed_kl, fetcher, surface_index, store)
        linked = linker.link_raw_groups(raw_groups)
        summary = linker.summarize(linked)

        assert summary.total_groups == len(raw_groups)
        assert summary.validation_error_count == 0
        assert summary.counts_by_doc_type["DDI"] == 800
        if kl == "K0":
            assert summary.counts_by_doc_type["INGREDIENT"] > 0
            assert summary.counts_by_doc_type["PRODUCT"] > 0
        elif kl == "K1":
            assert summary.counts_by_doc_type["INGREDIENT"] == 0
            assert summary.counts_by_doc_type["PRODUCT"] > 0
        elif kl == "K2":
            assert summary.counts_by_doc_type["INGREDIENT"] == 0
            assert summary.counts_by_doc_type["PRODUCT"] == 0
