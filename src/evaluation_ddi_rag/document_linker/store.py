from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, cast, runtime_checkable

from evaluation_ddi_rag.document_linker.config import DocumentLinkerConfig
from evaluation_ddi_rag.document_linker.models import DocType, KnowledgeLevel


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """Lightweight metadata-only projection of a corpus JSONL document.

    Full document `text` and dense vectors (`embedding.npy`) are intentionally
    omitted so the entire corpus index fits in ~48-58 MB RAM with O(1) lookup.
    """

    doc_id: str
    doc_type: DocType
    doc_level: str
    knowledge_level: KnowledgeLevel
    entity_ids: tuple[str, ...]
    resolved_rxcuis: tuple[str, ...]


@runtime_checkable
class DocumentStore(Protocol):
    """Read-only lookup protocol abstracting the indexed RAG corpus store.

    Decouples `DocumentLinker` from the concrete storage backend (local JSONL
    buffer, in-memory test fake, or future external adapter).
    """

    @property
    def knowledge_level(self) -> KnowledgeLevel: ...

    def __len__(self) -> int: ...

    def contains(self, doc_id: str) -> bool: ...

    def get(self, doc_id: str) -> IndexedDocument | None: ...

    def get_ddi_by_rxcui_pair(
        self, rxcui_a: str, rxcui_b: str
    ) -> IndexedDocument | None: ...

    def get_k0_products_by_brand(
        self, brand_name: str
    ) -> tuple[IndexedDocument, ...]: ...

    def get_k0_product_by_name(self, product_name: str) -> IndexedDocument | None: ...


@dataclass(frozen=True, slots=True)
class JsonlDocumentBuffer:
    """In-memory metadata-only corpus buffer backed by local JSONL artifacts.

    Memory & Streaming Contract:
        - `from_config()` streams `config.document_file` (`documents.jsonl` or
          fallback `bm25_index.jsonl`) line-by-line and discards raw `text`
          immediately after indexing metadata (never touches `embedding.npy`).
        - All lookups execute in O(1) hash-table time.
    """

    knowledge_level: KnowledgeLevel
    docs_by_id: dict[str, IndexedDocument]
    ddi_by_rxcui_pair: dict[tuple[str, str], IndexedDocument] = field(
        default_factory=dict
    )
    k0_products_by_brand: dict[str, tuple[IndexedDocument, ...]] = field(
        default_factory=dict
    )
    k0_product_by_name: dict[str, IndexedDocument] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.docs_by_id)

    def contains(self, doc_id: str) -> bool:
        return doc_id in self.docs_by_id

    def get(self, doc_id: str) -> IndexedDocument | None:
        return self.docs_by_id.get(doc_id)

    def get_ddi_by_rxcui_pair(
        self, rxcui_a: str, rxcui_b: str
    ) -> IndexedDocument | None:
        pair_key = (rxcui_a, rxcui_b) if rxcui_a < rxcui_b else (rxcui_b, rxcui_a)
        return self.ddi_by_rxcui_pair.get(pair_key)

    def get_k0_products_by_brand(self, brand_name: str) -> tuple[IndexedDocument, ...]:
        return self.k0_products_by_brand.get(brand_name.strip().lower(), ())

    def get_k0_product_by_name(self, product_name: str) -> IndexedDocument | None:
        return self.k0_product_by_name.get(product_name.strip().lower())

    @classmethod
    def from_documents(
        cls,
        knowledge_level: KnowledgeLevel,
        documents: Iterable[IndexedDocument],
        *,
        k0_products_by_brand: Mapping[str, tuple[IndexedDocument, ...]] | None = None,
        k0_product_by_name: Mapping[str, IndexedDocument] | None = None,
    ) -> JsonlDocumentBuffer:
        """Build an in-memory buffer directly from pre-parsed `IndexedDocument` records.

        Useful for unit tests and in-memory pipelines without touching disk.
        """
        docs_by_id: dict[str, IndexedDocument] = {}
        ddi_by_rxcui_pair: dict[tuple[str, str], IndexedDocument] = {}

        for doc in documents:
            if doc.knowledge_level != knowledge_level:
                raise ValueError(
                    f"Document '{doc.doc_id}' has knowledge_level='{doc.knowledge_level}', "
                    f"expected '{knowledge_level}'."
                )
            docs_by_id[doc.doc_id] = doc
            if doc.doc_type == "DDI" and len(doc.resolved_rxcuis) == 2:
                a, b = doc.resolved_rxcuis
                pair_key = (a, b) if a < b else (b, a)
                ddi_by_rxcui_pair[pair_key] = doc

        normalized_brand_map = (
            {k.strip().lower(): v for k, v in k0_products_by_brand.items()}
            if k0_products_by_brand is not None
            else {}
        )
        normalized_product_map = (
            {k.strip().lower(): v for k, v in k0_product_by_name.items()}
            if k0_product_by_name is not None
            else {}
        )

        return cls(
            knowledge_level=knowledge_level,
            docs_by_id=docs_by_id,
            ddi_by_rxcui_pair=ddi_by_rxcui_pair,
            k0_products_by_brand=normalized_brand_map,
            k0_product_by_name=normalized_product_map,
        )

    @classmethod
    def from_config(cls, config: DocumentLinkerConfig) -> JsonlDocumentBuffer:
        """Stream `config.document_file` into a lightweight metadata-only buffer."""
        docs_by_id: dict[str, IndexedDocument] = {}
        ddi_by_rxcui_pair: dict[tuple[str, str], IndexedDocument] = {}
        k0_products_by_brand: dict[str, list[IndexedDocument]] = {}
        k0_product_by_name: dict[str, IndexedDocument] = {}

        kl = config.knowledge_level
        with open(config.document_file, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                obj = json.loads(line_str)
                doc_id = str(obj["doc_id"]).strip()
                doc_type = cast(DocType, str(obj["doc_type"]).strip())
                meta = obj.get("metadata", {})

                doc_level = str(meta.get("doc_level", ""))
                raw_entity_ids = meta.get("entity_ids", [])
                entity_ids = tuple(
                    str(eid).strip()
                    for eid in raw_entity_ids
                    if eid is not None and str(eid).strip()
                )
                raw_rxcuis = meta.get("resolved_rxcuis", [])
                resolved_rxcuis = tuple(
                    str(rc).strip()
                    for rc in raw_rxcuis
                    if rc is not None and str(rc).strip()
                )

                indexed = IndexedDocument(
                    doc_id=doc_id,
                    doc_type=doc_type,
                    doc_level=doc_level,
                    knowledge_level=kl,
                    entity_ids=entity_ids,
                    resolved_rxcuis=resolved_rxcuis,
                )
                docs_by_id[doc_id] = indexed

                if doc_type == "DDI" and len(resolved_rxcuis) == 2:
                    a, b = resolved_rxcuis
                    pair_key = (a, b) if a < b else (b, a)
                    ddi_by_rxcui_pair[pair_key] = indexed

                if kl == "K0" and doc_type == "PRODUCT":
                    text = obj.get("text", "")
                    for text_line in text.splitlines()[:2]:
                        if text_line.startswith("Brand: "):
                            brand_name = text_line[7:].rstrip(".").strip().lower()
                            if brand_name:
                                k0_products_by_brand.setdefault(brand_name, []).append(
                                    indexed
                                )
                        elif text_line.startswith("Product: "):
                            prod_name = text_line[9:].rstrip(".").strip().lower()
                            if prod_name:
                                k0_product_by_name[prod_name] = indexed

        k0_brand_tuples = {k: tuple(v) for k, v in k0_products_by_brand.items()}

        return cls(
            knowledge_level=kl,
            docs_by_id=docs_by_id,
            ddi_by_rxcui_pair=ddi_by_rxcui_pair,
            k0_products_by_brand=k0_brand_tuples,
            k0_product_by_name=k0_product_by_name,
        )
