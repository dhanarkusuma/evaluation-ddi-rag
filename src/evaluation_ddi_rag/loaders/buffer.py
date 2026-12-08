from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from evaluation_ddi_rag.config import DatasetConfig
from evaluation_ddi_rag.loaders.concepts import RxNormReferenceConceptsLoader
from evaluation_ddi_rag.loaders.ddi import DDInterDatasetLoader
from evaluation_ddi_rag.loaders.normalization import freeze_sequence_map
from evaluation_ddi_rag.loaders.protocols import (
    DDIDatasetLoader,
    ReferenceConceptsLoader,
    SubstanceResolverLoader,
)
from evaluation_ddi_rag.loaders.resolver import (
    CompositeDrugNameResolver,
    RxNormResolverLoader,
    SubstanceConcept,
)
from evaluation_ddi_rag.models import (
    CategorySeverity,
    EntitySurfaceProfile,
    UnresolvedDDIPair,
)


@dataclass(frozen=True, slots=True)
class KnowledgeBuffer:
    """Immutable in-memory knowledge store for RxNorm substances, surfaces, and DDInter pairs."""

    # ddi_loader requirement
    # rxcui_substance_resolver {key: name, value: rxcui}
    rxcui_substance_resolver: dict[str, str]

    # synonym_ref_loader {key: synonym_name, value: rxcui}
    synonym_ref_loader: dict[str, str]

    # ddi positive & ddi negative requirement
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]]
    unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]
    substance_loader: set[str]

    # surface_form requirement (immutable tuples, uncapped for normalizer/linker resolution)
    # brand_ref_concept {key: ingredient RxCUI, values: list of brand names}
    brand_ref_concept: dict[str, tuple[str, ...]]
    # product_ref_concept {key: pin/in RxCUI, values: list of product names}
    product_ref_concept: dict[str, tuple[str, ...]]
    precise_ref_concept: dict[str, tuple[str, ...]]

    rxcui_to_substance_concept: dict[str, SubstanceConcept]
    synonym_ref_concept: dict[str, tuple[str, ...]]
    single_in_brands: set[str]
    single_pin_brands: set[str]
    homogeneous_brands: set[str]
    pin_to_in_rxcui: dict[str, str]
    in_to_pin_rxcuis: dict[str, tuple[str, ...]]
    resolved_ddi_rows: int
    unresolved_ddi_rows: int
    total_raw_ddi_rows: int

    # K2 PRODUCT_CAP-aligned surface eligibility maps (None -> uncapped fallback)
    capped_brand_ref_concept: dict[str, tuple[str, ...]] | None = None
    capped_product_ref_concept: dict[str, tuple[str, ...]] | None = None

    @property
    def unique_unresolved_pairs(self) -> int:
        return len(self.unresolved_ddi_loader)

    @property
    def unique_ddi_pairs(self) -> int:
        return len(self.ddi_loader)

    def is_single_ingredient_brand(self, brand: str) -> bool:
        """Check if brand is a single-ingredient brand (1-to-1 formulation)."""
        return brand in self.single_in_brands or brand in self.single_pin_brands

    def get_surface_profile(self, rxcui: str) -> EntitySurfaceProfile:
        """Return an immutable EntitySurfaceProfile directly from REF tables (zero-copy).

        Uses brand_ref_concept, product_ref_concept, and synonym_ref_concept only.
        precise_ref_concept is intentionally excluded in Phase 1 (deferred to Phase 2).
        """
        concept = self.rxcui_to_substance_concept.get(rxcui)
        tty = concept.tty if concept is not None else "IN"
        canonical_name = concept.name if concept is not None else ""
        root_cui = self.pin_to_in_rxcui.get(rxcui, rxcui)
        return EntitySurfaceProfile(
            rxcui=rxcui,
            canonical_name=canonical_name,
            tty=tty,
            root_in_rxcui=root_cui,
            brands=self.brand_ref_concept.get(rxcui, ()),
            products=self.product_ref_concept.get(rxcui, ()),
            synonyms=self.synonym_ref_concept.get(rxcui, ()),
        )

    def has_non_canonical_surface(self, rxcui: str) -> bool:
        """Return True iff rxcui has at least one Brand, Product, or Synonym surface form."""
        return bool(
            self.brand_ref_concept.get(rxcui)
            or self.product_ref_concept.get(rxcui)
            or self.synonym_ref_concept.get(rxcui)
        )

    @classmethod
    def from_config(cls, config: DatasetConfig) -> KnowledgeBuffer:
        """Load and initialize KnowledgeBuffer from DatasetConfig."""
        return KnowledgeBufferBuilder().build(config)

    def summary(self) -> dict[str, int]:
        """Compute summary statistics for all loaded components."""
        return KnowledgeBufferStats.compute_summary(self)


class KnowledgeBufferBuilder:
    """Assembles an immutable `KnowledgeBuffer` via injectable loader protocols (SRP + DIP)."""

    def __init__(
        self,
        *,
        resolver_loader: SubstanceResolverLoader | None = None,
        concepts_loader: ReferenceConceptsLoader | None = None,
        ddi_loader: DDIDatasetLoader | None = None,
    ) -> None:
        self._resolver_loader: SubstanceResolverLoader = (
            resolver_loader if resolver_loader is not None else RxNormResolverLoader()
        )
        self._concepts_loader: ReferenceConceptsLoader = (
            concepts_loader
            if concepts_loader is not None
            else RxNormReferenceConceptsLoader()
        )
        self._ddi_loader: DDIDatasetLoader = (
            ddi_loader if ddi_loader is not None else DDInterDatasetLoader()
        )

    def build(self, config: DatasetConfig) -> KnowledgeBuffer:
        """Execute all loader stages, freeze surface collections, and return a `KnowledgeBuffer`."""
        resolver_result = self._resolver_loader.load(config)
        concepts_result = self._concepts_loader.load(config, resolver_result)
        drug_resolver = CompositeDrugNameResolver(
            rxcui_substance_resolver=resolver_result.rxcui_substance_resolver,
            synonym_ref_loader=resolver_result.synonym_ref_loader,
        )
        ddi_result = self._ddi_loader.load(config, drug_resolver)

        full_pin_to_in = self._merge_pin_to_in_mapping(
            resolver_result.pin_to_in_rxcui,
            concepts_result.brand_rxcui_to_in,
        )
        capped_brand_ref_concept = (
            freeze_sequence_map(concepts_result.capped_brand_ref_concept)
            if config.product_cap is not None
            else None
        )
        capped_product_ref_concept = (
            freeze_sequence_map(concepts_result.capped_product_ref_concept)
            if config.product_cap is not None
            else None
        )

        return KnowledgeBuffer(
            substance_loader=resolver_result.substance_loader,
            rxcui_substance_resolver=resolver_result.rxcui_substance_resolver,
            synonym_ref_loader=resolver_result.synonym_ref_loader,
            synonym_ref_concept=freeze_sequence_map(
                resolver_result.synonym_ref_concept
            ),
            precise_ref_concept=freeze_sequence_map(
                concepts_result.precise_ref_concept
            ),
            brand_ref_concept=freeze_sequence_map(concepts_result.brand_ref_concept),
            product_ref_concept=freeze_sequence_map(
                concepts_result.product_ref_concept
            ),
            capped_brand_ref_concept=capped_brand_ref_concept,
            capped_product_ref_concept=capped_product_ref_concept,
            single_in_brands=concepts_result.single_in_brands,
            single_pin_brands=concepts_result.single_pin_brands,
            homogeneous_brands=concepts_result.homogeneous_brands,
            ddi_loader=ddi_result.ddi_loader,
            unresolved_ddi_loader=ddi_result.unresolved_ddi_loader,
            rxcui_to_substance_concept=resolver_result.rxcui_to_substance_concept,
            pin_to_in_rxcui=full_pin_to_in,
            in_to_pin_rxcuis=freeze_sequence_map(resolver_result.in_to_pin_rxcuis),
            resolved_ddi_rows=ddi_result.resolved_rows,
            unresolved_ddi_rows=ddi_result.unresolved_rows,
            total_raw_ddi_rows=ddi_result.total_raw_rows,
        )

    @staticmethod
    def _merge_pin_to_in_mapping(
        pin_to_in_rxcui: Mapping[str, str],
        brand_rxcui_to_in: Mapping[str, str],
    ) -> dict[str, str]:
        """Merge brand/product-to-IN links so non-canonical CUIs resolve to their root IN."""
        merged = dict(pin_to_in_rxcui)
        for cui, in_cui in brand_rxcui_to_in.items():
            merged.setdefault(cui, in_cui)
        return merged


class KnowledgeBufferStats:
    """Computes aggregate summary counts for a `KnowledgeBuffer` (SRP)."""

    @classmethod
    def compute_summary(cls, buffer: KnowledgeBuffer) -> dict[str, int]:
        """Return summary statistics covering substances, brands, and DDI pair breakdowns."""
        in_substances, pin_substances = cls._count_substance_ttys(buffer)
        in_in_pairs, in_pin_pairs, pin_pin_pairs = cls._count_ddi_pair_ttys(buffer)

        return {
            "in_substances": in_substances,
            "pin_substances": pin_substances,
            "total_substances": len(buffer.substance_loader),
            "homogeneous_brands": len(buffer.homogeneous_brands),
            "single_in_brands": len(buffer.single_in_brands),
            "single_pin_brands": len(buffer.single_pin_brands),
            "resolved_ddi_rows": buffer.resolved_ddi_rows,
            "unresolved_ddi_rows": buffer.unresolved_ddi_rows,
            "total_raw_ddi_rows": buffer.total_raw_ddi_rows,
            "unique_ddi_pairs": len(buffer.ddi_loader),
            "unique_unresolved_ddi_pairs": len(buffer.unresolved_ddi_loader),
            "unique_unresolved_pairs": len(buffer.unresolved_ddi_loader),
            "in_in_pairs": in_in_pairs,
            "in_pin_pairs": in_pin_pairs,
            "pin_pin_pairs": pin_pin_pairs,
        }

    @staticmethod
    def _count_substance_ttys(buffer: KnowledgeBuffer) -> tuple[int, int]:
        in_count = sum(
            1
            for substance in buffer.rxcui_to_substance_concept.values()
            if substance.tty == "IN"
        )
        pin_count = sum(
            1
            for substance in buffer.rxcui_to_substance_concept.values()
            if substance.tty == "PIN"
        )
        return in_count, pin_count

    @staticmethod
    def _count_ddi_pair_ttys(buffer: KnowledgeBuffer) -> tuple[int, int, int]:
        in_in_pairs = 0
        in_pin_pairs = 0
        pin_pin_pairs = 0

        for cui_a, cui_b in buffer.ddi_loader:
            concept_a = buffer.rxcui_to_substance_concept.get(cui_a)
            concept_b = buffer.rxcui_to_substance_concept.get(cui_b)
            tty_a = concept_a.tty if concept_a is not None else ""
            tty_b = concept_b.tty if concept_b is not None else ""

            if tty_a == "IN" and tty_b == "IN":
                in_in_pairs += 1
            elif (tty_a == "IN" and tty_b == "PIN") or (
                tty_a == "PIN" and tty_b == "IN"
            ):
                in_pin_pairs += 1
            elif tty_a == "PIN" and tty_b == "PIN":
                pin_pin_pairs += 1

        return in_in_pairs, in_pin_pairs, pin_pin_pairs
