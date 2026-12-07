from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from evaluation_ddi_rag.config import DatasetConfig
    from evaluation_ddi_rag.loaders.concepts import ReferenceConceptsResult
    from evaluation_ddi_rag.loaders.ddi import DDILoaderResult
    from evaluation_ddi_rag.loaders.resolver import (
        SubstanceConcept,
        SubstanceResolverResult,
    )


@runtime_checkable
class DrugNameResolver(Protocol):
    """Segregated lookup contract resolving a lowercased drug/synonym string to an RxCUI."""

    def resolve(self, lower_name: str) -> str | None:
        """Return the origin RxCUI for a lowercased drug name or alias, or None."""
        ...


@runtime_checkable
class SynonymSurfacePolicy(Protocol):
    """Policy controlling which synonyms enter surface-sampling pools and how they are capped."""

    def is_allowed(
        self,
        alias_name: str,
        canonical_norm: str,
        sources: Sequence[str],
    ) -> bool:
        """Return True if `alias_name` is eligible for persisted surface sampling."""
        ...

    def finalize(self, aliases: Sequence[str]) -> list[str]:
        """Sort and optionally truncate eligible aliases deterministically."""
        ...


@runtime_checkable
class SurfaceWindowPolicy(Protocol):
    """Policy computing capped brand/product surface maps aligned with downstream retrieval caps."""

    def build_capped_maps(
        self,
        *,
        brand_ref_concept: Mapping[str, Sequence[str]],
        product_ref_concept: Mapping[str, Sequence[str]],
        raw_brands_by_cui: Mapping[str, Sequence[str]],
        raw_products_by_cui: Mapping[str, Sequence[str]],
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None,
        in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None,
        product_cap: int | None,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """Return `(capped_brand_ref_concept, capped_product_ref_concept)`."""
        ...


@runtime_checkable
class SubstanceResolverLoader(Protocol):
    """Loader contract producing canonical IN/PIN substance and synonym resolution maps."""

    def load(self, config: DatasetConfig) -> SubstanceResolverResult:
        """Load substance concepts, resolver indexes, and synonym surface maps."""
        ...


@runtime_checkable
class ReferenceConceptsLoader(Protocol):
    """Loader contract producing brand, product, and precise-ingredient reference maps."""

    def load(
        self,
        config: DatasetConfig,
        resolver_result: SubstanceResolverResult,
    ) -> ReferenceConceptsResult:
        """Load reference concept tables using already-loaded substance metadata."""
        ...


@runtime_checkable
class DDIDatasetLoader(Protocol):
    """Loader contract producing resolved and unresolved DDI interaction tables."""

    def load(
        self,
        config: DatasetConfig,
        resolver: DrugNameResolver,
    ) -> DDILoaderResult:
        """Load and resolve DDI interaction records using `resolver`."""
        ...
