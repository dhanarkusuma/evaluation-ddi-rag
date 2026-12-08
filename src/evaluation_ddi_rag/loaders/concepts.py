from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from evaluation_ddi_rag.loaders.normalization import (
    append_unique_ci,
    extract_composition_rxcuis,
    normalize_name,
    parse_composition_dicts,
)
from evaluation_ddi_rag.loaders.protocols import SurfaceWindowPolicy
from evaluation_ddi_rag.loaders.resolver import SubstanceConcept

if TYPE_CHECKING:
    from evaluation_ddi_rag.config import DatasetConfig
    from evaluation_ddi_rag.loaders.resolver import SubstanceResolverResult


@dataclass(frozen=True, slots=True)
class ReferenceConceptsResult:
    precise_ref_concept: dict[str, list[str]]
    brand_ref_concept: dict[str, list[str]]
    product_ref_concept: dict[str, list[str]]
    single_in_brands: set[str]
    single_pin_brands: set[str]
    brand_rxcui_to_in: dict[str, str]
    homogeneous_brands: set[str]
    capped_brand_ref_concept: dict[str, list[str]] = field(default_factory=dict)
    capped_product_ref_concept: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _BrandProductRow:
    """Parsed representation of a single row from `rx_norm_brand_products.csv`."""

    brand_cui: str
    brand_name: str
    product_cui: str
    product_name: str
    in_cuis: frozenset[str]
    pin_cuis: frozenset[str]
    in_malformed: bool
    pin_malformed: bool

    @property
    def linked_cuis(self) -> frozenset[str]:
        return self.in_cuis | self.pin_cuis

    @property
    def is_valid_k2_product_row(self) -> bool:
        return bool(
            self.brand_cui
            and self.brand_cui.lower() != "nan"
            and self.product_cui
            and self.product_cui.lower() != "nan"
            and not self.in_malformed
            and not self.pin_malformed
            and self.linked_cuis
        )


@dataclass(slots=True)
class _BrandProductAccumulator:
    """Mutable working state collected during the single pass over brand-product rows."""

    brand_ref_concept: dict[str, list[str]] = field(default_factory=dict)
    product_ref_concept: dict[str, list[str]] = field(default_factory=dict)
    single_in_brands: set[str] = field(default_factory=set)
    single_pin_brands: set[str] = field(default_factory=set)
    homogeneous_brands: set[str] = field(default_factory=set)
    brand_rxcui_to_in: dict[str, str] = field(default_factory=dict)

    # brand_in_sets: {key: brand_name, values: set of ingredients <composition>}
    brand_in_sets: dict[str, set[frozenset[str]]] = field(default_factory=dict)

    # brand_in_sets: {key: brand_name, values: set of ingredients <composition>}
    brand_pin_sets: dict[str, set[frozenset[str]]] = field(default_factory=dict)

    # brand_cui_in_sets: {key: brand (rxcui), values: set of ingredients <composition>}
    brand_cui_in_sets: dict[str, set[frozenset[str]]] = field(default_factory=dict)

    # product_cui_in_sets: {key: product (rxcui), values: str of ingredient rxcui}
    # only append when len(in_cuis) == 1
    product_cui_in_sets: dict[str, str] = field(default_factory=dict)

    seen_products: dict[str, set[str]] = field(default_factory=dict)
    seen_brands: dict[str, set[str]] = field(default_factory=dict)

    # Raw ddi-rag-aligned indexes deduplicated by product_rxcui for exact PRODUCT_CAP windowing
    seen_valid_product_rxcuis: set[str] = field(default_factory=set)
    raw_brands_by_cui: dict[str, list[str]] = field(default_factory=dict)
    raw_products_by_cui: dict[str, list[str]] = field(default_factory=dict)


class PreciseRefConceptLoader:
    """Loads pure RxNorm `IN rxcui -> list[PIN name]` reference mappings."""

    def load(self, precise_ingredients_path: Path) -> dict[str, list[str]]:
        """Load precise_ref_concept mapping: IN rxcui -> list of PIN names."""
        precise_ref_concept: dict[str, list[str]] = {}
        seen_pin_names: dict[str, set[str]] = {}

        with open(precise_ingredients_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                in_cui = row["rxcui_ingredient"].strip()
                pin_name = row["name"].strip()
                if not in_cui or not pin_name:
                    continue
                append_unique_ci(precise_ref_concept, seen_pin_names, in_cui, pin_name)

        return precise_ref_concept


class K2ProductCapWindowPolicy:
    """Computes `ddi-rag` `K2` top-`product_cap` filtered brand/product surface pools."""

    @staticmethod
    def _dedup_sort_and_cap_names(
        names: Sequence[str],
        cap: int | None,
    ) -> set[str]:
        """Replicate `ddi-rag` `ParticipantResolver.get_products_and_brands` normalized window."""
        seen_norm: set[str] = set()
        deduped: list[str] = []
        for name in names:
            norm = normalize_name(name)
            if norm and norm not in seen_norm:
                seen_norm.add(norm)
                deduped.append(name)
        deduped.sort(key=lambda s: s.lower())
        if cap is not None and cap > 0:
            deduped = deduped[:cap]
        return {normalize_name(s) for s in deduped}

    @staticmethod
    def _is_in_concept(
        cui: str,
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None,
    ) -> bool:
        if rxcui_to_substance_concept is None:
            return True
        concept = rxcui_to_substance_concept.get(cui)
        return concept.tty == "IN" if concept is not None else True

    @staticmethod
    def _collect_candidate_names(
        cui: str,
        *,
        is_in: bool,
        raw_by_cui: Mapping[str, Sequence[str]],
        in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None,
    ) -> list[str]:
        candidates = list(raw_by_cui.get(cui, ()))
        if is_in and in_to_pin_rxcuis is not None:
            for pin_cui in in_to_pin_rxcuis.get(cui, ()):
                if pin_cui != cui:
                    candidates.extend(raw_by_cui.get(pin_cui, ()))
        return candidates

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
        """Filter brand/product surface maps to entries inside `ddi-rag`'s `PRODUCT_CAP` window."""
        if product_cap is None or product_cap <= 0:
            return (
                {k: list(v) for k, v in brand_ref_concept.items()},
                {k: list(v) for k, v in product_ref_concept.items()},
            )

        all_cuis = set(brand_ref_concept.keys()) | set(product_ref_concept.keys())
        capped_brands: dict[str, list[str]] = {}
        capped_products: dict[str, list[str]] = {}

        for cui in all_cuis:
            is_in = self._is_in_concept(cui, rxcui_to_substance_concept)
            cand_brands = self._collect_candidate_names(
                cui,
                is_in=is_in,
                raw_by_cui=raw_brands_by_cui,
                in_to_pin_rxcuis=in_to_pin_rxcuis,
            )
            cand_prods = self._collect_candidate_names(
                cui,
                is_in=is_in,
                raw_by_cui=raw_products_by_cui,
                in_to_pin_rxcuis=in_to_pin_rxcuis,
            )

            allowed_brands = self._dedup_sort_and_cap_names(cand_brands, product_cap)
            allowed_prods = self._dedup_sort_and_cap_names(cand_prods, product_cap)

            kept_brands = [
                b
                for b in brand_ref_concept.get(cui, ())
                if normalize_name(b) in allowed_brands
            ]
            if kept_brands:
                capped_brands[cui] = kept_brands

            kept_prods = [
                p
                for p in product_ref_concept.get(cui, ())
                if normalize_name(p) in allowed_prods
            ]
            if kept_prods:
                capped_products[cui] = kept_prods

        return capped_brands, capped_products


class BrandProductRefLoader:
    """Loads brand/product surface mappings, homogeneity sets, and optional K2-capped pools."""

    def __init__(self, window_policy: SurfaceWindowPolicy | None = None) -> None:
        self._window_policy: SurfaceWindowPolicy = (
            window_policy if window_policy is not None else K2ProductCapWindowPolicy()
        )

    def load(
        self,
        brand_products_path: Path,
        *,
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None = None,
        in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None = None,
        product_cap: int | None = None,
    ) -> tuple[
        dict[str, list[str]],
        dict[str, list[str]],
        set[str],
        set[str],
        dict[str, str],
        set[str],
        dict[str, list[str]],
        dict[str, list[str]],
    ]:
        """Parse `brand_products_path` and build uncapped + capped brand/product tables."""
        acc = _BrandProductAccumulator()

        with open(brand_products_path, "r", encoding="utf-8") as f:
            for raw_row in csv.DictReader(f):
                parsed = self._parse_row(raw_row)
                self._record_row(parsed, acc)

        self._classify_and_index_in_brands(acc)
        self._index_homogeneous_pin_brands(acc)
        self._build_brand_rxcui_to_in(acc)

        capped_brand_ref, capped_product_ref = self._window_policy.build_capped_maps(
            brand_ref_concept=acc.brand_ref_concept,
            product_ref_concept=acc.product_ref_concept,
            raw_brands_by_cui=acc.raw_brands_by_cui,
            raw_products_by_cui=acc.raw_products_by_cui,
            rxcui_to_substance_concept=rxcui_to_substance_concept,
            in_to_pin_rxcuis=in_to_pin_rxcuis,
            product_cap=product_cap,
        )

        return (
            acc.brand_ref_concept,
            acc.product_ref_concept,
            acc.single_in_brands,
            acc.single_pin_brands,
            acc.brand_rxcui_to_in,
            acc.homogeneous_brands,
            capped_brand_ref,
            capped_product_ref,
        )

    @staticmethod
    def _parse_row(row: Mapping[str, str]) -> _BrandProductRow:
        brand_cui = (
            row.get("brand_rxcui") or row.get("rx_cui") or row.get("rxcui") or ""
        ).strip()
        brand_name = (row.get("brand_name") or row.get("name") or "").strip()
        product_cui = row.get("product_rxcui", "").strip()
        product_name = row.get("product_name", "").strip()

        in_list, in_malformed = parse_composition_dicts(row.get("ingredients", ""))
        pin_list, pin_malformed = parse_composition_dicts(
            row.get("precise_ingredients", "")
        )

        return _BrandProductRow(
            brand_cui=brand_cui,
            brand_name=brand_name,
            product_cui=product_cui,
            product_name=product_name,
            in_cuis=extract_composition_rxcuis(in_list),
            pin_cuis=extract_composition_rxcuis(pin_list),
            in_malformed=in_malformed,
            pin_malformed=pin_malformed,
        )

    @staticmethod
    def _record_row(parsed: _BrandProductRow, acc: _BrandProductAccumulator) -> None:
        acc.brand_in_sets.setdefault(parsed.brand_name, set()).add(parsed.in_cuis)
        acc.brand_pin_sets.setdefault(parsed.brand_name, set()).add(parsed.pin_cuis)

        if parsed.brand_cui:
            acc.brand_cui_in_sets.setdefault(parsed.brand_cui, set()).add(
                parsed.in_cuis
            )

        if len(parsed.in_cuis) == 1 and parsed.product_cui:
            acc.product_cui_in_sets[parsed.product_cui] = next(iter(parsed.in_cuis))

        for cui in parsed.in_cuis:
            append_unique_ci(
                acc.product_ref_concept, acc.seen_products, cui, parsed.product_name
            )
        for cui in parsed.pin_cuis:
            append_unique_ci(
                acc.product_ref_concept, acc.seen_products, cui, parsed.product_name
            )

        if (
            parsed.is_valid_k2_product_row
            and parsed.product_cui not in acc.seen_valid_product_rxcuis
        ):
            acc.seen_valid_product_rxcuis.add(parsed.product_cui)
            for cui in parsed.linked_cuis:
                acc.raw_brands_by_cui.setdefault(cui, []).append(parsed.brand_name)
                acc.raw_products_by_cui.setdefault(cui, []).append(parsed.product_name)

    @staticmethod
    def _classify_and_index_in_brands(acc: _BrandProductAccumulator) -> None:
        """Identify homogeneous IN brands, single-IN/single-PIN brands, and index IN brands."""
        for brand_name, in_sets in acc.brand_in_sets.items():
            if len(in_sets) != 1:
                continue

            acc.homogeneous_brands.add(brand_name)
            in_set = next(iter(in_sets))
            if len(in_set) == 1:
                acc.single_in_brands.add(brand_name)
                pin_sets = acc.brand_pin_sets.get(brand_name, set())
                if len(pin_sets) == 1 and len(next(iter(pin_sets))) == 1:
                    acc.single_pin_brands.add(brand_name)

            for in_cui in in_set:
                append_unique_ci(
                    acc.brand_ref_concept, acc.seen_brands, in_cui, brand_name
                )

    @staticmethod
    def _index_homogeneous_pin_brands(acc: _BrandProductAccumulator) -> None:
        """Index homogeneous PIN brands under each constituent PIN RxCUI."""
        for brand_name, pin_sets in acc.brand_pin_sets.items():
            if len(pin_sets) != 1:
                continue
            pin_set = next(iter(pin_sets))
            for pin_cui in pin_set:
                append_unique_ci(
                    acc.brand_ref_concept, acc.seen_brands, pin_cui, brand_name
                )

    @staticmethod
    def _build_brand_rxcui_to_in(acc: _BrandProductAccumulator) -> None:
        """Map unambiguous single-IN brand and product RxCUIs to their root IN RxCUI."""
        for brand_cui, in_sets in acc.brand_cui_in_sets.items():
            if len(in_sets) == 1:
                in_set = next(iter(in_sets))
                if len(in_set) == 1:
                    acc.brand_rxcui_to_in[brand_cui] = next(iter(in_set))

        acc.brand_rxcui_to_in.update(acc.product_cui_in_sets)


class RxNormReferenceConceptsLoader:
    """Coordinates precise-ingredient and brand/product reference concept loading."""

    def __init__(
        self,
        precise_loader: PreciseRefConceptLoader | None = None,
        brand_product_loader: BrandProductRefLoader | None = None,
    ) -> None:
        self._precise_loader = (
            precise_loader if precise_loader is not None else PreciseRefConceptLoader()
        )
        self._brand_product_loader = (
            brand_product_loader
            if brand_product_loader is not None
            else BrandProductRefLoader()
        )

    def load(
        self,
        config: DatasetConfig,
        resolver_result: SubstanceResolverResult,
    ) -> ReferenceConceptsResult:
        """Load reference concept tables from `DatasetConfig` and substance metadata."""
        return self.load_from_paths(
            precise_ingredients_path=config.rxnorm_precise_ingredient,
            brand_products_path=config.rxnorm_brand_products,
            rxcui_to_substance_concept=resolver_result.rxcui_to_substance_concept,
            in_to_pin_rxcuis=resolver_result.in_to_pin_rxcuis,
            product_cap=config.product_cap,
        )

    def load_from_paths(
        self,
        *,
        precise_ingredients_path: Path,
        brand_products_path: Path,
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None = None,
        in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None = None,
        product_cap: int | None = None,
    ) -> ReferenceConceptsResult:
        """Load all reference concept tables from explicit CSV paths."""
        precise_ref = self._precise_loader.load(precise_ingredients_path)
        (
            brand_ref,
            product_ref,
            single_in_brands,
            single_pin_brands,
            brand_rxcui_to_in,
            homogeneous_brands,
            capped_brand_ref,
            capped_product_ref,
        ) = self._brand_product_loader.load(
            brand_products_path,
            rxcui_to_substance_concept=rxcui_to_substance_concept,
            in_to_pin_rxcuis=in_to_pin_rxcuis,
            product_cap=product_cap,
        )
        return ReferenceConceptsResult(
            precise_ref_concept=precise_ref,
            brand_ref_concept=brand_ref,
            product_ref_concept=product_ref,
            single_in_brands=single_in_brands,
            single_pin_brands=single_pin_brands,
            brand_rxcui_to_in=brand_rxcui_to_in,
            homogeneous_brands=homogeneous_brands,
            capped_brand_ref_concept=capped_brand_ref,
            capped_product_ref_concept=capped_product_ref,
        )


def load_precise_ref_concept(precise_ingredients_path: Path) -> dict[str, list[str]]:
    """Load precise_ref_concept mapping: IN rxcui -> list of PIN names."""
    return PreciseRefConceptLoader().load(precise_ingredients_path)


def build_k2_capped_surface_maps(
    *,
    brand_ref_concept: Mapping[str, Sequence[str]],
    product_ref_concept: Mapping[str, Sequence[str]],
    raw_brands_by_cui: Mapping[str, Sequence[str]],
    raw_products_by_cui: Mapping[str, Sequence[str]],
    rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None,
    in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None,
    product_cap: int | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Compute exact `ddi-rag` `K2` top-`product_cap` filtered brand/product surface maps.

    Leaves raw `brand_ref_concept` and `product_ref_concept` untouched while building
    surface-eligibility pools whose entries are guaranteed to reside inside `ddi-rag`'s
    `PRODUCT_CAP` inlined document window (verified 0 mismatches across 18,406 concepts).
    """
    return K2ProductCapWindowPolicy().build_capped_maps(
        brand_ref_concept=brand_ref_concept,
        product_ref_concept=product_ref_concept,
        raw_brands_by_cui=raw_brands_by_cui,
        raw_products_by_cui=raw_products_by_cui,
        rxcui_to_substance_concept=rxcui_to_substance_concept,
        in_to_pin_rxcuis=in_to_pin_rxcuis,
        product_cap=product_cap,
    )


def load_brand_and_product_ref_concepts(
    brand_products_path: Path,
    *,
    rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None = None,
    in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None = None,
    product_cap: int | None = None,
) -> tuple[
    dict[str, list[str]],
    dict[str, list[str]],
    set[str],
    set[str],
    dict[str, str],
    set[str],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    """Load brand_ref_concept, product_ref_concept, and optional K2-capped surface pools."""
    return BrandProductRefLoader().load(
        brand_products_path,
        rxcui_to_substance_concept=rxcui_to_substance_concept,
        in_to_pin_rxcuis=in_to_pin_rxcuis,
        product_cap=product_cap,
    )


def load_reference_concepts(
    precise_ingredients_path: Path,
    brand_products_path: Path,
    *,
    rxcui_to_substance_concept: Mapping[str, SubstanceConcept] | None = None,
    in_to_pin_rxcuis: Mapping[str, Sequence[str]] | None = None,
    product_cap: int | None = None,
) -> ReferenceConceptsResult:
    """Convenience function loading all reference concepts and optional K2-capped pools."""
    return RxNormReferenceConceptsLoader().load_from_paths(
        precise_ingredients_path=precise_ingredients_path,
        brand_products_path=brand_products_path,
        rxcui_to_substance_concept=rxcui_to_substance_concept,
        in_to_pin_rxcuis=in_to_pin_rxcuis,
        product_cap=product_cap,
    )
