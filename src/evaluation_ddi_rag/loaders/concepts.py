from __future__ import annotations

import ast
import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.loaders.resolver import SubstanceConcept, normalize_name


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


def load_precise_ref_concept(precise_ingredients_path: Path) -> dict[str, list[str]]:
    """Load precise_ref_concept mapping: IN rxcui -> list of PIN names."""
    precise_ref_concept: dict[str, list[str]] = {}
    seen_pin_names: dict[str, set[str]] = {}

    with open(precise_ingredients_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            in_cui = row["rxcui_ingredient"].strip()
            pin_name = row["name"].strip()
            if not in_cui or not pin_name:
                continue

            seen = seen_pin_names.setdefault(in_cui, set())
            pin_lower = pin_name.lower()
            if pin_lower not in seen:
                seen.add(pin_lower)
                precise_ref_concept.setdefault(in_cui, []).append(pin_name)

    return precise_ref_concept


def _parse_composition_dicts(raw_val: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse serialized Python literal composition list and return `(dicts, is_malformed)`."""
    cleaned = raw_val.strip()
    if not cleaned or cleaned.lower() in {"nan", "none", "[]"}:
        return [], False
    try:
        parsed = ast.literal_eval(cleaned)
    except (ValueError, SyntaxError):
        return [], True
    if not isinstance(parsed, list):
        return [], True
    return [item for item in parsed if isinstance(item, dict)], False


def _dedup_sort_and_cap_names(
    names: Sequence[str], cap: int | None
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
    if product_cap is None or product_cap <= 0:
        return (
            {k: list(v) for k, v in brand_ref_concept.items()},
            {k: list(v) for k, v in product_ref_concept.items()},
        )

    all_cuis = set(brand_ref_concept.keys()) | set(product_ref_concept.keys())
    capped_brands: dict[str, list[str]] = {}
    capped_products: dict[str, list[str]] = {}

    for cui in all_cuis:
        is_in = True
        if rxcui_to_substance_concept is not None:
            concept = rxcui_to_substance_concept.get(cui)
            if concept is not None:
                is_in = concept.tty == "IN"

        cand_brands: list[str] = list(raw_brands_by_cui.get(cui, ()))
        cand_prods: list[str] = list(raw_products_by_cui.get(cui, ()))
        if is_in and in_to_pin_rxcuis is not None:
            for pin_cui in in_to_pin_rxcuis.get(cui, ()):
                if pin_cui != cui:
                    cand_brands.extend(raw_brands_by_cui.get(pin_cui, ()))
                    cand_prods.extend(raw_products_by_cui.get(pin_cui, ()))

        allowed_brands = _dedup_sort_and_cap_names(cand_brands, product_cap)
        allowed_prods = _dedup_sort_and_cap_names(cand_prods, product_cap)

        kept_b = [
            b
            for b in brand_ref_concept.get(cui, ())
            if normalize_name(b) in allowed_brands
        ]
        if kept_b:
            capped_brands[cui] = kept_b

        kept_p = [
            p
            for p in product_ref_concept.get(cui, ())
            if normalize_name(p) in allowed_prods
        ]
        if kept_p:
            capped_products[cui] = kept_p

    return capped_brands, capped_products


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
    brand_ref_concept: dict[str, list[str]] = {}
    product_ref_concept: dict[str, list[str]] = {}
    single_in_brands: set[str] = set()
    single_pin_brands: set[str] = set()
    homogeneous_brands: set[str] = set()
    brand_rxcui_to_in: dict[str, str] = {}

    brand_in_sets: dict[str, set[frozenset[str]]] = {}
    brand_pin_sets: dict[str, set[frozenset[str]]] = {}
    brand_cui_in_sets: dict[str, set[frozenset[str]]] = {}
    product_cui_in_sets: dict[str, str] = {}

    seen_products: dict[str, set[str]] = {}
    seen_brands: dict[str, set[str]] = {}

    # Raw ddi-rag-aligned indexes deduplicated by product_rxcui for exact PRODUCT_CAP windowing
    seen_valid_product_rxcuis: set[str] = set()
    raw_brands_by_cui: dict[str, list[str]] = {}
    raw_products_by_cui: dict[str, list[str]] = {}

    with open(brand_products_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            brand_cui = (
                row.get("brand_rxcui")
                or row.get("rx_cui")
                or row.get("rxcui")
                or ""
            ).strip()
            brand_name = (row.get("brand_name") or row.get("name") or "").strip()
            product_cui = row.get("product_rxcui", "").strip()
            product_name = row.get("product_name", "").strip()

            raw_in = row.get("ingredients", "")
            raw_pin = row.get("precise_ingredients", "")

            in_list, in_malformed = _parse_composition_dicts(raw_in)
            pin_list, pin_malformed = _parse_composition_dicts(raw_pin)

            in_cuis = frozenset(
                str(x.get("rx_cui") or x.get("rxcui", "")).strip()
                for x in in_list
                if str(x.get("rx_cui") or x.get("rxcui", "")).strip()
                and str(x.get("rx_cui") or x.get("rxcui", "")).strip().lower() != "nan"
            )
            pin_cuis = frozenset(
                str(x.get("rx_cui") or x.get("rxcui", "")).strip()
                for x in pin_list
                if str(x.get("rx_cui") or x.get("rxcui", "")).strip()
                and str(x.get("rx_cui") or x.get("rxcui", "")).strip().lower() != "nan"
            )

            brand_in_sets.setdefault(brand_name, set()).add(in_cuis)
            brand_pin_sets.setdefault(brand_name, set()).add(pin_cuis)

            if brand_cui:
                brand_cui_in_sets.setdefault(brand_cui, set()).add(in_cuis)

            if len(in_cuis) == 1:
                in_cui = next(iter(in_cuis))
                if product_cui:
                    product_cui_in_sets[product_cui] = in_cui

            for in_cui in in_cuis:
                p_seen = seen_products.setdefault(in_cui, set())
                if product_name.lower() not in p_seen:
                    p_seen.add(product_name.lower())
                    product_ref_concept.setdefault(in_cui, []).append(product_name)

            for pin_cui in pin_cuis:
                p_seen = seen_products.setdefault(pin_cui, set())
                if product_name.lower() not in p_seen:
                    p_seen.add(product_name.lower())
                    product_ref_concept.setdefault(pin_cui, []).append(product_name)

            # Populate ddi-rag ParticipantResolver-aligned raw brand/product pools
            linked_cuis = in_cuis | pin_cuis
            if (
                brand_cui
                and brand_cui.lower() != "nan"
                and product_cui
                and product_cui.lower() != "nan"
                and not in_malformed
                and not pin_malformed
                and linked_cuis
                and product_cui not in seen_valid_product_rxcuis
            ):
                seen_valid_product_rxcuis.add(product_cui)
                for cui in linked_cuis:
                    raw_brands_by_cui.setdefault(cui, []).append(brand_name)
                    raw_products_by_cui.setdefault(cui, []).append(product_name)

    # 1. Homogeneous IN brands
    for brand_name, in_sets in brand_in_sets.items():
        if len(in_sets) == 1:
            homogeneous_brands.add(brand_name)
            in_set = next(iter(in_sets))
            if len(in_set) == 1:
                single_in_brands.add(brand_name)
                pin_sets = brand_pin_sets.get(brand_name, set())
                if len(pin_sets) == 1:
                    pin_set = next(iter(pin_sets))
                    if len(pin_set) == 1:
                        single_pin_brands.add(brand_name)

            for in_cui in in_set:
                b_seen = seen_brands.setdefault(in_cui, set())
                if brand_name.lower() not in b_seen:
                    b_seen.add(brand_name.lower())
                    brand_ref_concept.setdefault(in_cui, []).append(brand_name)

    # 2. Homogeneous PIN brands
    for brand_name, pin_sets in brand_pin_sets.items():
        if len(pin_sets) == 1:
            pin_set = next(iter(pin_sets))
            if pin_set:
                for pin_cui in pin_set:
                    b_seen = seen_brands.setdefault(pin_cui, set())
                    if brand_name.lower() not in b_seen:
                        b_seen.add(brand_name.lower())
                        brand_ref_concept.setdefault(pin_cui, []).append(brand_name)

    for b_cui, in_sets in brand_cui_in_sets.items():
        if len(in_sets) == 1 and len(next(iter(in_sets))) == 1:
            brand_rxcui_to_in[b_cui] = next(iter(next(iter(in_sets))))

    brand_rxcui_to_in.update(product_cui_in_sets)

    capped_brand_ref, capped_product_ref = build_k2_capped_surface_maps(
        brand_ref_concept=brand_ref_concept,
        product_ref_concept=product_ref_concept,
        raw_brands_by_cui=raw_brands_by_cui,
        raw_products_by_cui=raw_products_by_cui,
        rxcui_to_substance_concept=rxcui_to_substance_concept,
        in_to_pin_rxcuis=in_to_pin_rxcuis,
        product_cap=product_cap,
    )

    return (
        brand_ref_concept,
        product_ref_concept,
        single_in_brands,
        single_pin_brands,
        brand_rxcui_to_in,
        homogeneous_brands,
        capped_brand_ref,
        capped_product_ref,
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
    precise_ref = load_precise_ref_concept(precise_ingredients_path)
    (
        brand_ref,
        product_ref,
        single_in_brands,
        single_pin_brands,
        brand_rxcui_to_in,
        homogeneous_brands,
        capped_brand_ref,
        capped_product_ref,
    ) = load_brand_and_product_ref_concepts(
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
