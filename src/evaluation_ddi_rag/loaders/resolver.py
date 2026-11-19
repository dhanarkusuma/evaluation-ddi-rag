from __future__ import annotations

import ast
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from evaluation_ddi_rag.models import SubstanceTTY


@dataclass(frozen=True, slots=True)
class SubstanceConcept:
    name: str
    tty: SubstanceTTY


@dataclass(frozen=True, slots=True)
class SubstanceResolverResult:
    substance_loader: set[str]
    rxcui_substance_resolver: dict[str, str]
    synonym_ref_loader: dict[str, str]
    synonym_ref_concept: dict[str, list[str]]
    rxcui_to_substance_concept: dict[str, SubstanceConcept]
    pin_to_in_rxcui: dict[str, str]
    in_to_pin_rxcuis: dict[str, list[str]]


def load_substances_and_resolvers(
    ingredients_path: Path,
    precise_ingredients_path: Path,
) -> tuple[
    set[str],
    dict[str, str],
    dict[str, SubstanceConcept],
    dict[str, str],
    dict[str, list[str]],
]:
    """Load canonical IN and PIN substances from RxNorm files.

    Returns:
        (substance_loader, rxcui_substance_resolver, rxcui_to_substance_concept, pin_to_in_rxcui, in_to_pin_rxcuis)
    """
    substance_loader: set[str] = set()
    rxcui_substance_resolver: dict[str, str] = {}
    rxcui_to_substance_concept: dict[str, SubstanceConcept] = {}
    pin_to_in_rxcui: dict[str, str] = {}
    in_to_pin_rxcuis: dict[str, list[str]] = {}

    # 1. Load canonical IN
    with open(ingredients_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rx_cui = row["rx_cui"].strip()
            name = row["name"].strip()

            substance_loader.add(rx_cui)
            rxcui_to_substance_concept[rx_cui] = SubstanceConcept(name, "IN")
            rxcui_substance_resolver[name.lower()] = rx_cui

    # 2. Load canonical PIN
    with open(precise_ingredients_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rx_cui = row["rxcui"].strip()
            in_cui = row["rxcui_ingredient"].strip()
            name = row["name"].strip()

            substance_loader.add(rx_cui)
            rxcui_to_substance_concept[rx_cui] = SubstanceConcept(name, "PIN")
            pin_to_in_rxcui[rx_cui] = in_cui
            in_to_pin_rxcuis.setdefault(in_cui, []).append(rx_cui)
            # Direct IN takes precedence over PIN for identical lowercased concept names
            rxcui_substance_resolver.setdefault(name.lower(), rx_cui)

    return (
        substance_loader,
        rxcui_substance_resolver,
        rxcui_to_substance_concept,
        pin_to_in_rxcui,
        in_to_pin_rxcuis,
    )


def load_synonyms(
    ingredient_synonyms_path: Path,
    precise_ingredient_synonyms_path: Path,
    rxcui_to_substance_concept: dict[str, SubstanceConcept],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Load ingredient and precise ingredient synonyms.

    IN synonyms take precedence over PIN synonyms.
    Builds synonym_ref_loader: map[synonym.lower()] -> origin_rxcui
    and synonym_ref_concept: map[origin_rxcui] -> list[alias]
    (deduplicating case-insensitively, preserving original casing,
    and excluding aliases identical to the canonical name).
    """
    synonym_ref_loader: dict[str, str] = {}
    synonym_ref_concept: dict[str, list[str]] = {}
    seen_aliases: dict[str, set[str]] = {}

    def _process_file(file_path: Path, is_pin: bool) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rx_cui = row["rxcui"].strip()
                substance = rxcui_to_substance_concept.get(rx_cui)
                canonical_name = (
                    row.get("name", "").strip()
                    if substance is None
                    else substance.name.lower()
                )

                raw_aliases = row["aliases"].strip()
                if not raw_aliases:
                    continue
                try:
                    aliases_list = ast.literal_eval(raw_aliases)
                except Exception:
                    continue

                for alias_obj in aliases_list:
                    if not isinstance(alias_obj, dict):
                        continue
                    alias_name = alias_obj.get("name", "").strip()
                    if not alias_name:
                        continue
                    alias_lower = alias_name.lower()

                    # Direct IN synonyms take precedence over PIN synonyms
                    if not is_pin:
                        synonym_ref_loader.setdefault(alias_lower, rx_cui)
                    else:
                        if alias_lower not in synonym_ref_loader:
                            synonym_ref_loader[alias_lower] = rx_cui

                    # Exclude aliases identical to canonical name
                    if alias_lower == canonical_name:
                        continue

                    # Deduplicate aliases case-insensitively per RxCUI
                    seen = seen_aliases.setdefault(rx_cui, set())
                    if alias_lower not in seen:
                        seen.add(alias_lower)
                        synonym_ref_concept.setdefault(rx_cui, []).append(alias_name)

    # 1. Process IN synonyms first (so IN takes precedence)
    _process_file(ingredient_synonyms_path, is_pin=False)
    # 2. Process PIN synonyms second
    _process_file(precise_ingredient_synonyms_path, is_pin=True)

    return synonym_ref_loader, synonym_ref_concept


def load_resolver_buffer(
    ingredients_path: Path,
    precise_ingredients_path: Path,
    ingredient_synonyms_path: Path,
    precise_ingredient_synonyms_path: Path,
) -> SubstanceResolverResult:
    """Convenience function loading all substance and synonym mappings."""
    (
        substance_loader,
        rxcui_substance_resolver,
        rxcui_to_substance_concept,
        pin_to_in_rxcui,
        in_to_pin_rxcuis,
    ) = load_substances_and_resolvers(ingredients_path, precise_ingredients_path)

    synonym_ref_loader, synonym_ref_concept = load_synonyms(
        ingredient_synonyms_path,
        precise_ingredient_synonyms_path,
        rxcui_to_substance_concept,
    )

    return SubstanceResolverResult(
        substance_loader=substance_loader,
        rxcui_substance_resolver=rxcui_substance_resolver,
        synonym_ref_loader=synonym_ref_loader,
        synonym_ref_concept=synonym_ref_concept,
        rxcui_to_substance_concept=rxcui_to_substance_concept,
        pin_to_in_rxcui=pin_to_in_rxcui,
        in_to_pin_rxcuis=in_to_pin_rxcuis,
    )
