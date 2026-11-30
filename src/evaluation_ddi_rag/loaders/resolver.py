from __future__ import annotations

import ast
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation_ddi_rag.models import SubstanceTTY


def normalize_name(name: str | None) -> str:
    """Normalize drug or ingredient name deterministically (aligned with kg-ddi-qa & ddi-rag).

    Steps:
    1. Handle None, empty strings, and literal 'nan'.
    2. Lowercase all characters.
    3. Collapse internal whitespace runs into a single space.
    4. Strip leading/trailing whitespace and trailing dots.
    """
    if name is None:
        return ""
    text = str(name).strip()
    if not text or text.lower() == "nan":
        return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(". \t\r\n")


def _is_rxnorm_source(source: str) -> bool:
    """Return True when a synonym provenance label represents RXNORM / RxNav_RXNORM."""
    return source.strip().lower() in {"rxnorm", "rxnav_rxnorm"}


def _extract_alias_sources(raw_sources: Any) -> list[str]:
    """Extract cleaned provenance source list from an alias dictionary entry."""
    if isinstance(raw_sources, list):
        cleaned = [str(s).strip() for s in raw_sources if str(s).strip()]
        return cleaned if cleaned else ["RXNORM"]
    if isinstance(raw_sources, str) and raw_sources.strip():
        return [raw_sources.strip()]
    return ["RXNORM"]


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
    *,
    only_rxnorm: bool = True,
    alias_cap: int | None = 10,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Load ingredient and precise ingredient synonyms with strict parity separation.

    1. Build-time resolution (`synonym_ref_loader: map[synonym.lower()] -> origin_rxcui`):
       Always indexes ALL non-empty aliases (IN first, PIN second) regardless of
       `only_rxnorm` or `alias_cap`, matching build-time DDInter participant resolution
       in `kg-ddi-qa` and `ddi-rag` (`133,455` resolved DDI pairs).
    2. Persisted surface sampling (`synonym_ref_concept: map[origin_rxcui] -> list[alias]`):
       Applies `only_rxnorm` provenance filtering (`RXNORM` / `RxNav_RXNORM`), excludes
       canonical-name duplicates via `normalize_name`, deduplicates per RxCUI by
       `normalize_name`, sorts deterministically, and truncates to `[:alias_cap]`.
    """
    synonym_ref_loader: dict[str, str] = {}
    raw_concept_aliases: dict[str, list[str]] = {}
    seen_aliases: dict[str, set[str]] = {}

    def _process_file(file_path: Path, is_pin: bool) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rx_cui = row["rxcui"].strip()
                substance = rxcui_to_substance_concept.get(rx_cui)
                canonical_norm = (
                    normalize_name(row.get("name", ""))
                    if substance is None
                    else normalize_name(substance.name)
                )

                raw_aliases = row["aliases"].strip()
                if not raw_aliases:
                    continue
                try:
                    aliases_list = ast.literal_eval(raw_aliases)
                except (ValueError, SyntaxError):
                    continue

                for alias_obj in aliases_list:
                    if not isinstance(alias_obj, dict):
                        continue
                    alias_name = str(alias_obj.get("name", "")).strip()
                    if not alias_name:
                        continue
                    alias_lower = alias_name.lower()

                    # 1. Build-time resolution index: always unfiltered & uncapped (IN precedence)
                    if not is_pin:
                        synonym_ref_loader.setdefault(alias_lower, rx_cui)
                    elif alias_lower not in synonym_ref_loader:
                        synonym_ref_loader[alias_lower] = rx_cui

                    # 2. Surface sampling index: must exist in master IN/PIN concepts
                    if substance is None:
                        continue

                    norm_alias = normalize_name(alias_name)
                    if not norm_alias or norm_alias == canonical_norm:
                        continue

                    sources = _extract_alias_sources(alias_obj.get("source", []))
                    if only_rxnorm and not any(_is_rxnorm_source(s) for s in sources):
                        continue

                    seen = seen_aliases.setdefault(rx_cui, set())
                    if norm_alias not in seen:
                        seen.add(norm_alias)
                        raw_concept_aliases.setdefault(rx_cui, []).append(alias_name)

    # 1. Process IN synonyms first (so IN takes precedence in synonym_ref_loader)
    _process_file(ingredient_synonyms_path, is_pin=False)
    # 2. Process PIN synonyms second
    _process_file(precise_ingredient_synonyms_path, is_pin=True)

    synonym_ref_concept: dict[str, list[str]] = {}
    for rx_cui, alias_names in raw_concept_aliases.items():
        sorted_names = sorted(
            alias_names, key=lambda s: (normalize_name(s), s.lower())
        )
        if alias_cap is not None and alias_cap > 0:
            sorted_names = sorted_names[:alias_cap]
        if sorted_names:
            synonym_ref_concept[rx_cui] = sorted_names

    return synonym_ref_loader, synonym_ref_concept


def load_resolver_buffer(
    ingredients_path: Path,
    precise_ingredients_path: Path,
    ingredient_synonyms_path: Path,
    precise_ingredient_synonyms_path: Path,
    *,
    only_rxnorm: bool = True,
    alias_cap: int | None = 10,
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
        only_rxnorm=only_rxnorm,
        alias_cap=alias_cap,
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
