from __future__ import annotations

import ast
import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evaluation_ddi_rag.loaders.normalization import normalize_name
from evaluation_ddi_rag.loaders.protocols import SynonymSurfacePolicy
from evaluation_ddi_rag.models import SubstanceTTY

if TYPE_CHECKING:
    from evaluation_ddi_rag.config import DatasetConfig

_RXNORM_SOURCE_TOKENS = frozenset({"rxnorm", "rxnav_rxnorm"})


def _is_rxnorm_source(source: str) -> bool:
    """Return True when a synonym provenance label represents RXNORM / RxNav_RXNORM."""
    return source.strip().lower() in _RXNORM_SOURCE_TOKENS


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


class CompositeDrugNameResolver:
    """Resolves lowercased drug names using canonical concepts first, then synonyms."""

    def __init__(
        self,
        rxcui_substance_resolver: Mapping[str, str],
        synonym_ref_loader: Mapping[str, str],
    ) -> None:
        self._rxcui_substance_resolver = rxcui_substance_resolver
        self._synonym_ref_loader = synonym_ref_loader

    def resolve(self, lower_name: str) -> str | None:
        """Resolve a lowercased drug or alias name to its origin RxCUI."""
        return self._rxcui_substance_resolver.get(
            lower_name
        ) or self._synonym_ref_loader.get(lower_name)


@dataclass(frozen=True, slots=True)
class RxNormSynonymPolicy:
    """Default provenance-filtering and deterministic capping policy for surface synonyms."""

    only_rxnorm: bool = True
    alias_cap: int | None = 10

    def is_allowed(
        self,
        alias_name: str,
        canonical_norm: str,
        sources: Sequence[str],
    ) -> bool:
        """Return True iff `alias_name` passes normalization, deduplication, and provenance checks."""
        norm_alias = normalize_name(alias_name)
        if not norm_alias or norm_alias == canonical_norm:
            return False
        return not self.only_rxnorm or any(_is_rxnorm_source(s) for s in sources)

    def finalize(self, aliases: Sequence[str]) -> list[str]:
        """Sort aliases deterministically and apply optional `alias_cap` truncation."""
        sorted_names = sorted(
            aliases, key=lambda s: (normalize_name(s), s.lower())
        )
        if self.alias_cap is not None and self.alias_cap > 0:
            return sorted_names[: self.alias_cap]
        return sorted_names


class SubstanceCatalogLoader:
    """Loads canonical IN and PIN substance tables from RxNorm CSV files."""

    def load(
        self,
        ingredients_path: Path,
        precise_ingredients_path: Path,
    ) -> tuple[
        set[str],
        dict[str, str],
        dict[str, SubstanceConcept],
        dict[str, str],
        dict[str, list[str]],
    ]:
        """Load canonical IN and PIN substances, preserving IN precedence on name collisions."""
        substance_loader: set[str] = set()
        rxcui_substance_resolver: dict[str, str] = {}
        rxcui_to_substance_concept: dict[str, SubstanceConcept] = {}
        pin_to_in_rxcui: dict[str, str] = {}
        in_to_pin_rxcuis: dict[str, list[str]] = {}

        self._load_ingredients(
            ingredients_path,
            substance_loader=substance_loader,
            rxcui_substance_resolver=rxcui_substance_resolver,
            rxcui_to_substance_concept=rxcui_to_substance_concept,
        )
        self._load_precise_ingredients(
            precise_ingredients_path,
            substance_loader=substance_loader,
            rxcui_substance_resolver=rxcui_substance_resolver,
            rxcui_to_substance_concept=rxcui_to_substance_concept,
            pin_to_in_rxcui=pin_to_in_rxcui,
            in_to_pin_rxcuis=in_to_pin_rxcuis,
        )

        return (
            substance_loader,
            rxcui_substance_resolver,
            rxcui_to_substance_concept,
            pin_to_in_rxcui,
            in_to_pin_rxcuis,
        )

    @staticmethod
    def _load_ingredients(
        ingredients_path: Path,
        *,
        substance_loader: set[str],
        rxcui_substance_resolver: dict[str, str],
        rxcui_to_substance_concept: dict[str, SubstanceConcept],
    ) -> None:
        with open(ingredients_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rx_cui = row["rx_cui"].strip()
                name = row["name"].strip()

                substance_loader.add(rx_cui)
                rxcui_to_substance_concept[rx_cui] = SubstanceConcept(name, "IN")
                rxcui_substance_resolver[name.lower()] = rx_cui

    @staticmethod
    def _load_precise_ingredients(
        precise_ingredients_path: Path,
        *,
        substance_loader: set[str],
        rxcui_substance_resolver: dict[str, str],
        rxcui_to_substance_concept: dict[str, SubstanceConcept],
        pin_to_in_rxcui: dict[str, str],
        in_to_pin_rxcuis: dict[str, list[str]],
    ) -> None:
        with open(precise_ingredients_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rx_cui = row["rxcui"].strip()
                in_cui = row["rxcui_ingredient"].strip()
                name = row["name"].strip()

                substance_loader.add(rx_cui)
                rxcui_to_substance_concept[rx_cui] = SubstanceConcept(name, "PIN")
                pin_to_in_rxcui[rx_cui] = in_cui
                in_to_pin_rxcuis.setdefault(in_cui, []).append(rx_cui)
                # Direct IN takes precedence over PIN for identical lowercased concept names
                rxcui_substance_resolver.setdefault(name.lower(), rx_cui)


class SynonymIndexLoader:
    """Loads build-time synonym resolution maps and policy-filtered surface alias pools."""

    def __init__(self, policy: SynonymSurfacePolicy | None = None) -> None:
        self._policy: SynonymSurfacePolicy = (
            policy if policy is not None else RxNormSynonymPolicy()
        )

    def load(
        self,
        ingredient_synonyms_path: Path,
        precise_ingredient_synonyms_path: Path,
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept],
    ) -> tuple[dict[str, str], dict[str, list[str]]]:
        """Load IN then PIN synonyms, separating unfiltered resolution from filtered sampling."""
        synonym_ref_loader: dict[str, str] = {}
        raw_concept_aliases: dict[str, list[str]] = {}
        seen_aliases: dict[str, set[str]] = {}

        # 1. Process IN synonyms first (so IN takes precedence in synonym_ref_loader)
        self._process_file(
            ingredient_synonyms_path,
            is_pin=False,
            rxcui_to_substance_concept=rxcui_to_substance_concept,
            synonym_ref_loader=synonym_ref_loader,
            raw_concept_aliases=raw_concept_aliases,
            seen_aliases=seen_aliases,
        )
        # 2. Process PIN synonyms second
        self._process_file(
            precise_ingredient_synonyms_path,
            is_pin=True,
            rxcui_to_substance_concept=rxcui_to_substance_concept,
            synonym_ref_loader=synonym_ref_loader,
            raw_concept_aliases=raw_concept_aliases,
            seen_aliases=seen_aliases,
        )

        synonym_ref_concept: dict[str, list[str]] = {}
        for rx_cui, alias_names in raw_concept_aliases.items():
            finalized = self._policy.finalize(alias_names)
            if finalized:
                synonym_ref_concept[rx_cui] = finalized

        return synonym_ref_loader, synonym_ref_concept

    def _process_file(
        self,
        file_path: Path,
        *,
        is_pin: bool,
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept],
        synonym_ref_loader: dict[str, str],
        raw_concept_aliases: dict[str, list[str]],
        seen_aliases: dict[str, set[str]],
    ) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self._process_row(
                    row,
                    is_pin=is_pin,
                    rxcui_to_substance_concept=rxcui_to_substance_concept,
                    synonym_ref_loader=synonym_ref_loader,
                    raw_concept_aliases=raw_concept_aliases,
                    seen_aliases=seen_aliases,
                )

    def _process_row(
        self,
        row: Mapping[str, str],
        *,
        is_pin: bool,
        rxcui_to_substance_concept: Mapping[str, SubstanceConcept],
        synonym_ref_loader: dict[str, str],
        raw_concept_aliases: dict[str, list[str]],
        seen_aliases: dict[str, set[str]],
    ) -> None:
        rx_cui = row["rxcui"].strip()
        substance = rxcui_to_substance_concept.get(rx_cui)
        canonical_norm = (
            normalize_name(row.get("name", ""))
            if substance is None
            else normalize_name(substance.name)
        )

        aliases_list = self._parse_aliases_literal(row["aliases"])
        for alias_obj in aliases_list:
            if not isinstance(alias_obj, dict):
                continue
            self._index_alias_entry(
                alias_obj,
                rx_cui=rx_cui,
                is_pin=is_pin,
                has_master_concept=substance is not None,
                canonical_norm=canonical_norm,
                synonym_ref_loader=synonym_ref_loader,
                raw_concept_aliases=raw_concept_aliases,
                seen_aliases=seen_aliases,
            )

    @staticmethod
    def _parse_aliases_literal(raw_aliases: str) -> list[Any]:
        cleaned = raw_aliases.strip()
        if not cleaned:
            return []
        try:
            parsed = ast.literal_eval(cleaned)
        except (ValueError, SyntaxError):
            return []
        return parsed if isinstance(parsed, list) else []

    def _index_alias_entry(
        self,
        alias_obj: Mapping[str, Any],
        *,
        rx_cui: str,
        is_pin: bool,
        has_master_concept: bool,
        canonical_norm: str,
        synonym_ref_loader: dict[str, str],
        raw_concept_aliases: dict[str, list[str]],
        seen_aliases: dict[str, set[str]],
    ) -> None:
        alias_name = str(alias_obj.get("name", "")).strip()
        if not alias_name:
            return
        alias_lower = alias_name.lower()

        # 1. Build-time resolution index: always unfiltered & uncapped (IN precedence)
        if not is_pin:
            synonym_ref_loader.setdefault(alias_lower, rx_cui)
        elif alias_lower not in synonym_ref_loader:
            synonym_ref_loader[alias_lower] = rx_cui

        # 2. Surface sampling index: must exist in master IN/PIN concepts and pass policy
        if not has_master_concept:
            return

        sources = _extract_alias_sources(alias_obj.get("source", []))
        if not self._policy.is_allowed(alias_name, canonical_norm, sources):
            return

        norm_alias = normalize_name(alias_name)
        seen = seen_aliases.setdefault(rx_cui, set())
        if norm_alias not in seen:
            seen.add(norm_alias)
            raw_concept_aliases.setdefault(rx_cui, []).append(alias_name)


class RxNormResolverLoader:
    """Coordinates substance catalog and synonym index loading from `DatasetConfig`."""

    def __init__(
        self,
        substance_loader: SubstanceCatalogLoader | None = None,
        synonym_policy: SynonymSurfacePolicy | None = None,
    ) -> None:
        self._substance_loader = (
            substance_loader if substance_loader is not None else SubstanceCatalogLoader()
        )
        self._synonym_policy = synonym_policy

    def load(self, config: DatasetConfig) -> SubstanceResolverResult:
        """Load substance and synonym resolver maps from `DatasetConfig`."""
        policy = (
            self._synonym_policy
            if self._synonym_policy is not None
            else RxNormSynonymPolicy(
                only_rxnorm=config.only_rxnorm,
                alias_cap=config.alias_cap,
            )
        )
        return self.load_from_paths(
            ingredients_path=config.rxnorm_ingredients,
            precise_ingredients_path=config.rxnorm_precise_ingredient,
            ingredient_synonyms_path=config.rxnorm_ingredient_synonyms,
            precise_ingredient_synonyms_path=config.rxnorm_precise_ingredient_synonyms,
            synonym_policy=policy,
        )

    def load_from_paths(
        self,
        *,
        ingredients_path: Path,
        precise_ingredients_path: Path,
        ingredient_synonyms_path: Path,
        precise_ingredient_synonyms_path: Path,
        synonym_policy: SynonymSurfacePolicy,
    ) -> SubstanceResolverResult:
        """Load substance and synonym resolver maps from explicit CSV paths."""
        (
            substance_loader,
            rxcui_substance_resolver,
            rxcui_to_substance_concept,
            pin_to_in_rxcui,
            in_to_pin_rxcuis,
        ) = self._substance_loader.load(ingredients_path, precise_ingredients_path)

        synonym_loader = SynonymIndexLoader(policy=synonym_policy)
        synonym_ref_loader, synonym_ref_concept = synonym_loader.load(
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
    return SubstanceCatalogLoader().load(ingredients_path, precise_ingredients_path)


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
    policy = RxNormSynonymPolicy(only_rxnorm=only_rxnorm, alias_cap=alias_cap)
    return SynonymIndexLoader(policy=policy).load(
        ingredient_synonyms_path,
        precise_ingredient_synonyms_path,
        rxcui_to_substance_concept,
    )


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
    policy = RxNormSynonymPolicy(only_rxnorm=only_rxnorm, alias_cap=alias_cap)
    return RxNormResolverLoader().load_from_paths(
        ingredients_path=ingredients_path,
        precise_ingredients_path=precise_ingredients_path,
        ingredient_synonyms_path=ingredient_synonyms_path,
        precise_ingredient_synonyms_path=precise_ingredient_synonyms_path,
        synonym_policy=policy,
    )
