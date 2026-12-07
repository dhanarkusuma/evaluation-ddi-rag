from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from evaluation_ddi_rag.config import DDI_CATEGORY_MAP
from evaluation_ddi_rag.loaders.protocols import DrugNameResolver
from evaluation_ddi_rag.loaders.resolver import CompositeDrugNameResolver
from evaluation_ddi_rag.models import (
    CategorySeverity,
    DDIParticipant,
    SeverityLevel,
    SourceCode,
    UnresolvedDDIPair,
)

if TYPE_CHECKING:
    from evaluation_ddi_rag.config import DatasetConfig


@dataclass(frozen=True, slots=True)
class DDILoaderResult:
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]]
    unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]
    total_raw_rows: int
    resolved_rows: int
    unresolved_rows: int


@dataclass(slots=True)
class _DDIAccumulator:
    """Mutable working accumulator aggregating resolved and unresolved DDI facts."""

    ddi_loader: dict[tuple[str, str], list[CategorySeverity]] = field(
        default_factory=dict
    )
    seen_facts_per_pair: dict[tuple[str, str], set[tuple[str, str, str]]] = field(
        default_factory=dict
    )
    unresolved_facts_per_pair: dict[tuple[str, str], list[CategorySeverity]] = field(
        default_factory=dict
    )
    seen_unresolved_facts: dict[tuple[str, str], set[tuple[str, str, str]]] = field(
        default_factory=dict
    )
    unresolved_participants: dict[
        tuple[str, str], tuple[DDIParticipant, DDIParticipant]
    ] = field(default_factory=dict)
    total_raw_rows: int = 0
    resolved_rows: int = 0
    unresolved_rows: int = 0

    def record_resolved(
        self,
        rxcui_a: str,
        rxcui_b: str,
        fact: CategorySeverity,
        fact_key: tuple[str, str, str],
    ) -> None:
        self.resolved_rows += 1
        pair_key = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
        seen = self.seen_facts_per_pair.setdefault(pair_key, set())
        if fact_key not in seen:
            seen.add(fact_key)
            self.ddi_loader.setdefault(pair_key, []).append(fact)

    def record_unresolved(
        self,
        pair_key: tuple[str, str],
        participants: tuple[DDIParticipant, DDIParticipant],
        fact: CategorySeverity,
        fact_key: tuple[str, str, str],
    ) -> None:
        self.unresolved_rows += 1
        seen_unres = self.seen_unresolved_facts.setdefault(pair_key, set())
        if fact_key not in seen_unres:
            seen_unres.add(fact_key)
            self.unresolved_facts_per_pair.setdefault(pair_key, []).append(fact)
            if pair_key not in self.unresolved_participants:
                self.unresolved_participants[pair_key] = participants

    def to_result(self) -> DDILoaderResult:
        unresolved_ddi_loader = {
            pair_key: UnresolvedDDIPair(
                participant_a=self.unresolved_participants[pair_key][0],
                participant_b=self.unresolved_participants[pair_key][1],
                category_severities=tuple(facts),
            )
            for pair_key, facts in self.unresolved_facts_per_pair.items()
        }
        return DDILoaderResult(
            ddi_loader=self.ddi_loader,
            unresolved_ddi_loader=unresolved_ddi_loader,
            total_raw_rows=self.total_raw_rows,
            resolved_rows=self.resolved_rows,
            unresolved_rows=self.unresolved_rows,
        )


class DDInterDatasetLoader:
    """Loads DDInter 2.0 CSV files and resolves participants via an injected `DrugNameResolver`."""

    def __init__(
        self,
        category_map: Mapping[str, str] = DDI_CATEGORY_MAP,
    ) -> None:
        self._category_map = category_map

    def load(
        self,
        config: DatasetConfig,
        resolver: DrugNameResolver,
    ) -> DDILoaderResult:
        """Load DDInter records configured by `DatasetConfig`."""
        return self.load_from_directory(config.ddi_inter_dataset, resolver)

    def load_from_directory(
        self,
        ddi_inter_dir: Path,
        resolver: DrugNameResolver,
    ) -> DDILoaderResult:
        """Load DDInter 2.0 interaction records from code A–V CSV files in `ddi_inter_dir`."""
        acc = _DDIAccumulator()

        for file_path in self._discover_csv_files(ddi_inter_dir):
            source_code = self._extract_source_code(file_path)
            if source_code is None:
                continue
            category_desc = self._category_map[source_code]
            self._load_file(
                file_path,
                source_code=source_code,
                category_desc=category_desc,
                resolver=resolver,
                acc=acc,
            )

        return acc.to_result()

    @staticmethod
    def _discover_csv_files(ddi_inter_dir: Path) -> list[Path]:
        csv_files = sorted(ddi_inter_dir.glob("ddinter_downloads_code_*.csv"))
        if csv_files:
            return csv_files
        return sorted(ddi_inter_dir.glob("*.csv"))

    def _extract_source_code(self, file_path: Path) -> SourceCode | None:
        code = file_path.stem.split("_")[-1].upper()
        if code not in self._category_map:
            return None
        return cast(SourceCode, code)

    def _load_file(
        self,
        file_path: Path,
        *,
        source_code: SourceCode,
        category_desc: str,
        resolver: DrugNameResolver,
        acc: _DDIAccumulator,
    ) -> None:
        with open(file_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self._process_row(
                    row,
                    source_code=source_code,
                    category_desc=category_desc,
                    resolver=resolver,
                    acc=acc,
                )

    def _process_row(
        self,
        row: Mapping[str, str],
        *,
        source_code: SourceCode,
        category_desc: str,
        resolver: DrugNameResolver,
        acc: _DDIAccumulator,
    ) -> None:
        acc.total_raw_rows += 1

        raw_drug_a = row.get("Drug_A", "").strip()
        raw_drug_b = row.get("Drug_B", "").strip()
        drug_a = raw_drug_a.lower()
        drug_b = raw_drug_b.lower()
        id_a = row.get("DDInterID_A", "").strip()
        id_b = row.get("DDInterID_B", "").strip()
        severity_raw = row.get("Level", "").strip()

        if not drug_a or not drug_b or not severity_raw:
            return

        rxcui_a = resolver.resolve(drug_a)
        rxcui_b = resolver.resolve(drug_b)

        severity = cast(SeverityLevel, severity_raw)
        fact = CategorySeverity(
            source_code=source_code,
            category=category_desc,
            severity=severity,
        )
        fact_key = (source_code, category_desc, severity)

        if rxcui_a and rxcui_b and rxcui_a != rxcui_b:
            acc.record_resolved(rxcui_a, rxcui_b, fact, fact_key)
        else:
            pair_key, participants = self._build_ordered_participants(
                id_a=id_a,
                raw_drug_a=raw_drug_a,
                rxcui_a=rxcui_a,
                id_b=id_b,
                raw_drug_b=raw_drug_b,
                rxcui_b=rxcui_b,
            )
            acc.record_unresolved(pair_key, participants, fact, fact_key)

    @staticmethod
    def _build_ordered_participants(
        *,
        id_a: str,
        raw_drug_a: str,
        rxcui_a: str | None,
        id_b: str,
        raw_drug_b: str,
        rxcui_b: str | None,
    ) -> tuple[tuple[str, str], tuple[DDIParticipant, DDIParticipant]]:
        pair_key = (min(id_a, id_b), max(id_a, id_b))
        first = DDIParticipant(ddinter_id=id_a, drug_name=raw_drug_a, rxcui=rxcui_a)
        second = DDIParticipant(ddinter_id=id_b, drug_name=raw_drug_b, rxcui=rxcui_b)
        if id_a < id_b:
            return pair_key, (first, second)
        return pair_key, (second, first)


def load_ddi_dataset(
    ddi_inter_dir: Path,
    rxcui_substance_resolver: dict[str, str],
    synonym_ref_loader: dict[str, str],
) -> DDILoaderResult:
    """Load DDInter 2.0 interaction records from code A-V CSV files.

    Resolves Drug_A and Drug_B to origin RxCUI (supporting IN-IN, IN-PIN, and PIN-PIN).
    Canonical resolved pairs are stored in ddi_loader.
    Pairs where at least one participant cannot be resolved to an RxNorm RxCUI are
    stored in unresolved_ddi_loader.
    Deduplicates (source_code, category, severity) per pair.
    Preserves all severities including 'Unknown'.
    """
    resolver = CompositeDrugNameResolver(
        rxcui_substance_resolver=rxcui_substance_resolver,
        synonym_ref_loader=synonym_ref_loader,
    )
    return DDInterDatasetLoader().load_from_directory(ddi_inter_dir, resolver)
