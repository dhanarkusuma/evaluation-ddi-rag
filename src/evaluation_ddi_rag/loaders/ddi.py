from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from evaluation_ddi_rag.config import DDI_CATEGORY_MAP
from evaluation_ddi_rag.models import (
    CategorySeverity,
    DDIParticipant,
    SeverityLevel,
    SourceCode,
    UnresolvedDDIPair,
)


@dataclass(frozen=True, slots=True)
class DDILoaderResult:
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]]
    unresolved_ddi_loader: dict[tuple[str, str], UnresolvedDDIPair]
    total_raw_rows: int
    resolved_rows: int
    unresolved_rows: int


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
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]] = {}
    seen_facts_per_pair: dict[tuple[str, str], set[tuple[str, str, str]]] = {}

    unresolved_facts_per_pair: dict[tuple[str, str], list[CategorySeverity]] = {}
    seen_unresolved_facts: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    unresolved_participants: dict[
        tuple[str, str], tuple[DDIParticipant, DDIParticipant]
    ] = {}

    total_raw_rows = 0
    resolved_rows = 0
    unresolved_rows = 0

    csv_files = sorted(ddi_inter_dir.glob("ddinter_downloads_code_*.csv"))
    if not csv_files:
        csv_files = sorted(ddi_inter_dir.glob("*.csv"))

    for file_path in csv_files:
        # Extract source code (e.g. "A" from "ddinter_downloads_code_A.csv")
        stem = file_path.stem
        code = stem.split("_")[-1].upper()
        if code not in DDI_CATEGORY_MAP:
            continue
        source_code: SourceCode = code  # type: ignore[assignment]
        category_desc = DDI_CATEGORY_MAP[source_code]

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_raw_rows += 1
                raw_drug_a = row.get("Drug_A", "").strip()
                raw_drug_b = row.get("Drug_B", "").strip()
                drug_a = raw_drug_a.lower()
                drug_b = raw_drug_b.lower()
                id_a = row.get("DDInterID_A", "").strip()
                id_b = row.get("DDInterID_B", "").strip()
                severity_raw = row.get("Level", "").strip()

                if not drug_a or not drug_b or not severity_raw:
                    continue

                rxcui_a = rxcui_substance_resolver.get(
                    drug_a
                ) or synonym_ref_loader.get(drug_a)
                rxcui_b = rxcui_substance_resolver.get(
                    drug_b
                ) or synonym_ref_loader.get(drug_b)

                severity: SeverityLevel = severity_raw  # type: ignore[assignment]
                category_fact = CategorySeverity(
                    source_code=source_code,
                    category=category_desc,
                    severity=severity,
                )
                fact_key = (source_code, category_desc, severity)

                if rxcui_a and rxcui_b and rxcui_a != rxcui_b:
                    # Fully resolved pair
                    resolved_rows += 1
                    pair_key = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
                    seen = seen_facts_per_pair.setdefault(pair_key, set())
                    if fact_key not in seen:
                        seen.add(fact_key)
                        ddi_loader.setdefault(pair_key, []).append(category_fact)
                else:
                    # Unresolved interaction pair
                    unresolved_rows += 1
                    unres_pair_key = (min(id_a, id_b), max(id_a, id_b))
                    if id_a < id_b:
                        part_a = DDIParticipant(
                            ddinter_id=id_a, drug_name=raw_drug_a, rxcui=rxcui_a
                        )
                        part_b = DDIParticipant(
                            ddinter_id=id_b, drug_name=raw_drug_b, rxcui=rxcui_b
                        )
                    else:
                        part_a = DDIParticipant(
                            ddinter_id=id_b, drug_name=raw_drug_b, rxcui=rxcui_b
                        )
                        part_b = DDIParticipant(
                            ddinter_id=id_a, drug_name=raw_drug_a, rxcui=rxcui_a
                        )

                    seen_unres = seen_unresolved_facts.setdefault(unres_pair_key, set())
                    if fact_key not in seen_unres:
                        seen_unres.add(fact_key)
                        unresolved_facts_per_pair.setdefault(unres_pair_key, []).append(
                            category_fact
                        )
                        if unres_pair_key not in unresolved_participants:
                            unresolved_participants[unres_pair_key] = (part_a, part_b)

    unresolved_ddi_loader = {
        k: UnresolvedDDIPair(
            participant_a=unresolved_participants[k][0],
            participant_b=unresolved_participants[k][1],
            category_severities=tuple(unresolved_facts_per_pair[k]),
        )
        for k in unresolved_facts_per_pair
    }

    return DDILoaderResult(
        ddi_loader=ddi_loader,
        unresolved_ddi_loader=unresolved_ddi_loader,
        total_raw_rows=total_raw_rows,
        resolved_rows=resolved_rows,
        unresolved_rows=unresolved_rows,
    )
