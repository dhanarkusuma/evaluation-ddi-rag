from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from evaluation_ddi_rag.config import DDI_CATEGORY_MAP
from evaluation_ddi_rag.models import CategorySeverity, SeverityLevel, SourceCode


@dataclass(frozen=True, slots=True)
class DDILoaderResult:
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]]
    total_raw_rows: int
    resolved_rows: int


def load_ddi_dataset(
    ddi_inter_dir: Path,
    rxcui_substance_resolver: dict[str, str],
    synonym_ref_loader: dict[str, str],
) -> DDILoaderResult:
    """Load DDInter 2.0 interaction records from code A-V CSV files.

    Resolves Drug_A and Drug_B to origin RxCUI (supporting IN-IN, IN-PIN, and PIN-PIN),
    skips self-loops and unresolved rows, and deduplicates (source_code, category, severity) per pair.
    Preserves all severities including 'Unknown'.
    """
    ddi_loader: dict[tuple[str, str], list[CategorySeverity]] = {}
    seen_facts_per_pair: dict[tuple[str, str], set[tuple[str, str, str]]] = {}

    total_raw_rows = 0
    resolved_rows = 0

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
                drug_a = row.get("Drug_A", "").strip().lower()
                drug_b = row.get("Drug_B", "").strip().lower()
                severity_raw = row.get("Level", "").strip()

                if not drug_a or not drug_b or not severity_raw:
                    continue

                rxcui_a = rxcui_substance_resolver.get(drug_a) or synonym_ref_loader.get(drug_a)
                rxcui_b = rxcui_substance_resolver.get(drug_b) or synonym_ref_loader.get(drug_b)

                if not rxcui_a or not rxcui_b or rxcui_a == rxcui_b:
                    continue

                resolved_rows += 1
                pair_key = (min(rxcui_a, rxcui_b), max(rxcui_a, rxcui_b))
                severity: SeverityLevel = severity_raw  # type: ignore[assignment]

                fact_key = (source_code, category_desc, severity)
                seen = seen_facts_per_pair.setdefault(pair_key, set())
                if fact_key not in seen:
                    seen.add(fact_key)
                    ddi_loader.setdefault(pair_key, []).append(
                        CategorySeverity(
                            source_code=source_code,
                            category=category_desc,
                            severity=severity,
                        )
                    )

    return DDILoaderResult(
        ddi_loader=ddi_loader,
        total_raw_rows=total_raw_rows,
        resolved_rows=resolved_rows,
    )
