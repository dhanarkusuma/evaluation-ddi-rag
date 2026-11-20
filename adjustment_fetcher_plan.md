# Fetcher Consolidation Plan: Unified `DDIFetcher` Architecture

**Document Purpose:** Architectural specification, API design, and migration task breakdown for consolidating `PositiveDDIFetcher` and `NegativeDDIFetcher` into a single unified **`DDIFetcher`**, aligned with the revised positive-only retrieval pipeline (Issue #1).  
**Author:** Senior AI Engineer & Senior Python Engineer  
**Target Repository:** `evaluation-ddi-rag`  
**Related Issues:**
- Architecture & Plan (Updated): [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1)
- Strict `PIN` Ground-Truth Semantics: [Issue #5](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/5)
- Lookup-Table Terminology Refactor: [Issue #8](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/8)

> **Status:** Plan only — **no source code has been modified yet.**

---

## 1. Executive Summary & Architectural Rationale

### Why Consolidate `PositiveDDIFetcher` & `NegativeDDIFetcher` Now?
Following the pipeline revision in [Issue #1](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/1), the standalone **Negative Sampling** stage has been removed from Sampling Construction because retrieval evaluation (**MRR**, **Recall@K**, **Precision@K**) requires at least one positive relevant ground-truth DDI fact per query.

Auditing the current Stage 2 fetcher module reveals an architectural mismatch:

| Current Component | Current File | Active Role in Revised Pipeline (Stages 1–4) | Issue |
| :--- | :--- | :--- | :--- |
| `PositiveDDIFetcher` | `fetchers/positive.py` | Core lookup engine (`get_ddi`, `iter_ddi_pairs`, `get_interacting_partners`, `interaction_count`, `get_surface_profile`, `ddi_participants`, `partner_lookup`). | Named "Positive" even though it is now the **only** active fetcher feeding Stages 1–4. |
| `NegativeDDIFetcher` | `fetchers/negative.py` | Only `is_negative_pair()` is actively needed (to verify the non-interacting `(A, C)` pair in 3-drug open-chain `A–B–C` sampling and `AnswerGenerator`). Its 4 negative-pair samplers (`sample_shared_partner_negative_pairs`, `sample_safe_triplets`, `sample_pure_negative_pairs`, `sample_pure_negative_triplets`) are **not used** by Stages 1–4. | Maintaining a separate fetcher class solely for unused negative-pair collection adds unnecessary indirection and splits lookup invariants across two classes. |

### Target Architecture (1-to-1 Alignment with Architecture Diagrams)

```mermaid
flowchart LR
    subgraph LOADERS["Stage 1: KnowledgeBuffer Loaders"]
        DDI["ddi_loader<br/>(133,455 canonical pairs)"]
        SUB["substance_loader<br/>(18,377 IN + PIN RxCUIs)"]
        REF["Reference Concepts<br/>(brand / product / precise / synonym)"]
    end

    subgraph STAGE2["Stage 2: Unified Fetcher"]
        FETCHER["DDIFetcher<br/>(fetchers/ddi_fetcher.py)<br/>────────────────────<br/>• ddi_participants (1,606)<br/>• non_participant_substances (16,771)<br/>• partner_lookup (inverted index)<br/>• surface_profiles (isolated IN/PIN)<br/>• potential_positive_root_pairs (133,235)<br/>• potential_positive_parent_ins (50)"]
    end

    subgraph STAGE3["Stage 3: Positive Retrieval Samplers"]
        S1["stage_1: One Interaction"]
        S2["stage_2: Chained Interaction"]
        S3["stage_3: Mixed Complexity"]
        S4["stage_4: High-Level Sampling"]
    end

    FETCHER --> DDI
    FETCHER --> SUB
    FETCHER --> REF

    S1 & S2 & S3 & S4 --> FETCHER
    S1 & S2 & S3 & S4 --> REF
```

**Core Design Goals:**
1. **Single Entry Point (`DDIFetcher`):** One immutable lookup-table fetcher initialized via `DDIFetcher.from_buffer(buffer)` — eliminating the two-step `PositiveDDIFetcher.from_buffer` -> `NegativeDDIFetcher.from_positive_fetcher` ceremony.
2. **Preserve Every Validated Ground-Truth Rule:**
   - Strict `PIN` ground-truth isolation from Issue #5 (zero upward `PIN -> IN` projection in `get_ddi()`, zero downward parent-`IN` leakage onto the `52` participating `PIN`s, zero `PIN -> parent IN` brand fallback, and exclusion of participating `PIN`s from parent `IN` `precise_ingredients`).
   - Clean pairing-relationship & lookup-table terminology from Issue #8 (zero graph analogies).
   - Three-Zone non-interacting pair validation (`is_non_interacting_pair` / `is_negative_pair`) preserved in `O(1)` lookup time for open-chain sampling (`A–B–C`) and `AnswerGenerator`.
3. **Explicitly Defer Standalone Negative Sampling:** Keep `DDIFetcher` focused on **lookup, pairing relationships, and pair validation** — not sampling policy. Negative-only pair generation (if needed later for QA abstention/hallucination evaluation) can be added cleanly as a dedicated Stage 3 sampler without cluttering Stage 2.

---

## 2. Detailed Consolidation Mapping (Before -> After)

### 2.1 File-Level Migration

| Before (`src/evaluation_ddi_rag/fetchers/`) | After (`src/evaluation_ddi_rag/fetchers/`) | Action |
| :--- | :--- | :--- |
| `fetchers/positive.py` (`PositiveDDIFetcher`) | `fetchers/ddi_fetcher.py` (`DDIFetcher`) | Consolidated into unified `DDIFetcher` |
| `fetchers/negative.py` (`NegativeDDIFetcher`) | *(removed)* | Lookup sets (`potential_positive_root_pairs`, `potential_positive_parent_ins`) & `O(1)` validation (`is_non_interacting_pair`) moved into `DDIFetcher`; unused negative samplers deferred |
| `fetchers/__init__.py` | `fetchers/__init__.py` | Exports `DDIFetcher` |

### 2.2 Field & Method Disposition Audit

Every field and method across the current `PositiveDDIFetcher` and `NegativeDDIFetcher` is accounted for:

| Existing Symbol | Source Class | Target in Unified `DDIFetcher` | Rationale |
| :--- | :--- | :--- | :--- |
| `buffer: KnowledgeBuffer` | `PositiveDDIFetcher` | **Keep** (`buffer`) | Backing `ddi_loader`, `substance_loader`, and `REF` tables |
| `partner_lookup: dict[str, set[str]]` | `PositiveDDIFetcher` | **Keep** (`partner_lookup`) | `O(1)` reverse lookup for `stage_2` Chained Interaction sampling (`A–B–C` / triangles) |
| `ddi_participants: set[str]` | `PositiveDDIFetcher` | **Keep** (`ddi_participants`) | `1,606` substances participating in resolved DDInter 2.0 pairs |
| `surface_profiles: dict[str, EntitySurfaceProfile]` | `PositiveDDIFetcher` | **Keep** (`surface_profiles`) | Strictly isolated `IN`/`PIN` surface profiles for `stage_3` (`Mixed`) & `stage_4` (`High-Level`) |
| `potential_positive_parent_ins: frozenset[str]` | `NegativeDDIFetcher` | **Move to `DDIFetcher`** | `50` base `IN`s whose `PIN` child participates in DDInter 2.0 |
| `potential_positive_root_pairs: frozenset[tuple[str, str]]` | `NegativeDDIFetcher` | **Move to `DDIFetcher`** | `133,235` root-projected pairs used for `O(1)` family-safe non-interacting verification |
| `exclude_potential_positive_ins: bool = False` | `NegativeDDIFetcher` | **Move to `DDIFetcher`** | Optional Strategy N2 strictness toggle for non-interacting validation |
| `get_ddi(rxcui_a, rxcui_b)` | `PositiveDDIFetcher` | **Keep** | Primary ground-truth lookup (exact match first; non-participant downward fallback only) |
| `get_pair_type(rxcui_a, rxcui_b)` | `PositiveDDIFetcher` | **Keep** | Returns `"IN-IN"`, `"IN-PIN"`, or `"PIN-PIN"` |
| `iter_ddi_pairs(require_rich_surface=False)` | `PositiveDDIFetcher` | **Keep** | Primary pair enumerator for `stage_1` (`One Interaction`) |
| `get_interacting_partners(rxcui)` | `PositiveDDIFetcher` | **Keep** | Partner lookup for `stage_2` (`Chained Interaction`) |
| `interaction_count(rxcui)` | `PositiveDDIFetcher` | **Keep** | Partner count for deterministic ordering & high-coverage selection |
| `get_surface_profile(rxcui)` | `PositiveDDIFetcher` | **Keep** | Isolated surface-form retrieval for `stage_3` & `stage_4` |
| `root_in(rxcui)` | Both | **Keep** | Canonical base `IN` lookup |
| `is_negative_pair(rxcui_a, rxcui_b)` | `NegativeDDIFetcher` | **Move & Rename to `is_non_interacting_pair(rxcui_a, rxcui_b)`** *(see Section 4)* | Essential for validating `(A, C)` in open chains `A–B–C` and `AnswerGenerator.non_interacting_pairs` |
| `is_ddi_participant(rxcui)` / `is_in_vocabulary(rxcui)` | *(new lightweight helpers)* | **Add** | Clean `O(1)` membership helpers exposing both `ddi_loader` and `substance_loader` dependencies |
| `non_participant_substances: frozenset[str]` *(or property)* | Replaced `pure_negative_pool` | **Optional lightweight read-only lookup** (`buffer.substance_loader - ddi_participants`) | Satisfies `fetcher --> substance` cleanly and preserves non-participant pool access if future negative collection is needed |
| `sample_shared_partner_negative_pairs`, `sample_safe_triplets`, `sample_pure_negative_pairs`, `sample_pure_negative_triplets` | `NegativeDDIFetcher` | **Defer / Remove from Stage 2** *(Option A — Recommended; see Section 4)* | Sampling belongs in Stage 3 (`samplers/`), not Stage 2 (`fetchers/`). Full blueprint remains preserved in Issue #7 and git history if needed later. |

---

## 3. Target `DDIFetcher` Blueprint (`src/evaluation_ddi_rag/fetchers/ddi_fetcher.py`)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from evaluation_ddi_rag.loaders.buffer import KnowledgeBuffer
from evaluation_ddi_rag.models import (
    CategorySeverity,
    EntitySurfaceProfile,
)


@dataclass(frozen=True, slots=True)
class DDIFetcher:
    """Unified Stage 2 DDI lookup and pair-relationship resolver.

    Backed by KnowledgeBuffer's ddi_loader (133,455 canonical pairs) and
    substance_loader (18,377 IN + PIN RxCUIs). Enforces strict PIN ground-truth
    semantics and provides O(1) lookup tables for Stage 3 sampling stages.
    """

    buffer: KnowledgeBuffer
    partner_lookup: dict[str, set[str]]
    surface_profiles: dict[str, EntitySurfaceProfile]
    ddi_participants: frozenset[str]
    potential_positive_root_pairs: frozenset[tuple[str, str]]
    potential_positive_parent_ins: frozenset[str]
    exclude_potential_positive_ins: bool = False

    @classmethod
    def from_buffer(
        cls,
        buffer: KnowledgeBuffer,
        exclude_potential_positive_ins: bool = False,
    ) -> DDIFetcher:
        """Build unified DDI lookup tables from a loaded KnowledgeBuffer."""
        ...

    # --- Substance & Vocabulary Lookup Helpers ---
    def root_in(self, rxcui: str) -> str: ...
    def is_in_vocabulary(self, rxcui: str) -> bool: ...
    def is_ddi_participant(self, rxcui: str) -> bool: ...
    def get_non_participant_substances(self) -> frozenset[str]: ...

    # --- Positive Pair & Partner Lookups (Stages 1-4 + AnswerGenerator) ---
    def get_ddi(self, rxcui_a: str, rxcui_b: str) -> list[CategorySeverity]: ...
    def get_pair_type(
        self, rxcui_a: str, rxcui_b: str
    ) -> Literal["IN-IN", "IN-PIN", "PIN-PIN"]: ...
    def iter_ddi_pairs(
        self, require_rich_surface: bool = False
    ) -> list[tuple[str, str]]: ...
    def get_interacting_partners(self, rxcui: str) -> set[str]: ...
    def interaction_count(self, rxcui: str) -> int: ...
    def get_surface_profile(self, rxcui: str) -> EntitySurfaceProfile: ...

    # --- Family-Safe Non-Interacting Validation (Open-Chain Stage 2 & AnswerGenerator) ---
    def is_non_interacting_pair(self, rxcui_a: str, rxcui_b: str) -> bool:
        """Return True iff (rxcui_a, rxcui_b) is guaranteed non-interacting in O(1) time.

        Rejects:
        1. Self-pairing (rxcui_a == rxcui_b)
        2. Same-family pairing (root_in(rxcui_a) == root_in(rxcui_b))
        3. Substance-level parent-IN exclusion (when exclude_potential_positive_ins=True)
        4. Exact DDI pairs in buffer.ddi_loader (including 'Unknown' severity)
        5. Potential-positive root pairs in potential_positive_root_pairs
        """
        ...
```

### Why Moving Sampling Out of Stage 2 Improves Architecture
Look at the user's `Architecture Stage` and `Architecture Dependencies` diagrams:
- **Stage 1 (`Loader`)**: Loads CSV files into raw lookup structures (`KnowledgeBuffer`).
- **Stage 2 (`DDIFetcher`)**: Pure **query & lookup layer** over `ddi_loader` and `substance_loader` — deterministic, stateless after initialization, zero `random.Random` dependency!
- **Stage 3 (`Sampling Construction` + `Sampling Collector`)**: Owns **all** stochastic / seed-controlled sampling (`stage_1`..`stage_4`), reading pairs from `DDIFetcher` and surface concepts from `REF`.

Removing `random` sampling loops from Stage 2 makes `DDIFetcher` a clean, single-responsibility lookup service!

---

## 4. Open Design Decisions for Alignment

Before modifying any source code, please confirm these three points:

1. **Handling of Existing Unused Negative Samplers (`negative.py`):**
   - **Option A (Recommended — Clean Consolidation):** Remove `fetchers/positive.py` and `fetchers/negative.py`, consolidate lookup + `is_non_interacting_pair()` into `fetchers/ddi_fetcher.py` (`DDIFetcher`), and drop the 4 unused negative samplers from Stage 2 (recoverable anytime from git history / Issue #7 if a future QA abstention stage needs them).
   - **Option B (Keep Passive Negative-Pair Collector Helper):** Consolidate into `DDIFetcher`, but also expose a read-only `get_negative_candidate_pools()` helper (returning participant vs. non-participant pools) without stochastic samplers.
2. **Method Name for Non-Interacting Validation:**
   - Rename `is_negative_pair(rxcui_a, rxcui_b)` -> **`is_non_interacting_pair(rxcui_a, rxcui_b)`** (recommended — matches `non_interacting_pairs` in `EvalSampleRecord` and avoids positive/negative fetcher terminology), or keep `is_negative_pair()`?
3. **Module File Naming:**
   - `src/evaluation_ddi_rag/fetchers/ddi_fetcher.py` (explicit, unambiguous) or `src/evaluation_ddi_rag/fetchers/fetcher.py`?

---

## 5. Verification & Test Migration Plan (`tests/test_stage2_fetchers.py`)

When approved and implemented:
1. **Fixtures (`tests/conftest.py`):** Replace `pos_fetcher` and `neg_fetcher` session fixtures with a single `ddi_fetcher: DDIFetcher` fixture (`DDIFetcher.from_buffer(knowledge_buffer)`).
2. **Preserved Regression Coverage (`tests/test_stage2_fetchers.py`):**
   - `IN–PIN` exact lookup (`acarbose` + `medroxyprogesterone acetate`).
   - Non-participant downward parent-`IN` resolution (`Prilosec` / `omeprazole magnesium` + `warfarin`).
   - Strict `PIN` ground truth: zero upward `PIN -> IN` projection (`trastuzumab + paroxetine`, `isosorbide + ibuprofen`, `acarbose + medroxyprogesterone`).
   - Zero downward parent-`IN` leakage onto participating `PIN`s (`hydrocortisone butyrate + temazepam`, exact severity preservation for `hydrocortisone butyrate + ciprofloxacin` and `ado-trastuzumab emtansine + warfarin`).
   - Surface profile integrity (`canonical_name` correctness, zero `PIN -> parent IN` brand fallback, exclusion of participating `PIN`s from parent `IN` `precise_ingredients`).
   - `is_non_interacting_pair()` verification: same-family rejection, family-member rejection, `"Unknown"` severity rejection, Three-Zone exclusion (`trastuzumab + paroxetine`, sibling `PIN` shadow, downward `PIN` shadow), and Strategy N2 (`exclude_potential_positive_ins=True`).
   - Vocabulary & lookup-table API verification (`iter_ddi_pairs`, `get_interacting_partners`, `interaction_count`, `is_in_vocabulary`, `is_ddi_participant`, `get_non_participant_substances` disjointness with `ddi_participants`).
3. **Full Suite Check:** Run `uv run pytest -v` and confirm 100% pass rate with zero references to `PositiveDDIFetcher` / `NegativeDDIFetcher` remaining in `src/` or `tests/`.

---

## 6. Actionable Implementation Checklist

- [ ] **Phase 1: Confirm Open Design Decisions** (Section 4: Option A vs. B, `is_non_interacting_pair` naming, module filename).
- [ ] **Phase 2: Implement Unified `DDIFetcher`**
  - [ ] Create `src/evaluation_ddi_rag/fetchers/ddi_fetcher.py` containing `DDIFetcher`.
  - [ ] Update `src/evaluation_ddi_rag/fetchers/__init__.py` to export `DDIFetcher`.
  - [ ] Remove deprecated `src/evaluation_ddi_rag/fetchers/positive.py` and `src/evaluation_ddi_rag/fetchers/negative.py`.
- [ ] **Phase 3: Update Test Suite & Verify**
  - [ ] Update `tests/conftest.py` to provide `ddi_fetcher` fixture.
  - [ ] Migrate `tests/test_stage2_fetchers.py` to `DDIFetcher` while preserving all ground-truth, isolation, and exclusion regression tests.
  - [ ] Run `uv run pytest -v` and verify 100% pass rate.
