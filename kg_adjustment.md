# KG-DDI-QA Adjustment Plan (`Diff D`): Exposing DDInter 2.0 ATC Interaction Categories in `ContextBuilder`

| Metadata | Details |
| :--- | :--- |
| **Target Repository** | `../kg-ddi-qa` (`src/ddi_qa/context_builder/`) |
| **Evaluator Consumer** | `evaluation-ddi-rag` (`KGDDIAdapter`, `SharedLLMGenerator`, `QAScorer.atc_category_recall`) |
| **Companion Plan** | `plan_diff.md` (GitHub Issue [#25](https://github.com/dhanarkusuma/evaluation-ddi-rag/issues/25) — Diff A, Diff B, & Diff C in `evaluation-ddi-rag`) |
| **Neo4j Schema / Re-Ingestion Required?** | **No (Zero Neo4j changes required)** — `d.source_dataset` is already ingested and returned verbatim on every `:DDI` node! |
| **Status** | Audited Against Live Neo4j Retrieval Output (`627 / 627` interactions verified) — Ready for Implementation |

---

## 1. Problem Statement & Root-Cause Analysis

In `evaluation-ddi-rag`'s comparative evaluation (`reports/comparative_report.md`), **Attribute Fidelity** includes **`ATC Category Recall`** alongside `Severity Exact Match` and `Ordinal Weighted Kappa`:
- **`hybrid_k2_5_3` (`ddi-rag` `K2`):** Achieves **`89.3%`** `ATC Category Recall`, because `ddi-rag` (`src/ddi_rag/document_build/stages/gather_dataset.py:22-33`) maps each DDInter CSV filename (`ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv`) to its canonical ATC therapeutic interaction category sentence and prints it directly in the document text:
  ```text
  Reported interaction categories and severity levels:
  - Interaction involving antineoplastic and immunomodulating agents drugs: Major.
  ```
- **`kg_ddi` (`kg-ddi-qa`):** Scores **`0.0%`** `ATC Category Recall` across all 600 queries — **not because the data is missing from Neo4j**, but because `ContextBuilder._format_interactions()` drops `source_dataset` during serialization!

### End-to-End Provenance Verification (Live Codebase & Cached Retrieval Audit)
Auditing the live `../kg-ddi-qa` pipeline and `outputs/retrieved_kg_ddi.jsonl` confirms that ATC provenance is **already preserved end-to-end all the way into `GraphTraversalResult.interactions`**:

1. **KG Ingestion (`ddi_builder.py:255-264` & `neo4j_client.py:290-296`):**
   - `DDIBuilder.build_ddis()` accumulates every DDInter source CSV filename into `d.source_dataset` (a `list[str]`, e.g., `["ddinter_downloads_code_B.csv", "ddinter_downloads_code_L.csv"]`)—including appending secondary CSV files whenever a DDI pair appears across multiple ATC tables (lines 240–244).
   - `Neo4jClient.ingest_kg_data()` persists `SET d.source_dataset = row.source_dataset`.
2. **Graph Traversal (`ddi_repository.py:48-58` & `traverse.py:226-234`):**
   - `DDIRepository.find_ddi_records()` returns `d.source_dataset AS source_dataset`.
   - `TraverseService._traverse_path()` populates `InteractionResult(..., source="DDInter 2.0", source_dataset=r.get("source_dataset"))`.
   - **Live Audit Proof:** Across all **`627`** found interactions in `evaluation-ddi-rag/outputs/retrieved_kg_ddi.jsonl`, **`627 / 627` (`100.0%`)** already carry populated `source_dataset` lists covering all 8 DDInter ATC files (`code_A`, `B`, `D`, `H`, `L`, `P`, `R`, `V`), with **`0`** missing entries!
3. **Where the Information Is Lost (`src/ddi_qa/context_builder/builder.py:255-264`):**
   ```python
   source = inter.source
   if not source and inter.source_dataset:
       source = ", ".join(inter.source_dataset)
   elif not source:
       source = "Unknown"

   tup = (drug_a, drug_b, level, str(source))
   if tup not in seen_tuples:
       seen_tuples.add(tup)
       formatted.append(f"({drug_a}, {drug_b}, {level}, {source})")
   ```
   Because `inter.source` is always `"DDInter 2.0"`, the `if not source and inter.source_dataset:` branch is **dead code**, and `inter.source_dataset` is never translated to human-readable ATC interaction categories or rendered into the `Interactions:` section.

---

## 2. Senior AI Engineer Design Decisions

### 2.1 Zero-Migration, Pure Presentation-Layer Fix (Minimal Blast Radius)
- **No Neo4j migration or `build-kg` rebuild needed:** The exact multi-label ATC provenance is already present in Neo4j (`d.source_dataset`) and in `GraphTraversalResult.interactions[*].source_dataset`.
- **Zero breakage to `kg-ddi-qa`'s existing tests (`tests/test_context_builder.py`):** Existing unit tests in `kg-ddi-qa` assert exact tuple strings like `(acetaminophen, warfarin, Moderate, DDInter 2.0)` under default `ContextBuilderConfig()`. Therefore, the ATC category rendering must be **explicitly configurable** via a flag on `ContextBuilderConfig` (or cleanly opt-in / backward-compatible) so existing `kg-ddi-qa` unit tests do not break unexpectedly unless intentionally updated.

### 2.2 Canonical DDInter Filename-to-ATC Category Mapping (100% Parity with `ddi-rag` & `evaluation-ddi-rag`)
Create a single canonical lookup helper (supporting both `ddinter_downloads_code_X.csv` and shorthand `ddinter_code_X.csv` used in `kg-ddi-qa` unit tests via regex `code_([ABDHLP R V])\.csv$` / stem suffix parsing):

| DDInter Code | Filename(s) Matched | Canonical ATC Interaction Category String (Matches `ddi-rag` & `evaluation-ddi-rag` Verbatim) |
| :---: | :--- | :--- |
| **`A`** | `ddinter_downloads_code_A.csv` / `ddinter_code_A.csv` | `Interaction involving alimentary tract and metabolism drugs` |
| **`B`** | `ddinter_downloads_code_B.csv` / `ddinter_code_B.csv` | `Interaction involving blood and blood forming organs drugs` |
| **`D`** | `ddinter_downloads_code_D.csv` / `ddinter_code_D.csv` | `Interaction involving dermatologicals drugs` |
| **`H`** | `ddinter_downloads_code_H.csv` / `ddinter_code_H.csv` | `Interaction involving systemic hormonal preparations, excluding sex hormones and insulins drugs` |
| **`L`** | `ddinter_downloads_code_L.csv` / `ddinter_code_L.csv` | `Interaction involving antineoplastic and immunomodulating agents drugs` |
| **`P`** | `ddinter_downloads_code_P.csv` / `ddinter_code_P.csv` | `Interaction involving antiparasitic products, insecticides and repellents drugs` |
| **`R`** | `ddinter_downloads_code_R.csv` / `ddinter_code_R.csv` | `Interaction involving respiratory system drugs` |
| **`V`** | `ddinter_downloads_code_V.csv` / `ddinter_code_V.csv` | `Interaction involving various drugs` |

### 2.3 Output Format Design (Compact, Token-Efficient, Unambiguous for `SharedLLMGenerator` & `LLMJudge`)
Consider two formatting options for `ContextBuilder._format_interactions()`:

- **Option A (Selected — Inline 5th Element or Dedicated Category Tag on Interaction Line):**
  When `include_interaction_categories=True` and mapped ATC categories exist for an interaction:
  ```text
  Interactions:
  (aspirin, warfarin, Major, DDInter 2.0, Categories: Interaction involving blood and blood forming organs drugs; Interaction involving alimentary tract and metabolism drugs)
  ```
  *(When `source_dataset` is empty or has no mappable DDInter code, gracefully falls back to the 4-tuple `(aspirin, warfarin, Major, DDInter 2.0)`.)*

- **Why Option A Beats a Separate Section:**
  1. **Zero binding ambiguity in multi-drug (`N=3`) queries:** In `open_chain` or `triangle` queries with 2–3 distinct DDI pairs, keeping each interaction's categories bound inside the exact interaction tuple prevents the LLM from misattributing Pair 1's ATC categories to Pair 2.
  2. **Deterministic tuple boundary for `_apply_token_budget()`:** Each interaction remains a single line/tuple, preserving `test_token_budget_selection_does_not_truncate_tuples` with zero extra logic.
  3. **Minimal token overhead (~12–18 tokens per interaction):** Preserves `kg-ddi-qa`'s token-efficiency advantage (`~900` avg tokens vs. `~1,796` / `~2,874` for `hybrid_k2`).
  4. **Seamless compatibility with `SharedLLMGenerator` & `LLMJudge`:** `QA_SYSTEM_PROMPT` in `evaluation-ddi-rag/src/evaluation_ddi_rag/runners/prompts.py:19` already instructs:
     > *"For `interaction_categories`, list the ATC therapeutic interaction categories explicitly stated in `<context>`"*
     No prompt changes are needed in `evaluation-ddi-rag`!

---

## 3. Step-by-Step Implementation Plan

### Step 1: Extend `ContextBuilderConfig` (`../kg-ddi-qa/src/ddi_qa/context_builder/config.py`)
1. Add boolean field with backward-compatible default:
   ```python
   include_interaction_categories: bool = False
   ```
   *(Default `False` guarantees 100% backward compatibility with all existing `kg-ddi-qa` unit tests and downstream callers. Alternatively, if you want `kg-ddi-qa`'s own CLI & `LLMResponse` service to include ATC categories by default, set `include_interaction_categories: bool = True` and update the 3 assertions in `tests/test_context_builder.py`.)*
2. **Recommendation:** Default to `include_interaction_categories: bool = False` on `ContextBuilderConfig` (or expose `--include-interaction-categories` CLI flag / env var `CONTEXT_BUILDER_INCLUDE_CATEGORIES=true`) AND explicitly pass `include_interaction_categories=True` in `evaluation-ddi-rag/src/evaluation_ddi_rag/runners/kg_adapter.py` (`_INLINE_KG_BATCH_SCRIPT` and `cli` mode).
   - **Bonus Benefit:** If you want **both** standalone `kg-ddi-qa` users and `evaluation-ddi-rag` to benefit, setting `include_interaction_categories: bool = True` by default and updating `tests/test_context_builder.py` keeps the two systems' default behaviors 100% aligned without hidden evaluation-only flags! Decide which default fits your thesis methodology:
     - **Thesis Fairness Best Practice:** Enable `include_interaction_categories: bool = True` as the **native default** in `kg-ddi-qa` (so `evaluation-ddi-rag` invokes `ContextBuilder()` with zero evaluation-only hacks, strictly upholding *Fairness Rule #2: Native Context*).

### Step 2: Implement ATC Mapping & Tuple Serialization (`../kg-ddi-qa/src/ddi_qa/context_builder/builder.py`)
1. Add module-level constant `DDINTER_CODE_TO_CATEGORY: Dict[str, str]` covering codes `A, B, D, H, L, P, R, V`.
2. Add pure helper function `_resolve_interaction_categories(source_dataset: Optional[List[str]]) -> List[str]`:
   - Accepts `list[str]` (or single `str` defensively).
   - Extracts the uppercase ATC letter from filenames matching `r"_code_([A-Za-z])(?:\.csv)?$"` (handling both `ddinter_downloads_code_B.csv` and `ddinter_code_B.csv`).
   - Maps to canonical ATC description, deduplicates, and sorts alphabetically (`sorted(set(...))`) for deterministic output matching `ddi-rag`.
3. Update `ContextBuilder._format_interactions()`:
   - When `self.config.include_interaction_categories` is `True`:
     - Compute `categories = _resolve_interaction_categories(inter.source_dataset)`.
     - If `categories` is non-empty, format tuple as:
       `f"({drug_a}, {drug_b}, {level}, {source}, Categories: {'; '.join(categories)})"`
     - Include `tuple(categories)` in `seen_tuples` deduplication key so identical interactions are deduplicated cleanly without losing category labels.
4. *(Edge Case — Duplicate `ddi_id` across `pairwise_results`)*:
   - Verify `TraverseService.traverse()` (`src/ddi_qa/graph_traversal/services/traverse.py:121-125`) preserves `inter.source_dataset` when deduplicating `all_interactions` by `ddi_id` — confirmed: it copies the full `InteractionResult` directly from `DDIRepository`, which already holds the full merged `d.source_dataset` list from Neo4j.

### Step 3: Update `kg-ddi-qa` CLI & Tests (`../kg-ddi-qa`)
1. **CLI (`src/ddi_qa/commands/context_builder.py` — if present):** Ensure `ddi-qa context-builder` constructs `ContextBuilder` with the updated default (and optionally accepts `--no-interaction-categories`).
2. **Unit Tests (`tests/test_context_builder.py`):**
   - Add dedicated tests:
     - `test_interaction_categories_mapped_from_source_dataset_single_and_multi`: verifies single (`["ddinter_downloads_code_L.csv"]`) and multi-category (`["ddinter_downloads_code_B.csv", "ddinter_downloads_code_R.csv"]`) deterministic alphabetical formatting.
     - `test_interaction_categories_deduplicated_and_fallback_when_empty`: verifies graceful 4-tuple fallback when `source_dataset` is `None`, `[]`, or contains an unrecognized filename.
     - `test_interaction_categories_disabled_by_config`: verifies `ContextBuilderConfig(include_interaction_categories=False)` preserves the legacy 4-tuple format.
   - If defaulting `include_interaction_categories=True`, update existing assertions in `tests/test_context_builder.py` (`make_sample_traversal()` already populates `source_dataset=["ddinter_code_B.csv"]` and `["ddinter_code_B.csv", "ddinter_code_R.csv"]`!).
3. **Run `kg-ddi-qa` Test Suite:**
   ```bash
   cd /home/dhanar/Projects/kg-ddi-qa
   uv run pytest -v
   ```

### Step 4: Verify Downstream Compatibility in `evaluation-ddi-rag` (Zero Code Changes Needed if Native Default = `True`)
1. Check `evaluation-ddi-rag/src/evaluation_ddi_rag/runners/kg_adapter.py`:
   - `_INLINE_KG_BATCH_SCRIPT` line 41 instantiates:
     `ContextBuilder(config=ContextBuilderConfig(include_question=True, indicate_no_ddi=True))`
   - With `include_interaction_categories: bool = True` as `kg-ddi-qa`'s native default, **`kg_adapter.py` automatically receives ATC categories in `context_text` with zero changes!**
   - `KGDDIAdapter` extracts `retrieved_pairs` from `reasoning_paths` (JSON structure, not `context_text` string), so `EvidenceScorer` and `ErrorTaxonomyClassifier` remain 100% unaffected.
2. **Fast Offline Smoke Validation (Without Re-Querying Neo4j!):**
   - Because `outputs/retrieved_kg_ddi.jsonl` already stores `retrieval_output` with full `source_dataset` on all 627 found interactions, you can immediately test rendering `ContextBuilder().build(gt_dict, question=query)` over `outputs/retrieved_kg_ddi.jsonl` to confirm 100% of found interactions render their exact expected ATC categories and verify average token count increase before running full Stage 3–5 re-evaluation.

---

## 4. Expected Impact & Verification Metrics

| Metric | Before (`Diff D` Unfixed) | Expected After (`Diff D` Fixed) |
| :--- | :---: | :---: |
| **`kg_ddi` `ATC Category Recall`** | **`0.0%`** (not exposed in context) | **`~95%–100%`** on matched pairs (comparable to or higher than `hybrid_k2_5_3`'s `89.3%`) |
| **`kg_ddi` Avg Context Tokens** | `880.5` tokens | `~900–930` tokens (still ~2x–3x more compact than `hybrid_k2`) |
| **`kg_ddi` Extrinsic Hallucination (Blind Judge)** | `1.0%` | Unchanged (`<= 1.0%`), since every emitted category is verbatim grounded in `<retrieved_context>` |
| **Neo4j Rebuild Required?** | N/A | **None** (`d.source_dataset` already populated in Neo4j) |

---

## 5. Checklist Before Submitting `../kg-ddi-qa` PR/Issue
- [ ] Add `DDINTER_CODE_TO_CATEGORY` & `_resolve_interaction_categories()` in `../kg-ddi-qa/src/ddi_qa/context_builder/builder.py`.
- [ ] Add `include_interaction_categories: bool = True` to `../kg-ddi-qa/src/ddi_qa/context_builder/config.py`.
- [ ] Render `, Categories: ...` deterministically in `ContextBuilder._format_interactions()`.
- [ ] Update & add unit tests in `../kg-ddi-qa/tests/test_context_builder.py` and run `uv run pytest -v`.
- [ ] Verify token count impact via `ContextBuilder.compare_token_count()` and smoke-test rendering against `evaluation-ddi-rag/outputs/retrieved_kg_ddi.jsonl`.
