# evaluation-ddi-rag

Unified Drug-Drug Interaction (DDI) Evaluation Platform for comparative RAG assessment (`v0.2.0`). Compares Hybrid Retrieval RAG (`ddi-rag` K2) and Knowledge Graph RAG (`kg-ddi-qa`) against clinical pharmacology ground truth using a strictly decoupled **Prediction Stage** vs. **Blind LLM-as-a-Judge Stage**.

---

## Quickstart

### 1. Environment Setup

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Key environment configuration variables:
- **Corpus & Datasets:**
  - `DDI_INTER_DATASET`: DDInter 2.0 dataset directory (`ddinter_downloads_code_{A..V}.csv`)
  - `RXNORM_INGREDIENTS`: RxNorm canonical ingredients table (`rx_norm_ingredients.csv`)
  - `RXNORM_PRECISE_INGREDIENT`: RxNorm precise ingredients table (`rx_norm_normalize_precise_ingredients.csv`)
  - `RXNORM_INGREDIENT_SYNONYMS`: RxNorm ingredient synonyms table (`rx_norm_ingredient_synonyms.csv`)
  - `RXNORM_PRECISE_INGREDIENT_SYNONYMS`: RxNorm precise ingredient synonyms table (`rx_norm_precise_ingredients_synonyms.csv`)
  - `RXNORM_BRAND_PRODUCTS`: RxNorm brand products table (`rx_norm_brand_products.csv`)
- **System Adapters:**
  - `HYBRID_RAG_MODE`: `jsonl` (cached retrieval JSONL), `cli` (subprocess worker), or `http`
  - `HYBRID_RAG_REPO_DIR`: Path to sibling `ddi-rag` repository (default: `../ddi-rag`)
  - `HYBRID_RAG_K2_DOCS_PATH`: Path to corpus `output/K2/documents.jsonl`
  - `KG_RAG_MODE`: `jsonl`, `cli`, or `http`
  - `KG_RAG_REPO_DIR`: Path to sibling `kg-ddi-qa` repository (default: `../kg-ddi-qa`)
- **Shared LLM Generator (Prediction Stage):**
  - `GENERATOR_PROVIDER`: `openai`, `openrouter`, `gemini`, `openai_compatible`, or `mock`
  - `GENERATOR_MODEL`: LLM model name (default: `gpt-4o-mini`)
  - `GENERATOR_TEMPERATURE`: Fixed temperature (default: `0.0`)
  - `GENERATOR_SEED`: Deterministic seed (default: `42`)
- **Blind LLM Judge (Judge Stage — Zero Docker Required):**
  - `JUDGE_PROVIDER`: `openrouter`, `gemini`, `openai`, `openai_compatible`, or `mock`
  - `JUDGE_MODEL`: Judge model name (e.g., `anthropic/claude-sonnet-5.5` on OpenRouter, or `gemini-2.5-pro`)
  - `OPENROUTER_API_KEY`: Required when `JUDGE_PROVIDER=openrouter` (aligned with `../ddi-rag` & `../kg-ddi-qa`)
  - `JUDGE_REASONING_EFFORT` / `JUDGE_MAX_TOKENS`: Auto-defaults to `low` / `2048` for Claude 5.x adaptive-thinking models on OpenRouter

---

## Decoupled Pipeline Orchestration (Recommended)

The operational workflow is cleanly split into two resumable scripts (see [`flow_evaluate.md`](./flow_evaluate.md) for architectural details):

### Stage A — Prediction Pipeline (`scripts/run_predict.sh`)

```bash
./scripts/run_predict.sh status                # Check retrieval & generation checkpoint progress
./scripts/run_predict.sh retrieve-all          # Batch retrieval across Hybrid K2 & KG-DDI-QA
./scripts/run_predict.sh generate              # Run locked SharedLLMGenerator across all 4 arms
./scripts/run_predict.sh verify                # Validate 100% coverage & emit outputs/prediction_manifest.json
./scripts/run_predict.sh preview-eval          # Zero-cost ($0) deterministic Layer 1-2 preview report
```

### Stage B — Blind LLM Judge & Clinical Audit Pipeline (`scripts/run_judge.sh`)

Runs **100% without Docker containers** on top of immutable prediction files:

```bash
./scripts/run_judge.sh preflight     # Hash validation + `judge-qa --dry-run` token estimate (0 API calls)
./scripts/run_judge.sh judge         # Execute isolated Blind LLM Judge -> outputs/judge_eval.jsonl
./scripts/run_judge.sh report        # Assemble final report offline (`evaluate-qa --judge-results`, 0 API calls)
./scripts/run_judge.sh export-audit  # Export 50 stratified blinded rows -> reports/human_audit.csv
./scripts/run_judge.sh score-audit   # Compute Cohen's kappa after clinician fills human_audit.csv
```

*(Note: `OUT_DIR=outputs/my_run REPORT_DIR=reports/my_run` can be passed to isolate individual experiments.)*

---

## Direct CLI Subcommands

### 1. Build the Unified QA Benchmark (`build-qa-benchmark`)

```bash
uv run evaluation-ddi-rag build-qa-benchmark \
  --out qa_benchmark.jsonl \
  --seed 42 \
  --n-negative 100
```

### 2. Retrieve, Generate & Verify Predictions (`retrieve-qa`, `run-qa`, `verify-predictions`)

```bash
# Batch native retrieval
uv run evaluation-ddi-rag retrieve-qa --system hybrid_k2_5_3 --benchmark qa_benchmark.jsonl --out outputs/retrieved_hybrid_k2_5_3.jsonl
uv run evaluation-ddi-rag retrieve-qa --system hybrid_k2_8_6 --benchmark qa_benchmark.jsonl --out outputs/retrieved_hybrid_k2_8_6.jsonl
uv run evaluation-ddi-rag retrieve-qa --system kg_ddi        --benchmark qa_benchmark.jsonl --out outputs/retrieved_kg_ddi.jsonl

# Controlled SharedLLMGenerator inference
uv run evaluation-ddi-rag run-qa --system hybrid_k2_5_3 --benchmark qa_benchmark.jsonl --out outputs/qa_hybrid_k2_5_3.jsonl
uv run evaluation-ddi-rag run-qa --system hybrid_k2_8_6 --benchmark qa_benchmark.jsonl --out outputs/qa_hybrid_k2_8_6.jsonl
uv run evaluation-ddi-rag run-qa --system kg_ddi        --benchmark qa_benchmark.jsonl --out outputs/qa_kg_ddi.jsonl
uv run evaluation-ddi-rag run-qa --system no_rag        --benchmark qa_benchmark.jsonl --out outputs/qa_no_rag.jsonl

# Verify completeness & emit prediction_manifest.json
uv run evaluation-ddi-rag verify-predictions \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
            no_rag=outputs/qa_no_rag.jsonl
```

### 3. Run Isolated Blind LLM-as-a-Judge (`judge-qa`)

```bash
# Preflight dry-run (0 API calls, checks input_hash staleness & estimates token budget)
uv run evaluation-ddi-rag judge-qa \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
            no_rag=outputs/qa_no_rag.jsonl \
  --out outputs/judge_eval.jsonl \
  --dry-run

# Live execution (joint blind shuffle across all arms)
uv run evaluation-ddi-rag judge-qa \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
            no_rag=outputs/qa_no_rag.jsonl \
  --out outputs/judge_eval.jsonl \
  --workers 4
```

### 4. Score & Render Comparative Report Offline (`evaluate-qa`)

```bash
# Deterministic-only preview ($0, no Judge)
uv run evaluation-ddi-rag evaluate-qa \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
            no_rag=outputs/qa_no_rag.jsonl \
  --out reports/comparative_report_deterministic.json

# Final report merging pre-computed Judge verdicts (100% offline read-only)
uv run evaluation-ddi-rag evaluate-qa \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
            no_rag=outputs/qa_no_rag.jsonl \
  --judge-results outputs/judge_eval.jsonl \
  --out reports/comparative_report.json
```

### 5. Blinded Human Clinical Audit (`export-human-audit` & `score-human-audit`)

```bash
uv run evaluation-ddi-rag export-human-audit \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
  --n 50 \
  --out reports/human_audit.csv

uv run evaluation-ddi-rag score-human-audit \
  --csv reports/human_audit.csv \
  --key-file reports/human_audit.key.json \
  --judge-checkpoint outputs/judge_eval.jsonl \
  --out reports/human_audit_agreement.json
```

---

## Running Verification & Tests

```bash
# Run full unit and integration test suite
uv run pytest -v

# Run Ruff linter
uv run ruff check .

# Run Pyright static type checker
uv run pyright
```
