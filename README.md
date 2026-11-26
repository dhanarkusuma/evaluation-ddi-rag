# evaluation-ddi-rag

Unified Drug-Drug Interaction (DDI) Evaluation Platform for comparative RAG assessment (`v0.2.0`). Compares Hybrid Retrieval RAG (`ddi-rag` K2) and Knowledge Graph RAG (`kg-ddi-qa`) against clinical pharmacology ground truth.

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
  - `HYBRID_RAG_MODE`: `in_process` (direct Python import), `subprocess` (batch worker script), or `http`
  - `HYBRID_RAG_REPO_DIR`: Path to sibling `ddi-rag` repository (default: `../ddi-rag`)
  - `HYBRID_RAG_K2_DOCS_PATH`: Path to corpus `output/K2/documents.jsonl`
  - `KG_RAG_MODE`: `subprocess`, `in_process`, or `http`
  - `KG_RAG_REPO_DIR`: Path to sibling `kg-ddi-qa` repository (default: `../kg-ddi-qa`)
- **Shared LLM Generator:**
  - `GENERATOR_PROVIDER`: `openai`, `gemini`, `openai_compatible`, or `mock`
  - `GENERATOR_MODEL`: LLM model name (default: `gpt-4o-mini`)
  - `GENERATOR_TEMPERATURE`: Fixed temperature (default: `0.0`)
  - `GENERATOR_SEED`: Deterministic seed (default: `42`)
  - `OPENAI_API_KEY` / `GEMINI_API_KEY`: API keys
- **Blind LLM Judge:**
  - `JUDGE_PROVIDER`: `gemini`, `openai`, `openai_compatible`, or `mock`
  - `JUDGE_MODEL`: Judge model name (default: `gemini-2.5-pro`)

---

## End-to-End Workflow & CLI Usage

### 1. Build the Unified QA Benchmark (`build-qa-benchmark`)

Generates 600 clinically grounded queries (500 positive across 4 sampling categories + 100 stratified negatives) with polarity-neutral clinical questions:

```bash
uv run evaluation-ddi-rag build-qa-benchmark \
  --out qa_benchmark.jsonl \
  --seed 42 \
  --n-negative 100
```

### 2. Run Controlled Inference across RAG Arms (`run-qa`)

Runs retrieval through system adapters and feeds context into the locked `SharedLLMGenerator`, checkpointing line-by-line to append-only JSONL:

```bash
# Arm 1: Hybrid DDI-RAG (K2 top-5 dense + top-3 reranked)
uv run evaluation-ddi-rag run-qa --system hybrid_k2_5_3 --benchmark qa_benchmark.jsonl --out outputs/qa_hybrid_5_3.jsonl

# Arm 2: Hybrid DDI-RAG (K2 top-8 dense + top-6 reranked)
uv run evaluation-ddi-rag run-qa --system hybrid_k2_8_6 --benchmark qa_benchmark.jsonl --out outputs/qa_hybrid_8_6.jsonl

# Arm 3: KG-DDI-QA (Neo4j Graph Traversal & Context Builder)
uv run evaluation-ddi-rag run-qa --system kg_ddi        --benchmark qa_benchmark.jsonl --out outputs/qa_kg_ddi.jsonl

# Optional Control Ablation: No-RAG (Closed-book generator baseline)
uv run evaluation-ddi-rag run-qa --system no_rag        --benchmark qa_benchmark.jsonl --out outputs/qa_no_rag.jsonl
```

### 3. Score, Statistical Significance & Comparative Reporting (`evaluate-qa`)

Computes multi-layer metrics (Major FNR, Sensitivity, Specificity/NRR, Intra-Query FPR, MCC, Pairwise F1, Exact Match EM, Ordinal Kappa, Evidence Recall), McNemar test, Paired Bootstrap 95% CIs, and Error Taxonomy breakdown:

```bash
uv run evaluation-ddi-rag evaluate-qa \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_5_3.jsonl \
            hybrid_k2_8_6=outputs/qa_hybrid_8_6.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
  --with-judge \
  --out reports/comparative_report.json
```

Generates both `reports/comparative_report.json` and publication-ready Markdown tables in `reports/comparative_report.md`.

### 4. Export Blinded Queries for Human Audit (`export-human-audit`)

Exports a 50-query stratified blinded CSV for clinician audit alongside an encrypted/hidden key mapping file:

```bash
uv run evaluation-ddi-rag export-human-audit \
  --benchmark qa_benchmark.jsonl \
  --systems hybrid_k2_5_3=outputs/qa_hybrid_5_3.jsonl \
            kg_ddi=outputs/qa_kg_ddi.jsonl \
  --n 50 \
  --out reports/human_audit.csv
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
