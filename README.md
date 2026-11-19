# evaluation-ddi-rag

Hybrid RAG Evaluation & Dataset Generation Toolkit for Drug-Drug Interaction (DDI) Retrieval across Knowledge Levels (`K0`, `K1`, `K2`).

---

## Quickstart

### 1. Environment Setup

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Verify or update the dataset paths in `.env` if stored in custom directories:
- `DDI_INTER_DATASET`: DDInter 2.0 interaction dataset directory (`ddinter_downloads_code_{A..V}.csv`)
- `RXNORM_INGREDIENTS`: RxNorm canonical ingredients table (`rx_norm_ingredients.csv`)
- `RXNORM_PRECISE_INGREDIENT`: RxNorm precise ingredients table (`rx_norm_normalize_precise_ingredients.csv`)
- `RXNORM_INGREDIENT_SYNONYMS`: RxNorm ingredient synonyms table (`rx_norm_ingredient_synonyms.csv`)
- `RXNORM_PRECISE_INGREDIENT_SYNONYMS`: RxNorm precise ingredient synonyms table (`rx_norm_precise_ingredients_synonyms.csv`)
- `RXNORM_BRAND_PRODUCTS`: RxNorm brand products table (`rx_norm_brand_products.csv`)

---

## CLI Usage

### View Available Commands & Options (`--help`)

```bash
uv run evaluation-ddi-rag --help
```

Output:
```text
usage: evaluation-ddi-rag [-h] [--version] <command> ...

Hybrid RAG Evaluation & Dataset Generation Toolkit

options:
  -h, --help  show this help message and exit
  --version   Show program's version number and exit

Available Subcommands:
  <command>
    summary   Load knowledge buffer and display dataset summary statistics
```

---

### View Summary Statistics (`summary`)

Load all concept references and DDInter 2.0 records into `KnowledgeBuffer` and display formatted summary statistics:

```bash
uv run evaluation-ddi-rag summary
```

Example Output:
```text
[INFO] Initializing DatasetConfig from: /home/dhanar/Projects/evaluation-ddi-rag/.env
[INFO] Loading KnowledgeBuffer (Stage 1 Loader)...

==================================================
 KnowledgeBuffer Summary Statistics              
==================================================
  Canonical Ingredients (IN)           :  14,718
  Precise Ingredients (PIN)            :   3,659
  Total Active Substances (IN + PIN)   :  18,377
  Single-Ingredient Brands (IN)        :   4,034
  Single-Ingredient Brands (PIN)       :   1,204
  DDInter Resolved Rows                : 184,246
  DDInter Unique Substance Pairs       : 133,455
    - IN ↔ IN Pairs                    : 129,310
    - IN ↔ PIN Pairs                   :   4,121
    - PIN ↔ PIN Pairs                  :      24
  Load Time (seconds)                  :   2.34s
--------------------------------------------------
```

#### JSON Output Format (`--json`)

```bash
uv run evaluation-ddi-rag summary --json
```

#### Custom Environment File (`--env-file`)

```bash
uv run evaluation-ddi-rag summary --env-file /path/to/custom.env
```

---

## Running Unit Tests

Run the full test suite with `pytest`:

```bash
uv run pytest -v
```
