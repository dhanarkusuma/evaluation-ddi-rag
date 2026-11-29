# Panduan & Inventaris Backup Artefak Evaluasi (`evaluation-ddi-rag` v0.2.0)

Dokumen ini menjelaskan **daftar seluruh file artefak hasil evaluasi**, **asal-usul cara pembangkitannya (*generated from where*)**, **rincian pemakaian biaya API berbayar (~$10.00 USD)**, serta **cara me-*restore* dan mengolah ulang laporan secara 100% gratis/offline (`$0.00`)** di kemudian hari.

---

## 1. Checklist File yang Wajib Dibawa Saat Backup

> **PENTING:** Selain membawa folder **`outputs/`** dan seluruh **`sampled_groups*.json*`**, **WAJIB ikut menyalin `qa_benchmark.jsonl` dan folder `reports/`**!
> Mengapa? Karena `sampled_groups.json` hanya berisi 500 grup positif (`v0.1.0`), sedangkan seluruh hasil API di `outputs/*.jsonl` menggunakan `query_id` (`q_0001` s/d `q_0600` = 500 positif + 100 negatif) yang disimpan di **`qa_benchmark.jsonl`**.

Daftar lengkap file yang harus diamankan dalam satu paket backup (~38 MB sebelum kompresi, ~6 MB jika di-`.tar.gz` / `.zip`):

```text
evaluation-ddi-rag/
├── backup_readme.md                       # Dokumen inventaris & panduan backup ini
├── flow_evaluate.md                       # Dokumentasi alur metodologi evaluasi
├── sampled_groups.json                    # [v0.1.0] 500 grup entitas positif (format JSON array)
├── sampled_groups.jsonl                   # [v0.1.0] 500 grup entitas positif (format JSONL)
├── sampled_groups_k0.jsonl                # [v0.1.0] 500 grup positif + expected_docs level K0
├── sampled_groups_k1.jsonl                # [v0.1.0] 500 grup positif + expected_docs level K1
├── sampled_groups_k2.jsonl                # [v0.1.0] 500 grup positif + expected_docs level K2
├── qa_benchmark.jsonl                     # [v0.2.0 - WAJIB] 600 query klinis (500 pos + 100 neg) + ground truth
├── outputs/                               # [BERBAYAR - WAJIB] Seluruh hasil mentah pemanggilan API (~$10 USD)
│   ├── judge_eval.jsonl                   # 2.400 hasil audit Blind Judge (gpt-4o)
│   ├── qa_hybrid_k2_5_3.jsonl             # 600 jawaban SharedLLMGenerator (gpt-4o-mini) - Hybrid K2 (5,3)
│   ├── qa_hybrid_k2_8_6.jsonl             # 600 jawaban SharedLLMGenerator (gpt-4o-mini) - Hybrid K2 (8,6)
│   ├── qa_kg_ddi.jsonl                    # 600 jawaban SharedLLMGenerator (gpt-4o-mini) - KG-DDI-QA
│   ├── qa_no_rag.jsonl                    # 600 jawaban SharedLLMGenerator (gpt-4o-mini) - Kontrol No-RAG
│   ├── retrieved_hybrid_k2_5_3.jsonl      # 600 hasil retrieval & trace Hybrid K2 (top_k=5, top_n=3)
│   ├── retrieved_hybrid_k2_8_6.jsonl      # 600 hasil retrieval & trace Hybrid K2 (top_k=8, top_n=6)
│   ├── retrieved_kg_ddi.jsonl             # 600 hasil NER + Neo4j traversal + ContextBuilder KG-DDI-QA
│   └── smoke_10_benchmark.jsonl           # 10 sampel uji coba awal (smoke test)
└── reports/                               # [HASIL AKHIR] Tabel laporan komparatif & CSV audit manusia
    ├── comparative_report.md              # Tabel Markdown komparatif utama siap masuk tesis/paper
    ├── comparative_report.json            # Data metrik lengkap, p-value McNemar & Bootstrap 95% CI
    ├── human_audit.csv                    # 50 sampel blinded untuk validasi kesepakatan Judge (Cohen's kappa)
    ├── human_audit.key.json               # Kunci pembuka identitas sistem (unblinding key) untuk human_audit.csv
    ├── smoke_10_report.md                 # Laporan smoke test 10 query (Markdown)
    └── smoke_10_report.json               # Laporan smoke test 10 query (JSON)
```

Command cepat jika ingin membungkus semuanya ke satu file arsip `.tar.gz`:
```bash
tar -czvf ddi_rag_eval_v020_full_backup.tar.gz \
  backup_readme.md flow_evaluate.md \
  sampled_groups* qa_benchmark.jsonl \
  outputs/ reports/
```

---

## 2. Rincian Biaya API Berbayar (~$10.00 USD)

Seluruh pemakaian saldo API berasal dari eksekusi *end-to-end* `600 query × 4 sistem` (ditambah `10 query` *smoke test* awal saat kalibrasi), dengan rincian per tahap sebagai berikut:

| Tahap / Komponen | File Hasil di `outputs/` | Layanan & Model API | Jumlah Call | Total Token (Aktual / Estimasi) | Biaya (USD) |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **Stage 1 — Retrieval `Hybrid K2 (5, 3)`** | `retrieved_hybrid_k2_5_3.jsonl` | OpenAI `text-embedding-3-small` + Voyage `rerank-2-lite` (+ Milvus & BM25 lokal) | 600 | ~20K embed tok + ~600 rerank req | **~$0.05** |
| **Stage 2 — Retrieval `Hybrid K2 (8, 6)`** | `retrieved_hybrid_k2_8_6.jsonl` | OpenAI `text-embedding-3-small` + Voyage `rerank-2-lite` (+ Milvus & BM25 lokal) | 600 | ~20K embed tok + ~600 rerank req | **~$0.08** |
| **Stage 3 — Retrieval `KG-DDI-QA`** | `retrieved_kg_ddi.jsonl` | OpenAI `gpt-4o-mini` via `LangExtract` NER (+ Neo4j `bolt://localhost:7687` lokal) | 600 | ~600K input / ~30K output | **~$0.11** |
| **Stage 4a — QA Gen `Hybrid K2 (5, 3)`** | `qa_hybrid_k2_5_3.jsonl` | OpenAI `gpt-4o-mini` (`temp=0.0, seed=42`) | 600 | **1.077.640** in / **73.305** out *(aktual)* | **$0.21** |
| **Stage 4b — QA Gen `Hybrid K2 (8, 6)`** | `qa_hybrid_k2_8_6.jsonl` | OpenAI `gpt-4o-mini` (`temp=0.0, seed=42`) | 600 | **1.724.654** in / **74.802** out *(aktual)* | **$0.30** |
| **Stage 4c — QA Gen `KG-DDI-QA`** | `qa_kg_ddi.jsonl` | OpenAI `gpt-4o-mini` (`temp=0.0, seed=42`) | 600 | **528.324** in / **58.395** out *(aktual)* | **$0.11** |
| **Stage 4d — QA Gen `No-RAG` (Kontrol)** | `qa_no_rag.jsonl` | OpenAI `gpt-4o-mini` (`temp=0.0, seed=42`) | 600 | **355.702** in / **18.600** out *(aktual)* | **$0.06** |
| **Stage 5 — Blind LLM-as-a-Judge** | **`judge_eval.jsonl`** | **OpenAI `gpt-4o`** (`$2.50/1M in`, `$10.00/1M out`, `temp=0.0, seed=42`) | **2.400** *(+40 smoke)* | ~3,5M–3,9M in / ~180K–208K out | **~$9.10–$9.30** |
| **Total Keseluruhan** | | | | | **~$10.00 USD** |

> **Catatan Penting Biaya:**
> File **`outputs/judge_eval.jsonl` (`989 KB`, 2.400 baris)** menyerap **~91% dari total biaya (~$9.20 USD)** karena dieksekusi menggunakan model tier atas `gpt-4o` sebanyak `2.400` kali. Pastikan file ini tidak pernah terhapus atau tertimpa.

---

## 3. Asal-Usul Pembangkitan & Deskripsi Lengkap Setiap File

### A. Grup Dataset & Benchmark (`Offline / Deterministik — $0.00`)

| File | Ukuran | Baris | SHA-256 (16 char) | Di-generate dari Mana & Deskripsi Isi |
| :--- | :---: | :---: | :---: | :--- |
| `sampled_groups.json` | 369 KB | 17.402 | `4c3ddff3e5a31dd0` | **Generated dari:** `uv run evaluation-ddi-rag generate --seed 42 -o sampled_groups.json` (membaca CSV lokal `datasets/ddinter2.0` & `datasets/rxnorm`).<br>**Isi:** 500 grup entitas obat positif (`v0.1.0`) lintas 4 *stage* (`one_interaction`, `chained_interaction`, `mixed_complexity`, `high_level_full_brand_alias`) dalam format JSON *array*. |
| `sampled_groups.jsonl` | 254 KB | 500 | `54666ed5cc6e32ff` | **Generated dari:** Konversi JSONL 1-grup-per-baris dari `sampled_groups.json` (500 grup positif). |
| `sampled_groups_k0.jsonl` | 829 KB | 500 | `84337d80d53ebc91` | **Generated dari:** `uv run evaluation-ddi-rag link-docs --knowledge-level K0 -i sampled_groups.jsonl` menggunakan korpus lokal `output/K0/documents.jsonl`.<br>**Isi:** 500 grup positif yang diperkaya dengan `expected_docs` (`DDI`, `INGREDIENT`, `PRODUCT` *bridge docs*) untuk evaluasi IR murni level `K0`. |
| `sampled_groups_k1.jsonl` | 632 KB | 500 | `e824aad905473178` | **Generated dari:** `uv run evaluation-ddi-rag link-docs --knowledge-level K1 -i sampled_groups.jsonl` terhadap `output/K1/documents.jsonl`.<br>**Isi:** 500 grup positif + `expected_docs` level `K1`. |
| `sampled_groups_k2.jsonl` | 537 KB | 500 | `c4f31793e5dfa8a1` | **Generated dari:** `uv run evaluation-ddi-rag link-docs --knowledge-level K2 -i sampled_groups.jsonl` terhadap `output/K2/documents.jsonl`.<br>**Isi:** 500 grup positif + `expected_docs` level `K2`. |
| **`qa_benchmark.jsonl`** | **719 KB** | **600** | `6a7b0ebd0e082821` | **Generated dari:** `uv run evaluation-ddi-rag build-qa-benchmark --seed 42 --n-negative 100 --out qa_benchmark.jsonl` (`QAEnricher` + `NegativeInteractionSampler` + `ClinicalQueryBuilder`).<br>**Isi:** **Benchmark utama `v0.2.0` (`q_0001`–`q_0600`)**: 500 query positif (800 pasangan interaksi + 300 pasangan intra-query aman) + 100 query negatif terstratifikasi (60 *Hard In-Corpus*, 20 *Two-Hop Adversarial*, 20 *Out-of-Corpus*) lengkap dengan kalimat pertanyaan klinis, `sampled_rxcuis`, `resolved_ddi_rxcuis` (`IN -> PIN`), `severity`, dan `interaction_categories`. |

---

### B. Hasil Eksekusi API Berbayar di Folder `outputs/` (`~$10.00 USD`)

| File di `outputs/` | Ukuran | Baris | SHA-256 (16 char) | Di-generate dari Mana & Deskripsi Isi |
| :--- | :---: | :---: | :---: | :--- |
| **`judge_eval.jsonl`** | **990 KB** | **2.400** | `9a3ed11fd176a1f1` | **Generated dari:** `uv run evaluation-ddi-rag evaluate-qa ... --with-judge --judge-checkpoint outputs/judge_eval.jsonl` (`LLMJudge`, OpenAI `gpt-4o`, `temp=0.0, seed=42`).<br>**Isi:** 2.400 hasil audit buta (*blinded* & diacak lintas 4 sistem) berisi `query_id`, `system_name`, `anonymized_run_id`, `extrinsic_hallucination` (`0\|1`), `json_consistency` (`0\|1`), dan `rationale`. |
| `qa_hybrid_k2_5_3.jsonl` | 2,9 MB | 600 | `e1d51075f723bb35` | **Generated dari:** `uv run evaluation-ddi-rag run-qa --system hybrid_k2_5_3 --benchmark qa_benchmark.jsonl --out outputs/qa_hybrid_k2_5_3.jsonl` (`SharedLLMGenerator`, OpenAI `gpt-4o-mini`, membaca cache `retrieved_hybrid_k2_5_3.jsonl`).<br>**Isi:** 600 record `QARunOutput` lengkap (`retrieved_context`, `retrieved_pairs`, `llm_output` JSON tervalidasi, serta `telemetry` latensi & jumlah token aktual). |
| `qa_hybrid_k2_8_6.jsonl` | 5,1 MB | 600 | `d1fcd2959dda9c75` | **Generated dari:** `uv run evaluation-ddi-rag run-qa --system hybrid_k2_8_6 --benchmark qa_benchmark.jsonl --out outputs/qa_hybrid_k2_8_6.jsonl` (`SharedLLMGenerator`, OpenAI `gpt-4o-mini`, membaca cache `retrieved_hybrid_k2_8_6.jsonl`).<br>**Isi:** 600 record `QARunOutput` untuk baseline keamanan klinis `Hybrid K2 (top_k=8, top_n=6)`. |
| `qa_kg_ddi.jsonl` | 1,3 MB | 600 | `5f55f8408c147f2c` | **Generated dari:** `uv run evaluation-ddi-rag run-qa --system kg_ddi --benchmark qa_benchmark.jsonl --out outputs/qa_kg_ddi.jsonl` (`SharedLLMGenerator`, OpenAI `gpt-4o-mini`, membaca cache `retrieved_kg_ddi.jsonl` + resolusi `KnowledgeBuffer`).<br>**Isi:** 600 record `QARunOutput` untuk `KG-DDI-QA`, termasuk telemetri khusus graf (`linked_rxcuis`, `unresolved_mentions`, `pairwise_statuses`). |
| `qa_no_rag.jsonl` | 300 KB | 600 | `9cefbbdfb3991753` | **Generated dari:** `uv run evaluation-ddi-rag run-qa --system no_rag --benchmark qa_benchmark.jsonl --out outputs/qa_no_rag.jsonl` (`NoRAGAdapter` + `SharedLLMGenerator` `gpt-4o-mini`).<br>**Isi:** 600 record kontrol ablasi *closed-book* (konteks kosong `""`). |
| `retrieved_hybrid_k2_5_3.jsonl` | 6,7 MB | 600 | `49dc35eb0d296fcd` | **Generated dari:** `uv run evaluation-ddi-rag retrieve-qa --system hybrid_k2_5_3` -> memanggil *batch worker* ke repo `../ddi-rag` (`Milvus` koleksi `ddi_documents_k2` + `BM25` `output/K2/bm25_index.jsonl` + OpenAI `text-embedding-3-small` + Voyage `rerank-2-lite`, `top_k=5, top_n=3`).<br>**Isi:** 600 trace *retrieval* mentah (`reranked_documents`, skor, `stage_timings_ms`, `total_latency_ms`, dan `context_text` asli). |
| `retrieved_hybrid_k2_8_6.jsonl` | 12,4 MB | 600 | `2d096eb00f5d7e34` | **Generated dari:** `uv run evaluation-ddi-rag retrieve-qa --system hybrid_k2_8_6` -> memanggil repo `../ddi-rag` dengan konfigurasi `dense_top_k=8, bm25_top_k=8, rerank_top_n=6`.<br>**Isi:** 600 trace *retrieval* mentah & `context_text` asli untuk `Hybrid K2 (8, 6)`. |
| `retrieved_kg_ddi.jsonl` | 5,0 MB | 600 | `036c8c89b16c9a1e` | **Generated dari:** `uv run evaluation-ddi-rag retrieve-qa --system kg_ddi` -> memanggil *batch worker* ke repo `../kg-ddi-qa` (`LangExtract` `gpt-4o-mini` + Neo4j `kg-ddi-neo4j` + `ContextBuilder` asli).<br>**Isi:** 600 `ScoredRetrievalResult` JSON penuh (`resolved_entities`, `unresolved_entities`, `interactions`, `reasoning_paths`, `pairwise_results`), `context_text` asli, dan `retrieval_latency_ms`. |
| `smoke_10_benchmark.jsonl` | 11 KB | 10 | `e58718ba923ec651` | **Generated dari:** Sampling 10 query terstratifikasi (2 per kategori) dari `qa_benchmark.jsonl` untuk uji coba awal (*smoke test*). |

---

### C. Laporan Evaluasi & Audit Manusia di Folder `reports/` (`Offline Re-generable — $0.00`)

| File di `reports/` | Ukuran | SHA-256 (16 char) | Di-generate dari Mana & Deskripsi Isi |
| :--- | :---: | :---: | :--- |
| `comparative_report.md` | 11 KB | `276712fd90a9b1d7` | **Generated dari:** `ComparativeReporter` pada subcommand `evaluate-qa`.<br>**Isi:** Tabel Markdown siap publikasi (Overall KPIs, Judge & KG Diagnostics, Uji Statistik `McNemar` + `Bootstrap B=10.000`, Error Taxonomy 5+1 bucket, serta irisan per Kategori, Topologi, `negative_subtype`, dan `IN -> PIN` `resolution_type`). |
| `comparative_report.json` | 245 KB | `2d2621269035f0c1` | **Generated dari:** `evaluate-qa` (pasangan JSON dari `comparative_report.md` berisi seluruh angka presisi penuh & hitungan mentah TP/FP/TN/FN). |
| `human_audit.csv` | 252 KB | `831bce712e55ab77` | **Generated dari:** `uv run evaluation-ddi-rag export-human-audit --n 50 --seed 42`.<br>**Isi:** 50 sampel terstratifikasi tanpa label sistem (`AUDIT_001`–`AUDIT_050`) untuk diisi `0/1` oleh peneliti guna menguji kesepakatan `Cohen's kappa` terhadap `LLMJudge`. |
| `human_audit.key.json` | 14 KB | `d01e9e70ed01ff57` | **Generated dari:** `export-human-audit`.<br>**Isi:** Kunci pemetaan rahasia `AUDIT_xxx -> (system_name, query_id, sampling_type, error_bucket)`. |
| `smoke_10_report.{md,json}` | 9 KB / 187 KB | `c8be3f3b` / `a593068d` | **Generated dari:** Hasil `evaluate-qa` pada 10 query *smoke test* sebelum eksekusi penuh 600 query. |

---

## 4. Cara Mengolah Ulang Laporan dari Backup Secara 100% Gratis (`$0.00`)

Selama folder `datasets/`, file `qa_benchmark.jsonl`, dan folder `outputs/` tersedia di mesin mana pun:

1. **Hitung ulang seluruh metrik deterministik, taksonomi error, dan uji statistik *tanpa* menyentuh API sama sekali (murni offline, ~3 detik):**
   ```bash
   uv run evaluation-ddi-rag evaluate-qa \
     --benchmark qa_benchmark.jsonl \
     --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
               hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
               kg_ddi=outputs/qa_kg_ddi.jsonl \
               no_rag=outputs/qa_no_rag.jsonl \
     --out reports/comparative_report.json
   ```

2. **Sertakan juga skor *Blind Judge* dari cache `outputs/judge_eval.jsonl` (`0` pemanggilan API baru karena ke-2.400 pasangan `(query_id, system_name)` sudah lengkap di dalam `outputs/judge_eval.jsonl`):**
   ```bash
   uv run evaluation-ddi-rag evaluate-qa \
     --benchmark qa_benchmark.jsonl \
     --systems hybrid_k2_5_3=outputs/qa_hybrid_k2_5_3.jsonl \
               hybrid_k2_8_6=outputs/qa_hybrid_k2_8_6.jsonl \
               kg_ddi=outputs/qa_kg_ddi.jsonl \
               no_rag=outputs/qa_no_rag.jsonl \
     --with-judge \
     --judge-checkpoint outputs/judge_eval.jsonl \
     --out reports/comparative_report.json
   ```
   *(Catatan: Selama `outputs/judge_eval.jsonl` memiliki 2.400 baris lengkap untuk ke-4 nama sistem di atas, `LLMJudge` otomatis membaca 100% dari cache tanpa melakukan request ke OpenAI.)*

3. **Hitung skor kesepakatan *Human Audit* (`Cohen's kappa`) setelah mengisi 50 baris di `reports/human_audit.csv` (`0` pemanggilan API):**
   ```bash
   uv run evaluation-ddi-rag score-human-audit \
     --csv reports/human_audit.csv \
     --key-file reports/human_audit.key.json \
     --judge-checkpoint outputs/judge_eval.jsonl \
     --out reports/human_audit_agreement.json
   ```
