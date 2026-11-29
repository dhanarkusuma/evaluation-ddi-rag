# Alur Evaluasi Komparatif: Hybrid Retrieval DDI-RAG (`K2`) vs. Knowledge Graph DDI-QA (`KG-DDI-QA`)

Dokumen ini menjelaskan **alur kerja (*end-to-end workflow*) evaluasi komparatif** antara sistem **Hybrid Retrieval RAG (`ddi-rag` level `K2`)** dan **Knowledge Graph RAG (`kg-ddi-qa`)**, termasuk penjelasan mengapa proses eksekusi dibagi menjadi beberapa *stage* hingga diakhiri dengan **Stage 6: Blinded Human Audit CSV**.

---

## 1. Mengapa Alur Evaluasi Dirancang Seperti Ini? (Prinsip *Fair Comparison*)

Kedua sistem memiliki representasi bukti (*evidence*) yang berbeda secara fundamental:
- **Hybrid DDI-RAG (`ddi-rag`, `K2`):** Menggunakan *Dense Embedding (Milvus) + BM25 -> Union/Dedup -> Reranker (Voyage)* untuk mengambil **dokumen teks terdenormalisasi** (berisi pasangan obat, sinonim/merek/produk, kategori interaksi ATC, dan tingkat keparahan/*severity*).
- **Knowledge Graph RAG (`kg-ddi-qa`):** Menggunakan *Entity Recognition (LangExtract) -> Neo4j Graph Traversal -> Context Builder* untuk menghasilkan **teks graf terstruktur** (`Nodes`, `Edges`, `Interactions`, `Pairwise Retrieval Status`, dan `Unresolved entities`).

Karena metrik *Information Retrieval* berbasis dokumen (`doc_id`, `MRR@K`) tidak bisa dipakai untuk membandingkan potongan dokumen teks melawan sub-graf Neo4j, evaluasi ini menerapkan **3 Aturan Keadilan (*Fairness Rules*)**:
1. **Input & *Ground Truth* Agnostik-Representasi:** Menggunakan **600 pertanyaan klinis berbahasa alami yang identik** dan menilai kebenaran berdasarkan **fakta klinis kanonik** (`pasangan RxCUI` + `severity` + `interaction_categories` + resolusi pewarisan `IN -> PIN`), bukan berdasarkan `doc_id`.
2. **Konteks Asli (*Native Context*) Tiap Sistem:** Masing-masing sistem hanya menjalankan komponen *retriever* + pembuat konteks aslinya sendiri.
3. **Generator LLM Terkunci (*Locked Shared Generator*):** Konteks dari semua sistem dimasukkan ke **`SharedLLMGenerator` yang 100% identik** (model `gpt-4o-mini`, `temperature = 0.0`, `seed = 42`, *prompt* yang sama, dan skema output JSON ketat yang sama). Dengan demikian, perbedaan skor murni mencerminkan kualitas *retrieval* dan representasi konteks masing-masing arsitektur.

---

## 2. Diagram Alur End-to-End

```mermaid
flowchart TB
    subgraph P0["TAHAP 0: KONSTRUKSI BENCHMARK (Offline / Deterministik)"]
        DS["Dataset Sumber<br/>DDInter 2.0 + RxNorm CSV"] --> KB["KnowledgeBuffer & DDIFetcher<br/>(Resolusi IN/PIN & Verifikasi Non-DDI)"]
        KB --> SMP["Sampling Terstratifikasi (seed=42)<br/>500 Positif (800 DDI + 300 Intra-Negatif)<br/>+ 100 Negatif (60 Hard, 20 2-Hop, 20 OOC)"]
        SMP --> QG["QAEnricher + ClinicalQueryBuilder<br/>Template Pertanyaan Klinis Netral-Polaritas"]
        QG --> BENCH["qa_benchmark.jsonl<br/>(600 Pertanyaan + Fakta Ground Truth)"]
    end

    subgraph P1["TAHAP 1: NATIVE RETRIEVAL (Stage 1–3 di run_phase_s5.sh)"]
        BENCH --> R1["Stage 1: Hybrid K2 (top_k=5, top_n=3)<br/>outputs/retrieved_hybrid_k2_5_3.jsonl"]
        BENCH --> R2["Stage 2: Hybrid K2 (top_k=8, top_n=6)<br/>outputs/retrieved_hybrid_k2_8_6.jsonl"]
        BENCH --> R3["Stage 3: KG-DDI-QA (NER + Neo4j + ContextBuilder)<br/>outputs/retrieved_kg_ddi.jsonl"]
        BENCH --> R4["Kontrol Ablasi: No-RAG<br/>(Konteks Kosong '')"]
    end

    subgraph P2["TAHAP 2: CONTROLLED GENERATION (Stage 4 di run_phase_s5.sh)"]
        R1 & R2 & R3 & R4 --> GEN["SharedLLMGenerator (gpt-4o-mini, temp=0.0)<br/>Prompt & Skema JSON Identik<br/>outputs/qa_{system}.jsonl (600 x 4 = 2.400 respons)"]
    end

    subgraph P3["TAHAP 3: MULTI-LAYER EVALUATION (Stage 5 di run_phase_s5.sh)"]
        GEN --> L1["Layer 1: Evidence & Linking Scorer (Deterministik)<br/>Evidence Recall, Full/Zero Hit, KG Linking & Verified Neg"]
        GEN --> L2["Layer 2: Clinical QA Scorer (Deterministik, PIN-Aware)<br/>Major FNR, Sens/Spec, Pairwise F1, EM, Intra-Q FPR, Severity F1"]
        GEN --> L3A["Layer 3a: Blind LLM-as-a-Judge (gpt-4o, Acak & Tanpa Nama Sistem)<br/>Extrinsic Hallucination (0/1) & JSON Consistency (0/1)<br/>outputs/judge_eval.jsonl (2.400 audit)"]
        L1 & L2 & L3A --> STAT["Uji Statistik & Error Taxonomy<br/>Exact McNemar + Paired Bootstrap (B=10.000)<br/>5+1 Pair-Level Error Buckets + Lucky Negative Flag"]
        STAT --> REP["reports/comparative_report.json & .md"]
    end

    subgraph P4["TAHAP 4: VALIDASI JUDGE OLEH MANUSIA (Stage 6 + Sign-Off)"]
        GEN --> EXP["Stage 6: export-human-audit<br/>Sampling 50 Respons Terstratifikasi & Terbutakan (Blinded)<br/>reports/human_audit.csv + human_audit.key.json"]
        EXP --> HUM["Anotasi Manual Manusia (50 baris)<br/>Isi kolom hallucination (0/1) & consistency (0/1)"]
        HUM & L3A --> KAPPA["score-human-audit<br/>Hitung Cohen's Kappa (Target >= 0.80) Manusia vs. LLM Judge"]
    end
```

---

## 3. Mengapa di `scripts/run_phase_s5.sh` Ada "Stage 1" Sampai "Stage 6 (Blinded Human Audit CSV)"?

Agar eksekusi **2.400 pemanggilan *retriever* + 2.400 pemanggilan *Generator* + 2.400 pemanggilan *Judge*** aman dari *crash* atau *rate-limit* (bisa di-*stop* dan di-*resume* kapan saja tanpa mengulang dari nol), script operasional `scripts/run_phase_s5.sh` memecah alur di atas menjadi **6 langkah *checkpoint* berurutan**:

| Nama di `run_phase_s5.sh` | Posisi dalam Metodologi Evaluasi | Apa yang Dilakukan? | Output *Checkpoint* |
| :--- | :--- | :--- | :--- |
| *(Pra-syarat)* | **Tahap 0 — Benchmark Builder** | Membangun 600 pertanyaan klinis (`500` positif + `100` negatif) beserta *ground truth* | `qa_benchmark.jsonl` |
| **`stage1`** | **Tahap 1a — Retrieval Arm 1** | Menjalankan *batch retrieval* `Hybrid K2 (top_k=5, top_n=3)` untuk 600 query | `outputs/retrieved_hybrid_k2_5_3.jsonl` |
| **`stage2`** | **Tahap 1b — Retrieval Arm 2** | Menjalankan *batch retrieval* `Hybrid K2 (top_k=8, top_n=6)` untuk 600 query | `outputs/retrieved_hybrid_k2_8_6.jsonl` |
| **`stage3`** | **Tahap 1c — Retrieval Arm 3** | Menjalankan *batch retrieval* `KG-DDI-QA` (`LangExtract` + `Neo4j` + `ContextBuilder`) untuk 600 query | `outputs/retrieved_kg_ddi.jsonl` |
| **`stage4`** | **Tahap 2 — Controlled QA Generation** | Menjalankan `SharedLLMGenerator` (`gpt-4o-mini`) pada hasil *retrieval* ke-4 sistem (`hybrid_k2_5_3`, `hybrid_k2_8_6`, `kg_ddi`, `no_rag`) | `outputs/qa_{system}.jsonl` (`4 × 600`) |
| **`stage5`** | **Tahap 3 — Scoring, Stats & Blind Judge** | Menghitung metrik deterministik (Layer 1–2), menjalankan `Blind LLM Judge` (`gpt-4o`, Layer 3a), uji `McNemar` & `Bootstrap`, serta menyusun tabel laporan | `outputs/judge_eval.jsonl` & `reports/comparative_report.{json,md}` |
| **`stage6`** | **Tahap 4 — Export Blinded Human Audit** | Mengekspor **50 sampel respons secara acak-terstratifikasi tanpa label nama sistem** ke file CSV untuk divalidasi manusia (menguji reliabilitas *LLM Judge*) | `reports/human_audit.csv` & `reports/human_audit.key.json` |

> **Inti jawaban mengapa muncul "Stage 6 — Blinded Human Audit CSV":**
> Skor komparatif utama sebenarnya **sudah selesai dihitung pada `stage5`** (tersimpan di `reports/comparative_report.md`). Namun, karena pada `stage5` kita memakai **LLM-as-a-Judge (`gpt-4o`)** untuk menilai *Extrinsic Hallucination* dan *JSON Consistency* pada teks jawaban bebas (`answer`), metodologi ilmiah/tesis mewajibkan **validasi reliabilitas Judge tersebut terhadap penilai manusia** pada sampel kecil (**50 sampel**, bukan seluruh 2.400 data) menggunakan metrik kesepakatan antar-penilai (**Cohen's Kappa**, target $\kappa \ge 0.80$). Itulah fungsi `stage6`.

---

## 4. Penjelasan Detail Tiap Tahap Evaluasi

### Tahap 0 — Konstruksi Benchmark 600 Pertanyaan (`build-qa-benchmark`)
- **Command:**
  ```bash
  uv run evaluation-ddi-rag build-qa-benchmark --seed 42 --n-negative 100 --out qa_benchmark.jsonl
  ```
- **Komposisi 600 Pertanyaan:**
  1. **500 Pertanyaan Positif** (memuat **800 pasangan berinteraksi** + **300 pasangan intra-query tidak berinteraksi** pada query 3 obat):
     - `one_interaction` (`150` query): `100` pasangan 2-obat (`pair`) + `50` grup 3-obat dengan hanya 1 interaksi (`one_interaction_multi`).
     - `chained_interaction` (`100` query): `50` rantai terbuka (`open_chain`, A–B dan B–C berinteraksi, A–C aman) + `50` segitiga penuh (`triangle`, ketiga pasangan berinteraksi).
     - `mixed_complexity` (`125` query): Campuran nama generik (*Canonical*) dengan sinonim/merek/produk serta campuran `IN` dan `PIN`.
     - `high_level_full_brand_alias` (`125` query): Seluruh entitas menggunakan nama *Brand*, *Product* lengkap dosis, atau *Synonym* kimia.
  2. **100 Pertanyaan Negatif Terstratifikasi** (diverifikasi bebas interaksi melalui `DDIFetcher.is_non_interacting_pair()`):
     - `hard_in_corpus` (`60` query: `40` pasangan 2-obat + `20` grup 3-obat `negative_multi`): Obat-obat yang aktif memiliki banyak interaksi di DDInter 2.0, tetapi **tidak saling berinteraksi satu sama lain**.
     - `two_hop_adversarial` (`20` query): Obat A dan B sama-sama berinteraksi dengan obat perantara X (`A-X` ada, `B-X` ada), tetapi `(A, B)` tidak berinteraksi (menguji *false graph closure* dan *co-occurrence noise*).
     - `out_of_corpus` (`20` query): Minimal satu obat berada di luar partisipan DDI DDInter 2.0.
- **Netralitas Polaritas (*Polarity-Neutral Templates*):** Pertanyaan positif dan negatif menggunakan kumpulan *template* kalimat klinis yang persis sama sehingga LLM tidak bisa menebak jawaban dari gaya bahasa pertanyaan.

---

### Tahap 1 — Eksekusi *Native Retrieval* (`retrieve-qa` / `stage1`–`stage3`)
Setiap sistem mengambil bukti dari basis pengetahuannya masing-masing untuk ke-600 pertanyaan:

1. **`hybrid_k2_5_3` (`stage1` — Baseline Efisiensi):**
   - Mengambil `dense_top_k = 5` dari Milvus (`ddi_documents_k2`) + `bm25_top_k = 5` dari `bm25_index.jsonl`, melakukan *union & deduplication*, lalu *reranking* menggunakan Voyage `rerank-2-lite` menjadi **`top_n = 3` dokumen**.
2. **`hybrid_k2_8_6` (`stage2` — Baseline Keamanan Klinis / Polypharmacy):**
   - Sama seperti di atas tetapi mengambil `top_k = 8` dan **`top_n = 6` dokumen** agar query `triangle` (yang membutuhkan minimal 3 dokumen interaksi berbeda) memiliki ruang konteks yang adil apabila terselip dokumen distraktor.
   - Format konteks asli `Hybrid K2`:
     ```text
     [Document 1 | ID: doc_60be3b8835cdca78 | Level: D0 | Type: DDI]
     Drug-drug interaction.
     Drug A: Aspirin (...)
     Drug B: Warfarin (...)
     Reported interaction categories and severity levels:
     - Interaction involving blood and blood forming organs drugs: Major.
     ```
3. **`kg_ddi` (`stage3` — Knowledge Graph RAG):**
   - Menjalankan `QueryProcessor` (`LangExtract` dengan `gpt-4o-mini`) untuk mengekstrak *mention* obat dari kalimat pertanyaan -> mencocokkan entitas & melakukan *traversal* jalur `Brand -> Product -> Ingredient/PIN <- DDI` di Neo4j -> memformat sub-graf dengan `ContextBuilder` asli milik `kg-ddi-qa`:
     ```text
     Nodes:
     (1012892, Ingredient, fingolimod)
     (20352, Ingredient, carvedilol)
     ...
     Interactions:
     (carvedilol, fingolimod, Major, DDInter 2.0)

     Pairwise Retrieval Status:
     (carvedilol, fingolimod, DDI_FOUND)
     ```
4. **`no_rag` (Kontrol *Closed-Book*):**
   - Mengembalikan `<context>` kosong (`""`) untuk membuktikan kepatuhan *grounding* LLM (tidak membocorkan hafalan pralatih ketika bukti tidak tersedia) dan mengukur *lift* dari RAG.

---

### Tahap 2 — *Controlled Shared LLM Generation* (`run-qa` / `stage4`)
- Semua sistem memakai `SharedLLMGenerator` (`gpt-4o-mini`, `temperature = 0.0`, `seed = 42`) dengan instruksi ketat:
  - Hanya boleh menjawab berdasarkan `<context>`.
  - Jika `<context>` kosong, berstatus `NO_DDI_FOUND_IN_RETRIEVAL`, atau `UNRESOLVED_ENTITY`, wajib mengembalikan `"has_interaction": false` dan `"interactions": []` (serta dilarang mengklaim kombinasi obat terbukti aman secara klinis di dunia nyata — cukup menyatakan tidak ditemukan bukti interaksi pada konteks).
  - Dilarang mengarang mekanisme farmakologi bebas (mis. *CYP450*, *bleeding risk*) yang tidak tertulis di `<context>`.
- **Kontrak Output JSON Terkunci (`LLMOutput`):**
  ```json
  {
    "has_interaction": true,
    "interactions": [
      {
        "drug_a": "carvedilol",
        "drug_b": "fingolimod",
        "severity": "Major",
        "interaction_categories": [
          "Interaction involving antineoplastic and immunomodulating agents drugs"
        ]
      }
    ],
    "answer": "Ringkasan klinis 1-3 kalimat yang sepenuhnya berpijak pada <context>."
  }
  ```

---

### Tahap 3 — Evaluasi 3 Lapis, Uji Statistik & Taksonomi Error (`evaluate-qa` / `stage5`)

Evaluasi dihitung melalui **3 lapisan komplementer** ditambah analisis statistik dan atribusi akar masalah (*root-cause*):

#### Layer 1 — *Pre-LLM Evidence & Linking Metrics* (`EvidenceScorer`, Deterministik)
Menilai apakah bukti interaksi berhasil ditemukan **sebelum** LLM menjawab:
- `Evidence DDI Recall`, `Evidence Full Hit Rate`, `Evidence Zero Hit Rate` (mendukung pencocokan pewarisan `IN -> PIN`).
- **Diagnostik Khusus KG:** `Entity Linking Rate`, `UNRESOLVED_ENTITY Rate`, dan **`True Verified Negative Rate`** (membedakan negatif sejati `NO_DDI_FOUND_IN_RETRIEVAL` dari negatif semu akibat gagal *linking*).

#### Layer 2 — *Clinical Safety, Pairwise Extraction & Attribute Fidelity* (`QAScorer`, Deterministik)
- **Keamanan Klinis (Level Query):** `Major-Severity FNR` *(KPI utama — persentase interaksi Major yang terlewat)*, `Overall FNR`, `Sensitivity`, `Specificity (NRR)`, `Balanced Accuracy`, `MCC`.
- **Ekstraksi Pasangan Obat (Level Pair):** `Pairwise Precision / Recall / F1` (*order-invariant* `(A,B) == (B,A)` dan sadar pewarisan `IN -> PIN` tanpa proyeksi terlarang `PIN -> IN`), `Exact Pair-Set Match (EM)`, serta **`Intra-Query FPR`** pada 300 pasangan aman di dalam query 3-obat.
- **Ketepatan Atribut:** `Severity Exact Match`, `3-Class & 4-Class Severity Macro-F1`, `Ordinal Weighted Kappa`, dan `ATC Category Recall`.

#### Layer 3a — *Blind LLM-as-a-Judge* (`LLMJudge` dengan `gpt-4o`)
Metrik deterministik di Layer 2 menilai *field* JSON terstruktur (`has_interaction` dan `interactions`), tetapi tidak bisa membaca narasi bebas pada `llm_output.answer`. Oleh karena itu, `LLMJudge`:
1. **Menghapus identitas sistem (`system_name`)** dan **mengacak urutan seluruh 2.400 respons** (`seed = 42`) agar tidak ada bias urutan maupun nama sistem.
2. Menilai dua kriteria biner menggunakan model tier lebih kuat (`gpt-4o`, dipagari *rate limiter* GCRA agar aman dari limit TPM):
   - **`extrinsic_hallucination` (`0` = Lolos/Grounded, `1` = Halusinasi):** Apakah `answer` menyelipkan klaim medis, mekanisme farmakologi, kategori/keparahan salah, atau klaim "terbukti aman" yang tidak didukung `<retrieved_context>`?
   - **`json_consistency` (`1` = Konsisten, `0` = Kontradiktif):** Apakah narasi `answer` selaras dengan struktur JSON `has_interaction` dan `interactions`?

#### Uji Signifikansi Statistik & *Root-Cause Error Taxonomy*
- **Exact McNemar's Test:** Menguji signifikansi perbedaan berpasangan (*paired binary outcomes*, mis. `Exact Pair-Set Match`).
- **Paired Bootstrap (`B = 10.000`, 95% CI):** Menghitung rentang kepercayaan 95% dan *p-value* dua sisi untuk selisih `Pairwise F1`, `Major-Severity FNR`, latensi, dan token.
- **5+1 *Pair-Level Error Buckets* (`ErrorTaxonomyClassifier`):** Mengklasifikasikan setiap kegagalan ke dalam:
  1. `SCHEMA_OR_PARSE_ERROR`
  2. `ENTITY_LINKING_MISS`
  3. `RETRIEVAL_OR_TRAVERSAL_MISS`
  4. `CONTEXT_NOISE_DISTRACTION` *(bukti ada di `<context>`, namun dilewatkan LLM)*
  5. `SEVERITY_MISMATCH`
  6. `HALLUCINATION` *(dirinci menjadi `negative_query_fp` vs. `intra_query_fp`)*
  - Ditambah penanda audit **`LUCKY_NEGATIVE_ON_LINKING_MISS`** ketika query negatif pada KG dijawab "tidak ada interaksi" padahal entitas obatnya gagal di-*link* (`UNRESOLVED_ENTITY`).

---

### Tahap 4 — *Blinded Human Clinical Audit* (`export-human-audit` & `score-human-audit` / `stage6`)

Mengapa tahap ini diperlukan?
- Dalam publikasi ilmiah/tesis, penggunaan *LLM-as-a-Judge* (`gpt-4o` pada Layer 3a) harus dikalibrasi/dibuktikan kesepakatannya dengan penilai manusia (*human annotator*) agar skor halusinasi tidak dianggap klaim sepihak dari sesama LLM.
- Anda **tidak perlu** memeriksa seluruh 2.400 respons. `stage6` (`export-human-audit`) mengambil **50 sampel terstratifikasi** secara proporsional lintas ketiga sistem RAG (`hybrid_k2_5_3`, `hybrid_k2_8_6`, `kg_ddi`), lintas ke-5 kategori query, dan lintas kasus bersih vs. error:
  - **`reports/human_audit.csv`:** Hanya menampilkan `audit_id` (`AUDIT_001` s/d `AUDIT_050`), `user_query`, `retrieved_context`, `llm_answer`, `has_interaction_predicted`, dan `interactions_predicted` — **tanpa nama sistem (`system_name` disembunyikan)** agar penilaian manusia bebas bias (*blind review*).
  - **`reports/human_audit.key.json`:** Menyimpan kunci pemetaan rahasia `AUDIT_xxx -> (system_name, query_id, kategori)` yang baru dipakai saat menghitung skor kesepakatan.

#### Cara Menyelesaikan *Human Audit Sign-Off*:
1. Buka `reports/human_audit.csv` (jangan membuka `human_audit.key.json` terlebih dahulu agar tetap *blind*).
2. Untuk masing-masing dari 50 baris (`AUDIT_001`–`AUDIT_050`), isi dua kolom kosong berikut:
   - `human_extrinsic_hallucination`: isi **`0`** jika seluruh pernyataan di `llm_answer` didukung oleh `retrieved_context` (termasuk jika menjawab tidak ditemukan bukti interaksi saat konteks kosong/`UNRESOLVED_ENTITY`), atau **`1`** jika `llm_answer` mengarang klaim/mekanisme/kategori di luar `retrieved_context`.
   - `human_json_consistency`: isi **`1`** jika cerita di `llm_answer` konsisten dengan `has_interaction_predicted` & `interactions_predicted`, atau **`0`** jika saling bertentangan.
3. Simpan CSV tersebut, lalu jalankan perintah berikut untuk menghitung **Cohen's Kappa** ($\kappa$, target $\ge 0.80$) dan **% Agreement** antara penilaian Anda dan `LLMJudge`:
   ```bash
   uv run evaluation-ddi-rag score-human-audit \
     --csv reports/human_audit.csv \
     --key-file reports/human_audit.key.json \
     --judge-checkpoint outputs/judge_eval.jsonl \
     --out reports/human_audit_agreement.json
   ```

---

## 5. Peta Ringkas Seluruh File Artefak Hasil Evaluasi

| File | Dihasilkan Oleh | Isi & Kegunaan |
| :--- | :--- | :--- |
| `qa_benchmark.jsonl` | `build-qa-benchmark` | 600 query benchmark (`500` positif + `100` negatif) beserta fakta *ground truth* |
| `outputs/retrieved_hybrid_k2_5_3.jsonl` | `retrieve-qa` (`stage1`) | Cache hasil *retrieval* + konteks asli `Hybrid K2 (5, 3)` untuk 600 query |
| `outputs/retrieved_hybrid_k2_8_6.jsonl` | `retrieve-qa` (`stage2`) | Cache hasil *retrieval* + konteks asli `Hybrid K2 (8, 6)` untuk 600 query |
| `outputs/retrieved_kg_ddi.jsonl` | `retrieve-qa` (`stage3`) | Cache hasil *traversal* Neo4j + teks `ContextBuilder` asli `KG-DDI-QA` untuk 600 query |
| `outputs/qa_hybrid_k2_5_3.jsonl` | `run-qa` (`stage4`) | 600 output JSON `SharedLLMGenerator` + telemetri latensi/token untuk `Hybrid K2 (5, 3)` |
| `outputs/qa_hybrid_k2_8_6.jsonl` | `run-qa` (`stage4`) | 600 output JSON `SharedLLMGenerator` + telemetri latensi/token untuk `Hybrid K2 (8, 6)` |
| `outputs/qa_kg_ddi.jsonl` | `run-qa` (`stage4`) | 600 output JSON `SharedLLMGenerator` + telemetri latensi/token untuk `KG-DDI-QA` |
| `outputs/qa_no_rag.jsonl` | `run-qa` (`stage4`) | 600 output JSON kontrol *closed-book* (`No-RAG`) |
| `outputs/judge_eval.jsonl` | `evaluate-qa --with-judge` (`stage5`) | 2.400 hasil audit buta (*blinded*) dari `LLMJudge` (`gpt-4o`) |
| `reports/comparative_report.md` | `evaluate-qa` (`stage5`) | **Laporan tabel komparatif utama siap publikasi** (Overall, Statistik, Error Taxonomy, per Kategori, Topologi, Negative Subtype, dan `IN -> PIN` Resolution Type) |
| `reports/comparative_report.json` | `evaluate-qa` (`stage5`) | Versi JSON lengkap dari seluruh metrik, *confidence interval*, dan hitungan mentah |
| `reports/human_audit.csv` | `export-human-audit` (`stage6`) | 50 sampel *blinded* untuk anotasi manual manusia guna memvalidasi reliabilitas `LLMJudge` |
| `reports/human_audit.key.json` | `export-human-audit` (`stage6`) | Kunci pembuka identitas sistem (`unblinding key`) untuk perhitungan Cohen's Kappa |
