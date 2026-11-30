# Analisis Kesesuaian Sampling (`evaluation-ddi-rag`) & Rencana Sinkronisasi State Antara `kg-ddi-qa` dan `ddi-rag`

Dokumen ini menyajikan hasil **audit ulang pasca-*re-sync* dataset** terhadap kesesuaian pipeline *sampling* dan *ground-truth* pada **`evaluation-ddi-rag`** (`KnowledgeBuffer`, `DDIFetcher`, `SurfaceAssigner`, `QAEnricher`, `DrugNormalizer`) dibandingkan dengan dua sistem RAG yang dievaluasi:
1. **`../kg-ddi-qa`** (Knowledge Graph Neo4j — `RxEntityBuilder`, `DDIBuilder`, `BrandMapper`, `TraverseService`, `ContextBuilder`)
2. **`../ddi-rag`** (Hybrid Retrieval Corpus `K0`/`K1`/`K2` — `ParticipantResolver`, `GatherDatasetStage`, `ParseDocumentsStage`)

---

## 1. Status Audit Ulang Pasca Re-Sync Datasets (`Commit 4166759` vs `f569477`)

Berdasarkan pengecekan SHA-256 dan status `git submodule` pada folder `datasets` di ketiga repositori:

| Repositori | Commit Submodule `datasets` | Jumlah `IN` | Jumlah `PIN` | Status Artefak Basis Pengetahuan Saat Ini |
| :--- | :--- | :---: | :---: | :--- |
| **`evaluation-ddi-rag`** | **`4166759`** *(Sudah Ter-update)* | `14.718` | **`3.688`** | `KnowledgeBuffer` saat dijalankan langsung membaca `3.688` PIN, **tetapi** `qa_benchmark.jsonl` di disk dibuat tanggal 26 Nov sebelum sync & tanpa filter `only_rxnorm` |
| **`../kg-ddi-qa`** | **`4166759`** *(Sudah Ter-update)* | `14.718` | **`3.688`** | `reports/validation_report.md` & Neo4j KG sudah pada state `4166759` (`3.688` PIN, `1.958` Synonym `RXNORM`) |
| **`../ddi-rag`** | **`f569477`** *(Belum Di-pull ke `4166759`)* | `14.718` | **`3.659`** | `output/K0`, `output/K1`, `output/K2` (`manifest.json`) masih dibangun dari commit `f569477` (`3.659` PIN, `1.960` Synonym) |

### Bukti Paritas Entitas 100% Antara `kg-ddi-qa` dan `ddi-rag` Jika `ddi-rag/datasets` Di-update ke `4166759`
Kami menjalankan simulasi `build_parity_snapshot()` pada `ddi-rag` menggunakan dataset commit `4166759` dan membandingkan SHA-256 seluruh himpunan entitas terhadap `kg-ddi-qa`. Hasilnya **100% identik (8 dari 8 SHA-256 hash sama persis)**:

| Himpunan Entitas Kanonik | Jumlah di `kg-ddi-qa` (`4166759`) | Jumlah di `ddi-rag` (`f569477` - Saat Ini) | Jumlah di `ddi-rag` (`4166759` - Setelah Sync) | SHA-256 Set Hash (`kg-ddi-qa` == `ddi-rag` @ `4166759`) |
| :--- | :---: | :---: | :---: | :--- |
| `ingredients_rxnorm` (`IN`) | `14.718` | `14.718` | **`14.718`** | `4c1ee96dca1cc57c...` (**MATCH 100%**) |
| `ingredients_ddinter_only` | `325` | `325` | **`325`** | `ad9b92ed06dae8be...` (**MATCH 100%**) |
| `precise_ingredients` (`PIN`) | `3.688` | `3.659` *(selisih 29)* | **`3.688`** | `b441ba2e5bd7520d...` (**MATCH 100%**) |
| `ingredient_synonyms` (`IN`) | `1.836` | `1.838` *(selisih 2)* | **`1.836`** | `13732f5eadfa8ac6...` (**MATCH 100%**) |
| `precise_ingredient_synonyms` (`PIN`) | `122` | `122` | **`122`** | `33835cad9e85ca7b...` (**MATCH 100%**) |
| `brands` (`Brand`) | `5.104` | `5.104` | **`5.104`** | `a847ea575915344e...` (**MATCH 100%**) |
| `products` (`Product`) | `9.686` | `9.686` | **`9.686`** | `4e6257784be4e45b...` (**MATCH 100%**) |
| `ddi_pairs` (Total Consolidated) | `160.235` | `160.235` | **`160.235`** | `deb829dd2e762997...` (**MATCH 100%**) |
| `resolved_ddi_pairs` (RxCUI-RxCUI) | `133.455` | `133.455` | **`133.455`** | **MATCH 100%** |

> **Dampak pada Dokumen `ddi-rag` Saat `datasets` Di-update ke `4166759`:**
> - **`K0`:** Bertambah `29` dokumen `INGREDIENT` baru (untuk 29 PIN baru, dari `188.298` menjadi `188.327` dokumen) dan `27` dokumen `INGREDIENT` (`IN`) berubah teksnya karena ketambahan daftar `Precise forms:`.
> - **`K1`:** Bertambah `16` dokumen `PRODUCT` baru (dari `163.269` menjadi `163.285` dokumen) dan `268` dokumen `DDI` berubah teksnya (mis. *Desmopressin* ketambahan `precise forms: desmopressin acetate trihydrate`).
> - **`K2`:** Jumlah dokumen tetap `160.235`, namun **`268` dokumen `DDI` berubah teksnya** karena klausa `precise forms:` dan `aliases:` diperbarui mengikuti dataset `4166759`.

---

## 2. Daftar Perbedaan State yang Masih Tersisa (Antara `evaluation-ddi-rag`, `kg-ddi-qa`, dan `ddi-rag`)

Setelah `datasets` disinkronkan ke `4166759`, berikut adalah **4 perbedaan kode/konfigurasi** yang masih menyebabkan *generate sampling* dan *scoring* di `evaluation-ddi-rag` belum 100% selaras dengan state `kg-ddi-qa` dan `ddi-rag`:

### Diff A (Kritis — Penyebab 210/217 Sinonim Unresolved): `evaluation-ddi-rag` Belum Memfilter `BUILD_KNOWLEDGE_ONLY_RXNORM=true` & `ALIAS_CAP=10`
- **State di `kg-ddi-qa` & `ddi-rag`:**
  Keduanya menggunakan `BUILD_KNOWLEDGE_ONLY_RXNORM=true` dan `ALIAS_CAP=10`.
  - Saat me-resolusi nama obat DDInter 2.0 (*build-time resolution*), keduanya tetap memakai seluruh alias (`RXNORM` + `DRUGBANK`) sehingga menghasilkan `133.455` pasangan DDI kanonik.
  - Namun, untuk entitas sinonim yang disimpan ke basis pengetahuan (`:Synonym` di Neo4j dan klausa `aliases:` di dokumen `K0`/`K1`/`K2`), keduanya **hanya menyimpan alias yang memiliki `"RXNORM"` pada list `source`-nya**, diurutkan secara alfabetis (`normalize_name`), dan dipotong maksimal `10` alias per RxCUI (`1.958` sinonim).
- **State di `evaluation-ddi-rag` ([src/evaluation_ddi_rag/loaders/resolver.py](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/loaders/resolver.py#L84-L151)):**
  - Fungsi `load_synonyms()` memuat **seluruh `20.764` alias** (`RXNORM` + `DRUGBANK`) ke dalam `synonym_ref_concept` tanpa memeriksa `source` dan tanpa `alias_cap=10`.
  - Akibatnya, ketika `SurfaceAssigner` men-*sample* `entity_type="Synonym"`, **`210` dari `217` sinonim (`96.8%`)** yang terpilih di `qa_benchmark.jsonl` adalah sinonim murni `DRUGBANK` yang tidak pernah di-*ingest* ke Neo4j maupun ditulis ke teks dokumen `K2`.

### Diff B (Moderasi — Pemotongan Brand/Product di `K2`): `PRODUCT_CAP=10` di `ddi-rag` vs Tanpa Cap di `kg-ddi-qa` & `evaluation-ddi-rag`
- **State di `kg-ddi-qa`:** Menyimpan seluruh `5.104` Brand dan `9.686` Product sebagai node di Neo4j tanpa *cap*.
- **State di `ddi-rag` ([src/ddi_rag/document_build/resolver.py](file:///home/dhanar/Projects/ddi-rag/src/ddi_rag/document_build/resolver.py#L415-L452)):** Membatasi daftar `Used in products:` dan `Used in brands:` yang di-*inline* ke dokumen `K1`/`K2` maksimal `PRODUCT_CAP=10` item pertama (urutan alfabetis) per bahan aktif.
- **State di `evaluation-ddi-rag` ([src/evaluation_ddi_rag/stages/surface_assigner.py](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/stages/surface_assigner.py#L37-L62)):** Men-*sample* dari seluruh *single-ingredient* Brand dan Product tanpa `product_cap`, sehingga `23/343` Brand dan `13/75` Product di benchmark berada di urutan alfabetis `> 10` (ada di Neo4j, tetapi tidak tertulis di dokumen `K2`).

### Diff C (Penting — Bug Scoring `PIN-PIN-INHERITED`): `effective_rxcui` Hasil *Surface Narrowing* Ditolak oleh `DrugNormalizer.matches_ground_truth()`
- Pada [src/evaluation_ddi_rag/qa_builder/enricher.py](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/qa_builder/enricher.py#L96-L163), ketika suatu entitas `IN` diberi *surface form* Brand/Product yang spesifik ke satu `PIN` (mis. `Fluticare` -> `50121` *fluticasone propionate*), `QAEnricher` mempersempit `effective_rxcui` ke `PIN` tersebut dan melabeli interaksi sebagai `PIN-PIN-INHERITED` atau `IN-PIN-INHERITED`.
- Namun, `GroundTruthInteraction` hanya menyimpan `sampled_rxcuis` (berisi `IN` awal) dan `resolved_ddi_rxcuis` (berisi `IN` induk di DDInter), **tanpa menyimpan `effective_rxcui` (`PIN`)**.
- Ketika `kg_ddi` atau `hybrid_k2` memprediksi nama `PIN` atau nama Brand tersebut, `DrugNormalizer.normalize_pair()` me-resolusinya ke `PIN` (`effective_rxcui`), lalu `DrugNormalizer.matches_ground_truth()` ([src/evaluation_ddi_rag/evaluators/normalizer.py](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/evaluators/normalizer.py#L143-L168)) menolaknya karena hanya mencocokkan terhadap `sampled_rxcuis` dan `resolved_ddi_rxcuis`. Hal ini membuat `15` prediksi benar dari `kg_ddi` (termasuk 100% kategori `PIN-PIN-INHERITED`) dinilai salah (`Pairwise F1 = 0.0000`).

### Diff D (Opsional — Representasi Kategori ATC): Konteks `kg-ddi-qa` Tidak Mencantumkan Kategori ATC DDInter
- `ddi-rag` mencantumkan kalimat kategori ATC (`code_A..V`, mis. *"Interaction involving blood and blood forming organs drugs"*) di teks dokumen `K0`/`K1`/`K2`.
- `kg-ddi-qa` menyimpan nama file CSV di `d.source_dataset` pada node `:DDI`, tetapi `ContextBuilder._format_interactions()` ([src/ddi_qa/context_builder/builder.py](file:///home/dhanar/Projects/kg-ddi-qa/src/ddi_qa/context_builder/builder.py#L255-L264)) hanya mencetak `d.source` (`"DDInter 2.0"`), sehingga `ATC Category Recall` untuk `kg_ddi` selalu `0.0%`.

---

## 3. Rencana Eksekusi (*Action Plan*) untuk Menyamakan State di Ketiga Sistem

Berikut adalah rencana terstruktur **5 Langkah (Step-by-Step Plan)** untuk menyamakan state dataset, indeks basis pengetahuan (`ddi-rag` & `kg-ddi-qa`), serta *sampling* & *scoring* (`evaluation-ddi-rag`):

```mermaid
flowchart LR
    S1["Langkah 1<br/>Sync Submodule datasets<br/>di ddi-rag ke 4166759"] --> S2["Langkah 2<br/>Rebuild Dokumen & Index<br/>ddi-rag (K2 / K0 / K1)"]
    S2 --> S3["Langkah 3<br/>Verify / Rebuild Neo4j<br/>di kg-ddi-qa (4166759)"]
    S3 --> S4["Langkah 4<br/>Patch evaluation-ddi-rag<br/>(Synonym Filter + PIN Scorer)"]
    S4 --> S5["Langkah 5<br/>Regenerate Benchmark<br/>& Re-run Evaluation"]
```

---

### Langkah 1: Sinkronkan Submodule `datasets` di `../ddi-rag` ke Commit `4166759`
Saat ini `evaluation-ddi-rag/datasets` dan `kg-ddi-qa/datasets` sudah berada di commit `4166759`, sedangkan `ddi-rag/datasets` masih di `f569477`.

- **Tindakan di `../ddi-rag`:**
  ```bash
  cd /home/dhanar/Projects/ddi-rag/datasets
  git pull origin main
  # Pastikan commit HEAD adalah 416675980862c35fcfe4413b1732e6d7f3454928
  git rev-parse HEAD
  ```
- **Hasil yang Diharapkan:**
  Ketiga repositori memiliki file CSV `rxnorm/*` dan `ddinter2.0/*` yang 100% identik secara byte-to-byte (`3.688` PIN di `rx_norm_normalize_precise_ingredients.csv` dan `rx_norm_precise_ingredients.csv`).

---

### Langkah 2: Rebuild Artefak Dokumen & Index pada `../ddi-rag` (Minimal Level `K2`)
Karena `268` dokumen `DDI` pada `K2` berubah teksnya setelah sinkronisasi `3.688` PIN dan pembaruan sinonim di commit `4166759`, korpus `output/K2` (`documents.jsonl`, `bm25_index.jsonl`, `embedding.npy`, dan Milvus collection `ddi_documents_k2`) perlu dibangun ulang agar sinkron dengan `kg-ddi-qa`.

- **Tindakan di `../ddi-rag`:**
  1. Pastikan di `/home/dhanar/Projects/ddi-rag/.env`:
     ```dotenv
     KNOWLEDGE_LEVEL=K2
     BUILD_KNOWLEDGE_ONLY_RXNORM=true
     ALIAS_CAP=10
     PRODUCT_CAP=10
     ```
  2. Jalankan pipeline build dokumen dan *ingestion* Milvus untuk `K2` (dan `K0`/`K1` jika masih digunakan untuk eksperimen internal `ddi-rag`):
     ```bash
     cd /home/dhanar/Projects/ddi-rag
     # Rebuild documents.jsonl & bm25_index.jsonl + embeddings + Milvus ingest untuk K2
     KNOWLEDGE_LEVEL=K2 uv run ddi-rag build-knowledge
     ```
  3. Verifikasi `output/K2/manifest.json` telah mencatat `"dataset_commit": "4166759"`, `"only_rxnorm": true`, `"alias_cap": 10`, dan `"total_documents": 160235`.

---

### Langkah 3: Verifikasi State Neo4j pada `../kg-ddi-qa`
Laporan `kg-ddi-qa/reports/validation_report.md` menunjukkan bahwa `kg-ddi-qa` sudah pernah dijalankan dengan dataset `3.688` PIN (`1.958` Synonym, `5.104` Brand, `9.686` Product, `160.235` DDI).

- **Tindakan di `../kg-ddi-qa`:**
  1. Pastikan container Neo4j aktif dan isi database Neo4j saat ini benar-benar hasil *ingest* terakhir (bukan volume lama sebelum `3.688` PIN):
     ```bash
     cd /home/dhanar/Projects/kg-ddi-qa
     uv run python main.py build-kg
     ```
  2. Pastikan jumlah node di Neo4j cocok dengan `reports/validation_report.md`:
     - `:Ingredient`: `15.043` (`14.718` RxNorm + `325` DDInter)
     - `:PreciseIngredient`: `3.688`
     - `:Synonym`: `1.958`
     - `:Brand`: `5.104`
     - `:Product`: `9.686`
     - `:DDI`: `160.235`

---

### Langkah 4: Selaraskan Kode *Loader*, *Sampler*, dan *Scorer* di `evaluation-ddi-rag`

Agar *generate sampling* dan *evaluasi* di `evaluation-ddi-rag` membaca ruang pengetahuan yang persis sama dengan `kg-ddi-qa` dan `ddi-rag`, lakukan 2 perubahan terfokus berikut pada `evaluation-ddi-rag`:

#### 4.1. Selaraskan Filter `only_rxnorm` & `alias_cap` pada `load_synonyms()` ([src/evaluation_ddi_rag/loaders/resolver.py](file:///home/dhanar/Projects/evaluation-ddi-rag/src/evaluation_ddi_rag/loaders/resolver.py#L84-L151))
- **Prinsip:**
  - `synonym_ref_loader` (yang dipakai me-resolusi nama obat DDInter 2.0 ke RxCUI pada `load_ddi_dataset`) **tetap memuat semua sinonim** (`RXNORM` + `DRUGBANK`), sama persis seperti `loader.synonym_to_concepts` di `kg-ddi-qa` dan `ParticipantResolver.synonym_to_concepts` di `ddi-rag`. Dengan demikian, jumlah pasangan DDI ter-resolusi tetap **`133.455`**.
  - Namun, `synonym_ref_concept` (yang dipakai oleh `SurfaceAssigner` untuk memilih *surface form* bertipe `Synonym` pada pertanyaan benchmark) **difilter dengan `only_rxnorm=True` dan `alias_cap=10`**:
    1. Hanya masukkan alias ke `synonym_ref_concept[rx_cui]` jika `alias_obj.get("source", [])` mengandung `"RXNORM"` (atau `"RxNav_RXNORM"`).
    2. Urutkan kandidat alias per `rx_cui` secara deterministik (`key=lambda s: s.lower()`) dan batasi maksimal `alias_cap=10` (mengikuti parameter di `DatasetConfig`, default `only_rxnorm: bool = True`, `alias_cap: int = 10`).
- **Dampak:**
  - 100% entitas `Synonym` yang di-*sample* ke dalam benchmark dijamin berasal dari `1.958` sinonim standar `RXNORM` yang **ada di Neo4j (`kg-ddi-qa`) sekaligus ada di teks dokumen `K1`/`K2` (`ddi-rag`)**.

#### 4.2. Perbaiki Pencocokan `effective_rxcui` (*Surface Narrowing*) pada `DrugNormalizer` ([src/evaluation_ddi_rag/evaluators/normalizer.py](file:///home/dhanar/Projects/evaluation-ddi_rag/src/evaluation_ddi_rag/evaluators/normalizer.py#L143-L168))
- **Prinsip:**
  - Ketika sebuah query positif memiliki interaksi yang mengalami *surface narrowing* (`IN -> PIN` melalui Brand/Product tunggal) atau berjenis `*-INHERITED` (`IN-PIN-INHERITED`, `PIN-PIN-INHERITED`, `PIN-PIN-INHERITED-PARTIAL`), sistem RAG yang mengembalikan pasangan pada tingkat `PIN` spesifik (`effective_rxcui`) maupun pada tingkat `IN` induk (`root_in`) sama-sama benar secara klinis.
  - Pada `DrugNormalizer.matches_ground_truth(candidate_pair, gt)`:
    - Selain menerima kecocokan eksak terhadap `gt.sampled_rxcuis` dan `gt.resolved_ddi_rxcuis`, jika `gt.resolution_type` adalah tipe pewarisan (`IN-PIN-INHERITED`, `PIN-PIN-INHERITED`, `PIN-PIN-INHERITED-PARTIAL`), terima juga pasangan `(cand_a, cand_b)` apabila proyeksi `(root_in(cand_a), root_in(cand_b))` cocok dengan `(root_in(s_a), root_in(s_b))` dari `gt.sampled_rxcuis`.
    - Tetap tolak proyeksi ke atas (`PIN -> IN`) apabila `gt.resolution_type` adalah `IN-PIN-EXPLICIT` atau `PIN-PIN-EXPLICIT` (menjaga aturan *strict PIN precedence*).

#### 4.3. Keputusan Desain untuk `PRODUCT_CAP=10` dan Kategori ATC (Pilih Salah Satu Opsi)
Anda dapat memilih salah satu dari dua kebijakan berikut untuk `PRODUCT_CAP` dan `ATC Category`:
- **Opsi 1 (Direkomendasikan untuk Tesis — Pertahankan Arsitektur Asli Masing-Masing Sistem):**
  - Biarkan `SurfaceAssigner` tetap men-*sample* dari seluruh *single-ingredient* Brand (`4.034`) dan Product tanpa dibatasi ke 10 nama pertama. Hal ini secara objektif menguji perbedaan arsitektur: Neo4j menyimpan seluruh graf Brand/Product tanpa batas *context window* dokumen, sedangkan `ddi-rag` (`K2`) membatasi *inlining* hingga `PRODUCT_CAP=10` demi mencegah pembengkakan token dokumen.
- **Opsi 2 (Strict Inlined-Surface Parity):**
  - Jika Anda ingin seluruh Brand/Product yang di-*sample* juga 100% tertulis di dalam teks dokumen `K2`, tambahkan `product_cap: int = 10` pada `SurfaceAssigner` (atau naikkan `PRODUCT_CAP` saat membangun `K2`).

---

### Langkah 5: Regenerasi Benchmark & Jalankan Ulang Evaluasi

Setelah Langkah 1–4 diterapkan:
1. **Regenerasi `sampled_groups.jsonl` dan `qa_benchmark.jsonl`:**
   ```bash
   cd /home/dhanar/Projects/evaluation-ddi-rag
   uv run evaluation-ddi-rag generate-samples --out sampled_groups.jsonl --seed 42
   uv run evaluation-ddi-rag build-qa-benchmark --out qa_benchmark.jsonl --seed 42 --n-negative 100
   ```
2. **Verifikasi 0 Missing Entity sebelum Inference:**
   Pastikan `0` dari `1.520` entitas di `qa_benchmark.jsonl` hilang dari Neo4j `kg-ddi-qa` (`Canonical: 0`, `Synonym: 0`, `Brand: 0`, `Product: 0`).
3. **Jalankan Ulang Pipeline Evaluasi (`scripts/run_phase_s5.sh`):**
   Hapus cache lama di `outputs/retrieved_*.jsonl` dan `outputs/qa_*.jsonl` (atau gunakan direktori output baru) lalu jalankan Stage 1 s/d Stage 6.
