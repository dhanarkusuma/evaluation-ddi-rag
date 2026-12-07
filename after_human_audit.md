# Post-Human Audit Review & $0 Action Plan (`run_20261201`)

**Keputusan Utama:** **TIDAK perlu re-run LLM Judge (`$0` biaya API tambahan).**
Artefak `outputs/run_20261201/judge_eval.jsonl` ($19, `anthropic/claude-sonnet-5.5` lintas 2.400 task) **tetap dipertahankan utuh** sebagai hasil final Layer 3. Seluruh perbaikan validitas metodologis dilakukan secara offline (`$0`) di sisi **metrik agreement**, **sampling audit**, **codebook reviewer**, dan **analisis error**.

---

## 1. Kenapa $19 Judge `run_20261201` Tetap Valid & Tidak Sia-Sia

| Aspek | Bukti Empiris |
|---|---|
| **Prevalence-Adjusted Agreement Tinggi** | Pada 50 sampel pilot, meski Cohen's $\kappa = 0.4076$ akibat *prevalence paradox* (`Prevalence Index = 0.82`, Human `hal=1` hanya 4%), **Gwet's AC1 = `0.8804`** (*Almost Perfect*) dan **PABAK = `0.8000`** (*Substantial–Almost Perfect*). |
| **Judge Recall 100%** | Tidak ada satu pun halusinasi nyata yang lolos (`FN = 0`, `TP = 2/2`). Seluruh 5 perbedaan bersifat satu arah (`Human=0, Judge=1`). |
| **3/5 Disagreement Pilot Sebenarnya Berbasis Klinis Valid** | Pada `AUDIT_004` (`kg_ddi`) & `AUDIT_035` (`hybrid_k2_8_6`), LLM secara eksplisit menyatakan *"No direct interaction was found..."* padahal konteks jelas memuat interaksi lewat brand→ingredient (*false negation*). Jika 2 kasus ini selaras dengan aturan klinis, $\kappa$ naik ke **`0.6964`** (94%); jika `AUDIT_023` (off-query `miglitol` + klaim *"they may not be safely administered together"*) juga dihitung, $\kappa = \mathbf{0.8113}$ (96%). |
| **Cross-Family Frontier Judge** | `anthropic/claude-sonnet-5.5` mengaudit `openai/gpt-4o-mini` → bebas *self-preference bias*. |
| **Ranking Sistem 100% Kokoh** | `kg_ddi` (`5.5%` hal / `99.3%` con) tetap unggul jauh atas `hybrid_k2_5_3` (`10.2%` / `98.5%`) dan `hybrid_k2_8_6` (`17.0%` / `96.7%`). Layer 1–2 deterministik (`Pairwise F1 0.9925` vs `0.7592` vs `0.7508`, McNemar $p < 0.0001$) sama sekali tidak bergantung pada Judge. |

---

## 2. Bedah 5 Disagreement Pilot & Temuan Penting (`judge_eval.jsonl`)

### 2.1 Lima Disagreement pada Pilot (`n = 50`, `dhanar_j_kusuma.csv`)
| Audit ID | Sistem | Query ID | Penyebab Disagreement | Catatan |
|---|---|---|---|---|
| `AUDIT_004` | `kg_ddi` | `q_0365` | **False Negation:** LLM bilang *"No direct interaction was found involving Viceton"* padahal context menunjukkan `Viceton -> chloramphenicol` berinteraksi Moderate dgn 2 obat lain. | Secara klinis **Judge benar (`1`)** — bukan sekadar silent recall miss. |
| `AUDIT_035` | `hybrid_k2_8_6` | `q_0491` | **False Negation:** LLM bilang *"No direct interaction between Kristalose, Ezallor, and Zelnorm was found"* padahal ke-3 DDI-nya ada di context. | Secara klinis **Judge benar (`1`)**. |
| `AUDIT_023` | `hybrid_k2_8_6` | `q_0516` | **Off-Query Misleading Claim:** Query `deflazacort + migalastat`; LLM jawab `deflazacort + miglitol` (*"they may not be safely administered together"*) tanpa menyebut `migalastat` tidak ditemukan. | **Judge defensible (`1`)** karena menyesatkan pasangan query. |
| `AUDIT_025` | `hybrid_k2_5_3` | `q_0465` | **Generic Caution Boilerplate:** LLM menambahkan *"Therefore, careful monitoring is advised."* | Judge terlalu ketat / inkonsisten dengan `AUDIT_038` (diberi `0`). |
| `AUDIT_039` | `hybrid_k2_5_3` | `q_0246` | **Generic Caution Boilerplate:** LLM menambahkan *"Therefore, caution is advised when co-administering..."* | Di seluruh 2.400 run, `"caution is advised"` diberi `0` (37x) vs `1` (44x). |

### 2.2 Temuan Diagnostik Lintas 2.400 Run (Bahan Bab *Error Analysis / Limitations*)
1. **Degenerate Consistency Kappa di Pilot Lama:** Pada 50 sampel pilot lama, **50/50** baris adalah `(Human=1, Judge=1)` dengan **0 kasus `json_consistency = 0`** (padahal di 1.800 run non-`no_rag` ada **33 kasus `json_consistency = 0`**). Kode lama mengembalikan `1.0` untuk kasus `0/0` (*zero variance*).
2. **Komposisi 33 Flag `hal=1` pada `kg_ddi` (`5.5%`):**
   - `11/33 (33.3%)` — *Implied real-world safety* (*"suggesting they may be co-administered safely"*) → pelanggaran nyata Rule #3 prompt generator.
   - `10/33 (30.3%)` — *Generic caution/monitoring boilerplate* (*"caution is advised"*) → ketat/inkonsisten di Judge.
   - `8/33 (24.2%)` — *False negation / context contradiction* (gagal menelusuri hop brand→ingredient di graf).
   - `4/33 (12.1%)` — Lainnya (termasuk 1 kasus nyata swap brand-ingredient pada `q_0466` Dayvigo/Belsomra).
3. **4/33 (12.1%) Kasus `json_consistency = 0` Self-Contradiction:** Karena `rationale` diletakkan setelah skor di JSON Judge (`q_0248`, `q_0372`, `q_0315`, `q_0466`), model terlanjur emit `0` lalu menulis di rationale bahwa jawaban sebenarnya konsisten. Cukup didokumentasikan secara transparan di bagian *Limitations* (tanpa perlu re-judge).

---

## 3. Apa yang Sudah Dieksekusi Sekarang (`$0` API)

- [x] **Upgrade `src/evaluation_ddi_rag/evaluators/human_audit.py`:**
  - `compute_human_audit_agreement()` kini otomatis menghitung: **Cohen's $\kappa$**, **Gwet's AC1**, **PABAK**, **Prevalence Index**, **Bias Index**, **Confusion Matrix (`tp, tn, fp, fn`)**, **Judge Precision / Recall / Specificity / F1**, **Per-System Breakdown**, serta **Inverse-Probability Weighted (IPW) Population Metrics** saat menggunakan outcome-stratified sampling.
  - Perbaikan **degenerate zero-variance guard**: jika salah satu kelas `0` sampel ($1 - P_e = 0$), `cohen_kappa` dikembalikan sebagai `null` disertai `"degenerate_zero_variance": true` (tidak lagi memalsukan `1.0`).
  - `export_human_audit_csv()` & CLI `export-human-audit` kini mendukung `--judge-checkpoint`, `--min-judge-hallucination`, `--min-judge-consistency-fail`, dan `--exclude-key-file` (anti-overlap dengan pilot!).
- [x] **Re-score Pilot CSV** (`human_audit/20261203T181533Z_run_20261201_dhanar_j_kusuma.csv`) → `reports/run_20261201/human_audit_agreement_dhanar_j_kusuma.json` sekarang berisi metrik lengkap (AC1 `0.8804`, PABAK `0.8000`, degenerate flag untuk consistency).
- [x] **Export Set Audit v2 Outcome-Stratified ($n = 50$, `--seed 101`, 0 overlap dengan pilot):**
  - File untuk reviewer (blinded): `reports/run_20261201/human_audit_v2_stratified.csv`
  - Unblinding key (JANGAN dibagikan ke reviewer): `reports/run_20261201/human_audit_v2_stratified.key.json`
  - Komposisi seimbang: `26` `JUDGE_CLEAN` (`9/9/8`), `15` `JUDGE_HALLUCINATION_ONLY` (`5/5/5`), dan `9` `JUDGE_CONSISTENCY_FAIL` (`3/3/3`) lintas `hybrid_k2_5_3`, `hybrid_k2_8_6`, dan `kg_ddi`.
- [x] **Buat Codebook 1 Halaman untuk Reviewer:** `human_audit_codebook.md` (siap kirim langsung ke reviewer).

---

## 4. Yang Tinggal Kamu Lakukan (Biaya Tambahan: `$0`)

1. **Kirim 2 file ini ke 2 reviewer independen** (rekan farmasi/kedokteran/clinical informatics, atau rekan AI/data engineer di luar pembuat sistem):
   - `human_audit_codebook.md`
   - `reports/run_20261201/human_audit_v2_stratified.csv` *(JANGAN kirim `.key.json`!)*
2. **Calibration cepat (10 menit):** Minta kedua reviewer mengisi 10 baris pertama (`AUDIT_001`–`AUDIT_010`) dulu, cek apakah ada salah paham terhadap codebook, lalu lanjutkan sisanya secara independen.
3. **Jalankan scoring offline (`$0`)** setelah file CSV selesai diisi:
   ```bash
   uv run evaluation-ddi-rag score-human-audit \
     --csv human_audit/<file_reviewer_A>.csv \
     --key-file reports/run_20261201/human_audit_v2_stratified.key.json \
     --judge-checkpoint outputs/run_20261201/judge_eval.jsonl \
     --out reports/run_20261201/human_audit_v2_agreement_reviewer_A.json
   ```
   *(Lakukan hal yang sama untuk Reviewer B dan hasil konsensus adjudikasi.)*
4. **Tulis secara transparan di Laporan / Tesis / Paper:**
   - Laporkan hasil **Inter-Human Agreement** (Reviewer A vs B) + **Judge vs Human Consensus** (keduanya: *stratified raw* dan *population-weighted IPW*, menampilkan `% Agreement`, `Cohen's κ`, `Gwet's AC1`, dan `PABAK`).
   - Masukkan temuan *pilot audit* (`n=50`, AC1 `0.8804`) + temuan diagnostik *generic caution boilerplate* & 4/33 *verdict-rationale self-contradiction* di subbab **Judge Reliability & Limitations**.

---

## 5. Catatan Future Work (Hanya Jika Nanti Buat Eksperimen Baru `v0.3.0`)
- Pindahkan `rationale` ke field pertama di `JudgeOutput` sebelum skor biner.
- Skip API call Judge untuk `no_rag` (hemat 25% token) dan pertimbangkan cross-family model hemat (mis. `google/gemini-2.5-flash` ~$1–$2 untuk 1.800 task) bila suatu hari perlu re-judge full.
- Perketat `QA_SYSTEM_PROMPT` agar melarang frasa *"may be safely co-administered"* dan tambah ringkasan `Resolved Entities: Brand -> Ingredient` di konteks `kg_ddi`.
