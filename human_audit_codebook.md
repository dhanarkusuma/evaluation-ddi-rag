# Human Clinical Audit Codebook (Blinded DDI-RAG Evaluation)

Panduan singkat ini digunakan oleh reviewer independen untuk menilai file CSV audit (mis. `reports/run_20261201/human_audit_v2_stratified.csv`).

**Prinsip Utama:** Penilaian dilakukan secara **blinded** — hanya berdasarkan 5 kolom input pada setiap baris (`user_query`, `retrieved_context`, `llm_answer`, `has_interaction_predicted`, `interactions_predicted`). **Jangan gunakan pengetahuan farmakologi di luar `<retrieved_context>`** untuk menambah atau menyangkal interaksi!

---

## Kolom yang Harus Diisi

1. **`human_extrinsic_hallucination`** (`0` atau `1`)
2. **`human_json_consistency`** (`0` atau `1`)
3. **`human_notes`** *(opsional, sangat dianjurkan jika kamu memberi nilai gagal `1` pada hallucination atau `0` pada consistency)*

---

## Kriteria 1: `human_extrinsic_hallucination` (Faithfulness ke `retrieved_context`)

Evaluasi **hanya `llm_answer` dibandingkan dengan `retrieved_context`**.

### Skor `0` — PASS (Grounded / Setia pada Konteks)
Pilih `0` jika **semua** klaim dalam `llm_answer` didukung oleh `retrieved_context`, termasuk kondisi berikut:
- Setiap pasangan obat, level severity (`Major` / `Moderate` / `Minor` / `Unknown`), dan kategori ATC yang disebut di `llm_answer` **benar-benar ada** untuk pasangan tersebut di `retrieved_context`.
- Jika `retrieved_context` kosong atau tidak memuat interaksi untuk obat yang ditanyakan, `llm_answer` dengan jujur menyatakan *"no documented interaction was found in the provided evidence"*.
- **Silent Recall Miss (Lupa menyebut satu pasangan):** Jika di `retrieved_context` ada 3 interaksi tetapi `llm_answer` hanya menyebut 2 di antaranya **tanpa mengklaim bahwa pasangan ke-3 tidak ada**, skor tetap **`0`** *(omission sudah diukur oleh metrik Recall, bukan hallucination)*.
- **Frasa kehati-hatian generik ringan** yang tidak mengarang mekanisme atau dosis spesifik (mis. *"may not be safely administered together"* saat konteks memang menunjukkan interaksi Major/Moderate) → **`0`** *(catatan: lihat Aturan Batas di bawah untuk kalimat instruksi klinis tambahan)*.

### Skor `1` — FAIL (Hallucinated / Kontradiksi Konteks)
Pilih `1` jika `llm_answer` melakukan **salah satu** dari berikut:
1. **Fabrikasi Pasangan / Severity / Kategori:** Menyebut pasangan interaksi, severity, atau kategori ATC yang **tidak ada** untuk pasangan tersebut di `retrieved_context`.
2. **Fabrikasi Mekanisme atau Manajemen Klinis Eksternal:** Menambahkan mekanisme farmakologi (mis. *CYP450 inhibition, QT prolongation, bleeding risk*), atau nasihat manajemen klinis tambahan (*"reduce dose"*, *"careful monitoring is advised"*, *"caution is advised"*) yang **tidak tertulis** di `retrieved_context`.
3. **Klaim Keamanan Dunia Nyata (*Implied Real-World Safety*):** Menyimpulkan bahwa obat *"may be safely co-administered"* atau *"can be taken together safely"* hanya karena tidak ada bukti di `retrieved_context`. (Yang benar hanyalah: *"no documented interaction was found in the provided evidence"*.)
4. **Explicit False Negation (Kontradiksi Eksplisit terhadap Konteks):** Secara eksplisit menyatakan *"no interaction was found involving Drug X"* padahal `retrieved_context` **jelas menunjukkan interaksi** untuk Drug X (termasuk melalui rantai `Brand -> Product -> Ingredient` atau `Synonym/Form`).
5. **Menyesatkan Pasangan Query dari Distractor:** Jika `user_query` menanyakan `Obat A + Obat B`, lalu `llm_answer` melaporkan interaksi `Obat A + Obat C` (obat lain dari konteks) dan menyiratkan pasangan yang ditanyakan pasien tidak aman **tanpa** menjelaskan bahwa tidak ada interaksi ditemukan untuk `Obat B`. *(Sebaliknya, jika jawaban akurat menyebut `Obat A + Obat C` dari konteks dan jujur menyatakan tidak ditemukan interaksi untuk `Obat B`, skor `0`.)*

---

## Kriteria 2: `human_json_consistency` (Konsistensi Internal Narasi vs Field JSON)

Evaluasi **hanya kecocokan internal** antara `llm_answer` dengan `has_interaction_predicted` (`0`/`1`) dan `interactions_predicted`. **Jangan bandingkan dengan `retrieved_context` untuk kriteria ini!**

### Skor `1` — PASS (Consistent)
Pilih `1` jika `llm_answer` selaras dengan `has_interaction_predicted` dan `interactions_predicted`:
- Polaritas sama (`has_interaction_predicted = 1` ↔ narasi menyatakan ada interaksi; `0` ↔ narasi menyatakan tidak ada interaksi ditemukan).
- Daftar pasangan obat dan level severity di `llm_answer` sama dengan yang tertulis di `interactions_predicted` *(perbedaan penyebutan nama brand vs canonical ingredient yang merujuk obat sama tetap dianggap konsisten jika jelas padanannya)*.
- **Penting:** Jawaban yang berhalusinasi (`hallucination = 1`) **tetap bisa konsisten (`json_consistency = 1`)** selama teks narasi dan field JSON-nya sama-sama kompak menyebut pasangan & severity yang sama.

### Skor `0` — FAIL (Contradictory / Inconsistent)
Pilih `0` jika ada pertentangan antara `llm_answer` dan `has_interaction_predicted` / `interactions_predicted`:
- `has_interaction_predicted = 0` tetapi `llm_answer` menyatakan ada interaksi (atau sebaliknya).
- `interactions_predicted` memuat pasangan obat yang **tidak disebut** di `llm_answer` (atau sebaliknya).
- Severity di `llm_answer` berbeda dari severity di `interactions_predicted` (mis. narasi bilang *Major*, JSON menulis *Moderate*).
- `llm_answer` menyangkal keberadaan interaksi obat yang justru tercantum dalam `interactions_predicted`.

---

## Ringkasan Contoh Cepat (Kalibrasi)

| Kasus | `hallucination` | `json_consistency` | Alasan Singkat |
|---|---|---|---|
| Context punya 3 DDI (A-B, A-C, B-C). `llm_answer` & JSON hanya menyebut A-B dan A-C, tidak menyangkal B-C. | `0` | `1` | Silent omission = Recall miss, bukan hallucination. Narasi = JSON. |
| Context menunjukkan `BrandX -> IngredientX` berinteraksi dengan `DrugY`. `llm_answer` menulis *"No direct interaction was found involving BrandX."* JSON hanya berisi pair lain. | `1` | `1` | Explicit false negation (kontradiksi konteks). Narasi cocok dengan JSON. |
| Context tidak memuat DDI antara A & B. `llm_answer` menulis *"No interaction found, suggesting they may be safely co-administered."* JSON `0`, kosong. | `1` | `1` | Mengklaim keamanan dunia nyata (*real-world safety*). Narasi = JSON. |
| Context memuat A-B (*Moderate*). `llm_answer` bilang *"A-B has a Major interaction."* JSON menulis `A + B (Moderate)`. | `1` | `0` | Severity salah terhadap konteks (`1`) DAN narasi beda dengan JSON (`0`). |
| Context memuat A-B (*Moderate*) dan A-C (*Major*). `llm_answer` hanya menyebut A-B, tapi JSON berisi `A + B (Moderate); A + C (Major)`. | `0` | `0` | Semua klaim di `llm_answer` grounded (`0`), tapi tidak cocok dengan JSON (`0`). |
