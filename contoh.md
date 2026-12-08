# Panduan Ringkas untuk Sidang: `sampled_rxcuis`, `effective_rxcuis`, `resolved_ddi_rxcuis` & Data Unresolved DDInter

Dokumen ini merangkum logika di balik `qa_benchmark.jsonl` dengan bahasa sederhana dan contoh nyata, supaya mudah dijelaskan ke dosen penguji tanpa harus membuka detail kode yang rumit.

---

## 0. Pemanasan 30 Detik: Apa Bedanya `IN` dan `PIN` di RxNorm?

Di standar penamaan obat **RxNorm**, setiap zat obat punya ID unik bernama **RxCUI**, dengan dua level utama:
- **`IN` (Ingredient)** = zat aktif dasarnya.
  - Contoh: `warfarin` (`11289`), `argatroban` (`15202`), `trastuzumab` (`224905`).
- **`PIN` (Precise Ingredient)** = bentuk garam, hidrat, atau konjugat spesifik dari `IN`.
  - Contoh: `warfarin sodium` (`114194`), `argatroban anhydrous` (`1546207`), `ado-trastuzumab emtansine` (`1371041`).

Relasinya adalah **induk → anak**: `IN` (induk) → `PIN` (anak).

---

## 1. Arti 3 Field di `ground_truth_interactions` (Versi Bahasa Sederhana)

Bayangkan alur pembuatan 1 soal benchmark terdiri dari **3 tahap berurutan**:

```text
1. sampled_rxcuis      ──▶  2. effective_rxcuis       ──▶  3. resolved_ddi_rxcuis
(Obat yang dipilih          (Obat yang sebenarnya           (Key baris di tabel DDInter 2.0
 oleh sampler)               disebut di teks soal)           tempat severity & category diambil)
```

| Field | Pertanyaan Sederhananya |
| :--- | :--- |
| **`sampled_rxcuis`** | Pasangan RxCUI apa yang **dipilih sampler** untuk dijadikan soal? |
| **`effective_rxcuis`** | Setelah nama obat diubah jadi merek/produk di teks pertanyaan, **sebenarnya bentuk obat apa** yang tertulis di pertanyaan? |
| **`resolved_ddi_rxcuis`** | **Baris mana di database DDInter 2.0** yang dipakai untuk mengambil fakta `severity` dan `interaction_categories`? |

---

## 2. Empat Contoh Nyata dari `qa_benchmark.jsonl`

### Contoh 1 — Kasus Paling Normal: Ketiganya SAMA
**Soal `q_0181`** (`IN-IN`, baris 181):
> *"Are there any documented pharmacological interactions among **loracarbef**, picosulfuric acid, and **warfarin** when taken together?"*

- **`sampled_rxcuis`**: `["11289", "28981"]` → `warfarin` (`IN`) + `loracarbef` (`IN`)
- **`effective_rxcuis`**: `["11289", "28981"]` → tetap sama, karena di soal ditulis langsung nama kanonikalnya (`warfarin`, `loracarbef`).
- **`resolved_ddi_rxcuis`**: `[["11289", "28981"]]` → pasangan ini **ada langsung** di DDInter 2.0 (`Moderate`).

**Kenapa sama?** Karena tidak ada perubahan ke merek/produk, dan pasangan tersebut memang tercatat langsung di DDInter 2.0.
*(Kasus ini mencakup mayoritas benchmark: **665 dari 800** interaksi ground truth — termasuk `IN-IN`, `IN-PIN-EXPLICIT`, dan `PIN-PIN-EXPLICIT`.)*

---

### Contoh 2 — `sampled_rxcuis` BEDA dari `resolved_ddi_rxcuis` (Sengaja Uji Pewarisan `IN → PIN`)
**Soal `q_0013`** (`IN-PIN-INHERITED`, baris 13):
> *"Please evaluate the drug interaction profile for a patient concurrently prescribed **argatroban anhydrous** and **streptokinase**."*

**Apa yang terjadi di balik layar?**
1. Di database DDInter 2.0, yang tercatat adalah interaksi `IN-IN`:
   - `streptokinase` (`10106`, `IN`) + `argatroban` (`15202`, `IN`) → `Major`.
2. Di DDInter 2.0, **tidak ada** baris khusus untuk `argatroban anhydrous` (`1546207`, `PIN`) + `streptokinase` (`10106`, `IN`).
3. **Kenapa sampler tetap memilih `argatroban anhydrous`?**
   Karena kita sengaja menyisihkan kuota **8%** soal tipe `IN-PIN-INHERITED` untuk menguji: *kalau user menanyakan bentuk garam/spesifiknya (`PIN`), apakah sistem RAG/KG cukup pintar untuk mewarisi interaksi dari zat aktif induknya (`IN`)?*

Hasil di `qa_benchmark.jsonl`:
- **`sampled_rxcuis`**: `["10106", "1546207"]` → `streptokinase` + `argatroban anhydrous` *(ini yang di-sample dan ditanyakan di soal)*.
- **`effective_rxcuis`**: `["10106", "1546207"]` → tetap sama, karena teks soal memang menulis nama kanonikalnya.
- **`resolved_ddi_rxcuis`**: `[["10106", "15202"]]` → `streptokinase` + `argatroban` *(karena di DDInter 2.0, baris interaksi aslinya tersimpan di induk `15202`)*.

> **Inti buat jawab dosen:** *"Meskipun `argatroban anhydrous` punya RxCUI valid (`1546207`), DDInter tidak punya baris khusus untuk bentuk anhidratnya—interaksinya tercatat di induknya `argatroban` (`15202`). Jadi `sampled_rxcuis` mencatat obat yang ditanyakan ke sistem, sedangkan `resolved_ddi_rxcuis` mencatat baris DDInter tempat jawaban ground truth-nya berasal."*

---

### Contoh 3 — `effective_rxcuis` BEDA dari `sampled_rxcuis`, tapi `resolved_ddi_rxcuis` Kembali ke Induk
**Soal `q_0290`** (`IN-PIN-INHERITED`, baris 290):
> *"What drug-drug interactions, if any, should be monitored when administering **metolazone** alongside **'warfarin sodium 10 MG Oral Tablet [Coumadin]'**?"*

**Apa yang terjadi di balik layar?**
1. Awalnya sampler memilih pasangan `IN-IN` dari DDInter:
   - `metolazone` (`6916`, `IN`) + `warfarin` (`11289`, `IN`).
2. Lalu tahap pembuatan query mengganti nama `warfarin` menjadi nama **produk komersial** dari RxNorm:
   - `"warfarin sodium 10 MG Oral Tablet [Coumadin]"`.
3. Perhatikan teks produknya: produk ini secara spesifik mengandung **`warfarin sodium`** (`114194`, `PIN`), bukan sembarang warfarin! Proses penyempitan dari `IN` ke `PIN` berdasarkan teks merek/produk inilah yang disebut ***surface narrowing***.
4. Saat dicek di DDInter 2.0, apakah ada interaksi khusus `metolazone + warfarin sodium`? Tidak ada—yang ada di DDInter adalah `metolazone + warfarin` (`11289`). Maka jatuh balik (*fallback*) ke induk `IN`-nya.

Hasil di `qa_benchmark.jsonl`:
- **`sampled_rxcuis`**: `["11289", "6916"]` → `warfarin` (`IN`) + `metolazone` (`IN`)
- **`effective_rxcuis`**: `["114194", "6916"]` → `warfarin sodium` (`PIN`) + `metolazone` (`IN`) *(menyempit karena nama produknya spesifik menyebut `warfarin sodium`)*
- **`resolved_ddi_rxcuis`**: `[["11289", "6916"]]` → `warfarin` (`IN`) + `metolazone` (`IN`) *(baris asli di DDInter 2.0)*

> **Kenapa `effective_rxcuis` perlu disimpan?**
> Supaya evaluator adil saat menilai jawaban LLM: kalau user bertanya soal *"warfarin sodium 10 MG Oral Tablet [Coumadin]"*, maka LLM yang menjawab **`warfarin` (`11289`)** MAUPUN **`warfarin sodium` (`114194`)** sama-sama dianggap **BENAR**!

---

### Contoh 4 — Ketiganya BEDA SEMUA (Gabungan Contoh 2 + Contoh 3)
**Soal `q_0257`** (`PIN-PIN-INHERITED`, baris 257):
> *"Assess potential drug-drug interactions between **fingolimod hydrochloride** and **Polivy** in concurrent therapy."*

1. **`sampled_rxcuis`**: `["1012891", "2174090"]`
   - `1012891` = `fingolimod hydrochloride` (`PIN`, hasil sampling `IN-PIN-INHERITED` dari `fingolimod`)
   - `2174090` = `polatuzumab vedotin` (`IN`)
2. **`effective_rxcuis`**: `["1012891", "2174091"]`
   - Nama merek **`Polivy`** di RxNorm secara unik merujuk ke `PIN` **`polatuzumab vedotin-piiq`** (`2174091`), jadi `2174090` menyempit ke `2174091`.
3. **`resolved_ddi_rxcuis`**: `[["1012892", "2174090"]]`
   - Pasangan `PIN-PIN` (`1012891`, `2174091`) tidak ada di DDInter 2.0, sehingga keduanya *fallback* ke induk `IN`-nya masing-masing: `fingolimod` (`1012892`) + `polatuzumab vedotin` (`2174090`).

---

### Bonus: Kenapa Harus Ada Aturan "Eksplisit Tidak Boleh Naik ke Induk" (Rule 1 vs Rule 2)?

Ini **bukti nyata dari DDInter 2.0** yang sangat kuat untuk menjawab dosen jika ditanya *"Kenapa tidak semua PIN disamakan saja dengan IN-nya?"*:

Di DDInter 2.0 sendiri:
- Total ada **24** pasangan `PIN-PIN` eksplisit (0% punya pasangan `IN-IN` di DDInter).
- Total ada **4.121** pasangan `IN-PIN` eksplisit:
  - **3.906 (94,8%)** tidak punya pasangan `IN-IN` sama sekali.
  - Dari **215 (5,2%)** yang punya pasangan `IN-IN`, **37 pasangan (17,2%) memiliki severity dan/atau category yang BERBEDA secara klinis!**
- Contoh nyata yang gampang diingat saat sidang:
  - **`ado-trastuzumab emtansine` (`PIN`) + `warfarin`** = **`Major`** *(karena ini obat konjugat/ADC yang membawa muatan kemoterapi sitotoksik)*, sedangkan induknya **`trastuzumab` (`IN`) + `warfarin`** hanya **`Moderate`**.
  - **`hydrocortisone butyrate` (`PIN`, krim topikal) + `ciprofloxacin`** = **`Unknown`** (1 kategori: dermatologi), sedangkan induknya **`hydrocortisone` (`IN`, sistemik) + `ciprofloxacin`** = **`Major`** (4 kategori).

Maka berlaku 2 aturan sederhana:
- **Rule 1 (Explicit Precedence):** Kalau DDInter sudah punya catatan spesifik untuk `PIN`, pakai catatan `PIN` itu—**jangan pernah** menimpa atau menaikkan ke `IN`.
- **Rule 2 (Downward Inheritance `IN → PIN`):** Kalau DDInter **tidak** punya catatan khusus untuk `PIN`, barulah `PIN` boleh mewarisi interaksi dari induk `IN`-nya.

---

## 3. Jawaban Nomor 2: Data DDInter 2.0 yang Tidak Punya RxCUI

**Ya, benar — entri DDInter 2.0 yang tidak punya RxCUI TIDAK dipakai untuk benchmark (`qa_benchmark.jsonl`).**

### Bagaimana Alurnya?
Saat `DDInterDatasetLoader` membaca semua file CSV DDInter 2.0:
1. Setiap pasangan `(Drug_A, Drug_B)` dicocokkan ke kamus RxNorm (`IN`, `PIN`, dan sinonimnya) untuk mendapatkan RxCUI.
2. **Jika kedua obat berhasil dapat RxCUI** → masuk ke **`ddi_loader`** (dipakai untuk sampling & ground truth).
3. **Jika salah satu atau kedua obat gagal dapat RxCUI** → dipisahkan ke **`unresolved_ddi_loader`** dengan key `DDInter ID` (mis. `DDInter274 + DDInter582`) dan **tidak pernah di-sample**.

### Angka Pasti di Dataset Anda (Siap Masuk Slide / Tabel Metodologi)
| Kategori Data DDInter 2.0 | Jumlah Baris Raw | Pasangan Unik | Dipakai di Benchmark? |
| :--- | :---: | :---: | :---: |
| **Resolved** (kedua obat punya RxCUI → `ddi_loader`) | **184.246** (82,9%) | **133.455** (`129.310` IN-IN, `4.121` IN-PIN, `24` PIN-PIN) | **Ya** |
| **Unresolved** (minimal 1 obat tanpa RxCUI → `unresolved_ddi_loader`) | **38.137** (17,1%) | **26.780** | **Tidak** |
| **Total Raw DDInter 2.0** | **222.383** (100%) | **160.235** | — |

### Contoh Data DDInter 2.0 yang Masuk `unresolved_ddi_loader`
Umumnya nama obat di DDInter yang mengandung keterangan rute/formulasi khusus yang tidak ada sebagai konsep substansi tunggal di RxNorm:
- `Amphotericin B (lipid complex)` + `Zidovudine`
- `Calcitriol (topical)` + `Abaloparatide`
- `Abametapir (topical)` + `Alosetron`
- `Calcium glubionate anhydrous` + `Dolutegravir`

---

## 4. Cheat Sheet: Cara Jawab Singkat Kalau Dosen Bertanya

1. **"Kenapa di ground truth ada 3 macam RxCUI (`sampled`, `effective`, `resolved`)? Bukannya cukup satu?"**
   > *"Karena di dunia nyata, nama yang ditanyakan pasien (mis. produk `Coumadin` yang berisi `warfarin sodium`) sering lebih spesifik daripada entri di database DDI (`warfarin`). Jadi `sampled` mencatat obat yang kita pilih, `effective` mencatat bentuk spesifik yang tertulis di teks soal, dan `resolved` mencatat baris DDInter tempat jawaban severity-nya diambil—supaya sistem dievaluasi secara adil tanpa bias penamaan."*

2. **"Kenapa `sampled_rxcuis` kadang beda sama `resolved_ddi_rxcuis`?"**
   > *"Karena 8% soal memang sengaja kami desain sebagai kasus pewarisan (`IN-PIN-INHERITED`), misalnya menanyakan bentuk garam `argatroban anhydrous` padahal di DDInter hanya tercatat induknya `argatroban`. Tujuannya menguji apakah sistem RAG/KG mampu menggeneralisasi dari zat aktif induk ke bentuk spesifiknya."*

3. **"Kenapa tidak semua `PIN` disamakan saja dengan induk `IN`-nya biar simpel?"**
   > *"Kami sudah analisis seluruh DDInter 2.0: dari 4.121 pasangan `IN-PIN` eksplisit, 94,8% tidak punya catatan di level `IN-IN`, dan dari 215 pasangan yang overlap, 17,2% berbeda severity atau kategorinya secara klinis. Contohnya `ado-trastuzumab emtansine + warfarin` itu Major, sedangkan `trastuzumab + warfarin` hanya Moderate. Jadi menyamakan semua PIN ke IN akan menghasilkan ground truth yang keliru secara medis."*

4. **"Kenapa 17,1% data DDInter yang tidak punya RxCUI tidak dipakai di benchmark?"**
   > *"Karena benchmark ini mengevaluasi variasi penamaan obat (sinonim, merek, produk) yang jembatannya adalah ontologi RxNorm (RxCUI). Baris DDInter yang gagal dipetakan ke RxCUI—biasanya karena format rute/formulasi non-standar seperti `Calcitriol (topical)`—tidak bisa dihubungkan secara valid ke sinonim maupun merek RxNorm, sehingga kami eksklusi secara sistematis dan catat di `unresolved_ddi_loader` sebagai batasan penelitian (scope/limitation)."*
