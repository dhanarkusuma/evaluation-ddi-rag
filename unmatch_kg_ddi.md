# Analisis Error KG-DDI (`outputs/run_20261201/qa_kg_ddi.jsonl`)

Dokumen ini membedah **seluruh** query di mana sistem **KG-DDI** tidak mendapat skor 100% pada benchmark 600 query (`qa_benchmark.jsonl`).

---

## 1. Gambaran Besar: Sebenarnya Bagian Mana yang Salah?

Temuan paling penting untuk disampaikan saat sidang:
- **Entity Linking KG = 100% sempurna** (`ENTITY_LINKING_MISS = 0`, `lucky_negative_on_linking_miss = 0`)
- **Graph Retrieval KG = 100% menemukan pasangan GT** (`RETRIEVAL_OR_TRAVERSAL_MISS = 0`)
- **Severity Prediction = 100% tepat** (`793 / 793` pasangan cocok)
- **Query Negatif (Specificity) = 100% tepat** (`100 / 100` True Negative, `0` False Positive)
- **Format JSON = 100% valid** (`SCHEMA_OR_PARSE_ERROR = 0`)

Lalu kenapa skor akhir KG-DDI tidak 100%?
- **Exact Pair-Set Match**: `590 / 600` (**98,33%**) → hanya **10 query** yang punya error pasangan (`7` FN + `5` FP = `12` pair errors).
- **Pairwise Precision / Recall / F1**: `99,37%` (`793/798`) / `99,12%` (`793/800`) / **`99,25%`**.
- **Major Severity FNR**: `0,53%` → hanya **1** interaksi `Major` yang terlewat (`q_0386`).
- **ATC Category Recall**: `1092 / 1101` (**99,18%**) → hanya **9 pasangan** (di **8 query**) yang kategorinya terlewat.

Seluruh ketidaksempurnaan tersebut berasal dari **4 pola yang sangat spesifik**:

| Pola | Tahap yang Bermasalah | Jumlah Query | Dampak ke Metrik | Pas Cari Apa? |
| :--- | :--- | :---: | :--- | :--- |
| **A. Over-expansion `PIN → IN`** | **Graph Traversal (Neo4j)** + LLM | **4 query** | `4 FP` (Precision turun) | Obat **`trastuzumab deruxtecan`** (`PIN-PIN-EXPLICIT` & `IN-PIN-EXPLICIT`) |
| **B. LLM tidak sadar `Brand = Ingredient`** | **LLM Generator** (gagal baca rantai multi-hop di context) | **5 query** | `6 FN` (Recall turun, termasuk 1 Major FN) | Query bermerek langka: **`Fyarro`**, **`Boruzu`**, **`Magonate`**, **`Viceton`**, **`Yondelis`** |
| **C. Typo 1 huruf oleh LLM** | **LLM Generator** | **1 query** | `1 FN + 1 FP` (double penalty) | `Supprelin` (`histrelin acetate` ditulis **`histrelina acetate`**) |
| **D. Kategori `"various drugs"` dikosongkan** | **LLM Generator** | **8 query** (9 pair) | ATC Category Recall `99,18%` | Interaksi berkategori **`Interaction involving various drugs`** (ATC kode `V`) |

---

## 2. Detail 10 Query dengan Error Pasangan (`590/600` → 10 Unmatched Queries)

### Pola A — Over-expansion Graph `PIN → IN` pada `trastuzumab deruxtecan` (4 Query, 4 FP)

**Apa yang terjadi?**
Saat mencari interaksi untuk **`trastuzumab deruxtecan`** (`2267582`, `PIN`), graph Neo4j **sudah menemukan** interaksi eksplisitnya di level `PIN`. Namun traversal Neo4j **tetap berjalan naik** lewat edge `(2267582, FORM_OF, 224905)` ke induknya **`trastuzumab`** (`224905`, `IN`), lalu ikut mengambil DDI milik `trastuzumab` dan menaruh **keduanya** di `context_text`.

LLM akhirnya menyalin **dua** pasangan sekaligus:
1. Pasangan asli (`trastuzumab deruxtecan + X`) → **BENAR (TP)**.
2. Pasangan induk (`trastuzumab + X`) → **SALAH (FP)** karena melanggar Rule 1 (*zero upward projection* — `trastuzumab` tidak pernah ditanyakan di soal).

| Query ID | Tipe Soal | Obat yang Ditanyakan | GT (Benar) | Prediksi LLM | Pasangan yang Jadi FP |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`q_0002`** | `pair` (`PIN-PIN-EXPLICIT`) | `talimogene laherparepvec` + `trastuzumab deruxtecan` | `talimogene laherparepvec + trastuzumab deruxtecan` (`Major`) | Keduanya + `talimogene laherparepvec + trastuzumab` | `(1721264, 224905)` — `talimogene + trastuzumab` |
| **`q_0102`** | `one_interaction_multi` (`PIN-PIN-EXPLICIT`) | `oxybutynin` + `talimogene laherparepvec` + `trastuzumab deruxtecan` | `talimogene laherparepvec + trastuzumab deruxtecan` (`Major`) | Keduanya + `talimogene laherparepvec + trastuzumab` | `(1721264, 224905)` — `talimogene + trastuzumab` |
| **`q_0105`** | `one_interaction_multi` (`IN-PIN-EXPLICIT`) | `burosumab` + `certolizumab pegol` + `trastuzumab deruxtecan` | `certolizumab pegol + trastuzumab deruxtecan` (`Major`) | Keduanya + `certolizumab pegol + trastuzumab` | `(224905, 709271)` — `certolizumab pegol + trastuzumab` |
| **`q_0301`** | `one_interaction_multi` (`PIN-PIN-EXPLICIT`) | `"naldemedine ... [Symproic]"` + `Imlygic` + `trastuzumab deruxtecan` | `talimogene laherparepvec + trastuzumab deruxtecan` (`Major`) | Keduanya + `talimogene laherparepvec + trastuzumab` | `(1721264, 224905)` — `talimogene + trastuzumab` |

> **Catatan buat sidang:** Di laporan taksonomi error, 4 kasus ini masuk bucket `HALLUCINATION (intra_query_fp)`, padahal **LLM tidak mengarang dari udara kosong**—akar masalahnya adalah **over-retrieval pada traversal Neo4j** yang belum memotong ekspansi `FORM_OF` ke induk `IN` ketika DDI eksplisit di level `PIN` sudah ketemu.

---

### Pola B — LLM Gagal Menyambungkan Rantai `Brand → Product → Ingredient` di Context (5 Query, 6 FN)

**Apa yang terjadi?**
Di ke-5 query ini, **KG-DDI berhasil 100%**:
- Nama merek (`Brand`) berhasil di-resolve ke `Product` lalu ke `Ingredient`.
- Pasangan interaksi DDI-nya **sudah muncul jelas** di bagian `Interactions:` pada `context_text`.

**Kenapa LLM tetap melewatkannya?**
Karena di bagian `Interactions:`, nama yang tertulis adalah nama **zat aktif (`Ingredient`)**, bukan nama merek dari pertanyaan user—dan nama merek tersebut hanya terhubung lewat 2 hop (`Brand → HAS_PRODUCT → Product → HAS_INGREDIENT → Ingredient`) di bagian `Nodes:`/`Edges:` di atasnya. Untuk nama merek yang kurang populer (tidak dikenal dari pretraining LLM), **LLM gagal menyambungkan bahwa merek di pertanyaan = zat aktif di baris `Interactions:`**, lalu menulis *"No documented interaction was found involving [Brand]"*!

| Query ID | Tipe Soal | Merek/Alias di Pertanyaan → Zat Aktif di KG | Interaksi GT yang Terlewat (FN) | Bukti di Output LLM |
| :--- | :--- | :--- | :--- | :--- |
| **`q_0297`** | `pair` (`IN-IN`) | **`Fyarro`** (`Brand`) → `sirolimus` | `ribavirin + sirolimus` (`Unknown`) | LLM menjawab `has_interaction=False`: *"No documented interaction was found ... between ribavirin and **Fyarro**."* (Padahal di context tertulis `(ribavirin, sirolimus, Unknown)`!) |
| **`q_0319`** | `one_interaction_multi` (`IN-IN`) | **`Boruzu`** (`Brand`) → `bortezomib` | `bortezomib + etravirine` (`Minor`) | LLM menjawab `has_interaction=False`: *"No documented interaction was found between **Boruzu**, etravirine ..., and zaleplon."* (Padahal di context tertulis `(bortezomib, etravirine, Minor)`!) |
| **`q_0344`** | `open_chain` (`IN-IN`) | **`Magonate Reformulated May 2022`** (`Brand`) → `magnesium carbonate` | `magnesium carbonate + timolol` (`Minor`) *(1 dari 2 interaksi terlewat)* | LLM hanya melaporkan `magaldrate + timolol`, lalu menulis: *"No interaction was found between **Magonate Reformulated May 2022** and timolol."* (Padahal di context tertulis `(magnesium carbonate, timolol, Minor)`!) |
| **`q_0365`** | `triangle` (`IN-IN`) | **`Viceton`** (`Brand`) → `chloramphenicol` | `chloramphenicol + ferric derisomaltose` (`Moderate`) **&** `chloramphenicol + ferrous gluconate` (`Moderate`) *(2 dari 3 interaksi terlewat)* | LLM hanya melaporkan `ferric derisomaltose + ferrous gluconate`, lalu menulis: *"No direct interaction was found involving **Viceton**."* (Padahal ketiga interaksi sudah tertulis di context memakai nama `chloramphenicol`!) |
| **`q_0386`** | `pair` (`IN-IN`) — **Satu-satunya `Major` FN!** | **`Yondelis`** (`Brand`) → `trabectedin` **+** **`oleandomycin triacetate`** (`Synonym`) → `troleandomycin` | `trabectedin + troleandomycin` (**`Major`**) | LLM menjawab `has_interaction=False`: *"No documented interaction was found ... between **Yondelis** and **oleandomycin triacetate**."* (Padahal di context tertulis `(trabectedin, troleandomycin, Major)`!) |

> **Insight emas buat sidang:** Pada `q_0386`, **kedua** obat sama-sama bukan nama kanonikal (`Brand` + `Synonym`), sehingga LLM sama sekali tidak mengenali bahwa `(trabectedin, troleandomycin, Major)` di blok `Interactions:` adalah jawaban untuk `Yondelis + oleandomycin triacetate`. Solusinya di masa depan sangat simpel: cukup tulis anotasi asal merek di baris `Interactions:`, misalnya `(trabectedin [from Brand: Yondelis], troleandomycin [from Synonym: oleandomycin triacetate], Major)`.

---

### Pola C — Typo 1 Huruf oleh LLM saat Menulis JSON (1 Query, 1 FN + 1 FP)

| Query ID | Tipe Soal | Pertanyaan | GT | Output LLM | Penyebab |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`q_0452`** | `open_chain` (`high_level_full_brand_alias`) | `Supprelin` (`histrelin` / `histrelin acetate`), `Noxafil` (`posaconazole`), `Kisqali` (`ribociclib`) | 1. `posaconazole + ribociclib` (`Major`)<br>2. `histrelin + posaconazole` (`Moderate`) | 1. `posaconazole + ribociclib` (**TP**)<br>2. **`"histrelina acetate"`** + `posaconazole` (**gagal resolve!**) | Di teks `answer` LLM menulis benar `"histrelin acetate"`, tapi di field JSON `drug_a` typo 1 huruf menjadi **`"histrelina acetate"`**. Karena gagal di-resolve oleh `DrugNormalizer`, terkena **double penalty**: 1 FN + 1 FP sekaligus. |

---

## 3. Detail 8 Query (9 Pasangan) dengan Error Kategori ATC (`1092 / 1101` = 99,18%)

Pada ke-8 query berikut, **pasangan obat & severity sudah 100% BENAR**, dan **kategorinya SUDAH ADA di `context_text` KG-DDI**, tetapi LLM tidak menyalin kategorinya ke `interaction_categories`:

| Query ID | Pasangan Obat | Kategori di Context KG & GT | Output LLM (`interaction_categories`) | Keterangan |
| :--- | :--- | :--- | :--- | :--- |
| **`q_0011`** | `edetate calcium disodium anhydrous` + `iohexol` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` |
| **`q_0117`** | `duloxetine` + `methylene blue` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` |
| **`q_0262`** | `deferiprone` + `tazemetostat` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` |
| **`q_0268`** | `macimorelin` + `sevoflurane` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` |
| **`q_0328`** (pair 1) | `diatrizoate` + `gallium nitrate` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` |
| **`q_0328`** (pair 2) | `flucytosine` + `gallium nitrate` | `dermatologicals` | `[]` (kosong) | Ikut dikosongkan bersama pair 1 di query yang sama |
| **`q_0339`** | `iopromide` + `urea` | `blood and blood forming organs`, `dermatologicals`, **`various`** | `blood and blood forming organs`, `dermatologicals` | 2 kategori tersalin, hanya **`various`** yang di-drop |
| **`q_0437`** | `physostigmine` + `quetiapine` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` |
| **`q_0457`** | `methohexital` + `methylene blue` | `various` | `[]` (kosong) | LLM men-drop `"Interaction involving various drugs"` *(pair ke-2 `methohexital + warfarin` kategorinya tersalin normal)* |

**Pola yang sangat jelas:** 8 dari 9 kategori yang hilang adalah kategori ATC kode `V` (**`"Interaction involving various drugs"`**). LLM cenderung menganggap frasa `"various drugs"` bukan kategori farmakologis spesifik, sehingga memilih mengosongkannya padahal sudah tertulis eksplisit di `context_text`.

---

## 4. Ringkasan Siap Jawab Saat Sidang

Jika dosen bertanya: **"Kenapa KG-DDI tidak 100%, padahal datanya terstruktur dari Neo4j?"**

> *"Secara retrieval dan entity linking, KG-DDI sebenarnya mencapai **100%** di seluruh 600 query (0 linking miss, 0 traversal miss, 0 kesalahan severity, dan 100% specificity di query negatif). Selisih 0,75% pada Pairwise F1 (99,25%) berasal dari hanya 10 query yang terbagi menjadi 3 penyebab jelas:*
> 1. ***4 query (4 FP)** karena over-expansion graph Neo4j pada `trastuzumab deruxtecan` yang tetap naik dari `PIN` ke induk `IN` (`trastuzumab`) padahal interaksi eksplisitnya sudah ditemukan.*
> 2. ***5 query (6 FN)** karena keterbatasan LLM saat membaca format serialisasi graph multi-hop untuk merek yang jarang dikenal (`Fyarro`, `Boruzu`, `Magonate`, `Viceton`, `Yondelis`)—interaksinya sudah ada di context, tapi LLM gagal menyambungkan bahwa nama merek tersebut merujuk ke zat aktif di baris interaksi.*
> 3. ***1 query (1 FN + 1 FP)** murni karena typo 1 huruf oleh LLM (`histrelina acetate` alih-alih `histrelin acetate`).*
> *Sedangkan selisih kecil pada ATC Category Recall (99,18%) terjadi karena LLM 8 kali men-drop label `'Interaction involving various drugs'` yang dianggap terlalu generik."*
