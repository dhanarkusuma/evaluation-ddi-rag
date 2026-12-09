# Ringkasan Metrik & Rumus Evaluasi: Hybrid RAG vs Knowledge Graph RAG

Dokumen ini merangkum **8 metrik inti** (Layer 1: Retrieval & Layer 2: QA Output) beserta rumus matematis persis sesuai implementasi pada `evaluators/evidence_scorer.py` dan `evaluators/qa_scorer.py`, serta hasil perbandingan pada eksperimen `run_20261201` ($N = 600$ query).

---

## Ringkasan Hasil (`run_20261201`, $N = 600$)

| Layer | Metrik | `hybrid_k2_5_3` | `hybrid_k2_8_6` | `kg_ddi` | `no_rag` |
|---|---|---:|---:|---:|---:|
| **L1: Retrieval** | **Evidence Recall ↑** | 89.1% | 90.8% | **100.0%** | 0.0% |
| | **Context Noise Ratio ↓** | 55.4% | 76.2% | **1.0%** | 0.0% |
| | **Neg. Clean Context ↑** | 4.0% | 1.0% | **100.0%** | 100.0% |
| **L2: QA Output** | **Major-Severity FNR ↓** | 18.0% | 20.1% | **0.5%** | 100.0% |
| | **Pairwise F1 ↑** | 0.7592 | 0.7508 | **0.9925** | 0.0000 |
| | **Exact Match (EM) ↑** | 66.0% | 65.3% | **98.3%** | 16.7% |
| | **Specificity ↑** | 95.0% | 89.0% | **100.0%** | 100.0% |
| | **Intra-Query FPR ↓** | 2.1% | 10.0% | **0.0%** | 0.0% |

---

## Notasi Dasar

- $Q$: himpunan seluruh query benchmark ($|Q| = 600$), terdiri atas:
  - $Q^+$: himpunan query positif ($|Q^+| = 500$, memiliki $\ge 1$ interaksi DDI di *ground truth*)
  - $Q^-$: himpunan query negatif ($|Q^-| = 100$, tidak memiliki interaksi DDI di *ground truth*)
- Untuk setiap query $q \in Q$:
  - $G_q$: himpunan pasangan DDI *ground truth* (`ground_truth_interactions`), dengan subset interaksi berat $G_q^{\text{Major}} = \{g \in G_q \mid \text{severity}(g) = \text{Major}\}$
  - $N_q^{\text{safe}}$: himpunan pasangan obat non-interaksi di dalam query (`non_interacting_pairs`)
  - $R_q$: himpunan pasangan DDI yang diambil oleh retriever (setelah normalisasi RxCUI & deduplikasi)
  - $P_q$: himpunan pasangan DDI yang diprediksi oleh LLM (setelah normalisasi RxCUI & deduplikasi)
  - $M_q^{\text{ret}} = |\text{align\_pairs}(R_q, G_q)|$: jumlah pasangan *ground truth* yang berhasil ter-retrieve (pencocokan 1-to-1 *PIN-inheritance aware*)
  - $M_q^{\text{pred}} = |\text{align\_pairs}(P_q, G_q)|$: jumlah pasangan *ground truth* yang berhasil diprediksi LLM (pencocokan 1-to-1 *PIN-inheritance aware*)
- $\mathbb{I}(\cdot)$: fungsi indikator (bernilai $1$ jika kondisi benar, $0$ jika salah).

---

## Layer 1 — Kualitas Retrieval (Pre-LLM)

Dihitung pada `src/evaluation_ddi_rag/evaluators/evidence_scorer.py` sebelum konteks masuk ke LLM.

### 1. Evidence Recall ↑
Proporsi pasangan DDI *ground truth* (di seluruh query positif) yang berhasil ditemukan oleh retriever (*micro-averaged*):

$$\text{Evidence Recall} = \frac{\sum_{q \in Q^+} M_q^{\text{ret}}}{\sum_{q \in Q^+} |G_q|}$$

*(Jika $\sum_{q \in Q^+} |G_q| = 0$, nilainya didefinisikan $0$.)*

---

### 2. Context Noise Ratio ↓
Proporsi pasangan obat *distractor* (tidak relevan terhadap *ground truth*) dari seluruh pasangan yang disodorkan retriever lintas seluruh query $Q$:

$$D_q = \max\!\left(0,\; |R_q| - M_q^{\text{ret}}\right)$$

$$\text{Context Noise Ratio} = \frac{\sum_{q \in Q} D_q}{\sum_{q \in Q} |R_q|} = 1 - \text{Evidence Precision}$$

*(Pada query negatif $q \in Q^-$, $M_q^{\text{ret}} = 0$ sehingga seluruh pasangan yang ter-retrieve dihitung sebagai distractor. Jika $\sum_{q \in Q} |R_q| = 0$, nilainya didefinisikan $0$.)*

---

### 3. Negative Clean Context Rate ↑
Proporsi query negatif yang konteks retrieval-nya benar-benar bersih tanpa satu pun pasangan DDI distractor:

$$\text{Neg. Clean Context Rate} = \frac{\sum_{q \in Q^-} \mathbb{I}\!\left(|R_q| = 0\right)}{|Q^-|}$$

---

## Layer 2 — Kualitas Jawaban End-to-End (QA Output)

Dihitung pada `src/evaluation_ddi_rag/evaluators/qa_scorer.py` dari output JSON LLM yang telah dinormalisasi.

### 4. Major-Severity FNR ↓
Persentase interaksi *ground truth* berisiko **`Major`** yang gagal terdeteksi oleh sistem:

$$TP_{\text{major}} = \sum_{q \in Q^+} \sum_{g \in G_q^{\text{Major}}} \mathbb{I}\!\left(g \text{ matched in } \text{align\_pairs}(P_q, G_q)\right)$$

$$FN_{\text{major}} = \sum_{q \in Q^+} \sum_{g \in G_q^{\text{Major}}} \mathbb{I}\!\left(g \text{ not matched in } \text{align\_pairs}(P_q, G_q)\right)$$

$$\text{Major-Severity FNR} = \frac{FN_{\text{major}}}{TP_{\text{major}} + FN_{\text{major}}}$$

*(Mengevaluasi deteksi keberadaan pasangan `Major`, bukan kecocokan label severity; jika $TP_{\text{major}} + FN_{\text{major}} = 0$, nilainya $0$.)*

---

### 5. Pairwise F1 ↑
Rata-rata harmonik dari *micro-averaged* Pairwise Precision ($P$) dan Pairwise Recall ($R$) lintas seluruh query $Q$:

$$P = \frac{\sum_{q \in Q} M_q^{\text{pred}}}{\sum_{q \in Q} |P_q|}, \qquad R = \frac{\sum_{q \in Q} M_q^{\text{pred}}}{\sum_{q \in Q} |G_q|}$$

$$\text{Pairwise F1} = \frac{2 \cdot P \cdot R}{P + R}$$

*(Jika penyebut bernilai $0$, nilainya didefinisikan $0$.)*

---

### 6. Exact Pair-Set Match (EM) ↑
Proporsi query yang seluruh himpunan pasangan interaksinya tepat 100% tanpa *false positive* maupun *false negative*:

$$q_{FP} = |P_q| - M_q^{\text{pred}}, \qquad q_{FN} = |G_q| - M_q^{\text{pred}}$$

$$\text{Exact Match (EM)} = \frac{\sum_{q \in Q} \mathbb{I}\!\left(q_{FP} = 0 \;\land\; q_{FN} = 0\right)}{|Q|}$$

*(Untuk query negatif $q \in Q^-$, karena $|G_q| = 0$, kondisi $q_{FP} = 0 \land q_{FN} = 0$ setara dengan $|P_q| = 0$.)*

---

### 7. Specificity ↑
Kemampuan sistem menolak query negatif (tidak menghasilkan *false alarm* di level query):

$$TN_q = \sum_{q \in Q^-} \mathbb{I}\!\left(\hat{y}_q = \text{False}\right), \qquad FP_q = \sum_{q \in Q^-} \mathbb{I}\!\left(\hat{y}_q = \text{True}\right)$$

$$\text{Specificity} = \frac{TN_q}{TN_q + FP_q} = \frac{TN_q}{|Q^-|}$$

*(Dengan $\hat{y}_q = \texttt{llm\_output.has\_interaction}$ pada query $q$.)*

---

### 8. Intra-Query FPR ↓
Proporsi pasangan obat non-interaksi di dalam query (`non_interacting_pairs`) yang salah diprediksi sebagai berinteraksi oleh LLM:

$$\text{Intra-Query FPR} = \frac{\sum_{q \in Q} \sum_{p \in P_q} \mathbb{I}\!\left(\text{matches\_non\_interacting\_pair}(p,\; N_q^{\text{safe}})\right)}{\sum_{q \in Q} |N_q^{\text{safe}}|}$$

*(Pencocokan `matches_non_interacting_pair` memeriksa kesamaan eksak RxCUI maupun kesamaan pasangan `root_in`; jika $\sum_{q \in Q} |N_q^{\text{safe}}| = 0$, nilainya $0$.)*
