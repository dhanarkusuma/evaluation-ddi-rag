# DDI-RAG Benchmark v0.2.0: Comparative Evaluation Report

**Total Benchmark Queries:** 600

## 1. Overall Performance (Layers 1–3 Headline KPIs)

| System | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Bal. Acc ↑ | MCC ↑ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Sev. F1 (3c) ↑ | ATC Recall ↑ | Evidence Recall ↑ | Avg Tokens | P95 Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 16.0% | 88.0% | 95.0% | 91.5% | 0.7067 | 0.8274 | 69.5% | 3.6% | 0.9990 | 89.3% | 87.6% | 1796.1 | 5867.1 |
| **hybrid_k2_8_6** | 17.0% | 87.8% | 91.0% | 89.4% | 0.6752 | 0.8084 | 69.5% | 11.1% | 0.9916 | 86.0% | 89.8% | 2874.4 | 5648.3 |
| **kg_ddi** | 24.5% | 79.6% | 100.0% | 89.8% | 0.6277 | 0.8438 | 75.7% | 0.0% | 1.0000 | 0.0% | 77.5% | 880.5 | 5754.7 |
| **no_rag** | 100.0% | 0.0% | 100.0% | 50.0% | 0.0000 | 0.0000 | 16.7% | 0.0% | 0.0000 | 0.0% | 0.0% | 592.8 | 2019.7 |

### 1b. Groundedness Audit (Blind Judge) & Pre-LLM KG Diagnostics

| System | Extrinsic Hallucination ↓ | JSON Consistency ↑ | KG Entity Linking ↑ | KG Unresolved Rate ↓ | KG True Verified Neg. ↑ |
|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 6.8% | 95.5% | N/A | N/A | N/A |
| **hybrid_k2_8_6** | 9.8% | 93.7% | N/A | N/A | N/A |
| **kg_ddi** | 1.0% | 99.2% | 85.8% | 29.3% | 59.0% |
| **no_rag** | 0.0% | 100.0% | N/A | N/A | N/A |

## 2. Statistical Significance (Exact McNemar & Paired Bootstrap B=10,000)

| Comparison (System A vs System B) | McNemar EM p-value | McNemar Sig. | Pairwise F1 Δ | Bootstrap 95% CI (F1) | Major FNR Δ | Bootstrap 95% CI (Major FNR) |
|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** vs **hybrid_k2_8_6** | 1.0000 | No | +0.0189 | [-0.0017, 0.0397] | -0.0106 | [-0.0635, 0.0393] |
| **hybrid_k2_5_3** vs **kg_ddi** | 0.0083 | Yes | -0.0165 | [-0.0465, 0.0140] | -0.0851 | [-0.1563, -0.0147] |
| **hybrid_k2_5_3** vs **no_rag** | 0.0000 | Yes | +0.8274 | [0.8032, 0.8511] | -0.8404 | [-0.8923, -0.7838] |
| **hybrid_k2_8_6** vs **kg_ddi** | 0.0063 | Yes | -0.0354 | [-0.0669, -0.0034] | -0.0745 | [-0.1466, 0.0000] |
| **hybrid_k2_8_6** vs **no_rag** | 0.0000 | Yes | +0.8084 | [0.7813, 0.8342] | -0.8298 | [-0.8838, -0.7718] |
| **kg_ddi** vs **no_rag** | 0.0000 | Yes | +0.8438 | [0.8157, 0.8700] | -0.7553 | [-0.8200, -0.6872] |

## 3. Root Cause Error Taxonomy (Pair-Level Buckets)

| System | Queries w/ Error | Total Pair Errors | Parse Error | Linking Miss | Retrieval Miss | Noise Distraction | Severity Mismatch | Hallucination (Neg / Intra) | Lucky Negative |
|---|---|---|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 185 | 270 | 0 | 0 | 97 | 68 | 2 | 103 (7 / 96) | 0 |
| **hybrid_k2_8_6** | 186 | 304 | 0 | 0 | 80 | 87 | 3 | 134 (12 / 122) | 0 |
| **kg_ddi** | 146 | 221 | 0 | 180 | 0 | 23 | 0 | 18 (0 / 18) | 41 |
| **no_rag** | 500 | 800 | 0 | 0 | 800 | 0 | 0 | 0 (0 / 0) | 0 |

## 4. Performance Sliced by Clinical Query Category

| Category | System | Queries | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Pairwise F1 ↑ | Exact Match ↑ | Evidence Recall ↑ |
|---|---|---|---|---|---|---|---|---|
| `chained_interaction` | **hybrid_k2_5_3** | 100 | 0.0% | 99.0% | 0.0% | 0.9256 | 72.0% | 95.2% |
| `chained_interaction` | **hybrid_k2_8_6** | 100 | 2.8% | 99.0% | 0.0% | 0.9344 | 80.0% | 98.8% |
| `chained_interaction` | **kg_ddi** | 100 | 0.0% | 100.0% | 0.0% | 0.9960 | 99.0% | 99.2% |
| `chained_interaction` | **no_rag** | 100 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `high_level_full_brand_alias` | **hybrid_k2_5_3** | 125 | 24.5% | 78.4% | 0.0% | 0.7554 | 52.0% | 81.0% |
| `high_level_full_brand_alias` | **hybrid_k2_8_6** | 125 | 24.5% | 80.0% | 0.0% | 0.7120 | 49.6% | 82.0% |
| `high_level_full_brand_alias` | **kg_ddi** | 125 | 39.6% | 63.2% | 0.0% | 0.6749 | 48.0% | 64.0% |
| `high_level_full_brand_alias` | **no_rag** | 125 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `mixed_complexity` | **hybrid_k2_5_3** | 125 | 28.3% | 82.4% | 0.0% | 0.7324 | 49.6% | 77.0% |
| `mixed_complexity` | **hybrid_k2_8_6** | 125 | 30.4% | 80.0% | 0.0% | 0.7205 | 49.6% | 80.0% |
| `mixed_complexity` | **kg_ddi** | 125 | 54.4% | 55.2% | 0.0% | 0.6186 | 38.4% | 47.0% |
| `mixed_complexity` | **no_rag** | 125 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `negative_interaction` | **hybrid_k2_5_3** | 100 | 0.0% | 0.0% | 95.0% | 0.0000 | 95.0% | 0.0% |
| `negative_interaction` | **hybrid_k2_8_6** | 100 | 0.0% | 0.0% | 91.0% | 0.0000 | 92.0% | 0.0% |
| `negative_interaction` | **kg_ddi** | 100 | 0.0% | 0.0% | 100.0% | 0.0000 | 100.0% | 0.0% |
| `negative_interaction` | **no_rag** | 100 | 0.0% | 0.0% | 100.0% | 0.0000 | 100.0% | 0.0% |
| `one_interaction` | **hybrid_k2_5_3** | 150 | 7.5% | 93.3% | 0.0% | 0.8803 | 82.0% | 98.0% |
| `one_interaction` | **hybrid_k2_8_6** | 150 | 7.5% | 93.3% | 0.0% | 0.8483 | 80.7% | 98.0% |
| `one_interaction` | **kg_ddi** | 150 | 0.0% | 100.0% | 0.0% | 0.9901 | 98.0% | 100.0% |
| `one_interaction` | **no_rag** | 150 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |

## 5. Performance Sliced by Graph Topology

| Topology | System | Queries | Major FNR ↓ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Evidence Recall ↑ |
|---|---|---|---|---|---|---|---|
| `negative_multi` | **hybrid_k2_5_3** | 20 | 0.0% | 0.0000 | 85.0% | 3.3% | 0.0% |
| `negative_multi` | **hybrid_k2_8_6** | 20 | 0.0% | 0.0000 | 85.0% | 5.0% | 0.0% |
| `negative_multi` | **kg_ddi** | 20 | 0.0% | 0.0000 | 100.0% | 0.0% | 0.0% |
| `negative_multi` | **no_rag** | 20 | 0.0% | 0.0000 | 100.0% | 0.0% | 0.0% |
| `one_interaction_multi` | **hybrid_k2_5_3** | 100 | 38.9% | 0.5871 | 35.0% | 5.0% | 82.0% |
| `one_interaction_multi` | **hybrid_k2_8_6** | 100 | 41.7% | 0.5438 | 34.0% | 16.0% | 84.0% |
| `one_interaction_multi` | **kg_ddi** | 100 | 30.6% | 0.7910 | 67.0% | 0.0% | 77.0% |
| `one_interaction_multi` | **no_rag** | 100 | 100.0% | 0.0000 | 0.0% | 0.0% | 0.0% |
| `open_chain` | **hybrid_k2_5_3** | 100 | 3.1% | 0.8371 | 55.0% | 2.0% | 91.0% |
| `open_chain` | **hybrid_k2_8_6** | 100 | 15.6% | 0.7850 | 56.0% | 9.0% | 92.5% |
| `open_chain` | **kg_ddi** | 100 | 25.0% | 0.8184 | 63.0% | 0.0% | 75.0% |
| `open_chain` | **no_rag** | 100 | 100.0% | 0.0000 | 0.0% | 0.0% | 0.0% |
| `pair` | **hybrid_k2_5_3** | 280 | 4.2% | 0.9326 | 92.1% | 2.5% | 94.5% |
| `pair` | **hybrid_k2_8_6** | 280 | 2.8% | 0.9361 | 91.8% | 6.2% | 95.0% |
| `pair` | **kg_ddi** | 280 | 26.8% | 0.8588 | 82.9% | 0.0% | 77.0% |
| `pair` | **no_rag** | 280 | 100.0% | 0.0000 | 28.6% | 0.0% | 0.0% |
| `triangle` | **hybrid_k2_5_3** | 100 | 24.5% | 0.8404 | 52.0% | 0.0% | 82.7% |
| `triangle` | **hybrid_k2_8_6** | 100 | 20.4% | 0.8478 | 53.0% | 0.0% | 86.3% |
| `triangle` | **kg_ddi** | 100 | 16.3% | 0.8678 | 72.0% | 0.0% | 79.7% |
| `triangle` | **no_rag** | 100 | 100.0% | 0.0000 | 0.0% | 0.0% | 0.0% |

## 6. Negative Rejection Sliced by Negative Subtype

| Negative Subtype | System | Queries | Specificity (NRR) ↑ | FPR ↓ | Exact Match ↑ | Lucky Negatives |
|---|---|---|---|---|---|---|
| `hard_in_corpus` | **hybrid_k2_5_3** | 60 | 93.3% | 6.7% | 93.3% | 0 |
| `hard_in_corpus` | **hybrid_k2_8_6** | 60 | 86.7% | 13.3% | 88.3% | 0 |
| `hard_in_corpus` | **kg_ddi** | 60 | 100.0% | 0.0% | 100.0% | 26 |
| `hard_in_corpus` | **no_rag** | 60 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **hybrid_k2_5_3** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **hybrid_k2_8_6** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **kg_ddi** | 20 | 100.0% | 0.0% | 100.0% | 8 |
| `out_of_corpus` | **no_rag** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `two_hop_adversarial` | **hybrid_k2_5_3** | 20 | 95.0% | 5.0% | 95.0% | 0 |
| `two_hop_adversarial` | **hybrid_k2_8_6** | 20 | 95.0% | 5.0% | 95.0% | 0 |
| `two_hop_adversarial` | **kg_ddi** | 20 | 100.0% | 0.0% | 100.0% | 7 |
| `two_hop_adversarial` | **no_rag** | 20 | 100.0% | 0.0% | 100.0% | 0 |

## 7. Pairwise & Evidence Recall Sliced by RxNorm Resolution Type (`IN -> PIN`)

| Resolution Type | System | GT Pairs | Major FNR ↓ | Pairwise Recall ↑ | Pairwise F1 ↑ | Severity Exact ↑ | Evidence Recall ↑ |
|---|---|---|---|---|---|---|---|
| `IN-IN` | **hybrid_k2_5_3** | 628 | 13.9% | 82.0% | 0.8477 | 99.6% | 89.5% |
| `IN-IN` | **hybrid_k2_8_6** | 628 | 15.7% | 82.0% | 0.8333 | 99.4% | 91.9% |
| `IN-IN` | **kg_ddi** | 628 | 24.3% | 77.9% | 0.8748 | 100.0% | 78.3% |
| `IN-IN` | **no_rag** | 628 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `IN-PIN-EXPLICIT` | **hybrid_k2_5_3** | 33 | 13.0% | 84.9% | 0.8358 | 100.0% | 100.0% |
| `IN-PIN-EXPLICIT` | **hybrid_k2_8_6** | 33 | 13.0% | 87.9% | 0.8529 | 100.0% | 100.0% |
| `IN-PIN-EXPLICIT` | **kg_ddi** | 33 | 26.1% | 78.8% | 0.8525 | 100.0% | 78.8% |
| `IN-PIN-EXPLICIT` | **no_rag** | 33 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `IN-PIN-INHERITED` | **hybrid_k2_5_3** | 116 | 23.8% | 65.5% | 0.7070 | 100.0% | 75.9% |
| `IN-PIN-INHERITED` | **hybrid_k2_8_6** | 116 | 23.8% | 62.1% | 0.6957 | 100.0% | 77.6% |
| `IN-PIN-INHERITED` | **kg_ddi** | 116 | 28.6% | 62.1% | 0.7200 | 100.0% | 74.1% |
| `IN-PIN-INHERITED` | **no_rag** | 116 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN-EXPLICIT` | **hybrid_k2_5_3** | 12 | 14.3% | 91.7% | 0.8800 | 100.0% | 100.0% |
| `PIN-PIN-EXPLICIT` | **hybrid_k2_8_6** | 12 | 14.3% | 91.7% | 0.7857 | 100.0% | 100.0% |
| `PIN-PIN-EXPLICIT` | **kg_ddi** | 12 | 0.0% | 66.7% | 0.7619 | 100.0% | 66.7% |
| `PIN-PIN-EXPLICIT` | **no_rag** | 12 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN-INHERITED` | **hybrid_k2_5_3** | 6 | 0.0% | 33.3% | 0.4444 | 100.0% | 33.3% |
| `PIN-PIN-INHERITED` | **hybrid_k2_8_6** | 6 | 0.0% | 33.3% | 0.3636 | 100.0% | 33.3% |
| `PIN-PIN-INHERITED` | **kg_ddi** | 6 | 0.0% | 0.0% | 0.0000 | 0.0% | 100.0% |
| `PIN-PIN-INHERITED` | **no_rag** | 6 | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **hybrid_k2_5_3** | 5 | 0.0% | 60.0% | 0.4286 | 100.0% | 80.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **hybrid_k2_8_6** | 5 | 0.0% | 80.0% | 0.4000 | 100.0% | 80.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **kg_ddi** | 5 | 0.0% | 40.0% | 0.5714 | 100.0% | 40.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **no_rag** | 5 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN` | **hybrid_k2_5_3** | 23 | 12.5% | 69.6% | 0.6667 | 100.0% | 78.3% |
| `PIN-PIN` | **hybrid_k2_8_6** | 23 | 12.5% | 73.9% | 0.5763 | 100.0% | 78.3% |
| `PIN-PIN` | **kg_ddi** | 23 | 0.0% | 43.5% | 0.4651 | 100.0% | 69.6% |
| `PIN-PIN` | **no_rag** | 23 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
