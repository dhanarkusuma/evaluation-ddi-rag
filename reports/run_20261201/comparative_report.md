# DDI-RAG Benchmark v0.2.0: Comparative Evaluation Report

**Total Benchmark Queries:** 600

## 1. Overall Performance (Layers 1–3 Headline KPIs)

| System | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Bal. Acc ↑ | MCC ↑ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Sev. F1 (3c) ↑ | ATC Recall ↑ | Evidence Recall ↑ | Avg Tokens | P95 Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 18.0% | 90.2% | 95.0% | 92.6% | 0.7435 | 0.7592 | 66.0% | 2.1% | 0.9995 | 90.5% | 89.1% | 1438.5 | 6524.8 |
| **hybrid_k2_8_6** | 20.1% | 90.8% | 89.0% | 89.9% | 0.7122 | 0.7508 | 65.3% | 10.0% | 0.9941 | 87.9% | 90.8% | 2189.5 | 6280.0 |
| **kg_ddi** | 0.5% | 99.4% | 100.0% | 99.7% | 0.9824 | 0.9925 | 98.3% | 0.0% | 1.0000 | 99.2% | 100.0% | 944.3 | 56056.8 |
| **no_rag** | 100.0% | 0.0% | 100.0% | 50.0% | 0.0000 | 0.0000 | 16.7% | 0.0% | 0.0000 | 0.0% | 0.0% | 589.9 | 2449.9 |

### 1a. Pure Retrieval Quality (Pre-LLM Signal-to-Noise & Coverage)

| System | Evidence Recall ↑ | Full-Query Hit@All ↑ | Evidence Precision ↑ | Evidence F1 ↑ | Context Noise Ratio ↓ | Neg. Clean Context ↑ | Avg Tokens | Ret. P50 (ms) | Ret. P95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 89.12% | 85.60% | 44.65% | 0.5949 | 55.35% | 4.0% | 1438.5 | 1176.0 | 1680.6 |
| **hybrid_k2_8_6** | 90.75% | 87.40% | 23.80% | 0.3770 | 76.20% | 1.0% | 2189.5 | 1260.2 | 1850.7 |
| **kg_ddi** | 100.00% | 100.00% | 99.01% | 0.9950 | 0.99% | 100.0% | 944.3 | 16368.6 | 53651.8 |
| **no_rag** | 0.00% | 0.00% | 0.00% | 0.0000 | 0.00% | 100.0% | 589.9 | 0.0 | 0.0 |

### 1b. Groundedness Audit (Blind Judge) & Pre-LLM KG Diagnostics

| System | Extrinsic Hallucination ↓ | JSON Consistency ↑ | KG Entity Linking ↑ | KG Unresolved Rate ↓ | KG True Verified Neg. ↑ |
|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 10.2% | 98.5% | N/A | N/A | N/A |
| **hybrid_k2_8_6** | 17.0% | 96.7% | N/A | N/A | N/A |
| **kg_ddi** | 5.5% | 99.3% | 100.0% | 0.0% | 100.0% |
| **no_rag** | 0.0% | 100.0% | N/A | N/A | N/A |

## 2. Statistical Significance (Exact McNemar & Paired Bootstrap B=10,000)

| Comparison (System A vs System B) | McNemar EM p-value | McNemar Sig. | Pairwise F1 Δ | Bootstrap 95% CI (F1) | Major FNR Δ | Bootstrap 95% CI (Major FNR) |
|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** vs **hybrid_k2_8_6** | 0.7343 | No | +0.0084 | [-0.0127, 0.0296] | -0.0212 | [-0.0631, 0.0194] |
| **hybrid_k2_5_3** vs **kg_ddi** | 0.0000 | Yes | -0.2333 | [-0.2660, -0.2017] | +0.1746 | [0.1143, 0.2383] |
| **hybrid_k2_5_3** vs **no_rag** | 0.0000 | Yes | +0.7592 | [0.7269, 0.7903] | -0.8201 | [-0.8798, -0.7577] |
| **hybrid_k2_8_6** vs **kg_ddi** | 0.0000 | Yes | -0.2417 | [-0.2749, -0.2089] | +0.1958 | [0.1383, 0.2563] |
| **hybrid_k2_8_6** vs **no_rag** | 0.0000 | Yes | +0.7508 | [0.7180, 0.7834] | -0.7989 | [-0.8549, -0.7398] |
| **kg_ddi** vs **no_rag** | 0.0000 | Yes | +0.9925 | [0.9873, 0.9969] | -0.9947 | [-1.0000, -0.9826] |

## 3. Root Cause Error Taxonomy (Pair-Level Buckets)

| System | Queries w/ Error | Total Pair Errors | Parse Error | Linking Miss | Retrieval Miss | Noise Distraction | Severity Mismatch | Hallucination (Neg / Intra) | Lucky Negative |
|---|---|---|---|---|---|---|---|---|---|
| **hybrid_k2_5_3** | 205 | 377 | 0 | 0 | 84 | 125 | 1 | 167 (8 / 159) | 0 |
| **hybrid_k2_8_6** | 209 | 393 | 0 | 0 | 73 | 141 | 1 | 178 (12 / 166) | 0 |
| **kg_ddi** | 10 | 12 | 0 | 0 | 0 | 7 | 0 | 5 (0 / 5) | 0 |
| **no_rag** | 500 | 800 | 0 | 0 | 800 | 0 | 0 | 0 (0 / 0) | 0 |

## 4. Performance Sliced by Clinical Query Category

| Category | System | Queries | Major FNR ↓ | Sensitivity ↑ | Specificity ↑ | Pairwise F1 ↑ | Exact Match ↑ | Evidence Recall ↑ |
|---|---|---|---|---|---|---|---|---|
| `chained_interaction` | **hybrid_k2_5_3** | 100 | 2.8% | 100.0% | 0.0% | 0.8725 | 69.0% | 96.8% |
| `chained_interaction` | **hybrid_k2_8_6** | 100 | 11.1% | 100.0% | 0.0% | 0.8730 | 70.0% | 98.8% |
| `chained_interaction` | **kg_ddi** | 100 | 0.0% | 100.0% | 0.0% | 1.0000 | 100.0% | 100.0% |
| `chained_interaction` | **no_rag** | 100 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `high_level_full_brand_alias` | **hybrid_k2_5_3** | 125 | 18.4% | 87.2% | 0.0% | 0.7306 | 54.4% | 87.0% |
| `high_level_full_brand_alias` | **hybrid_k2_8_6** | 125 | 14.3% | 88.0% | 0.0% | 0.7219 | 56.0% | 88.0% |
| `high_level_full_brand_alias` | **kg_ddi** | 125 | 2.0% | 99.2% | 0.0% | 0.9925 | 98.4% | 100.0% |
| `high_level_full_brand_alias` | **no_rag** | 125 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `mixed_complexity` | **hybrid_k2_5_3** | 125 | 35.3% | 81.6% | 0.0% | 0.6589 | 47.2% | 75.5% |
| `mixed_complexity` | **hybrid_k2_8_6** | 125 | 33.3% | 81.6% | 0.0% | 0.6549 | 45.6% | 77.5% |
| `mixed_complexity` | **kg_ddi** | 125 | 0.0% | 98.4% | 0.0% | 0.9848 | 96.0% | 100.0% |
| `mixed_complexity` | **no_rag** | 125 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `negative_interaction` | **hybrid_k2_5_3** | 100 | 0.0% | 0.0% | 95.0% | 0.0000 | 95.0% | 0.0% |
| `negative_interaction` | **hybrid_k2_8_6** | 100 | 0.0% | 0.0% | 89.0% | 0.0000 | 89.0% | 0.0% |
| `negative_interaction` | **kg_ddi** | 100 | 0.0% | 0.0% | 100.0% | 0.0000 | 100.0% | 0.0% |
| `negative_interaction` | **no_rag** | 100 | 0.0% | 0.0% | 100.0% | 0.0000 | 100.0% | 0.0% |
| `one_interaction` | **hybrid_k2_5_3** | 150 | 11.3% | 93.3% | 0.0% | 0.7421 | 70.0% | 97.3% |
| `one_interaction` | **hybrid_k2_8_6** | 150 | 18.9% | 94.7% | 0.0% | 0.7229 | 70.7% | 98.7% |
| `one_interaction` | **kg_ddi** | 150 | 0.0% | 100.0% | 0.0% | 0.9901 | 98.0% | 100.0% |
| `one_interaction` | **no_rag** | 150 | 100.0% | 0.0% | 0.0% | 0.0000 | 0.0% | 0.0% |

## 5. Performance Sliced by Graph Topology

| Topology | System | Queries | Major FNR ↓ | Pairwise F1 ↑ | Exact Match ↑ | Intra-Q FPR ↓ | Evidence Recall ↑ |
|---|---|---|---|---|---|---|---|
| `negative_multi` | **hybrid_k2_5_3** | 20 | 0.0% | 0.0000 | 85.0% | 0.0% | 0.0% |
| `negative_multi` | **hybrid_k2_8_6** | 20 | 0.0% | 0.0000 | 75.0% | 6.7% | 0.0% |
| `negative_multi` | **kg_ddi** | 20 | 0.0% | 0.0000 | 100.0% | 0.0% | 0.0% |
| `negative_multi` | **no_rag** | 20 | 0.0% | 0.0000 | 100.0% | 0.0% | 0.0% |
| `one_interaction_multi` | **hybrid_k2_5_3** | 100 | 33.3% | 0.5278 | 34.0% | 3.0% | 86.0% |
| `one_interaction_multi` | **hybrid_k2_8_6** | 100 | 41.7% | 0.5357 | 41.0% | 11.0% | 88.0% |
| `one_interaction_multi` | **kg_ddi** | 100 | 0.0% | 0.9802 | 96.0% | 0.0% | 100.0% |
| `one_interaction_multi` | **no_rag** | 100 | 100.0% | 0.0000 | 0.0% | 0.0% | 0.0% |
| `open_chain` | **hybrid_k2_5_3** | 100 | 16.1% | 0.7301 | 39.0% | 1.0% | 88.0% |
| `open_chain` | **hybrid_k2_8_6** | 100 | 19.4% | 0.7173 | 41.0% | 13.0% | 89.0% |
| `open_chain` | **kg_ddi** | 100 | 0.0% | 0.9925 | 98.0% | 0.0% | 100.0% |
| `open_chain` | **no_rag** | 100 | 100.0% | 0.0000 | 0.0% | 0.0% | 0.0% |
| `pair` | **hybrid_k2_5_3** | 280 | 7.0% | 0.8636 | 88.9% | 2.5% | 98.5% |
| `pair` | **hybrid_k2_8_6** | 280 | 7.0% | 0.8479 | 86.8% | 6.2% | 98.5% |
| `pair` | **kg_ddi** | 280 | 1.4% | 0.9925 | 98.9% | 0.0% | 100.0% |
| `pair` | **no_rag** | 280 | 100.0% | 0.0000 | 28.6% | 0.0% | 0.0% |
| `triangle` | **hybrid_k2_5_3** | 100 | 23.5% | 0.8036 | 57.0% | 0.0% | 84.7% |
| `triangle` | **hybrid_k2_8_6** | 100 | 23.5% | 0.7993 | 52.0% | 0.0% | 87.7% |
| `triangle` | **kg_ddi** | 100 | 0.0% | 0.9967 | 99.0% | 0.0% | 100.0% |
| `triangle` | **no_rag** | 100 | 100.0% | 0.0000 | 0.0% | 0.0% | 0.0% |

## 6. Negative Rejection Sliced by Negative Subtype

| Negative Subtype | System | Queries | Specificity (NRR) ↑ | FPR ↓ | Exact Match ↑ | Lucky Negatives |
|---|---|---|---|---|---|---|
| `hard_in_corpus` | **hybrid_k2_5_3** | 60 | 91.7% | 8.3% | 91.7% | 0 |
| `hard_in_corpus` | **hybrid_k2_8_6** | 60 | 83.3% | 16.7% | 83.3% | 0 |
| `hard_in_corpus` | **kg_ddi** | 60 | 100.0% | 0.0% | 100.0% | 0 |
| `hard_in_corpus` | **no_rag** | 60 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **hybrid_k2_5_3** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **hybrid_k2_8_6** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **kg_ddi** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `out_of_corpus` | **no_rag** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `two_hop_adversarial` | **hybrid_k2_5_3** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `two_hop_adversarial` | **hybrid_k2_8_6** | 20 | 95.0% | 5.0% | 95.0% | 0 |
| `two_hop_adversarial` | **kg_ddi** | 20 | 100.0% | 0.0% | 100.0% | 0 |
| `two_hop_adversarial` | **no_rag** | 20 | 100.0% | 0.0% | 100.0% | 0 |

## 7. Pairwise & Evidence Recall Sliced by RxNorm Resolution Type (`IN -> PIN`)

| Resolution Type | System | GT Pairs | Major FNR ↓ | Pairwise Recall ↑ | Pairwise F1 ↑ | Severity Exact ↑ | Evidence Recall ↑ |
|---|---|---|---|---|---|---|---|
| `IN-IN` | **hybrid_k2_5_3** | 617 | 17.6% | 75.5% | 0.7627 | 99.8% | 90.3% |
| `IN-IN` | **hybrid_k2_8_6** | 617 | 21.9% | 75.5% | 0.7658 | 99.6% | 91.9% |
| `IN-IN` | **kg_ddi** | 617 | 0.8% | 99.0% | 0.9943 | 100.0% | 100.0% |
| `IN-IN` | **no_rag** | 617 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `IN-PIN-EXPLICIT` | **hybrid_k2_5_3** | 36 | 4.0% | 94.4% | 0.8947 | 100.0% | 97.2% |
| `IN-PIN-EXPLICIT` | **hybrid_k2_8_6** | 36 | 8.0% | 88.9% | 0.8889 | 100.0% | 97.2% |
| `IN-PIN-EXPLICIT` | **kg_ddi** | 36 | 0.0% | 100.0% | 0.9863 | 100.0% | 100.0% |
| `IN-PIN-EXPLICIT` | **no_rag** | 36 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `IN-PIN-INHERITED` | **hybrid_k2_5_3** | 119 | 26.5% | 60.5% | 0.6457 | 100.0% | 81.5% |
| `IN-PIN-INHERITED` | **hybrid_k2_8_6** | 119 | 17.6% | 59.7% | 0.6147 | 100.0% | 84.0% |
| `IN-PIN-INHERITED` | **kg_ddi** | 119 | 0.0% | 99.2% | 0.9916 | 100.0% | 100.0% |
| `IN-PIN-INHERITED` | **no_rag** | 119 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN-EXPLICIT` | **hybrid_k2_5_3** | 12 | 28.6% | 83.3% | 0.9091 | 100.0% | 91.7% |
| `PIN-PIN-EXPLICIT` | **hybrid_k2_8_6** | 12 | 42.9% | 75.0% | 0.8571 | 100.0% | 91.7% |
| `PIN-PIN-EXPLICIT` | **kg_ddi** | 12 | 0.0% | 100.0% | 0.8889 | 100.0% | 100.0% |
| `PIN-PIN-EXPLICIT` | **no_rag** | 12 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN-INHERITED` | **hybrid_k2_5_3** | 12 | 0.0% | 58.3% | 0.7000 | 100.0% | 75.0% |
| `PIN-PIN-INHERITED` | **hybrid_k2_8_6** | 12 | 0.0% | 50.0% | 0.5455 | 100.0% | 75.0% |
| `PIN-PIN-INHERITED` | **kg_ddi** | 12 | 0.0% | 100.0% | 1.0000 | 100.0% | 100.0% |
| `PIN-PIN-INHERITED` | **no_rag** | 12 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **hybrid_k2_5_3** | 4 | 50.0% | 50.0% | 0.6667 | 100.0% | 100.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **hybrid_k2_8_6** | 4 | 50.0% | 50.0% | 0.4444 | 100.0% | 100.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **kg_ddi** | 4 | 0.0% | 100.0% | 1.0000 | 100.0% | 100.0% |
| `PIN-PIN-INHERITED-PARTIAL` | **no_rag** | 4 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
| `PIN-PIN` | **hybrid_k2_5_3** | 28 | 27.3% | 67.9% | 0.7917 | 100.0% | 85.7% |
| `PIN-PIN` | **hybrid_k2_8_6** | 28 | 36.4% | 60.7% | 0.6538 | 100.0% | 85.7% |
| `PIN-PIN` | **kg_ddi** | 28 | 0.0% | 100.0% | 0.9492 | 100.0% | 100.0% |
| `PIN-PIN` | **no_rag** | 28 | 100.0% | 0.0% | 0.0000 | 0.0% | 0.0% |
