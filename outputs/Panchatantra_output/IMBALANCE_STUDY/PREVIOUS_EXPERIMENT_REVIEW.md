# Previous Experiment Review — Objectives 1 & 2 (Panchatantra → News)

**Source Reference:** `outputs/Panchatantra_output/`  
**Primary Notebook:** `notebooks/Sanskrit_Panchatantra_CrossDomain_Experiments.ipynb`  
**Status:** 85 / 85 runs completed (`completed`, 0 failures)

---

## 1. Verified Baseline Results (Seed = 42)

### Stage 1: Panchatantra In-Domain (`panchatantra_train` → `panchatantra_test`, 695 sentences)
| Model ID | Model Name | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Checkpoint Path |
|---|---|---:|---:|---:|---:|---:|---|
| M1 | BiLSTM-CRF | 0.8202 | 0.4319 | 0.3756 | 0.3875 | 0.8070 | `outputs/Panchatantra_output/models/bilstm_crf/panchatantra_in_domain/checkpoint/model.pt` |
| M2 | XLM-RoBERTa | 0.8962 | 0.4823 | 0.4540 | 0.4665 | 0.8954 | `outputs/Panchatantra_output/models/xlm_roberta/panchatantra_in_domain/checkpoint` |
| M3 | IndicBERT v2 | **0.9077** | **0.4910** | **0.4985** | **0.4919** | **0.9086** | `outputs/Panchatantra_output/models/indicbert/panchatantra_in_domain/checkpoint` |
| M4 | MuRIL | 0.9018 | 0.4685 | 0.4109 | 0.4268 | 0.8959 | `outputs/Panchatantra_output/models/muril/panchatantra_in_domain/checkpoint` |
| M5 | Sanskrit-BERT | 0.8898 | 0.4649 | 0.4385 | 0.4494 | 0.8883 | `outputs/Panchatantra_output/models/sanskrit_bert/panchatantra_in_domain/checkpoint` |

### Stage 2: Zero-Shot Cross-Domain (Panchatantra Checkpoint → `news_test_locked`, 791 sentences)
| Model ID | Model Name | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Abs. Drop (pp) | Rel. Drop (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | BiLSTM-CRF | 0.5102 | 0.2094 | 0.1614 | 0.1514 | 0.4907 | 23.62 | 60.94% |
| M2 | XLM-RoBERTa | **0.6614** | **0.2352** | 0.2684 | **0.2374** | **0.6778** | 22.91 | 49.11% |
| M3 | IndicBERT v2 | 0.6537 | 0.2245 | **0.2762** | 0.2282 | 0.6675 | 26.36 | 53.60% |
| M4 | MuRIL | **0.6614** | 0.2266 | 0.2636 | 0.2313 | 0.6670 | **19.55** | **45.81%** |
| M5 | Sanskrit-BERT | 0.6348 | 0.2035 | 0.2344 | 0.1988 | 0.6319 | 25.06 | 55.76% |

---

## 2. Key Observations & Reuse Plan for Objectives 3, 4, and 5
1. **Why Macro F1 is ~0.39–0.49 in-domain and ~0.15–0.24 zero-shot despite 82–91% / 51–66% Accuracy:**
   - The 24-tag inventory exhibits severe class imbalance in `panchatantra_train` and `news_test_locked`. Frequent tags (`N`, `PU`, `SN`, `KP`, `AVN`) dominate accuracy, while rare/absent tags pull Macro F1 down.
2. **Baseline Reuse:**
   - All five Stage 1 checkpoints are verified and ready to be re-evaluated in **Objective 3 (Section 4.3)** for per-tag, frequent/medium/rare group analysis.
   - All **Objective 4** balancing experiments will train **from scratch** (from the same base pretrained checkpoints / fresh BiLSTM-CRF initialization with `seed=42`) on the balanced/weighted/augmented `panchatantra_train`, select best checkpoints on `panchatantra_validation` Macro F1, and evaluate on `news_test_locked` — ensuring a strictly fair, uncontaminated comparison against the Stage 1/2 baseline!
