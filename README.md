# Sanskrit POS Tagging: Cross-Domain Generalization, Few-Shot Adaptation, and Class Imbalance Study

**M.Tech Data Science Dissertation Project**  
**Title:** *Cross-Domain Generalization and Few-Shot Adaptation for Sanskrit POS Tagging*  
**Date:** November 2026  

---

## 1. Dissertation Objectives

This research investigates part-of-speech (POS) tagging for **Sanskrit** across five models (**BiLSTM-CRF**, **XLM-RoBERTa**, **IndicBERT v2**, **MuRIL**, and **Sanskrit-BERT**) using **Classical Sanskrit (`Panchatantra_clean.csv`)** as the primary source domain and **Modern Sanskrit News (`News_Annotated.csv`)** as the target domain:

1. **Objective 1 (Cross-Domain Generalization):** Quantify the performance difference between Panchatantra in-domain and zero-shot cross-domain (Panchatantra → News) POS tagging.
2. **Objective 2 (Few-Shot Adaptation):** Quantify to what extent independent few-shot fine-tuning (`50, 100, 200, 500, 1000` annotated news sentences across seeds `42, 123, 2026`) improves cross-domain performance.
3. **Objective 3 (Class Imbalance Impact):** Analyze natural class imbalance in Panchatantra (`109.68×` majority-to-minority ratio) and measure its causal effect via controlled imbalance sampling.
4. **Objective 4 (Data-Balancing Techniques):** Evaluate five independent balancing techniques — **Rare-Tag Oversampling**, **Inverse-Frequency Weighted Loss**, **Focal Loss**, **Class-Aware Sampling**, and **Label-Preserving Sanskrit Data Augmentation**.
5. **Objective 5 (Best Balancing Technique):** Compare and rank all five balancing methods using Macro F1, Rare-Tag F1, Rare-Tag Recall, Weighted F1, and paired bootstrap significance testing.

*(Earlier `Literature_Corpus.csv` baseline experiments are preserved untouched under `outputs/baseline_experiments/` and `outputs/experiments/` as historical reference.)*

---

## 2. Directory Structure

```text
Cross-Domain-23/
├── configs/                                               # Model hyperparameter configs
│   ├── bilstm_crf.json
│   ├── xlm_roberta.json
│   ├── indicbert_v2.json
│   ├── muril.json
│   └── sanskrit_bert.json
├── data/raw/
│   ├── Panchatantra_clean.csv                             # Primary source domain (43,653 tokens, 5,393 sentences)
│   ├── News_Annotated.csv                                 # Target domain gold (24,299 tokens, 2,645 sentences)
│   ├── News_Unannotated.csv                               # Unannotated news (3,000 sentences)
│   └── Literature_Corpus.csv                              # Historical reference source (excluded from Panchatantra runs)
├── notebooks/
│   ├── Sanskrit_Panchatantra_CrossDomain_Experiments.ipynb      # Objectives 1 & 2 primary notebook
│   ├── Sanskrit_Panchatantra_ClassImbalance_Experiments.ipynb   # Objectives 3, 4 & 5 primary notebook
│   └── Sanskrit_CrossDomain_POS_Experiments_Optimized.ipynb     # Earlier literature-to-news notebook
├── src/
│   ├── data_preparation/dataset.py                        # 24 TARGET_TAGS, split validation, nested few-shot sampling
│   ├── models/
│   │   ├── bilstm_crf.py                                  # Word-level BiLSTM-CRF
│   │   └── transformer_tagger.py                          # TransformerTagger + devanagari_to_iast() for M5
│   ├── training/trainer.py                                # Standard training loops & early stopping
│   ├── imbalance/
│   │   ├── losses.py                                      # Class weights, TokenFocalLoss, balanced Transformer/CRF trainers
│   │   └── sampling.py                                    # Controlled imbalance, oversampling, class-aware weights, augmentation
│   ├── evaluation/
│   │   ├── evaluator.py                                   # Macro/Weighted F1, per-tag metrics, 24x24 confusion matrix
│   │   └── visualizer.py                                  # Plots & comparison tables
│   └── experiments/                                       # Experiment runners & tracking
├── scripts/
│   ├── build_panchatantra_notebook.py                     # Generator for Objectives 1 & 2 notebook
│   ├── build_imbalance_notebook.py                        # Generator for Objectives 3–5 notebook
│   ├── run_panchatantra_notebook_gpu.sh                   # SLURM H100 runner for Objectives 1 & 2
│   └── sanskrit_pos_worker_48h.slurm                      # 48h SLURM H100 command worker
└── outputs/
    ├── Panchatantra_output/                               # Objectives 1 & 2 outputs (85/85 runs)
    │   ├── datasets/                                      # 70/15/15 Panchatantra + validated News splits
    │   ├── evaluations/                                   # In-domain, zero-shot, few-shot, per-tag, master CSVs
    │   ├── figures/                                       # Distributions, learning curves, 15 confusion matrices
    │   ├── PROJECT_AUDIT_REPORT.md
    │   ├── DATASET_AUDIT_REPORT.md
    │   ├── EXPERIMENT_STATUS.md
    │   ├── PANCHATANTRA_FINAL_EXPERIMENT_REPORT.md
    │   └── IMBALANCE_STUDY/                               # Objectives 3, 4 & 5 outputs (30/30 + 6 controlled runs)
    │       ├── datasets/
    │       ├── evaluations/                               # Unified table, ranking, bootstrap significance CSVs
    │       ├── figures/
    │       ├── experiment_status/
    │       └── reports/
    │           ├── OBJECTIVE_3_CLASS_IMBALANCE_ANALYSIS.md
    │           ├── OBJECTIVE_4_BALANCING_TECHNIQUE_RESULTS.md
    │           ├── OBJECTIVE_5_BEST_TECHNIQUE_COMPARISON.md
    │           └── PANCHATANTRA_CLASS_IMBALANCE_FINAL_REPORT.md
    └── baseline_experiments/                              # Preserved earlier Literature-to-News outputs
```

---

## 3. Standardized 24-Tag Sanskrit POS Tagset

All datasets and models evaluate against the exact same 24 tags:  
`N`, `NS`, `NV`, `KNV`, `SN`, `SNV`, `SNS`, `SAM`, `SAMY`, `SAMP`, `KP`, `UP`, `AVN`, `AVP`, `AVUP`, `SAMB`, `AVU`, `K`, `AKV`, `AB`, `AVC`, `DVI`, `A`, `PU`.

- **Panchatantra Mapping:** 27 valid source tags mapped to the 24 target tags (`99.98%` raw coverage; 7 sentences with 6 `NaN` + 1 `UA` token excluded), split 70/15/15 (`3,928` train / `763` validation / `695` test sentences, duplicate-free, `seed=42`).
- **News Splits (Locked Test):** `1,484` adaptation pool / `370` validation / `791` strictly locked test sentences.

---

## 4. Key Empirical Findings (Panchatantra → News)

### 4.1 Objectives 1 & 2: Cross-Domain Generalization & Few-Shot Adaptation

| Model | Panchatantra Acc | Panchatantra Macro F1 | Zero-Shot News Acc | Zero-Shot News Macro F1 | Drop (pp / %) | Few-Shot 1000 Macro F1 (Mean, 3 seeds) | Gain @ 1000 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M1: BiLSTM-CRF** | 0.8202 | 0.3875 | 0.5102 | 0.1514 | 23.62 / 60.94% | 0.1953 | +4.40 |
| **M2: XLM-RoBERTa** | 0.8962 | 0.4665 | **0.6614** | **0.2374** | 22.91 / 49.11% | **0.3286** | +9.13 |
| **M3: IndicBERT v2** | **0.9077** | **0.4919** | 0.6537 | 0.2282 | 26.36 / 53.60% | 0.3231 | +9.49 |
| **M4: MuRIL** | 0.9018 | 0.4268 | **0.6614** | 0.2313 | **19.55 / 45.81%** | 0.3046 | +7.33 |
| **M5: Sanskrit-BERT (IAST)** | 0.8898 | 0.4494 | 0.6348 | 0.1988 | 25.06 / 55.76% | 0.3139 | **+11.50** |

### 4.2 Objectives 3, 4 & 5: Class Imbalance & Data-Balancing Comparison (Locked News Test)

| Technique | Mean Macro F1 | Mean Δ Macro F1 (pp) | Mean Rare F1 | Mean Rare Recall | Mean Weighted F1 | Mean Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | **0.2094** | 0.00 | **0.2329** | 0.3897 | **0.6270** | **0.6243** |
| `weighted_loss` | 0.2071 | -0.23 | 0.2015 | **0.4240** | 0.6142 | 0.5999 |
| `data_augmentation` | 0.2064 | -0.29 | 0.2235 | 0.4070 | 0.6242 | 0.6167 |
| `oversampling` | 0.2040 | -0.54 | 0.2102 | 0.4010 | 0.6225 | 0.6138 |
| `class_aware_sampling` | 0.2039 | -0.55 | 0.2136 | 0.4174 | 0.6243 | 0.6198 |
| `focal_loss` | 0.2009 | -0.85 | 0.1968 | 0.4080 | 0.6068 | 0.5908 |

- **Objective 3:** Controlled imbalance subsampling on XLM-RoBERTa drops Rare-Tag F1 from `0.3136` (`natural`) to `0.2281` (`severe_imbalance`, -8.55 pp) and Rare-Tag Recall from `0.4777` to `0.3118` (-16.59 pp).
- **Objectives 4 & 5:** All five balancing methods improve mean Rare-Tag Recall (`0.3897` → up to `0.4240` with `weighted_loss`). Among balancing methods, **`weighted_loss`** ranks #1 in Mean Macro F1 (`0.2071`) and Rare Recall (`0.4240`), and yields a statistically significant gain on **BiLSTM-CRF** (`+0.75 pp`, `p = 0.0`). However, because 9 target News tags (`AB`, `SAM`, `SAMP`, `SAMB`, `AKV`, `K`, etc.) have zero support in Panchatantra, source-only balancing cannot replace target-domain few-shot adaptation.

---

## 5. Reproduction on SLURM (H100 GPU)

```bash
# Execute Objectives 1 & 2 notebook on H100 GPU
sbatch scripts/run_panchatantra_notebook_gpu.sh

# Or start the 48-hour persistent command worker and enqueue notebook runs
sbatch scripts/sanskrit_pos_worker_48h.slurm
```
