# Project Audit Report — Panchatantra Class Imbalance & Data-Balancing Study (Objectives 3, 4, 5)

**Dissertation:** Cross-Domain Generalization and Few-Shot Adaptation for Sanskrit POS Tagging  
**Repository:** `/home/siba/P25DS023/Cross-Domain-23`  
**Audit Date:** November 28, 2026  
**Output Directory:** `outputs/Panchatantra_output/IMBALANCE_STUDY/`

---

## 1. Existing Project Structure & Reused Modules
- `src/data_preparation/dataset.py`: Defines `TARGET_TAGS` (24 tags), `TAG2ID`, `ID2TAG`, `validate_split_frame`, `validate_split_leakage`, `get_nested_few_shot_subsets`.
- `src/models/bilstm_crf.py`: Word-level `BiLSTMCRF` with `torchcrf.CRF`, `SequenceTaggingDataset`, `build_vocabulary`, `collate_sequences`.
- `src/models/transformer_tagger.py`: `TransformerTagger` (`AutoModelForTokenClassification`), `WordTokenClassificationDataset` (with first-subword alignment and `-100` masking), and `devanagari_to_iast()` for M5.
- `src/training/trainer.py`: `train_bilstm_crf`, `decode_bilstm_predictions`, `train_transformer`.
- `src/evaluation/evaluator.py`: `evaluate_predictions`, `save_evaluation_results` (Macro/Weighted Precision/Recall/F1, Accuracy, per-tag metrics, 24x24 confusion matrix).
- `configs/`: `bilstm_crf.json`, `xlm_roberta.json`, `indicbert_v2.json`, `muril.json`, `sanskrit_bert.json`.

---

## 2. Dataset & Split Verification
- **Source Domain (`Panchatantra_clean.csv`):**
  - `outputs/Panchatantra_output/datasets/panchatantra_train.json`: **3,928 sentences**
  - `outputs/Panchatantra_output/datasets/panchatantra_validation.json`: **763 sentences**
  - `outputs/Panchatantra_output/datasets/panchatantra_test.json`: **695 sentences**
  - `Literature_Corpus.csv` is **excluded** and untouched.
- **Target Domain (`News_Annotated.csv`):**
  - `outputs/Panchatantra_output/datasets/news_adaptation_pool.json`: **1,484 sentences** (diagnostic only in this study)
  - `outputs/Panchatantra_output/datasets/news_validation.json`: **370 sentences**
  - `outputs/Panchatantra_output/datasets/news_test_locked.json`: **791 sentences** (**strictly locked**; used only for final evaluation).
- **POS Tagset & Mapping:** 24 `TARGET_TAGS` (`N, NS, NV, KNV, SN, SNV, SNS, SAM, SAMY, SAMP, KP, UP, AVN, AVP, AVUP, SAMB, AVU, K, AKV, AB, AVC, DVI, A, PU`), consistently mapped across all splits.

---

## 3. Model & Checkpoint Verification
All five models completed Stage 1 (Panchatantra in-domain) and Stage 2 (Zero-shot News) in Objectives 1 & 2, with valid checkpoints saved on disk:
1. **M1: BiLSTM-CRF** — `outputs/Panchatantra_output/models/bilstm_crf/panchatantra_in_domain/checkpoint/model.pt` (5.7 MB)
2. **M2: XLM-RoBERTa** (`FacebookAI/xlm-roberta-base`) — `outputs/Panchatantra_output/models/xlm_roberta/panchatantra_in_domain/checkpoint` (1.1 GB)
3. **M3: IndicBERT v2** (`ai4bharat/IndicBERTv2-MLM-only`) — `outputs/Panchatantra_output/models/indicbert/panchatantra_in_domain/checkpoint` (1.1 GB)
4. **M4: MuRIL** (`google/muril-base-cased`) — `outputs/Panchatantra_output/models/muril/panchatantra_in_domain/checkpoint` (905 MB)
5. **M5: Sanskrit-BERT** (`Matej/bert-base-buddhist-sanskrit-v2`, IAST via `devanagari_to_iast`) — `outputs/Panchatantra_output/models/sanskrit_bert/panchatantra_in_domain/checkpoint` (417 MB)

---

## 4. Hardware, Environment & Resource Constraints
- **SLURM Worker:** Job `34308` (`sanskrit_pos_worker`) running on `node1` (`16` CPUs, `gres/shard:H100:14`, NVIDIA H100 NVL).
- **Python Environment:** `/home/siba/anaconda3/envs/muril_env` (Python 3.12.12, PyTorch 2.10.0+cu128, Transformers 5.2.0, `pytorch-crf` 0.7.2).
- **Disk Space Constraint:** `/home` has **28 GB** free (`14T` total, ~100% full). To prevent disk exhaustion:
  - Controlled imbalance diagnostic models (Part 4.4) will be evaluated and their temporary weight files removed after saving metrics/predictions/logs.
  - Primary balancing technique checkpoints (`~3.5 GB` per full 5-model set, `~17.5 GB` across 5 techniques) fit within the 28 GB budget, and we will monitor free disk space before each stage.

---

## 5. Architecture-Specific Methodological Notes (CRF vs. Token-Level Losses)
- **Transformers (M2–M5):** Use token-level `CrossEntropyLoss(ignore_index=-100)`. Inverse-frequency weighted Cross-Entropy and token-level Focal Loss (`FL(p_t) = -alpha_t (1 - p_t)^gamma log(p_t)`) are mathematically exact and directly supported.
- **BiLSTM-CRF (M1):** Uses sequence-level CRF negative log-likelihood (`-log P(y | x)`). Token-level Cross-Entropy or token-level Focal Loss cannot be substituted directly into the CRF partition function without breaking sequence-level normalization.
  - For **Technique 2 (Weighted Loss)** on BiLSTM-CRF: we can investigate a **sentence-level weighted CRF objective** (weighting each sentence's NLL by the mean/max inverse-frequency weight of its rare tags) or document the limitation if token-level class weighting is not directly applicable to CRF transitions.
  - For **Technique 3 (Focal Loss)** on BiLSTM-CRF: we will implement **sequence-level Focal CRF** (`(1 - p(y|x))^gamma * (-log p(y|x))` where `p(y|x) = exp(-NLL)` normalized per token) OR clearly document why token-level focal loss is not directly applicable to CRF and report both/limitation transparently.
