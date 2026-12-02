# Project Inspection Report — Panchatantra v2 Master Execution

**Repository:** `/home/siba/P25DS023/Cross-Domain-23`  
**Inspection Date:** December 1, 2026  
**Output Root:** `outputs/Panchatantra_output_v2/`  
**Active SLURM Reservation:** Job `34481` (`sanskrit_pos_48h`, `node2`, `16` CPUs, `gres/shard:H100:14`, `48:00:00`)

---

## 1. Existing Project Architecture & Verified Modules
- **Dataset Preparation & Validation:**
  - `src/data_preparation/dataset.py`: Defines `TARGET_TAGS` (24 tags), `TAG2ID`, `ID2TAG`, `validate_split_frame`, `validate_split_leakage`, and `get_nested_few_shot_subsets`.
  - `src/data_preparation/panchatantra_mapping_v2.py`: Implements the approved Option A occurrence-level contextual mapping (`KNV→NV` with `बलवन्तः [2648]→KNV`, `AUP→K/AVP/AVUP/N`, `AVK→SAMB/AVP`, `APY→SAMB/AVN`, `AP→AVN/SN/SNV/N`, `A→AVN/AVP/SAMB/K`, and 112 slash-artifact resolutions).
- **Models (`src/models/`):**
  - **M1 (`BiLSTMCRF`, `bilstm_crf.py`):** Word-level BiLSTM + `torchcrf.CRF` (`embedding_dim=128`, `hidden_size=128`, `num_layers=2`, `dropout=0.3`, `use_morphology=false`, `lr=0.001`, `batch_size=32`, `epochs=25`, `patience=5`, `seed=42`).
  - **M2–M5 (`TransformerTagger`, `transformer_tagger.py`):** `FacebookAI/xlm-roberta-base`, `ai4bharat/IndicBERTv2-MLM-only`, `google/muril-base-cased`, and `Matej/bert-base-buddhist-sanskrit-v2` (with 1:1 `devanagari_to_iast` transliteration). All use `lr=3e-5`, `batch_size=8`, `epochs=10`, `max_length=256`, `warmup_ratio=0.1`, `patience=2`, `seed=42`, first-subword alignment with `-100` masking.
- **Training, Imbalance & Evaluation (`src/training/`, `src/imbalance/`, `src/evaluation/`):**
  - `src/training/trainer.py`: `train_bilstm_crf`, `decode_bilstm_predictions`, `train_transformer`.
  - `src/imbalance/losses.py` & `sampling.py`: `compute_class_weights`, `TokenFocalLoss`, `train_transformer_balanced`, `train_bilstm_crf_balanced`, `build_controlled_imbalance_datasets`, `oversample_rare_tags`, `compute_class_aware_weights`, `augment_rare_tags_sanskrit`.
  - `src/evaluation/evaluator.py`: `evaluate_predictions`, `save_evaluation_results`.

---

## 2. Existing Completed v1 Experiments (Preserved Untouched)
- `outputs/Panchatantra_output/` (85/85 Objectives 1–2 runs) and `outputs/Panchatantra_output/IMBALANCE_STUDY/` (30/30 + 6 controlled Objectives 3–5 runs) remain **100% untouched**.
- **Reason for v2 Rerun:** The linguistic audit (`MAPPING_AUDIT/`) identified 1,812 materially misclassified tokens (`KNV→NV`, `AUP→K`, `AVK/APY→SAMB`, `A` splits, `AP` pronouns) and 112 slash-tag artifacts, plus 1 normalized heading duplicate (`श्रीः ॥`).

---

## 3. Resource & Disk Management Plan
- **Compute:** Job `34481` running on `node2` (NVIDIA H100 NVL, 48h walltime).
- **Disk Space:** `34 GB` free on `/home`. To prevent disk exhaustion across 121 runs:
  - **Objective 1:** Retain all 5 Stage 1 checkpoints (`~3.5 GB`).
  - **Objective 2 (75 few-shot runs):** Retain `seed=42, budget=1000` checkpoints (`~3.5 GB`); for intermediate budgets/seeds, save all predictions, gold labels, per-tag metrics, confusion matrices, training histories, and configs, and remove large `model.safetensors` after evaluation.
  - **Controlled Imbalance (6 runs):** `save_checkpoint=False` (`0 GB`), keeping all predictions/metrics/logs.
  - **Objective 4 (30 runs):** Retain `weighted_loss` & `data_augmentation` checkpoints (`~7 GB`) + all `BiLSTM-CRF` checkpoints, and clean intermediate `model.safetensors` for remaining runs after full evaluation artifacts are saved.

---

## 4. Proposed v2 Execution Sequence (121 Total Runs)
1. **Smoke Test:** 1 complete Objective 1 run (`M1: BiLSTM-CRF`) + resume check.
2. **Objective 1 (5 runs):** Train & evaluate all 5 models on `panchatantra_train` → `panchatantra_validation` → `panchatantra_test` (v2).
3. **Objective 2 (5 zero-shot + 75 few-shot = 80 runs):** Evaluate Stage 1 v2 checkpoints zero-shot on `news_test_locked`, then fine-tune independently on nested subsets (`50, 100, 200, 500, 1000` × seeds `42, 123, 2026`).
4. **Objective 3 & Controlled Imbalance (6 runs):** Recalculate v2 class tiers (`N, PU, SN, AVN, KP, NV, SAMB, A` frequent; `AVP, NS, SNV` medium; `AVU, AVC, K, DVI` rare active; 9 absent) and run 6 controlled imbalance conditions (`M1`, `M2`).
5. **Objective 4 (25 new balancing runs + 5 Objective 2 zero-shot baselines = 30-run matrix):** Execute all 5 balancing techniques across all 5 models and evaluate on `news_test_locked`.
6. **Objective 5 & Final Reporting:** Paired sentence-level bootstrap significance tests (`n=1,000` replicates, Holm-Bonferroni correction), technique rankings, publication figures, and all 6 final reports.
