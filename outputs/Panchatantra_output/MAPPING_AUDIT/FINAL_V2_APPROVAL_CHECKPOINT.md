# Final v2 Mapping Approval Checkpoint (Pre-Training Review)

**Status:** All 7 Pre-Training Checks **PASSED** — Ready for User Review (**No training job launched yet.**)

---

## 1. Final Occurrence-Level Mapping Table
- Full 43,653-token breakdown saved in:
  - `outputs/Panchatantra_output/MAPPING_AUDIT/FINAL_DECISION_TABLE.csv`
  - `outputs/Panchatantra_output/MAPPING_AUDIT/AUP_OCCURRENCE_AUDIT.csv` (117 tokens)
  - `outputs/Panchatantra_output/MAPPING_AUDIT/AVK_OCCURRENCE_AUDIT.csv` (876 tokens)
  - `outputs/Panchatantra_output/MAPPING_AUDIT/APY_OCCURRENCE_AUDIT.csv` (541 tokens)
  - `outputs/Panchatantra_output/MAPPING_AUDIT/KNV_OCCURRENCE_AUDIT.csv` (278 tokens)
  - `outputs/Panchatantra_output/MAPPING_AUDIT/SLASH_ARTIFACT_RESOLUTIONS.csv` (112 mapped + 1 excluded)

### Resolution of the 4 Additional Review Cases
1. **`AUP` boundary tokens:**
   - `प्रति [3205]` (`प्रति अहम्` = daily) → **`AVUP`**
   - `अन्तरम् [2550]` (`अध्वनः अन्तरम् गच्छति`) → **`N`**
2. **`AVK` 219 boundary tokens (`ततः`, `अथ`, `यावत्`, `तावत्`, `तावद्`):**
   - `अथ` (69; 68/69 sentence-initial) → **`SAMB`**
   - `ततः` (73): sentence-initial (`word_number=1`, 64 tokens) → **`SAMB`**; non-initial (9 tokens) → **`AVP`**
   - `यावत्` (37) → **`SAMB`**; `तावत्`/`तावद्` (40): correlative with `यावत्` in same sentence → **`SAMB`**, standalone → **`AVP`**
3. **Source `A` 860 conjunctions/postpositions:**
   - `सह` (33) → **`K`**
   - `अथ, यदि, च, वा, अथवा, यतः, अतः, यत्, तु, चेत्, किन्तु, यद्यपि, तथापि, तस्मात्, परम्` → **`SAMB`**
   - `तत्र, अत्र, कदाचित्, पुनः, अद्य, भूयः, यत्र, अन्तरे, तदा, इह, ...` → **`AVP`**
   - Remaining general particles → **`AVN`**
4. **113 Slash Artifacts:**
   - 77 `word/TAG,` + 1 `भृत्याः।/NP` split into `[word (mapped from TAG), punctuation (PU)]`; 1 `॥/PUNC` → `॥ (PU)`; 16 `DV` & 3 embedded `/TAG` tokens stripped to clean word; 14 trailing `/` stripped; 1 `UA` (`प्रतिदिनम्/A`) excluded.

---

## 2. Resolved & Unresolved Token Counts
- **Token Accounting Equation:** `43,653 raw tokens − 85 excluded tokens (7 incomplete sentences) + 78 reconstructed punctuation splits = 43,646 mapped tokens`
- **Verified Split Totals:** `panchatantra_train` (`3,928` sents / `30,652` tokens) + `panchatantra_validation` (`764` sents / `6,563` tokens) + `panchatantra_test` (`694` sents / `6,431` tokens) = `5,386` sents / `43,646` tokens.
- **Final Integrity Checks:**
  - `token_tag_parity_100pct`: **PASS**
  - `valid_24_target_tags_100pct`: **PASS**
  - `zero_sentence_id_overlap`: **PASS**
  - `zero_normalized_text_overlap`: **PASS** (resolved `'श्रीः ॥'` by moving `sid=2` from `test` to `validation`)
  - `v2_train_token_sum_30652`: **PASS**
  - `token_accounting_43646`: **PASS**
  - `news_splits_unchanged`: **PASS**

---

## 3. Before-and-After Target Distributions (`panchatantra_train`, 3,928 sentences)
Saved in `outputs/Panchatantra_output/MAPPING_AUDIT/V2_TRAIN_BEFORE_AFTER_COMPARISON.csv`:
- `N`: 6,800 → **6,832** (+32) | `NV`: 2,492 → **2,684** (+192) | `KNV`: 183 → **0** (-183)
- `AVN`: 5,362 → **3,236** (-2,126) | `AVP`: 288 → **800** (+512) | `SAMB`: 0 → **1,585** (+1,585)
- `K`: 0 → **96** (+96) | `UP`: 85 → **0** (-85)
- `SN`: 3,436 → **3,457** (+21) | `SNV`: 283 → **286** (+3) | `KP`: 2,716 → **2,721** (+5) | `A`: 1,380 → **1,384** (+4) | `PU`: 6,712 → **6,712** (0)

---

## 4. Updated Active, Frequent, Medium, Rare, and Absent Class Lists (`panchatantra_train` v2)
- **Frequent (`>= 1,000`, 8 tags):** `N (6,832)`, `PU (6,712)`, `SN (3,457)`, `AVN (3,236)`, `KP (2,721)`, `NV (2,684)`, `SAMB (1,585)`, `A (1,384)`
- **Medium (`200–999`, 3 tags):** `AVP (800)`, `NS (495)`, `SNV (286)`
- **Rare Active (`1–199`, 4 tags):** `AVU (196)`, `AVC (106)`, `K (96)`, `DVI (62)`
- **Absent in `panchatantra_train` (`0`, 9 tags):** `KNV, SNS, SAM, SAMY, SAMP, UP, AVUP, AKV, AB` *(Note: `KNV` has 1 token and `AVUP` has 1 token in `panchatantra_test`)*

---

## 5. Files Modified or Created
- **Created (New Versioned Pipeline, v1 untouched):**
  - `src/data_preparation/panchatantra_mapping_v2.py`
  - `outputs/Panchatantra_output/datasets_v2/*` (`panchatantra_train/validation/test.{json,csv}`, `split_manifest_v2.json`)
  - `outputs/Panchatantra_output/MAPPING_AUDIT/*` (`CORRECTED_PANCHATANTRA_DATASET.csv`, `SLASH_ARTIFACT_RESOLUTIONS.csv`, `V2_TRAIN_BEFORE_AFTER_COMPARISON.csv`, `CORRECTED_SPLIT_VALIDATION_REPORT.md`, `FINAL_V2_APPROVAL_CHECKPOINT.md`)
- **Modified:** None of the v1 datasets, checkpoints, predictions, metrics, reports, or notebooks were overwritten.

---

## 6. Experiments Requiring Rerunning (After Your Approval)
Because `panchatantra_train`, `panchatantra_validation`, and `panchatantra_test` labels changed materially (restoring `SAMB`, `K`, and fixing `KNV→NV` and slash artifacts), **all Panchatantra-trained stages** should be rerun cleanly into new v2 output directories (`outputs/Panchatantra_output_v2/` or `v2` subfolders) without overwriting v1:
1. **Objectives 1 & 2 (5 models × 17 runs = 85 runs):** Stage 1 (Panchatantra In-Domain), Stage 2 (Zero-Shot News), Stage 3 (Few-Shot Adaptation at `50, 100, 200, 500, 1000` × 3 seeds).
2. **Objectives 3, 4 & 5 (5 models × 6 methods = 30 runs + 6 controlled runs):** Class imbalance analysis with updated tiers (`AVU, AVC, K, DVI` as rare active), controlled imbalance, and 5 data-balancing techniques.
