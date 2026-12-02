# Dataset Validation Report — Panchatantra v2 & Locked News

**Validation Date:** December 1, 2026  
**Source Mapping:** `src/data_preparation/panchatantra_mapping_v2.py`  
**Panchatantra v2 Path:** `outputs/Panchatantra_output/datasets_v2/`  
**News Target Path:** `outputs/Panchatantra_output/datasets/` (unchanged)

---

## 1. Verified Split Counts & SHA-256 Hashes

| Split | Domain | Sentences | Tokens | JSON SHA-256 (prefix) | Status |
|---|---|---:|---:|---|---|
| `panchatantra_train` | Source (v2) | 3,928 | 30,652 | `e0afa7f900bd` | **PASS** |
| `panchatantra_validation` | Source (v2) | 764 | 6,563 | `f833cb7dd0db` | **PASS** |
| `panchatantra_test` | Source (v2) | 694 | 6,431 | `a394f6511d75` | **PASS** |
| `news_adaptation_pool` | Target (unchanged) | 1,484 | 13,544 | `7460072e8334` | **PASS** |
| `news_validation` | Target (unchanged) | 370 | 3,431 | `5cf7ecacde6a` | **PASS** |
| `news_test_locked` | Target (unchanged) | 791 | 7,324 | `98fb7e1e6928` | **PASS** |

*(Full SHA-256 hashes for all `.json` and `.csv` files saved in `outputs/Panchatantra_output_v2/shared/environment/dataset_hashes.json`.)*

---

## 2. Integrity & Leakage Verification
- **24-Tag Inventory Compliance:** `PASS` (all tokens in all 6 splits belong to `TARGET_TAGS`).
- **Token-Tag Length Parity:** `PASS` (100% across all sentences).
- **Zero Panchatantra Sentence-ID Overlap:** `PASS`.
- **Zero Panchatantra Normalized Text Overlap:** `PASS`.
- **Zero News Document/Sentence Leakage:** `PASS`.
- **News Locked Test Unchanged:** `PASS`.
