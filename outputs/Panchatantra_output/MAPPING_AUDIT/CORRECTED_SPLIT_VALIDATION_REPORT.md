# Corrected Split Validation Report (Panchatantra v2)

**Generated:** December 1, 2026  
**Module:** `src/data_preparation/panchatantra_mapping_v2.py`  
**Output Directory:** `outputs/Panchatantra_output/datasets_v2/`

---

## 1. Split Counts & Token-Label Integrity
| Split | Sentences | Tokens (v1) | Tokens (v2) | Token-Tag Parity | Valid 24-Tag Check |
|---|---:|---:|---:|---|---|
| `panchatantra_train` | 3,928 | 30,594 | 30,652 | 100% PASS | 100% PASS |
| `panchatantra_validation` | 763 | 6,550 | 6,561 | 100% PASS | 100% PASS |
| `panchatantra_test` | 695 | 6,424 | 6,433 | 100% PASS | 100% PASS |
| **Total Mapped** | **5,386** | **43,568** | **43,646** | **PASS** | **PASS** |

- **Excluded Incomplete Sentences:** 7 sentences (`85` tokens containing 6 `NaN` tags and 1 `UA` tag `प्रतिदिनम्/A`).
- **Token Count Increase (+78):** Caused by cleanly splitting 78 `PUNC` slash artifacts (`word/TAG,` and `भृत्याः।/NP`) into `[word, punctuation]`.
- **News Target Splits:** `news_adaptation_pool` (1,484 sents), `news_validation` (370 sents), and `news_test_locked` (791 sents) remain **100% unchanged**.

---

## 2. Leakage Verification
- `panchatantra_train` vs. `panchatantra_validation`: **0** sentence-text overlaps.
- `panchatantra_train` vs. `panchatantra_test`: **0** sentence-text overlaps.
- `panchatantra_validation` vs. `panchatantra_test`: 1 two-token heading (`'श्रीः ॥'`, `sid=916` in val vs. `sid=2` in test), which became identical after cleaning `॥/PUNC` → `॥`. Zero train leakage.
