# Linguistic & Technical Audit Report: Panchatantra-to-News POS Tag Mapping

**Audit Date:** December 1, 2026  
**Source Corpus:** `data/raw/Panchatantra_clean.csv` (43,653 tokens, 5,393 sentences, 28 non-null tags + 6 `NaN`)  
**Target Corpus:** `data/raw/News_Annotated.csv` (24,299 tokens, 24 `TARGET_TAGS`, 0 missing/invalid)

---

## A. Dataset & Split Integrity
- **Excluded Incomplete Sentences:** 7 sentences (6 `NaN` tags + 1 `UA` tag `प्रतिदिनम्/A`) were cleanly excluded; **5,386** mapped sentences (**43,568** tokens) remain.
- **Saved Splits Verified:** `panchatantra_train` (`3,928` sents / `30,594` tokens), `panchatantra_validation` (`763` sents / `6,550` tokens), `panchatantra_test` (`695` sents / `6,424` tokens) — 100% token-tag parity, zero duplicate-sentence leakage, mapping applied once before splitting.
- **Upstream Token Artifacts:** 113 tokens contain `/` (e.g., `मित्राणि/NP,` tagged `PUNC`).

---

## B. Critical Linguistic Mapping Findings

| Source Tag | Count | Current Mapping | Proposed Mapping | Issue Type | Linguistic Evidence |
|---|---:|---|---|---|---|
| **`KNV`** | 278 | `KNV` | **`NV`** | **Tag-name collision** | Panchatantra `KNV` = *Kṛdanta Nāma Viśeṣaṇam* (`परिभ्रमन्`, `सन्`, `कुर्वन्`, `मन्यमानः`). News `NV` explicitly includes participles like `कुर्वन्`, whereas News `KNV` is *Taddhitāntarūpam* (`भारतीयः`, `धार्मिकम्`). |
| **`AUP`** | 117 | `UP` | **`K`** | **Incorrect category** | Panchatantra `AUP` tokens are case-governing postpositions (`सह`=63, `प्रति`=25, `विना`=11, `समम्`=5), NOT standalone verbal prefixes (`UP`). News `K` (*Karmapravacanīyaḥ*) explicitly cites `प्रति`. |
| **`AVK`** | 876 | `AVN` | **`SAMB`** | **Over-generalization** | Clausal conjunctions (`च`, `तत्`, `ततः`, `अथ`, `यत्`, `यतः`, `यावत्`, `तावत्`) belong to `SAMB` (*Sambandhakaḥ / Saṃyojakam*), which was completely zeroed out (`0` tokens) in `panchatantra_train`. |
| **`APY`** | 541 | `AVN` | **`SAMB`** | **Over-generalization** | Word-coordinating conjunctions (`च`=532, `वा`=5) belong to `SAMB`. |

### Total Impact of the 4 Proposed Corrections
- **Tokens Affected:** **1,812** / 43,653 tokens (**4.15%**) across **1,439** sentences.
- **Target Distribution Shift:**
  - `NV`: +278 tokens (adds participial adjectives `KNV` to `NV`)
  - `KNV`: 278 → 0 (removes false taddhitānta labels)
  - `K`: 0 → 117 (restores governing particle `K` support!)
  - `UP`: 117 → 0 (removes false verbal-prefix labels)
  - `SAMB`: 0 → 1,417 (restores conjunction `SAMB` support!)
  - `AVN`: -1,417 tokens

---

## C. Experiment Impact Assessment (Objectives 1–5)
1. **Material Label Impact:** Because **1,812 tokens** (`4.15%`) across **1,445 sentences** change target class—including **restoring 2 target tags (`K` and `SAMB`) from 0 to 117 and 1,417 training tokens** and fixing the `KNV → NV` collision—the current Panchatantra-to-News results are **materially affected** on those specific tags (`KNV`, `NV`, `K`, `UP`, `SAMB`, `AVN`).
2. **Recommendation:** Present these 4 evidence-backed corrections for approval, then rebuild the Panchatantra processed splits and rerun affected models/stages cleanly without overwriting the pre-correction archive.
