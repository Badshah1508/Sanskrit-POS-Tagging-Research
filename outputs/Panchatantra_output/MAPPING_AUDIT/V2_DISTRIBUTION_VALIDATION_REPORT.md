# v2 Distribution & Linguistic Boundary Validation Report

## 1. Complete 24-Tag Comparison (Actual v1 vs. v2 Training CSVs)
| Tag | v1 Train | v2 Train | Delta | v2 Train % | v2 Val | v2 Test |
|---|---:|---:|---:|---:|---:|---:|
| N | 6800 | 6832 | +32 | 22.289% | 1447 | 1437 |
| NS | 494 | 495 | +1 | 1.615% | 121 | 112 |
| NV | 2492 | 2684 | +192 | 8.756% | 577 | 562 |
| KNV | 183 | 0 | -183 | 0.000% | 0 | 1 |
| SN | 3436 | 3457 | +21 | 11.278% | 758 | 745 |
| SNV | 283 | 286 | +3 | 0.933% | 49 | 57 |
| SNS | 0 | 0 | +0 | 0.000% | 0 | 0 |
| SAM | 0 | 0 | +0 | 0.000% | 0 | 0 |
| SAMY | 0 | 0 | +0 | 0.000% | 0 | 0 |
| SAMP | 0 | 0 | +0 | 0.000% | 0 | 0 |
| KP | 2716 | 2721 | +5 | 8.877% | 582 | 553 |
| UP | 85 | 0 | -85 | 0.000% | 0 | 0 |
| AVN | 5362 | 3236 | -2126 | 10.557% | 707 | 715 |
| AVP | 288 | 800 | +512 | 2.610% | 163 | 167 |
| AVUP | 0 | 0 | +0 | 0.000% | 0 | 1 |
| SAMB | 0 | 1585 | +1585 | 5.171% | 360 | 350 |
| AVU | 195 | 196 | +1 | 0.639% | 56 | 49 |
| K | 0 | 96 | +96 | 0.313% | 24 | 20 |
| AKV | 0 | 0 | +0 | 0.000% | 0 | 0 |
| AB | 0 | 0 | +0 | 0.000% | 0 | 0 |
| AVC | 106 | 106 | +0 | 0.346% | 26 | 17 |
| DVI | 62 | 62 | +0 | 0.202% | 12 | 11 |
| A | 1380 | 1384 | +4 | 4.515% | 317 | 314 |
| PU | 6712 | 6712 | +0 | 21.897% | 1364 | 1320 |
| **TOTAL** | **30594** | **30652** | **+58** | **100.000%** | **6563** | **6431** |

## 2. Token Accounting Equation
`43,653 raw tokens − 85 excluded tokens (7 incomplete sentences) + 78 reconstructed punctuation splits = 43,646 mapped tokens`
- Verified across v2 splits: `30652 + 6563 + 6431 = 43646` tokens.

## 3. Source `NV` Semantics Audit
- Panchatantra `NV` (1,958 tokens: `महान्`, `महती`, `मूर्खः`, `प्रभूतम्`, `विदुषे`) denotes **Nāma Viśeṣaṇam (descriptive adjectives)**, which matches News target **`A`** (*Viśeṣaṇam*), whereas News target **`NV`** denotes *Kṛdantarūpam* (verbal nouns/participles). Mapping `Panchatantra NV → News A` is 100% linguistically consistent.

## 4. `AVK` Boundary Rules Audit
- `ततः` sentence-initial (`word_number == 1`): **64** tokens → `SAMB` (narrative clausal connector).
- `ततः` non-initial (`word_number > 1`): **9** tokens → `AVP` (ablative/temporal adverb, e.g. `ततः प्रभृति`).
- `तावत्`/`तावद्` correlative with `यावत्` in same sentence: **34** tokens → `SAMB`.
- `तावत्`/`तावद्` standalone (no `यावत्` in sentence): **6** tokens → `AVP` (adverbial "meanwhile/first").

## 5. Final Integrity Checks
- **token_tag_parity_100pct**: `PASS`
- **valid_24_target_tags_100pct**: `PASS`
- **zero_sentence_id_overlap**: `PASS`
- **zero_normalized_text_overlap**: `PASS`
- **v2_train_token_sum_30652**: `PASS`
- **token_accounting_43646**: `PASS`
- **news_splits_unchanged**: `PASS`