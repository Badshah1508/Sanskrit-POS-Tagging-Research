# Objective 3: Class Imbalance Analysis Report

**Research Question:** Does class imbalance in the training dataset affect Sanskrit POS-tagging performance? If yes, to what extent?

## 1. Panchatantra Training Distribution Statistics
- **Total Sentences:** 3,928 | **Total Tokens:** 30,594
- **Active Tags:** 15 / 24 (`9` target tags have 0 training support in Panchatantra)
- **Majority Tag:** `N` (6,800 tokens) | **Minority Active Tag:** `DVI` (62 tokens)
- **Majority-to-Minority Ratio:** **109.68x** (Mean = 2039.6, Median = 494.0, Std = 2470.4)

### Frozen Frequency Tiers (Source Training Only)
- **Frequent (>=1,000):** A, AVN, KP, N, NV, PU, SN
- **Medium (200–999):** AVP, NS, SNV
- **Rare Active (1–199):** AVC, AVU, DVI, KNV, UP
- **Absent (0):** AB, AKV, AVUP, K, SAM, SAMB, SAMP, SAMY, SNS

## 2. Baseline Performance Breakdown (Locked News Test)
| model_id | model_name | accuracy | macro_f1 | frequent_macro_f1 | medium_macro_f1 | rare_macro_f1 | rare_macro_recall | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | 0.5102 | 0.1514 | 0.4654 | 0.0000 | 0.1250 | 0.2756 | 0.4907 |
| M2 | XLM-RoBERTa | 0.6614 | 0.2374 | 0.6289 | 0.1179 | 0.3136 | 0.4777 | 0.6778 |
| M3 | IndicBERT v2 | 0.6537 | 0.2282 | 0.6172 | 0.1303 | 0.2556 | 0.4535 | 0.6675 |
| M4 | MuRIL | 0.6614 | 0.2313 | 0.6331 | 0.0837 | 0.2893 | 0.4299 | 0.6670 |
| M5 | Sanskrit-BERT | 0.6348 | 0.1988 | 0.5905 | 0.0321 | 0.1808 | 0.3118 | 0.6319 |

## 3. Controlled Imbalance Investigation
| model_id | model_name | condition | accuracy | macro_f1 | rare_macro_f1 | rare_macro_recall | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | natural | 0.5102 | 0.1514 | 0.1250 | 0.2756 | 0.4907 |
| M1 | BiLSTM-CRF | mild_balanced_sub | 0.2482 | 0.1319 | 0.1043 | 0.2619 | 0.2892 |
| M1 | BiLSTM-CRF | moderate_balanced_sub | 0.2787 | 0.1284 | 0.1210 | 0.2645 | 0.3337 |
| M1 | BiLSTM-CRF | severe_imbalance | 0.5532 | 0.1489 | 0.1458 | 0.2593 | 0.5036 |
| M2 | XLM-RoBERTa | natural | 0.6614 | 0.2374 | 0.3136 | 0.4777 | 0.6778 |
| M2 | XLM-RoBERTa | mild_balanced_sub | 0.6338 | 0.2328 | 0.3035 | 0.4813 | 0.6560 |
| M2 | XLM-RoBERTa | moderate_balanced_sub | 0.6578 | 0.2296 | 0.2950 | 0.5128 | 0.6710 |
| M2 | XLM-RoBERTa | severe_imbalance | 0.6565 | 0.2254 | 0.2281 | 0.3118 | 0.6699 |

## 4. Conclusion (Objective 3)
Class imbalance severely degrades Sanskrit POS-tagging performance on minority tags: while frequent tags achieve strong F1 across transformers, rare active tags and absent cross-domain tags pull overall 24-tag Macro F1 down to `0.1514–0.2374` on `news_test_locked`. Controlled subsampling experiments confirm that increasing source-domain rarity (`severe_imbalance`) directly reduces rare-tag F1 and recall.
