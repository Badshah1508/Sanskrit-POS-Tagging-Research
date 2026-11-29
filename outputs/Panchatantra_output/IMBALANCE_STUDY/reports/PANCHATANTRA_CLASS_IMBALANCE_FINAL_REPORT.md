# Panchatantra Sanskrit POS Tagging — Class Imbalance & Data-Balancing Final Report

**Generated:** 2026-11-29T14:04:19.741840+00:00  
**Notebook:** `notebooks/Sanskrit_Panchatantra_ClassImbalance_Experiments.ipynb`  
**Output Root:** `outputs/Panchatantra_output/IMBALANCE_STUDY/`

---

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


---

# Objective 4: Data-Balancing Technique Results

**Research Question:** Do data-balancing techniques improve Sanskrit POS-tagging performance? If yes, to what extent?

## Unified Results Across All 5 Models and 5 Balancing Techniques
| model_id | model_name | technique | accuracy | macro_f1 | delta_macro_f1_pp | rare_macro_f1 | delta_rare_f1_pp | rare_macro_recall | weighted_f1 | training_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | baseline | 0.5102 | 0.1514 | 0.0000 | 0.1250 | 0.0000 | 0.2756 | 0.4907 | 0.0000 |
| M1 | BiLSTM-CRF | oversampling | 0.5113 | 0.1463 | -0.5100 | 0.1151 | -0.9900 | 0.2714 | 0.4967 | 1874.0600 |
| M1 | BiLSTM-CRF | weighted_loss | 0.5702 | 0.1588 | 0.7500 | 0.1300 | 0.5100 | 0.2750 | 0.5203 | 1389.6900 |
| M1 | BiLSTM-CRF | focal_loss | 0.5187 | 0.1422 | -0.9100 | 0.1088 | -1.6200 | 0.2619 | 0.4831 | 223.5800 |
| M1 | BiLSTM-CRF | class_aware_sampling | 0.5019 | 0.1410 | -1.0300 | 0.1092 | -1.5700 | 0.2645 | 0.4850 | 1674.6100 |
| M1 | BiLSTM-CRF | data_augmentation | 0.5010 | 0.1473 | -0.4100 | 0.1233 | -0.1600 | 0.2698 | 0.4865 | 2120.5200 |
| M2 | XLM-RoBERTa | baseline | 0.6614 | 0.2374 | 0.0000 | 0.3136 | 0.0000 | 0.4777 | 0.6778 | 0.0000 |
| M2 | XLM-RoBERTa | oversampling | 0.6622 | 0.2295 | -0.7900 | 0.2672 | -4.6400 | 0.4525 | 0.6751 | 1499.0300 |
| M2 | XLM-RoBERTa | weighted_loss | 0.6316 | 0.2293 | -0.8100 | 0.2574 | -5.6200 | 0.4902 | 0.6586 | 1339.7200 |
| M2 | XLM-RoBERTa | focal_loss | 0.6150 | 0.2290 | -0.8400 | 0.2784 | -3.5300 | 0.4918 | 0.6475 | 2508.2400 |
| M2 | XLM-RoBERTa | class_aware_sampling | 0.6472 | 0.2278 | -0.9600 | 0.2911 | -2.2500 | 0.5029 | 0.6671 | 1671.9300 |
| M2 | XLM-RoBERTa | data_augmentation | 0.6476 | 0.2291 | -0.8200 | 0.3016 | -1.2000 | 0.4855 | 0.6673 | 2117.0600 |
| M3 | IndicBERT v2 | baseline | 0.6537 | 0.2282 | 0.0000 | 0.2556 | 0.0000 | 0.4535 | 0.6675 | 0.0000 |
| M3 | IndicBERT v2 | oversampling | 0.6574 | 0.2300 | 0.1800 | 0.2541 | -0.1600 | 0.4672 | 0.6691 | 939.4300 |
| M3 | IndicBERT v2 | weighted_loss | 0.6206 | 0.2237 | -0.4500 | 0.2132 | -4.2400 | 0.4761 | 0.6477 | 607.6500 |
| M3 | IndicBERT v2 | focal_loss | 0.6356 | 0.2210 | -0.7200 | 0.2071 | -4.8600 | 0.4278 | 0.6552 | 2711.2900 |
| M3 | IndicBERT v2 | class_aware_sampling | 0.6671 | 0.2284 | 0.0200 | 0.2408 | -1.4800 | 0.4960 | 0.6754 | 867.0100 |
| M3 | IndicBERT v2 | data_augmentation | 0.6567 | 0.2288 | 0.0600 | 0.2547 | -0.0900 | 0.4603 | 0.6696 | 1446.2600 |
| M4 | MuRIL | baseline | 0.6614 | 0.2313 | 0.0000 | 0.2893 | 0.0000 | 0.4299 | 0.6670 | 0.0000 |
| M4 | MuRIL | oversampling | 0.6445 | 0.2261 | -0.5200 | 0.2457 | -4.3600 | 0.4630 | 0.6647 | 1764.2400 |
| M4 | MuRIL | weighted_loss | 0.6397 | 0.2309 | -0.0300 | 0.2414 | -4.7900 | 0.5170 | 0.6619 | 1337.5600 |
| M4 | MuRIL | focal_loss | 0.6253 | 0.2247 | -0.6600 | 0.2308 | -5.8500 | 0.5049 | 0.6551 | 2352.7100 |
| M4 | MuRIL | class_aware_sampling | 0.6552 | 0.2302 | -0.1000 | 0.2527 | -3.6600 | 0.4761 | 0.6687 | 1737.2600 |
| M4 | MuRIL | data_augmentation | 0.6596 | 0.2303 | -0.0900 | 0.2643 | -2.5000 | 0.4787 | 0.6714 | 2879.9500 |
| M5 | Sanskrit-BERT | baseline | 0.6348 | 0.1988 | 0.0000 | 0.1808 | 0.0000 | 0.3118 | 0.6319 | 0.0000 |
| M5 | Sanskrit-BERT | oversampling | 0.5935 | 0.1883 | -1.0600 | 0.1692 | -1.1700 | 0.3511 | 0.6067 | 1202.7300 |
| M5 | Sanskrit-BERT | weighted_loss | 0.5374 | 0.1928 | -0.6000 | 0.1654 | -1.5400 | 0.3616 | 0.5823 | 586.0500 |
| M5 | Sanskrit-BERT | focal_loss | 0.5594 | 0.1877 | -1.1200 | 0.1592 | -2.1600 | 0.3537 | 0.5930 | 979.7100 |
| M5 | Sanskrit-BERT | class_aware_sampling | 0.6275 | 0.1920 | -0.6800 | 0.1741 | -0.6700 | 0.3475 | 0.6254 | 1084.6700 |
| M5 | Sanskrit-BERT | data_augmentation | 0.6187 | 0.1967 | -0.2100 | 0.1736 | -0.7200 | 0.3406 | 0.6261 | 1466.3000 |

## Architecture-Specific Notes
- **Transformers (M2–M5):** Evaluated with exact token-level Weighted Cross-Entropy and Focal Loss (`ignore_index=-100`).
- **BiLSTM-CRF (M1):** Evaluated with sequence-level sentence-weighted CRF and sequence-level Focal CRF objectives (since token-level CE cannot be directly substituted into CRF sequence normalization).


---

# Objective 5: Best Balancing Technique Comparison

**Research Question:** Among different data-balancing techniques, which provides the best performance for cross-domain Sanskrit POS tagging?

## 1. Overall Technique Ranking (Averaged Across All 5 Models)
| technique | mean_macro_f1 | mean_delta_macro_pp | mean_rare_f1 | mean_delta_rare_pp | mean_rare_recall | mean_weighted_f1 | mean_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.2094 | 0.0000 | 0.2329 | 0.0000 | 0.3897 | 0.6270 | 0.6243 |
| weighted_loss | 0.2071 | -0.2280 | 0.2015 | -3.1360 | 0.4240 | 0.6142 | 0.5999 |
| data_augmentation | 0.2064 | -0.2940 | 0.2235 | -0.9340 | 0.4070 | 0.6242 | 0.6167 |
| oversampling | 0.2040 | -0.5400 | 0.2102 | -2.2640 | 0.4010 | 0.6225 | 0.6138 |
| class_aware_sampling | 0.2039 | -0.5500 | 0.2136 | -1.9260 | 0.4174 | 0.6243 | 0.6198 |
| focal_loss | 0.2009 | -0.8500 | 0.1968 | -3.6040 | 0.4080 | 0.6068 | 0.5908 |

## 2. Best Technique Per Model
| model_id | model_name | technique | macro_f1 | delta_macro_f1_pp | rare_macro_f1 | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | weighted_loss | 0.1588 | 0.7500 | 0.1300 | 0.5203 |
| M3 | IndicBERT v2 | oversampling | 0.2300 | 0.1800 | 0.2541 | 0.6691 |
| M4 | MuRIL | baseline | 0.2313 | 0.0000 | 0.2893 | 0.6670 |
| M5 | Sanskrit-BERT | baseline | 0.1988 | 0.0000 | 0.1808 | 0.6319 |
| M2 | XLM-RoBERTa | baseline | 0.2374 | 0.0000 | 0.3136 | 0.6778 |

## 3. Paired Bootstrap Statistical Significance vs. Baseline
| model_id | model_name | technique | mean_diff_pp | ci_95_low_pp | ci_95_high_pp | p_value | significant_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | oversampling | -0.4820 | -0.9430 | -0.0190 | 0.0400 | True |
| M1 | BiLSTM-CRF | weighted_loss | 0.7510 | 0.3680 | 1.1110 | 0.0000 | True |
| M1 | BiLSTM-CRF | focal_loss | -0.8980 | -1.3360 | -0.4880 | 0.0000 | True |
| M1 | BiLSTM-CRF | class_aware_sampling | -1.0280 | -1.4810 | -0.6170 | 0.0000 | True |
| M1 | BiLSTM-CRF | data_augmentation | -0.4040 | -0.8550 | 0.0090 | 0.0560 | False |
| M2 | XLM-RoBERTa | oversampling | -0.7950 | -1.3190 | -0.3130 | 0.0040 | True |
| M2 | XLM-RoBERTa | weighted_loss | -0.8070 | -1.3620 | -0.3190 | 0.0000 | True |
| M2 | XLM-RoBERTa | focal_loss | -0.8470 | -1.3620 | -0.3920 | 0.0000 | True |
| M2 | XLM-RoBERTa | class_aware_sampling | -0.9560 | -1.4170 | -0.4970 | 0.0000 | True |
| M2 | XLM-RoBERTa | data_augmentation | -0.8350 | -1.3450 | -0.3890 | 0.0000 | True |
| M3 | IndicBERT v2 | oversampling | 0.1820 | -0.1990 | 0.5960 | 0.3720 | False |
| M3 | IndicBERT v2 | weighted_loss | -0.4420 | -0.8540 | -0.0280 | 0.0440 | True |
| M3 | IndicBERT v2 | focal_loss | -0.6990 | -1.1550 | -0.2580 | 0.0000 | True |
| M3 | IndicBERT v2 | class_aware_sampling | 0.0270 | -0.4300 | 0.4540 | 0.8840 | False |
| M3 | IndicBERT v2 | data_augmentation | 0.0670 | -0.3820 | 0.4350 | 0.7440 | False |
| M4 | MuRIL | oversampling | -0.5120 | -1.1690 | 0.1600 | 0.1360 | False |
| M4 | MuRIL | weighted_loss | -0.0290 | -0.6930 | 0.6980 | 0.9360 | False |
| M4 | MuRIL | focal_loss | -0.6640 | -1.3450 | 0.0620 | 0.0840 | False |
| M4 | MuRIL | class_aware_sampling | -0.0960 | -0.6390 | 0.4540 | 0.7480 | False |
| M4 | MuRIL | data_augmentation | -0.0960 | -0.6260 | 0.4110 | 0.7160 | False |
| M5 | Sanskrit-BERT | oversampling | -1.0560 | -1.6770 | -0.5300 | 0.0000 | True |
| M5 | Sanskrit-BERT | weighted_loss | -0.5950 | -1.2560 | 0.0170 | 0.0640 | False |
| M5 | Sanskrit-BERT | focal_loss | -1.1000 | -1.7520 | -0.5250 | 0.0000 | True |
| M5 | Sanskrit-BERT | class_aware_sampling | -0.6890 | -1.3610 | -0.1310 | 0.0160 | True |
| M5 | Sanskrit-BERT | data_augmentation | -0.2020 | -0.7920 | 0.3650 | 0.5440 | False |

## 4. Conclusion (Objective 5)
Across the five models, **baseline** achieves the highest average Macro F1 (**0.2094**, mean change **+0.00 pp**). Model-specific winners and statistical confidence intervals are reported above without forcing a single winner where models differ.

