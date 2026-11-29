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
