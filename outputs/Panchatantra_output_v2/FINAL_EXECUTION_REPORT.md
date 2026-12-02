# Final Execution Report — Panchatantra v2 (All 5 Objectives)

**Generated:** 2026-12-01T21:55:42.628918+00:00

# Objective 1 (v2): Panchatantra In-Domain POS Tagging

| model_id | model_name | accuracy | macro_f1 | weighted_f1 | train_time_sec |
| --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | 0.8209 | 0.4370 | 0.8101 | 67.8600 |
| M2 | XLM-RoBERTa | 0.8919 | 0.5038 | 0.8914 | 308.7000 |
| M3 | IndicBERT v2 | 0.9075 | 0.5130 | 0.9060 | 427.6800 |
| M4 | MuRIL | 0.8980 | 0.4634 | 0.8930 | 545.8800 |
| M5 | Sanskrit-BERT | 0.8806 | 0.4938 | 0.8793 | 439.6200 |

---
# Objective 2 (v2): Cross-Domain Zero-Shot & Few-Shot Adaptation

## Zero-Shot
| model_id | model_name | in_domain_macro_f1 | macro_f1 | abs_drop_pp | rel_drop_pct | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | 0.4370 | 0.1352 | 30.1900 | 69.0700 | 0.5239 |
| M2 | XLM-RoBERTa | 0.5038 | 0.2144 | 28.9500 | 57.4500 | 0.6230 |
| M3 | IndicBERT v2 | 0.5130 | 0.2119 | 30.1100 | 58.7000 | 0.6278 |
| M4 | MuRIL | 0.4634 | 0.2084 | 25.4900 | 55.0200 | 0.6241 |
| M5 | Sanskrit-BERT | 0.4938 | 0.1737 | 32.0100 | 64.8200 | 0.5931 |

## Few-Shot (Mean ± Std)
| model_id | model_name | budget | macro_f1_mean | macro_f1_std | accuracy_mean | weighted_f1_mean | improvement_pp_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | 0 | 0.1352 | 0.0000 | 0.5239 | 0.4864 | 0.0000 |
| M1 | BiLSTM-CRF | 50 | 0.1550 | 0.0017 | 0.5769 | 0.5410 | 1.9800 |
| M1 | BiLSTM-CRF | 100 | 0.1630 | 0.0021 | 0.6113 | 0.5637 | 2.7767 |
| M1 | BiLSTM-CRF | 200 | 0.1679 | 0.0002 | 0.6274 | 0.5742 | 3.2733 |
| M1 | BiLSTM-CRF | 500 | 0.1686 | 0.0009 | 0.6515 | 0.5921 | 3.3400 |
| M1 | BiLSTM-CRF | 1000 | 0.1847 | 0.0135 | 0.6576 | 0.5989 | 4.9500 |
| M2 | XLM-RoBERTa | 0 | 0.2144 | 0.0000 | 0.6230 | 0.6501 | 0.0000 |
| M2 | XLM-RoBERTa | 50 | 0.2425 | 0.0016 | 0.7159 | 0.7079 | 2.8200 |
| M2 | XLM-RoBERTa | 100 | 0.2538 | 0.0010 | 0.7325 | 0.7227 | 3.9467 |
| M2 | XLM-RoBERTa | 200 | 0.2726 | 0.0168 | 0.7547 | 0.7461 | 5.8300 |
| M2 | XLM-RoBERTa | 500 | 0.2998 | 0.0013 | 0.7735 | 0.7691 | 8.5400 |
| M2 | XLM-RoBERTa | 1000 | 0.3031 | 0.0007 | 0.7781 | 0.7741 | 8.8700 |
| M3 | IndicBERT v2 | 0 | 0.2119 | 0.0000 | 0.6278 | 0.6508 | 0.0000 |
| M3 | IndicBERT v2 | 50 | 0.2228 | 0.0036 | 0.6791 | 0.6773 | 1.0900 |
| M3 | IndicBERT v2 | 100 | 0.2343 | 0.0046 | 0.7081 | 0.6993 | 2.2367 |
| M3 | IndicBERT v2 | 200 | 0.2500 | 0.0138 | 0.7329 | 0.7223 | 3.8100 |
| M3 | IndicBERT v2 | 500 | 0.2897 | 0.0020 | 0.7664 | 0.7612 | 7.7767 |
| M3 | IndicBERT v2 | 1000 | 0.3001 | 0.0064 | 0.7777 | 0.7725 | 8.8200 |
| M4 | MuRIL | 0 | 0.2084 | 0.0000 | 0.6241 | 0.6467 | 0.0000 |
| M4 | MuRIL | 50 | 0.2061 | 0.0029 | 0.6387 | 0.6518 | -0.2367 |
| M4 | MuRIL | 100 | 0.2047 | 0.0073 | 0.7205 | 0.6847 | -0.3700 |
| M4 | MuRIL | 200 | 0.2034 | 0.0142 | 0.7366 | 0.6946 | -0.5100 |
| M4 | MuRIL | 500 | 0.2315 | 0.0112 | 0.7520 | 0.7261 | 2.3100 |
| M4 | MuRIL | 1000 | 0.2824 | 0.0039 | 0.7772 | 0.7646 | 7.3933 |
| M5 | Sanskrit-BERT | 0 | 0.1737 | 0.0000 | 0.5931 | 0.6047 | 0.0000 |
| M5 | Sanskrit-BERT | 50 | 0.1993 | 0.0026 | 0.6602 | 0.6504 | 2.5633 |
| M5 | Sanskrit-BERT | 100 | 0.2107 | 0.0053 | 0.6893 | 0.6745 | 3.6933 |
| M5 | Sanskrit-BERT | 200 | 0.2326 | 0.0095 | 0.7106 | 0.6979 | 5.8867 |
| M5 | Sanskrit-BERT | 500 | 0.2772 | 0.0154 | 0.7404 | 0.7323 | 10.3467 |
| M5 | Sanskrit-BERT | 1000 | 0.3066 | 0.0060 | 0.7532 | 0.7487 | 13.2867 |

---
# Objective 3 (v2): Class Imbalance Analysis

## Controlled Imbalance (News Locked Test)
| model_id | model_name | condition | accuracy | macro_f1 | rare_macro_f1 | rare_macro_recall | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | natural | 0.5239 | 0.1352 | 0.0635 | 0.5197 | 0.4864 |
| M1 | BiLSTM-CRF | mild_balanced_sub | 0.3719 | 0.1195 | 0.0557 | 0.5157 | 0.3942 |
| M1 | BiLSTM-CRF | moderate_balanced_sub | 0.3661 | 0.1198 | 0.0169 | 0.0315 | 0.4116 |
| M1 | BiLSTM-CRF | severe_imbalance | 0.5608 | 0.1296 | 0.0076 | 0.0039 | 0.4902 |
| M2 | XLM-RoBERTa | natural | 0.6230 | 0.2144 | 0.2718 | 0.3071 | 0.6501 |
| M2 | XLM-RoBERTa | mild_balanced_sub | 0.6281 | 0.2110 | 0.2902 | 0.3268 | 0.6478 |
| M2 | XLM-RoBERTa | moderate_balanced_sub | 0.6148 | 0.2166 | 0.3297 | 0.8661 | 0.6442 |
| M2 | XLM-RoBERTa | severe_imbalance | 0.6363 | 0.2159 | 0.2769 | 0.2638 | 0.6576 |

---
# Objective 4 (v2): Data-Balancing Techniques

| model_id | model_name | technique | accuracy | macro_f1 | delta_macro_f1_pp | rare_macro_f1 | rare_macro_recall | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | baseline | 0.5239 | 0.1352 | 0.0000 | 0.0635 | 0.5197 | 0.4864 |
| M2 | XLM-RoBERTa | baseline | 0.6230 | 0.2144 | 0.0000 | 0.2718 | 0.3071 | 0.6501 |
| M3 | IndicBERT v2 | baseline | 0.6278 | 0.2119 | 0.0000 | 0.2406 | 0.3031 | 0.6508 |
| M4 | MuRIL | baseline | 0.6241 | 0.2084 | 0.0000 | 0.2008 | 0.1969 | 0.6467 |
| M5 | Sanskrit-BERT | baseline | 0.5931 | 0.1737 | 0.0000 | 0.1412 | 0.1417 | 0.6047 |
| M1 | BiLSTM-CRF | oversampling | 0.5190 | 0.1377 | 0.2600 | 0.0702 | 0.5236 | 0.4852 |
| M2 | XLM-RoBERTa | oversampling | 0.6259 | 0.2129 | -0.1400 | 0.3003 | 0.3819 | 0.6485 |
| M3 | IndicBERT v2 | oversampling | 0.6200 | 0.2126 | 0.0700 | 0.2462 | 0.3189 | 0.6492 |
| M4 | MuRIL | oversampling | 0.6177 | 0.2112 | 0.2800 | 0.2364 | 0.2913 | 0.6438 |
| M5 | Sanskrit-BERT | oversampling | 0.6021 | 0.1769 | 0.3200 | 0.1193 | 0.1024 | 0.6092 |
| M1 | BiLSTM-CRF | weighted_loss | 0.5685 | 0.1397 | 0.4500 | 0.0692 | 0.5236 | 0.5044 |
| M2 | XLM-RoBERTa | weighted_loss | 0.6062 | 0.2147 | 0.0300 | 0.3053 | 0.8858 | 0.6375 |
| M3 | IndicBERT v2 | weighted_loss | 0.6102 | 0.2092 | -0.2700 | 0.2139 | 0.2913 | 0.6426 |
| M4 | MuRIL | weighted_loss | 0.5960 | 0.2122 | 0.3800 | 0.2665 | 0.3661 | 0.6317 |
| M5 | Sanskrit-BERT | weighted_loss | 0.5573 | 0.1729 | -0.0900 | 0.1568 | 0.6575 | 0.5841 |
| M1 | BiLSTM-CRF | focal_loss | 0.5505 | 0.1331 | -0.2100 | 0.0557 | 0.5157 | 0.4838 |
| M2 | XLM-RoBERTa | focal_loss | 0.5968 | 0.2124 | -0.1900 | 0.3132 | 0.8740 | 0.6314 |
| M3 | IndicBERT v2 | focal_loss | 0.6050 | 0.2023 | -0.9600 | 0.1734 | 0.2362 | 0.6374 |
| M4 | MuRIL | focal_loss | 0.6001 | 0.2104 | 0.2000 | 0.2793 | 0.8858 | 0.6334 |
| M5 | Sanskrit-BERT | focal_loss | 0.4985 | 0.1739 | 0.0200 | 0.1499 | 0.6299 | 0.5530 |
| M1 | BiLSTM-CRF | class_aware_sampling | 0.4907 | 0.1401 | 0.5000 | 0.0708 | 0.5236 | 0.4805 |
| M2 | XLM-RoBERTa | class_aware_sampling | 0.6292 | 0.2131 | -0.1300 | 0.2755 | 0.2874 | 0.6523 |
| M3 | IndicBERT v2 | class_aware_sampling | 0.6196 | 0.2103 | -0.1600 | 0.2308 | 0.3189 | 0.6472 |
| M4 | MuRIL | class_aware_sampling | 0.6131 | 0.2136 | 0.5200 | 0.2404 | 0.3189 | 0.6430 |
| M5 | Sanskrit-BERT | class_aware_sampling | 0.5735 | 0.1743 | 0.0600 | 0.1240 | 0.1220 | 0.5940 |
| M1 | BiLSTM-CRF | data_augmentation | 0.4013 | 0.1291 | -0.6000 | 0.0294 | 0.0157 | 0.4180 |
| M2 | XLM-RoBERTa | data_augmentation | 0.6303 | 0.2143 | -0.0100 | 0.2881 | 0.3425 | 0.6523 |
| M3 | IndicBERT v2 | data_augmentation | 0.6146 | 0.2079 | -0.4000 | 0.2351 | 0.3268 | 0.6431 |
| M4 | MuRIL | data_augmentation | 0.6193 | 0.2107 | 0.2200 | 0.2238 | 0.2520 | 0.6436 |
| M5 | Sanskrit-BERT | data_augmentation | 0.5844 | 0.1728 | -0.0900 | 0.1284 | 0.1299 | 0.5987 |

---
# Objective 5 (v2): Comparative Analysis & Statistical Significance

## Technique Ranking
| technique | mean_macro_f1 | mean_delta_macro_pp | mean_rare_f1 | mean_rare_recall | mean_weighted_f1 | mean_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| class_aware_sampling | 0.1903 | 0.1580 | 0.1883 | 0.3142 | 0.6034 | 0.5852 |
| oversampling | 0.1903 | 0.1580 | 0.1945 | 0.3236 | 0.6072 | 0.5969 |
| weighted_loss | 0.1897 | 0.1000 | 0.2023 | 0.5449 | 0.6001 | 0.5877 |
| baseline | 0.1887 | 0.0000 | 0.1836 | 0.2937 | 0.6077 | 0.5984 |
| data_augmentation | 0.1870 | -0.1760 | 0.1810 | 0.2134 | 0.5911 | 0.5700 |
| focal_loss | 0.1864 | -0.2280 | 0.1943 | 0.6283 | 0.5878 | 0.5702 |

## Paired Bootstrap (1,000 resamples)
| model_id | model_name | technique | mean_diff_pp | ci_95_low_pp | ci_95_high_pp | p_value_display | significant_0_05 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | oversampling | 0.2450 | -0.1780 | 0.6570 | 0.2520 | False |
| M1 | BiLSTM-CRF | weighted_loss | 0.4460 | 0.0950 | 0.7910 | 0.0100 | True |
| M1 | BiLSTM-CRF | focal_loss | -0.2150 | -0.6540 | 0.2010 | 0.3160 | False |
| M1 | BiLSTM-CRF | class_aware_sampling | 0.4930 | 0.0660 | 0.9220 | 0.0260 | True |
| M1 | BiLSTM-CRF | data_augmentation | -0.6020 | -1.2560 | -0.0450 | 0.0260 | True |
| M2 | XLM-RoBERTa | oversampling | -0.1410 | -0.5050 | 0.2220 | 0.4460 | False |
| M2 | XLM-RoBERTa | weighted_loss | 0.0320 | -0.4420 | 0.5340 | 0.9060 | False |
| M2 | XLM-RoBERTa | focal_loss | -0.1870 | -0.6710 | 0.3430 | 0.4660 | False |
| M2 | XLM-RoBERTa | class_aware_sampling | -0.1340 | -0.5010 | 0.2200 | 0.4720 | False |
| M2 | XLM-RoBERTa | data_augmentation | -0.0130 | -0.3690 | 0.3200 | 0.9320 | False |
| M3 | IndicBERT v2 | oversampling | 0.0730 | -0.2970 | 0.4130 | 0.6700 | False |
| M3 | IndicBERT v2 | weighted_loss | -0.2700 | -0.6230 | 0.0660 | 0.1120 | False |
| M3 | IndicBERT v2 | focal_loss | -0.9560 | -1.3920 | -0.5410 | < 0.001 | True |
| M3 | IndicBERT v2 | class_aware_sampling | -0.1570 | -0.4600 | 0.1200 | 0.3120 | False |
| M3 | IndicBERT v2 | data_augmentation | -0.3930 | -0.7400 | -0.0810 | 0.0100 | True |
| M4 | MuRIL | oversampling | 0.2720 | -0.2100 | 0.7310 | 0.2540 | False |
| M4 | MuRIL | weighted_loss | 0.3640 | -0.1310 | 0.8370 | 0.1320 | False |
| M4 | MuRIL | focal_loss | 0.1950 | -0.3280 | 0.8040 | 0.5120 | False |
| M4 | MuRIL | class_aware_sampling | 0.5080 | 0.0430 | 0.9910 | 0.0260 | True |
| M4 | MuRIL | data_augmentation | 0.2210 | -0.0780 | 0.5650 | 0.1700 | False |
| M5 | Sanskrit-BERT | oversampling | 0.3150 | -0.0340 | 0.6400 | 0.0740 | False |
| M5 | Sanskrit-BERT | weighted_loss | -0.0830 | -0.5690 | 0.4690 | 0.7220 | False |
| M5 | Sanskrit-BERT | focal_loss | 0.0230 | -0.4470 | 0.5070 | 0.9520 | False |
| M5 | Sanskrit-BERT | class_aware_sampling | 0.0630 | -0.2620 | 0.3980 | 0.7100 | False |
| M5 | Sanskrit-BERT | data_augmentation | -0.0790 | -0.3990 | 0.2460 | 0.6480 | False |

