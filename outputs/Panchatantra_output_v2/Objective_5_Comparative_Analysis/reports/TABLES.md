# Objective 5 (v2): Comparative Analysis & Statistical Significance — Summary Tables

## Table 5.1: Overall Technique Ranking

| technique | mean_macro_f1 | mean_delta_macro_pp | mean_rare_f1 | mean_rare_recall | mean_weighted_f1 | mean_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| class_aware_sampling | 0.1903 | 0.1580 | 0.1883 | 0.3142 | 0.6034 | 0.5852 |
| oversampling | 0.1903 | 0.1580 | 0.1945 | 0.3236 | 0.6072 | 0.5969 |
| weighted_loss | 0.1897 | 0.1000 | 0.2023 | 0.5449 | 0.6001 | 0.5877 |
| baseline | 0.1887 | 0.0000 | 0.1836 | 0.2937 | 0.6077 | 0.5984 |
| data_augmentation | 0.1870 | -0.1760 | 0.1810 | 0.2134 | 0.5911 | 0.5700 |
| focal_loss | 0.1864 | -0.2280 | 0.1943 | 0.6283 | 0.5878 | 0.5702 |

## Table 5.2: Unified Model × Technique Comparison

| model_id | model_name | technique | accuracy | macro_f1 | delta_macro_f1_pp | rare_macro_f1 | rare_macro_recall | medium_macro_f1 | frequent_macro_f1 | weighted_f1 | train_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | baseline | 0.5239 | 0.1352 | 0.0000 | 0.0635 | 0.5197 | 0.0000 | 0.3896 | 0.4864 | 0.0000 |
| M2 | XLM-RoBERTa | baseline | 0.6230 | 0.2144 | 0.0000 | 0.2718 | 0.3071 | 0.1174 | 0.5311 | 0.6501 | 0.0000 |
| M3 | IndicBERT v2 | baseline | 0.6278 | 0.2119 | 0.0000 | 0.2406 | 0.3031 | 0.1336 | 0.5254 | 0.6508 | 0.0000 |
| M4 | MuRIL | baseline | 0.6241 | 0.2084 | 0.0000 | 0.2008 | 0.1969 | 0.0928 | 0.5403 | 0.6467 | 0.0000 |
| M5 | Sanskrit-BERT | baseline | 0.5931 | 0.1737 | 0.0000 | 0.1412 | 0.1417 | 0.0318 | 0.4739 | 0.6047 | 0.0000 |
| M1 | BiLSTM-CRF | oversampling | 0.5190 | 0.1377 | 0.2600 | 0.0702 | 0.5236 | 0.0000 | 0.3956 | 0.4852 | 167.2200 |
| M2 | XLM-RoBERTa | oversampling | 0.6259 | 0.2129 | -0.1400 | 0.3003 | 0.3819 | 0.1014 | 0.5257 | 0.6485 | 425.3100 |
| M3 | IndicBERT v2 | oversampling | 0.6200 | 0.2126 | 0.0700 | 0.2462 | 0.3189 | 0.1353 | 0.5254 | 0.6492 | 437.4300 |
| M4 | MuRIL | oversampling | 0.6177 | 0.2112 | 0.2800 | 0.2364 | 0.2913 | 0.1216 | 0.5290 | 0.6438 | 620.2900 |
| M5 | Sanskrit-BERT | oversampling | 0.6021 | 0.1769 | 0.3200 | 0.1193 | 0.1024 | 0.0192 | 0.4936 | 0.6092 | 568.7500 |
| M1 | BiLSTM-CRF | weighted_loss | 0.5685 | 0.1397 | 0.4500 | 0.0692 | 0.5236 | 0.0000 | 0.4018 | 0.5044 | 124.5900 |
| M2 | XLM-RoBERTa | weighted_loss | 0.6062 | 0.2147 | 0.0300 | 0.3053 | 0.8858 | 0.1094 | 0.5267 | 0.6375 | 509.5600 |
| M3 | IndicBERT v2 | weighted_loss | 0.6102 | 0.2092 | -0.2700 | 0.2139 | 0.2913 | 0.1357 | 0.5233 | 0.6426 | 1355.8800 |
| M4 | MuRIL | weighted_loss | 0.5960 | 0.2122 | 0.3800 | 0.2665 | 0.3661 | 0.1356 | 0.5192 | 0.6317 | 1336.1800 |
| M5 | Sanskrit-BERT | weighted_loss | 0.5573 | 0.1729 | -0.0900 | 0.1568 | 0.6575 | 0.0445 | 0.4627 | 0.5841 | 1048.1000 |
| M1 | BiLSTM-CRF | focal_loss | 0.5505 | 0.1331 | -0.2100 | 0.0557 | 0.5157 | 0.0000 | 0.3853 | 0.4838 | 610.5500 |
| M2 | XLM-RoBERTa | focal_loss | 0.5968 | 0.2124 | -0.1900 | 0.3132 | 0.8740 | 0.1070 | 0.5189 | 0.6314 | 1393.4200 |
| M3 | IndicBERT v2 | focal_loss | 0.6050 | 0.2023 | -0.9600 | 0.1734 | 0.2362 | 0.1204 | 0.5183 | 0.6374 | 1410.6000 |
| M4 | MuRIL | focal_loss | 0.6001 | 0.2104 | 0.2000 | 0.2793 | 0.8858 | 0.1093 | 0.5205 | 0.6334 | 1378.1000 |
| M5 | Sanskrit-BERT | focal_loss | 0.4985 | 0.1739 | 0.0200 | 0.1499 | 0.6299 | 0.0632 | 0.4605 | 0.5530 | 758.0300 |
| M1 | BiLSTM-CRF | class_aware_sampling | 0.4907 | 0.1401 | 0.5000 | 0.0708 | 0.5236 | 0.0075 | 0.3999 | 0.4805 | 821.4400 |
| M2 | XLM-RoBERTa | class_aware_sampling | 0.6292 | 0.2131 | -0.1300 | 0.2755 | 0.2874 | 0.1056 | 0.5308 | 0.6523 | 1328.2900 |
| M3 | IndicBERT v2 | class_aware_sampling | 0.6196 | 0.2103 | -0.1600 | 0.2308 | 0.3189 | 0.1249 | 0.5263 | 0.6472 | 895.9700 |
| M4 | MuRIL | class_aware_sampling | 0.6131 | 0.2136 | 0.5200 | 0.2404 | 0.3189 | 0.1336 | 0.5306 | 0.6430 | 1419.0500 |
| M5 | Sanskrit-BERT | class_aware_sampling | 0.5735 | 0.1743 | 0.0600 | 0.1240 | 0.1220 | 0.0240 | 0.4830 | 0.5940 | 1266.1800 |
| M1 | BiLSTM-CRF | data_augmentation | 0.4013 | 0.1291 | -0.6000 | 0.0294 | 0.0157 | 0.0000 | 0.3800 | 0.4180 | 820.7100 |
| M2 | XLM-RoBERTa | data_augmentation | 0.6303 | 0.2143 | -0.0100 | 0.2881 | 0.3425 | 0.1126 | 0.5286 | 0.6523 | 1352.1500 |
| M3 | IndicBERT v2 | data_augmentation | 0.6146 | 0.2079 | -0.4000 | 0.2351 | 0.3268 | 0.1242 | 0.5185 | 0.6431 | 1217.1800 |
| M4 | MuRIL | data_augmentation | 0.6193 | 0.2107 | 0.2200 | 0.2238 | 0.2520 | 0.1080 | 0.5356 | 0.6436 | 1319.3600 |
| M5 | Sanskrit-BERT | data_augmentation | 0.5844 | 0.1728 | -0.0900 | 0.1284 | 0.1299 | 0.0248 | 0.4771 | 0.5987 | 854.6600 |

## Table 5.3: Paired Sentence-Level Bootstrap (n = 1,000)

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
