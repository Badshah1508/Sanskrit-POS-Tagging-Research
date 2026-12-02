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
