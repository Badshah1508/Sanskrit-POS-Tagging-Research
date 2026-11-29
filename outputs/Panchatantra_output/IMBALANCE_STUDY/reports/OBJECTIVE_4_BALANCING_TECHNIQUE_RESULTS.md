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
