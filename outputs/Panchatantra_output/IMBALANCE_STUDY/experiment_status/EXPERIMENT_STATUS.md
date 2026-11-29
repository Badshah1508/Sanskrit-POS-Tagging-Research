# Class Imbalance & Data-Balancing Experiment Status

**Updated:** 2026-11-29T13:59:12.615503+00:00

| Model | Technique | Status | Accuracy | Macro F1 | Rare F1 | Rare Recall | Weighted F1 |
|---|---|---|---:|---:|---:|---:|---:|
| BiLSTM-CRF | baseline | COMPLETED | 0.5102 | 0.1514 | 0.1250 | 0.2756 | 0.4907 |
| XLM-RoBERTa | baseline | COMPLETED | 0.6614 | 0.2374 | 0.3136 | 0.4777 | 0.6778 |
| IndicBERT v2 | baseline | COMPLETED | 0.6537 | 0.2282 | 0.2556 | 0.4535 | 0.6675 |
| MuRIL | baseline | COMPLETED | 0.6614 | 0.2313 | 0.2893 | 0.4299 | 0.6670 |
| Sanskrit-BERT | baseline | COMPLETED | 0.6348 | 0.1988 | 0.1808 | 0.3118 | 0.6319 |
| BiLSTM-CRF | oversampling | COMPLETED | 0.5113 | 0.1463 | 0.1151 | 0.2714 | 0.4967 |
| XLM-RoBERTa | oversampling | COMPLETED | 0.6622 | 0.2295 | 0.2672 | 0.4525 | 0.6751 |
| IndicBERT v2 | oversampling | COMPLETED | 0.6574 | 0.2300 | 0.2541 | 0.4672 | 0.6691 |
| MuRIL | oversampling | COMPLETED | 0.6445 | 0.2261 | 0.2457 | 0.4630 | 0.6647 |
| Sanskrit-BERT | oversampling | COMPLETED | 0.5935 | 0.1883 | 0.1692 | 0.3511 | 0.6067 |
| BiLSTM-CRF | weighted_loss | COMPLETED | 0.5702 | 0.1588 | 0.1300 | 0.2750 | 0.5203 |
| XLM-RoBERTa | weighted_loss | COMPLETED | 0.6316 | 0.2293 | 0.2574 | 0.4902 | 0.6586 |
| IndicBERT v2 | weighted_loss | COMPLETED | 0.6206 | 0.2237 | 0.2132 | 0.4761 | 0.6477 |
| MuRIL | weighted_loss | COMPLETED | 0.6397 | 0.2309 | 0.2414 | 0.5170 | 0.6619 |
| Sanskrit-BERT | weighted_loss | COMPLETED | 0.5374 | 0.1928 | 0.1654 | 0.3616 | 0.5823 |
| BiLSTM-CRF | focal_loss | COMPLETED | 0.5187 | 0.1422 | 0.1088 | 0.2619 | 0.4831 |
| XLM-RoBERTa | focal_loss | COMPLETED | 0.6150 | 0.2290 | 0.2784 | 0.4918 | 0.6475 |
| IndicBERT v2 | focal_loss | COMPLETED | 0.6356 | 0.2210 | 0.2071 | 0.4278 | 0.6552 |
| MuRIL | focal_loss | COMPLETED | 0.6253 | 0.2247 | 0.2308 | 0.5049 | 0.6551 |
| Sanskrit-BERT | focal_loss | COMPLETED | 0.5594 | 0.1877 | 0.1592 | 0.3537 | 0.5930 |
| BiLSTM-CRF | class_aware_sampling | COMPLETED | 0.5019 | 0.1410 | 0.1092 | 0.2645 | 0.4850 |
| XLM-RoBERTa | class_aware_sampling | COMPLETED | 0.6472 | 0.2278 | 0.2911 | 0.5029 | 0.6671 |
| IndicBERT v2 | class_aware_sampling | COMPLETED | 0.6671 | 0.2284 | 0.2408 | 0.4960 | 0.6754 |
| MuRIL | class_aware_sampling | COMPLETED | 0.6552 | 0.2302 | 0.2527 | 0.4761 | 0.6687 |
| Sanskrit-BERT | class_aware_sampling | COMPLETED | 0.6275 | 0.1920 | 0.1741 | 0.3475 | 0.6254 |
| BiLSTM-CRF | data_augmentation | COMPLETED | 0.5010 | 0.1473 | 0.1233 | 0.2698 | 0.4865 |
| XLM-RoBERTa | data_augmentation | COMPLETED | 0.6476 | 0.2291 | 0.3016 | 0.4855 | 0.6673 |
| IndicBERT v2 | data_augmentation | COMPLETED | 0.6567 | 0.2288 | 0.2547 | 0.4603 | 0.6696 |
| MuRIL | data_augmentation | COMPLETED | 0.6596 | 0.2303 | 0.2643 | 0.4787 | 0.6714 |
| Sanskrit-BERT | data_augmentation | COMPLETED | 0.6187 | 0.1967 | 0.1736 | 0.3406 | 0.6261 |
