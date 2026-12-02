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
