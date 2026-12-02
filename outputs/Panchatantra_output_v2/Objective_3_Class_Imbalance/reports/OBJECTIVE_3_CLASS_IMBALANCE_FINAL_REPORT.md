# Objective 3 (v2): Class Imbalance Analysis — Summary Tables

## Table 3.1: Panchatantra v2 Training Set 24-Tag Distribution

| pos_tag | tier | train_tokens | train_pct |
| --- | --- | --- | --- |
| N | frequent | 6832 | 22.2890 |
| PU | frequent | 6712 | 21.8970 |
| SN | frequent | 3457 | 11.2780 |
| AVN | frequent | 3236 | 10.5570 |
| KP | frequent | 2721 | 8.8770 |
| NV | frequent | 2684 | 8.7560 |
| SAMB | frequent | 1585 | 5.1710 |
| A | frequent | 1384 | 4.5150 |
| AVP | medium | 800 | 2.6100 |
| NS | medium | 495 | 1.6150 |
| SNV | medium | 286 | 0.9330 |
| AVU | rare | 196 | 0.6390 |
| AVC | rare | 106 | 0.3460 |
| K | rare | 96 | 0.3130 |
| DVI | rare | 62 | 0.2020 |
| KNV | absent | 0 | 0.0000 |
| SAM | absent | 0 | 0.0000 |
| SNS | absent | 0 | 0.0000 |
| SAMP | absent | 0 | 0.0000 |
| UP | absent | 0 | 0.0000 |
| AVUP | absent | 0 | 0.0000 |
| SAMY | absent | 0 | 0.0000 |
| AB | absent | 0 | 0.0000 |
| AKV | absent | 0 | 0.0000 |

## Table 3.2: Controlled Imbalance Experiments (News Locked Test)

| model_id | model_name | condition | accuracy | macro_f1 | rare_macro_f1 | rare_macro_recall | medium_macro_f1 | frequent_macro_f1 | weighted_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | natural | 0.5239 | 0.1352 | 0.0635 | 0.5197 | 0.0000 | 0.3896 | 0.4864 |
| M1 | BiLSTM-CRF | mild_balanced_sub | 0.3719 | 0.1195 | 0.0557 | 0.5157 | 0.0000 | 0.3447 | 0.3942 |
| M1 | BiLSTM-CRF | moderate_balanced_sub | 0.3661 | 0.1198 | 0.0169 | 0.0315 | 0.0000 | 0.3551 | 0.4116 |
| M1 | BiLSTM-CRF | severe_imbalance | 0.5608 | 0.1296 | 0.0076 | 0.0039 | 0.0000 | 0.3870 | 0.4902 |
| M2 | XLM-RoBERTa | natural | 0.6230 | 0.2144 | 0.2718 | 0.3071 | 0.1174 | 0.5311 | 0.6501 |
| M2 | XLM-RoBERTa | mild_balanced_sub | 0.6281 | 0.2110 | 0.2902 | 0.3268 | 0.0955 | 0.5246 | 0.6478 |
| M2 | XLM-RoBERTa | moderate_balanced_sub | 0.6148 | 0.2166 | 0.3297 | 0.8661 | 0.1157 | 0.5239 | 0.6442 |
| M2 | XLM-RoBERTa | severe_imbalance | 0.6363 | 0.2159 | 0.2769 | 0.2638 | 0.1167 | 0.5346 | 0.6576 |
