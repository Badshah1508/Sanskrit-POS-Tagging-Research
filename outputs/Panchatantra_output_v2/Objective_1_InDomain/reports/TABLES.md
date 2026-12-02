# Objective 1 (v2): In-Domain Panchatantra POS Tagging — Summary Table

| model_id | model_name | accuracy | macro_precision | macro_recall | macro_f1 | weighted_precision | weighted_recall | weighted_f1 | train_time_sec | inference_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | BiLSTM-CRF | 0.8209 | 0.4934 | 0.4132 | 0.4370 | 0.8157 | 0.8209 | 0.8101 | 67.8600 | 0.1500 |
| M2 | XLM-RoBERTa | 0.8919 | 0.5045 | 0.5052 | 0.5038 | 0.8920 | 0.8919 | 0.8914 | 308.7000 | 2.3700 |
| M3 | IndicBERT v2 | 0.9075 | 0.5296 | 0.5017 | 0.5130 | 0.9054 | 0.9075 | 0.9060 | 427.6800 | 1.5200 |
| M4 | MuRIL | 0.8980 | 0.4723 | 0.4589 | 0.4634 | 0.8889 | 0.8980 | 0.8930 | 545.8800 | 1.5600 |
| M5 | Sanskrit-BERT | 0.8806 | 0.4974 | 0.4922 | 0.4938 | 0.8786 | 0.8806 | 0.8793 | 439.6200 | 1.0800 |
