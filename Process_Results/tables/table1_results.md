# Table 1: Performance on different downstream tasks

| Method | Model | Multi-Domain (Avg.) | MMLU | MMLU-pro | BBH | GLUE | Livebench | GPQA | HumanEval | MBPP | GSM8K | MATH500 | NuminaTest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pretrained | DeepSeek-MoE-16B |  |  |  |  |  |  | 31.31 |  |  | 49.09 ± 3.90 |  |  |
| SFT | DeepSeek-V2-Lite | 49.40 | 55.53 ± 0.40 |  | 44.94 ± 0.56 | 47.72 ± 2.19 |  |  |  |  | 36.39 ± 1.33 |  |  |
| SFT | DeepSeek-V2-Lite |  |  |  |  |  |  |  |  |  | 2.05 ± 0.39 | 2.60 |  |
| With Aux Loss | DeepSeek-V2-Lite | 26.04 | 31.04 ± 0.39 |  | 0.03 ± 0.02 | 47.04 ± 2.20 |  |  |  |  | 28.05 ± 1.24 |  |  |
| Loss-Free Balancing | DeepSeek-V2-Lite | 29.38 | 39.31 ± 0.40 |  | 0.02 ± 0.02 | 48.81 ± 2.20 |  |  |  |  | 31.16 ± 1.28 |  |  |
| GShard | DeepSeek-V2-Lite |  |  |  |  |  |  |  |  |  | 1.97 ± 0.38 | 1.60 |  |
| ST-MOE | DeepSeek-V2-Lite | 25.72 | 27.39 ± 0.38 |  | 0.02 ± 0.02 | 49.76 ± 2.18 |  |  |  |  | 26.61 ± 1.22 |  |  |
| AWR | DeepSeek-V2-Lite |  |  |  |  |  |  |  |  |  | 5.76 ± 0.64 |  |  |
| ASAMWR | DeepSeek-V2-Lite |  |  |  |  |  |  |  |  |  | 8.00 ± 3.88 | 0.20 |  |
| AFBM | DeepSeek-V2-Lite |  |  |  |  |  |  |  |  |  | 1.74 ± 0.36 |  |  |
| AuxLoss Recon | DeepSeek-V2-Lite | 22.84 | 22.84 ± 0.35 |  |  |  |  |  |  |  | 1.21 ± 0.30 |  |  |
| LossFree Recon | DeepSeek-V2-Lite | 31.62 | 31.62 ± 0.39 |  |  |  |  |  |  |  | 14.86 ± 0.98 |  |  |
| deepseekv2_asamr | DeepSeek-V2-Lite |  |  |  |  |  |  |  |  |  | 1.14 ± 0.29 | 2.80 |  |
| pretrained | DeepSeek-V2-Lite |  |  |  |  |  |  | 33.84 |  |  |  |  |  |
| pretrained | Moonlight-16B-A3B |  |  |  |  |  |  | 35.86 |  |  |  |  |  |
