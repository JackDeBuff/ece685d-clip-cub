# Ablation (d): nonlinearity or objective?

_Written by `tools/ablation_d.py` from `optional/ablation_d.json`. Do not edit by hand._

All models use descriptions. Numbers are percentages, mean ± std over seeds 0–2 (CCA is deterministic).

## Validation top-1 by learning rate and weight decay (seed 0)

| model | lr 0.001, wd 0 | lr 0.001, wd 0.0001 | lr 0.001, wd 0.01 | lr 0.0003, wd 0 | lr 0.0003, wd 0.0001 | lr 0.0003, wd 0.01 |
|---|---|---|---|---|---|---|
| Linear + InfoNCE | 58.5 (15) | 58.5 (15) | 58.5 (15) | 59.4 (38) | 59.4 (38) | 59.4 (38) ✔ |
| Linear + MSE | 59.9 (17) | 59.9 (17) | 59.9 (17) | 61.2 (45) ✔ | 61.2 (45) | 61.2 (45) |

Best epoch in brackets; ✔ marks the chosen setting.

## Encoders against objective

| model | encoders | objective | val top-1 | test top-1 | test P@50 | test R@1 | seen top-1 | epochs | parameters |
|---|---|---|---|---|---|---|---|---|---|
| PCA + CCA, descriptions | linear | CCA | 61.4 | 58.8 | 46.0 | 0.67 | 55.6 |  |  |
| Linear + InfoNCE | linear | InfoNCE | 59.4 ± 0.1 | 55.9 ± 0.6 | 43.4 ± 0.4 | 0.94 ± 0.04 | 49.4 ± 0.6 | 36 | 131,585 |
| Linear + MSE | linear | MSE | 61.1 ± 0.2 | 58.4 ± 0.1 | 35.9 ± 0.2 | 0.63 ± 0.04 | 53.6 ± 0.5 | 42 | 65,792 |
| BoW + InfoNCE | MLP image head, bag-of-words text | InfoNCE | 53.0 ± 0.7 | 50.9 ± 2.5 | 46.1 ± 1.1 | 0.88 ± 0.08 | 44.7 ± 1.6 |  |  |
| LSTM + InfoNCE | MLP image head, LSTM text | InfoNCE | 56.5 ± 1.6 | 53.5 ± 2.3 | 47.7 ± 1.2 | 1.17 ± 0.06 | 46.8 ± 0.7 |  |  |
| LSTM + MSE | fixed image side, LSTM text | MSE | 61.1 ± 1.2 | 57.0 ± 1.5 | 39.6 ± 1.4 | 0.92 ± 0.03 | 54.4 ± 0.5 |  |  |
