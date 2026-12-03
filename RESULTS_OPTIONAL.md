# Optional results

_Written by section 15 of `project4.ipynb` from `optional/results.json`. Do not edit by hand._

Every model is refit with the config chosen on validation (matt, 2026-12-03T13:46:37, mps; neural seeds [0, 1, 2]). Neural refits differ slightly from the runs in `RESULTS.md`. Numbers are percentages, mean ± std over seeds.

## Descriptions + attributes: weight chosen on validation
Class score = alpha × cosine to the description prototype + (1 − alpha) × cosine to the attribute embedding, which is the cosine to the two prototypes concatenated with weights √alpha and √(1 − alpha). alpha is the best of 0, 0.1, …, 1 by mean val top-1.

| pair | descriptions only | attributes only | combined | alpha |
|---|---|---|---|---|
| CCA, descriptions & CCA, attributes | 61.4 | 53.1 | 64.5 | 0.8 |
| LSTM + InfoNCE & Attribute MLP | 57.0 ± 1.3 | 52.3 ± 1.4 | 62.9 ± 1.4 | 0.7 |
| LSTM + MSE & Attribute MLP | 58.9 ± 3.5 | 52.3 ± 1.4 | 64.7 ± 1.9 | 0.9 |
| BoW + InfoNCE & Attribute MLP | 53.0 ± 0.7 | 52.3 ± 1.4 | 61.6 ± 0.9 | 0.6 |

## Descriptions + attributes: test (50 unseen classes)
alpha fixed from validation; evaluated once.

| pair | alpha | descriptions only top-1 | attributes only top-1 | combined top-1 | combined P@50 |
|---|---|---|---|---|---|
| CCA, descriptions & CCA, attributes | 0.8 | 58.8 | 50.2 | 62.0 | 50.0 |
| LSTM + InfoNCE & Attribute MLP | 0.7 | 53.3 ± 1.7 | 55.4 ± 1.5 | 62.7 ± 2.1 | 59.1 ± 1.2 |
| LSTM + MSE & Attribute MLP | 0.9 | 57.4 ± 0.6 | 55.4 ± 1.5 | 62.5 ± 0.5 | 45.2 ± 1.4 |
| BoW + InfoNCE & Attribute MLP | 0.6 | 50.5 ± 1.0 | 55.4 ± 1.5 | 62.7 ± 1.9 | 59.9 ± 1.6 |

## Generalized zero-shot (test)
Each image is assigned to one of all 200 classes (150 seen + 50 unseen). Unseen: the 50 test classes' images. Seen: held-out images of the 150 seen classes. H: harmonic mean of the two. Average per-class top-1.

| model | unseen, 50 candidates (zero-shot) | unseen, 200 candidates | seen, 200 candidates | H |
|---|---|---|---|---|
| CCA, descriptions | 58.8 | 26.1 | 53.0 | 35.0 |
| CCA, attributes | 50.2 | 20.4 | 48.9 | 28.8 |
| LSTM + InfoNCE | 53.3 ± 1.7 | 24.3 ± 1.1 | 43.5 ± 0.4 | 31.2 ± 1.0 |
| LSTM + MSE | 57.4 ± 0.6 | 24.6 ± 0.7 | 53.1 ± 1.0 | 33.6 ± 0.7 |
| BoW + InfoNCE | 50.5 ± 1.0 | 20.8 ± 2.3 | 41.3 ± 0.5 | 27.6 ± 2.1 |
| Attribute MLP | 55.4 ± 1.5 | 21.1 ± 1.9 | 64.8 ± 0.6 | 31.7 ± 2.1 |
| LSTM + multi-positive | 51.9 ± 0.7 | 20.6 ± 0.2 | 41.7 ± 1.7 | 27.6 ± 0.5 |
| CCA, descriptions & CCA, attributes | 62.0 | 27.4 | 56.8 | 37.0 |
| LSTM + InfoNCE & Attribute MLP | 62.7 ± 2.1 | 27.8 ± 2.4 | 62.1 ± 0.4 | 38.3 ± 2.2 |
| LSTM + MSE & Attribute MLP | 62.5 ± 0.5 | 26.7 ± 0.3 | 61.0 ± 0.7 | 37.1 ± 0.3 |
| BoW + InfoNCE & Attribute MLP | 62.7 ± 1.9 | 26.6 ± 2.1 | 63.9 ± 0.5 | 37.5 ± 2.1 |
