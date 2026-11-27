# ECE 685D Final Project: CLIP-like Zero-Shot Bird Recognition (CUB)

Team 12 · Project 4 · Due **Mon Dec 7, 11:59 pm ET**

Align bird images, text descriptions and attribute vectors in one shared space, then name species the model never saw in training.

## Plan

| Part | What | Owner |
|---|---|---|
| Data + linear baseline | Load CUB, Reed descriptions, xlsa17 split and ResNet-101 features; PCA + CCA | TBD |
| Text models | LSTM and bag-of-words encoders with InfoNCE; LSTM with MSE | TBD |
| Attributes + evaluation | Attribute MLP (class-level contrastive); top-1, P@50, R@1/5/10; ablations | TBD |

## Data (not committed)

- CUB-200-2011: https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz
- Descriptions: https://github.com/reedscot/cvpr2016
- Proposed split v2 + ResNet-101 features (xlsa17): project page of Xian et al. 2018

Put everything under `data/` (ignored by git).

## Rules from the handout

- Test classes never touch training, PCA, CCA, vocabulary or normalization stats.
- Pick hyperparameters on the 50 validation classes; refit on train+val; evaluate once on test.
- Map labels through `allclasses_names`, not CUB's numeric order.
- At least two seeds per neural model (three for the best text model and the attribute model).
