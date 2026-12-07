# ECE 685D Final Project: CLIP-like Zero-Shot Bird Recognition (CUB)

Team 12 · Project 4 · Option F (frozen ResNet-101 features)

Align bird images, text descriptions and attribute vectors in one shared space, then name species the model never saw in training.

## What is in this repository

| Path | What it is |
|---|---|
| `project4.ipynb` | All of the code: data download, models, training, evaluation and figures |
| `runs/` | One JSON file per run: every validation setting and the final test runs (252 files) |
| `RESULTS.md` | The result tables, built from `runs/` |
| `RESULTS_OPTIONAL.md`, `optional/results.json` | Combined description + attribute models, and generalized zero-shot |
| `figures/` | The figures used in the report |
| `tools/make_results.py` | Builds `RESULTS.md` from `runs/` |
| `tools/analysis.py` | Prints the per-class analysis and the other numbers of the report that are not in `RESULTS.md` |
| `tools/ablation_d.py`, `RESULTS_ABLATION_D.md`, `optional/ablation_d.json` | Ablation (d): linear encoders trained with InfoNCE and MSE |
| `load_cub.py` | A standalone data loader that checks the data for consistency |

## Setup

Unzip the code archive, or clone the repository, and work from that folder:

```bash
cd ece685d-clip-cub        # the unzipped archive, or: git clone https://github.com/JackDeBuff/ece685d-clip-cub.git
python -m venv .venv && source .venv/bin/activate
pip install torch numpy scipy scikit-learn matplotlib pillow jupyter
```

- Open the notebook from this folder. It runs the same way from the unzipped archive and from a git clone.
- CUDA, Apple MPS and CPU all work.
- The steps below were checked with Python 3.14, PyTorch 2.15, NumPy 2.5, SciPy 1.18, scikit-learn 1.9 and Matplotlib 3.11.

## Data (not committed)

- CUB-200-2011: https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz
- Descriptions: https://github.com/reedscot/cvpr2016
- Proposed split v2 + ResNet-101 features (xlsa17): project page of Xian et al. 2018

Everything goes under `data/` (ignored by git). The notebook downloads the features, the split and the descriptions by itself on its first run (two archives of about 0.9 GB each, of which only the CUB parts are kept). The CUB photographs (1.1 GB) are downloaded only if `DOWNLOAD_IMAGES = True`, and are needed only for the example-retrieval figure.

## Reproducing the results

All settings are in the CONFIG cell at the top of the notebook. With the default settings the notebook trains nothing and pushes nothing.

### 1. Tables, from the stored runs

```bash
python tools/make_results.py
```

This rebuilds `RESULTS.md` from the files in `runs/`. It takes a second and needs no data and no packages.

```bash
python tools/analysis.py --refit
```

This prints everything in the report that `RESULTS.md` does not hold: the per-class comparison of descriptions and attributes, the overlap of their errors, the confusions and retrieval counts, the data statistics, and the two CCA checks (training against validation accuracy of the attribute model, and what a single sentence retrieves). It takes a few seconds and needs the data, which the notebook downloads on its first run. Without `--refit` it prints only the part that comes from the stored test predictions.

The last block (the largest attributes of a class) needs the attribute names, which are in `attributes.txt` at the top level of the CUB archive. The notebook does not unpack that file, so the script reads it from the start of the archive with `curl` (a few kilobytes, nothing is saved). If `data/CUB_200_2011/attributes.txt` exists, it is used instead.

### 2. Figures, from the stored runs

Run the whole notebook with the default settings. Every run that already has a file in `runs/` is skipped, so nothing is trained. Section 13 shows the tables, section 14 redraws the figures into `figures/`, and section 15 shows the optional results. This takes a few seconds once the data is downloaded. Set `DOWNLOAD_IMAGES = True` as well to redraw the example-retrieval figure.

### 3. Everything, from scratch

Runs with a file in `runs/` are skipped, so move the stored runs aside first:

```bash
mv runs runs_original
```

Then, in the CONFIG cell:

1. Set `WHO` to your name and `GRID = "all"`, and run the whole notebook. This runs every validation grid (235 runs).
2. Set `RUN_TEST = True` and run the whole notebook again. Finished runs are skipped. Section 12 refits each model on the 150 seen classes with the setting chosen on validation and evaluates it once on the 50 test classes (17 runs).
3. Delete `optional/results.json`, set `RUN_OPTIONAL = True` (with `RUN_TEST = True`) and run the notebook once more for section 15.
4. Run `python tools/make_results.py`.
5. Run `python tools/ablation_d.py --rerun` for the linear encoders of ablation (d). It takes under a minute and rewrites `RESULTS_ABLATION_D.md`.

The 252 runs took 24 minutes in total on an Apple GPU (MPS), and the optional experiments another 11 minutes. To go back to the stored runs, delete the new `runs/` folder and rename `runs_original` to `runs`.

The CCA models are deterministic: rerun on a second machine, the attribute grid gave the same validation top-1 as the stored runs to within 0.04 points. The neural models are not bit-identical across machines. When we refit the final models on a second machine, their mean test top-1 differed from the stored runs by at most 0.7 points.

### Seeds

- Neural models: seeds 0, 1 and 2, used for Python, NumPy and PyTorch. The learning-rate and weight-decay grids use seed 0.
- Ablation (c), less training text: seeds 0 and 1. The reduced training sets are drawn with the fixed seed 1234, so every training seed sees the same data.
- PCA and truncated SVD: `random_state=0`.

### Where each table and figure of the report comes from

| Report item | Source |
|---|---|
| Model table (trainable parameters) | `RESULTS.md`, "Validation leaderboard", last column (the counts during model selection; the test table has the counts of the final refit) |
| Top-1, P@50 and Recall@K tables | `RESULTS.md`, "Test: 50 unseen classes (final)" and "Validation leaderboard" |
| Overview of the test results on the three tasks (Figure 1) | `figures/overview_figure.tex`, drawn in LaTeX (TikZ) with no image file (`pdflatex overview_figure.tex`); values from `RESULTS.md`, "Test: 50 unseen classes (final)" (top-1, P@50 and Recall@1, mean and standard deviation over three seeds) |
| Accuracy against PCA components | `figures/acc_vs_pca.png` |
| Accuracy against the amount of training text | `figures/acc_vs_text.png`; numbers in `RESULTS.md`, "Ablation (c)" |
| Example retrievals, warbler confusion | `figures/retrievals.png`, `figures/confusion_similar.png` |
| Validation curves, per-class scatter (appendix) | `figures/val_curves.png`, `figures/desc_vs_attr.png` |
| Combined models, generalized zero-shot | `RESULTS_OPTIONAL.md` |
| CCA grid and chosen settings | `RESULTS.md`, "Every validation config, ranked" (the chosen config is marked ✔) |
| Best epochs per seed, refit epochs, ranges over the grids, temperatures | `python tools/analysis.py`, "Settings chosen on validation" |
| Standard against multi-positive InfoNCE | `RESULTS.md`, "Ablation (a)" |
| Linear encoders (nonlinearity or objective) | `RESULTS_ABLATION_D.md`, from `python tools/ablation_d.py` |
| Per-class differences, the warblers and sparrows, and error overlap | `python tools/analysis.py` |
| Numbers quoted in the text (data statistics, confusions, CCA checks, largest attributes of a class) | `python tools/analysis.py --refit` |
| Published attribute-based results | Xian et al., Tables 3 and 6 of the 2020 revision (arXiv:1707.00600v4), which reports results on Proposed Split version 2.0. The 2019 journal version has the numbers of the earlier split |

## Rules from the handout

- Test classes never touch training, PCA, CCA, vocabulary or normalization stats.
- Pick hyperparameters on the 50 validation classes; refit on train+val; evaluate once on test.
- Map labels through `allclasses_names`, not CUB's numeric order.
- At least two seeds per neural model (three for the best text model and the attribute model).
