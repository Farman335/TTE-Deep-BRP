# TTE-Deep-BRP

Reference implementation of **TTE-Deep-BRP**, a two-tier ensemble
learning framework for bacterial resistance protein (BRP) prediction,
matching the Methods section of the manuscript (Section 2 / Figure 1):

```
raw sequences
    -> feature extraction: FastText (2.2.1), ESM-2 (2.2.2), TAC (2.2.3)
    -> BTG feature selection (2.3)
    -> FET-Fusion (2.4)
    -> GAC-CNN: GAN + CapsNet + CNN + stacking meta-classifier (2.5-2.6)
    -> prediction (2.7)
```

## Overview

This is a correctness-first implementation, designed so that every
component genuinely matches its description in the manuscript: real
ESM-2 embeddings (not a substitute checkpoint), structure-derived TAC
angles with an explicit sine/cosine transform, a complete Binary Tree
Growth feature-selection cycle, a real GAN + capsule-routing + stacking
GAC-CNN, and a leak-free nested cross-validation training loop. See the
module docstrings (`features/`, `feature_selection/`, `models/gac_cnn.py`,
`train.py`) for the implementation details behind each component.

**Places still requiring author input** are marked `AUTHORS TO CONFIRM`
in code comments/docstrings: the exact FastText embedding dimension,
the exact TAC channel composition that yields an 80-dimensional
descriptor at max lag 26, the BTG fitness-function alpha weighting, the
p_caps/lambda_GP search grids, and -- most importantly -- the
provenance of the "independent test dataset" (Section 2.1.4).

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Place train/test FASTA splits under data/ (see data/README.md)
# 2. Fetch AlphaFold DB structures needed for TAC extraction
python data/fetch_structures.py --accessions data/accessions.txt --out data/structures

# 3. Extract and cache raw descriptors
python extract_features.py --data-root data --out results/raw_features.npz

# 4. Train with the leak-free nested cross-validation protocol
python train.py --features results/raw_features.npz

# 5. Evaluate: ROC/PR curves, t-SNE, ablation study
python evaluate.py --features results/raw_features.npz \
    --checkpoint checkpoints/tte_deep_brp_final.pt

# 6. Compare against BiLSTM / Temporal CNN / CapsNet baselines
python compare_baselines.py --features results/raw_features.npz --stage after
```

## Repository layout

```
config.py                  Central hyperparameter configuration (Table 1 + Section 2.1-2.7)
extract_features.py        Top-level feature extraction driver
train.py                   Nested cross-validation training (Section 2.7.1)
evaluate.py                ROC/PR curves, t-SNE, ablation study
compare_baselines.py       BiLSTM / Temporal CNN / CapsNet comparison (Tables 2-3)
features/
  fasttext_features.py     Section 2.2.1
  esm2_embeddings.py       Section 2.2.2 (real ESM-2, not ProtBERT)
  structural_features.py   Section 2.2.3 (real structure-derived TAC)
  feature_fusion.py        Section 2.4 (FET-Fusion)
feature_selection/
  btg.py                   Section 2.3 (complete growth/prune/regenerate/terminate cycle)
models/
  gac_cnn.py               Section 2.5 (real GAN + capsule dynamic routing + stacking)
  baselines.py              BiLSTM / Temporal CNN / standalone CapsNet
utils/
  data_loader.py            FASTA parsing / split loading (Section 2.1)
  metrics.py                 Accuracy/Sn/Sp/Pre/F1/AUC/MCC (Section 2.7)
  seed.py                    Reproducibility seeding
data/
  README.md                 Dataset provenance and expected layout
  fetch_structures.py       AlphaFold DB structure downloader (for TAC)
```

## Reproducibility notes

- `train.py` implements the exact nested outer-CV / inner-validation /
  feature-selection procedure described in Section 2.7.1: preprocessing
  and BTG feature selection are fit only on each outer fold's training
  partition, a new model is initialized per fold, and each held-out
  fold is evaluated exactly once.
- The independent test set referenced in Table 5 is **not** synthesized
  by this code -- `utils/data_loader.py` expects real
  `independent_test_positive.fasta` / `independent_test_negative.fasta`
  files whose provenance is documented per the Section 2.1.4 placeholder
  in the manuscript.
