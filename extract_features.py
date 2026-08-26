"""
Extract and cache raw (pre-feature-selection) FastText, ESM-2 and TAC
descriptors for every split, so train.py / evaluate.py can load them
without recomputing embeddings on every run.

Usage
-----
    python extract_features.py --data-root data --out results/raw_features.npz

Note: FastText is fit on the TRAINING split only and then applied to
all other splits, consistent with Section 2.7.1's leakage-avoidance
requirements. Re-fitting FastText per outer CV fold (for a fully
leak-free descriptor) is handled separately inside train.py; the cache
produced here corresponds to a single fit on the full training split,
suitable for the final model / independent-test evaluation and for
quick experimentation.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from config import Config
from features import ESM2FeatureExtractor, FastTextFeatureExtractor, TACFeatureExtractor
from utils import load_split, set_seed


def main():
    parser = argparse.ArgumentParser(description="Extract TTE-Deep-BRP features")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--out", type=str, default="results/raw_features.npz")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    cfg = Config()
    cfg.data_root = args.data_root
    set_seed(cfg.seed)

    print("Loading FASTA splits...")
    train = load_split(cfg.data_root, "train")
    test = load_split(cfg.data_root, "test")

    train_seq, train_y = train.as_arrays()
    test_seq, test_y = test.as_arrays()

    print(f"train={len(train_seq)}  test={len(test_seq)}")

    print("Fitting FastText on the training split...")
    ft = FastTextFeatureExtractor(cfg).fit(list(train_seq))
    train_ft = ft.transform(list(train_seq))
    test_ft = ft.transform(list(test_seq))

    print("Extracting ESM-2 embeddings (this loads a large PLM checkpoint)...")
    esm2 = ESM2FeatureExtractor(cfg, device=args.device)
    train_esm2 = esm2.transform(list(train_seq))
    test_esm2 = esm2.transform(list(test_seq))

    print("Extracting TAC descriptors (requires cached AlphaFold structures)...")
    tac = TACFeatureExtractor(cfg)
    train_tac = tac.transform(list(train.accessions))
    test_tac = tac.transform(list(test.accessions))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out,
        train_fasttext=train_ft, train_esm2=train_esm2, train_tac=train_tac, train_y=train_y,
        test_fasttext=test_ft, test_esm2=test_esm2, test_tac=test_tac, test_y=test_y,
    )
    print(f"Saved raw features to {args.out}")


if __name__ == "__main__":
    main()
