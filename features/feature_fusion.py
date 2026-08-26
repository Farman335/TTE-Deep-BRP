"""
FET-Fusion: concatenation of the (BTG-selected) FastText, ESM-2 and TAC
descriptors into a single fused representation (Section 2.4).

Feature selection (Section 2.3) must be applied to each descriptor
*before* fusion, and -- to avoid information leakage -- must be fit
only on the current outer-CV training fold. See train.py for how this
module is used inside the nested cross-validation loop.
"""

from __future__ import annotations

import numpy as np


def fuse(fasttext_feats: np.ndarray, esm2_feats: np.ndarray, tac_feats: np.ndarray) -> np.ndarray:
    """Concatenate three (already feature-selected) descriptor blocks."""
    blocks = [fasttext_feats, esm2_feats, tac_feats]
    n_samples = {b.shape[0] for b in blocks}
    if len(n_samples) != 1:
        raise ValueError(f"Mismatched sample counts across descriptors: {[b.shape for b in blocks]}")
    return np.concatenate(blocks, axis=1)
