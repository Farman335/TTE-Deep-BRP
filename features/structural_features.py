"""
Torsional Angle Auto-Covariance (TAC) descriptor (Section 2.2.3).

Derives phi/psi angles from each protein's actual three-dimensional
structure (via a locally cached AlphaFold DB model, fetched by UniProt
accession) and applies a genuine sine/cosine transform before computing
autocovariance across lags, so the descriptor reflects real structural
information rather than an amino-acid-identity approximation.

If a structure cannot be obtained for an accession, this raises rather
than silently substituting an approximate/fake angle.

AUTHORS TO CONFIRM: the manuscript reports an 80-dimensional descriptor
at max lag 26. This implementation produces
`tac_channels * max_lag` features (channels = sin(phi), cos(phi),
sin(psi), cos(psi) by default, i.e. 4 * 26 = 104). Adjust
`config.tac_channels` / `config.tac_max_lag`, or extend
`_autocovariance` to match, once the exact channel composition used to
obtain 80 dimensions is confirmed.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

import numpy as np


def compute_phi_psi_from_structure(pdb_path: str) -> np.ndarray:
    """Return an (L, 2) array of [phi, psi] in radians for each residue
    (first/last residue phi/psi that are undefined are set to 0.0)."""
    try:
        from Bio.PDB import PDBParser, PPBuilder
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "biopython is required to parse structures for TAC extraction: pip install biopython"
        ) from exc

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    model = next(structure.get_models())
    pp_builder = PPBuilder()

    angles: List[List[float]] = []
    for pp in pp_builder.build_peptides(model):
        for phi, psi in pp.get_phi_psi_list():
            angles.append([phi if phi is not None else 0.0,
                            psi if psi is not None else 0.0])
    return np.asarray(angles, dtype=np.float64)


def _sine_cosine_transform(phi_psi: np.ndarray) -> np.ndarray:
    """(L, 2) radians -> (L, 4) [sin(phi), cos(phi), sin(psi), cos(psi)]."""
    phi, psi = phi_psi[:, 0], phi_psi[:, 1]
    return np.stack([np.sin(phi), np.cos(phi), np.sin(psi), np.cos(psi)], axis=1)


def _autocovariance(channels: np.ndarray, max_lag: int) -> np.ndarray:
    """
    channels: (L, C) array of per-residue signal channels.
    Returns a (C * max_lag,) vector where entry [c, d] is the lag-d
    autocovariance of channel c:
        AC(c, d) = (1 / (L - d)) * sum_i (x_i,c - mean_c) * (x_{i+d},c - mean_c)
    """
    L, C = channels.shape
    means = channels.mean(axis=0)
    centered = channels - means
    out = np.zeros((C, max_lag), dtype=np.float64)
    for d in range(1, max_lag + 1):
        if L - d <= 0:
            continue  # leave zero-padded for sequences shorter than the lag
        out[:, d - 1] = np.mean(centered[:-d] * centered[d:], axis=0)
    return out.flatten()  # length C * max_lag


class TACFeatureExtractor:
    def __init__(self, cfg, structure_cache_dir: str = "data/structures"):
        self.cfg = cfg
        self.structure_cache_dir = structure_cache_dir
        os.makedirs(structure_cache_dir, exist_ok=True)

    def _structure_path_for(self, accession: str) -> str:
        """Path to a locally cached AlphaFold DB structure for this
        UniProt accession. Fetching/downloading is intentionally left to
        a separate data-preparation step (see data/README.md) so that
        feature extraction never silently proceeds without real
        structural data."""
        return os.path.join(self.structure_cache_dir, f"{accession}.pdb")

    def transform(self, accessions: List[str]) -> np.ndarray:
        n_features = self.cfg.tac_channels * self.cfg.tac_max_lag
        features = np.zeros((len(accessions), n_features), dtype=np.float32)
        missing = []
        for i, acc in enumerate(accessions):
            path = self._structure_path_for(acc)
            if not os.path.exists(path):
                missing.append(acc)
                continue
            phi_psi = compute_phi_psi_from_structure(path)
            if len(phi_psi) == 0:
                missing.append(acc)
                continue
            channels = _sine_cosine_transform(phi_psi)
            features[i] = _autocovariance(channels, self.cfg.tac_max_lag)

        if missing:
            raise FileNotFoundError(
                f"No cached structure found for {len(missing)} accession(s) "
                f"(e.g. {missing[:5]}). Run data/fetch_structures.py to download "
                f"AlphaFold DB models before extracting TAC features -- this "
                f"implementation will not substitute fabricated angles."
            )
        return features
