"""
Dataset loading (Section 2.1).

Expected layout, mirroring the manuscript's dataset construction:

    data/
      train_positive.fasta   # 1,209 BRP sequences (Section 2.1.3)
      train_negative.fasta   # 1,196 non-BRP sequences
      test_positive.fasta    # 303 BRP sequences (held-out 20% split)
      test_negative.fasta    # 299 non-BRP sequences
      independent_test_positive.fasta   # AUTHORS TO COMPLETE (Section 2.1.4)
      independent_test_negative.fasta   # AUTHORS TO COMPLETE (Section 2.1.4)

The independent test set is intentionally NOT synthesized here: its
provenance must be documented by the authors per the placeholder added
to Section 2.1.4 of the manuscript before this loader can be pointed at
real files for it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class SequenceDataset:
    accessions: List[str]
    sequences: List[str]
    labels: List[int]   # 1 = BRP, 0 = non-BRP

    def __len__(self) -> int:
        return len(self.sequences)

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.array(self.sequences, dtype=object), np.array(self.labels, dtype=int)


def _parse_fasta(path: str) -> Tuple[List[str], List[str]]:
    accessions, sequences = [], []
    with open(path) as f:
        header, seq_chunks = None, []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    accessions.append(header)
                    sequences.append("".join(seq_chunks))
                header = line[1:].split()[0]
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if header is not None:
            accessions.append(header)
            sequences.append("".join(seq_chunks))
    return accessions, sequences


def load_split(data_root: str, split: str) -> SequenceDataset:
    """split in {'train', 'test', 'independent_test'}."""
    pos_path = os.path.join(data_root, f"{split}_positive.fasta")
    neg_path = os.path.join(data_root, f"{split}_negative.fasta")
    for p in (pos_path, neg_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Expected FASTA file not found: {p}. See utils/data_loader.py "
                f"and data/README.md for the expected dataset layout."
            )

    pos_acc, pos_seq = _parse_fasta(pos_path)
    neg_acc, neg_seq = _parse_fasta(neg_path)

    accessions = pos_acc + neg_acc
    sequences = pos_seq + neg_seq
    labels = [1] * len(pos_seq) + [0] * len(neg_seq)
    return SequenceDataset(accessions=accessions, sequences=sequences, labels=labels)
