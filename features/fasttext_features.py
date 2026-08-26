"""
FastText subword-embedding features (Section 2.2.1).

Sequences are tokenized as overlapping k-mers ("subwords" in the protein
alphabet) and a FastText skip-gram model is trained over the corpus of
training sequences. Each sequence's embedding is the average of its
k-mer vectors, which captures local, short-range sequence motifs.

Usage
-----
    extractor = FastTextFeatureExtractor(cfg)
    extractor.fit(train_sequences)                  # train on TRAINING data only
    X_train = extractor.transform(train_sequences)
    X_test = extractor.transform(test_sequences)     # never re-fit on test data
"""

from __future__ import annotations

from typing import List

import numpy as np

try:
    from gensim.models import FastText
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "gensim is required for FastText feature extraction: pip install gensim"
    ) from exc


def _kmer_tokenize(sequence: str, k: int = 3) -> List[str]:
    """Overlapping k-mer tokenization of an amino-acid sequence."""
    seq = sequence.upper()
    if len(seq) < k:
        return [seq]
    return [seq[i:i + k] for i in range(len(seq) - k + 1)]


class FastTextFeatureExtractor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model: FastText | None = None
        self._k = 3  # base tokenization k-mer length for the corpus

    def fit(self, sequences: List[str]) -> "FastTextFeatureExtractor":
        """Fit FastText on the TRAINING sequences only (never on val/test)."""
        corpus = [_kmer_tokenize(s, self._k) for s in sequences]
        self.model = FastText(
            sentences=corpus,
            vector_size=self.cfg.fasttext_vector_size,
            window=self.cfg.fasttext_window,
            min_n=self.cfg.fasttext_min_n,
            max_n=self.cfg.fasttext_max_n,
            epochs=self.cfg.fasttext_epochs,
            sg=1,  # skip-gram
            seed=self.cfg.seed,
            workers=1,
        )
        return self

    def transform(self, sequences: List[str]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("FastTextFeatureExtractor.fit() must be called before transform().")
        features = np.zeros((len(sequences), self.cfg.fasttext_vector_size), dtype=np.float32)
        for i, seq in enumerate(sequences):
            tokens = _kmer_tokenize(seq, self._k)
            vectors = [self.model.wv[t] for t in tokens if t in self.model.wv]
            if vectors:
                features[i] = np.mean(vectors, axis=0)
        return features

    def save(self, path: str) -> None:
        if self.model is not None:
            self.model.save(path)

    def load(self, path: str) -> "FastTextFeatureExtractor":
        self.model = FastText.load(path)
        return self
