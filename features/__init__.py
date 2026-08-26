"""
Lazy package init: each extractor's heavy/optional dependency (gensim,
transformers, biopython) is only imported when that specific class is
actually requested, so e.g. `from features import fuse` or testing
structural_features in isolation doesn't require every dependency to be
installed.
"""


def __getattr__(name):
    if name == "FastTextFeatureExtractor":
        from .fasttext_features import FastTextFeatureExtractor
        return FastTextFeatureExtractor
    if name == "ESM2FeatureExtractor":
        from .esm2_embeddings import ESM2FeatureExtractor
        return ESM2FeatureExtractor
    if name == "TACFeatureExtractor":
        from .structural_features import TACFeatureExtractor
        return TACFeatureExtractor
    if name == "fuse":
        from .feature_fusion import fuse
        return fuse
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "FastTextFeatureExtractor",
    "ESM2FeatureExtractor",
    "TACFeatureExtractor",
    "fuse",
]
