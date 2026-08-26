"""Lazy package init -- see features/__init__.py for rationale (e.g.
`utils.metrics` should not require torch to be installed)."""


def __getattr__(name):
    if name in ("SequenceDataset", "load_split"):
        from . import data_loader
        return getattr(data_loader, name)
    if name in ("compute_metrics", "format_metrics"):
        from . import metrics
        return getattr(metrics, name)
    if name == "set_seed":
        from .seed import set_seed
        return set_seed
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SequenceDataset", "load_split", "compute_metrics", "format_metrics", "set_seed"]
