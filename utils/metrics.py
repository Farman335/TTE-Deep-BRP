"""
Evaluation metrics (Section 2.7): Accuracy, Sensitivity/Recall,
Specificity, Precision, F1-score, AUC, MCC.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["AUC"] = roc_auc_score(y_true, y_prob)
    return metrics


def format_metrics(metrics: dict) -> str:
    keys = ["Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "MCC", "AUC"]
    return " | ".join(f"{k}: {metrics[k]:.4f}" for k in keys if k in metrics)
