"""Performance metrics. Metrics that are mathematically undefined are returned
as None (never silently as 0)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

METRIC_KEYS = [
    "accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity",
    "fpr", "fnr", "roc_auc", "pr_auc", "selection_rate",
]


def _div(a, b):
    return float(a / b) if b else None


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """All required metrics for one set of predictions.

    - recall/fnr undefined if there are no positives
    - specificity/fpr undefined if there are no negatives
    - precision undefined if nothing was predicted positive
    - roc_auc/pr_auc undefined if only one class is present or no score given
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = int(len(y_true))
    pos, neg = int(tp + fn), int(tn + fp)
    recall = _div(tp, tp + fn)
    spec = _div(tn, tn + fp)
    precision = _div(tp, tp + fp)
    f1 = _div(2 * tp, 2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    out = {
        "n": n, "positives": pos, "negatives": neg,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": _div(tp + tn, n),
        "balanced_accuracy": (recall + spec) / 2 if recall is not None and spec is not None else None,
        "precision": precision,
        "recall": recall,
        "f1": f1 if recall is not None else None,
        "specificity": spec,
        "fpr": None if spec is None else 1 - spec,
        "fnr": None if recall is None else 1 - recall,
        "selection_rate": _div(tp + fp, n),
        "roc_auc": None, "pr_auc": None,
    }
    if y_score is not None and pos > 0 and neg > 0:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    return out


def predict_with_threshold(y_score, threshold: float = 0.5):
    return (np.asarray(y_score) >= threshold).astype(int)
