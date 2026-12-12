"""Small helpers shared by the models."""
from __future__ import annotations

import random

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def pick_device(requested: str | None = None):
    import torch

    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def classification_metrics(y_true, proba) -> dict[str, float]:
    """Accuracy, macro-F1, Matthews correlation and ROC-AUC from class probabilities."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = proba.argmax(axis=1)
    if proba.shape[1] == 2:
        auc = roc_auc_score(y_true, proba[:, 1])
    else:
        auc = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "auc": float(auc),
    }


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``
    (e.g. a 0/1 vector of correct predictions gives an interval for accuracy)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def sentiment_score(proba, labels: list[str]) -> np.ndarray:
    """Collapse class probabilities into one number in [-1, 1]:
    P(bullish) - P(bearish). Works for two classes or three (with neutral)."""
    proba = np.asarray(proba)
    return proba[:, labels.index("bullish")] - proba[:, labels.index("bearish")]
