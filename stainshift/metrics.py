"""Classification and calibration metrics computed from accumulated counts."""
from __future__ import annotations

import numpy as np


def per_class_recall(confusion: np.ndarray) -> np.ndarray:
    """Rows of ``confusion`` are true classes, columns are predictions."""
    support = confusion.sum(axis=1)
    return np.divide(np.diag(confusion), support,
                     out=np.full(len(support), np.nan), where=support > 0)


def macro_f1(confusion: np.ndarray) -> float:
    tp = np.diag(confusion).astype(float)
    predicted, actual = confusion.sum(axis=0), confusion.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[actual > 0].mean())


def expected_calibration_error(bin_count: np.ndarray, bin_conf: np.ndarray,
                               bin_correct: np.ndarray) -> float:
    """ECE from equal-width confidence bins: sum_b (n_b / N) |acc_b - conf_b|."""
    n = bin_count.sum()
    if n == 0:
        return float("nan")
    gap = np.abs(bin_correct - bin_conf)  # both are sums over the bin
    return float(gap.sum() / n)


def reliability_table(bin_count: np.ndarray, bin_conf: np.ndarray,
                      bin_correct: np.ndarray):
    """Per-bin mean confidence and accuracy, for reliability diagrams."""
    import pandas as pd

    edges = np.linspace(0, 1, len(bin_count) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({
            "bin_lower": edges[:-1],
            "bin_upper": edges[1:],
            "count": bin_count,
            "confidence": bin_conf / bin_count,
            "accuracy": bin_correct / bin_count,
        })
