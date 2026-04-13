from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import f1_score


def in_domain_accuracy(y_true: Iterable[str], y_pred: Iterable[str], oos_label: str = "oos") -> float:
    y_true_arr = np.asarray(list(y_true))
    y_pred_arr = np.asarray(list(y_pred))

    mask = y_true_arr != oos_label
    if not np.any(mask):
        return 0.0
    return float(np.mean(y_true_arr[mask] == y_pred_arr[mask]))


def oos_f1(y_true: Iterable[str], y_pred: Iterable[str], oos_label: str = "oos") -> float:
    y_true_arr = np.asarray(list(y_true))
    y_pred_arr = np.asarray(list(y_pred))

    y_true_bin = (y_true_arr == oos_label).astype(int)
    y_pred_bin = (y_pred_arr == oos_label).astype(int)
    return float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
