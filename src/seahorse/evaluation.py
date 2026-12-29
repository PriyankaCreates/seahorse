"""Continual-learning metrics and seed-level confidence intervals."""
from __future__ import annotations

import numpy as np
from scipy import stats


def average_accuracy(acc: np.ndarray) -> float:
    """Mean test accuracy over all tasks after the last task (ACC)."""
    return float(np.nanmean(acc[-1]))


def forgetting(acc: np.ndarray) -> float:
    """Average forgetting: best accuracy ever reached on a task minus its final accuracy,
    over all tasks except the last (Chaudhry et al., 2018). Lower is better."""
    T = acc.shape[0]
    if T < 2 or np.isnan(acc[:-1]).all():
        return float("nan")
    drops = [np.nanmax(acc[: T - 1, j]) - acc[-1, j] for j in range(T - 1)]
    return float(np.mean(drops))


def backward_transfer(acc: np.ndarray) -> float:
    """BWT (Lopez-Paz & Ranzato, 2017): final minus just-learned accuracy, averaged."""
    T = acc.shape[0]
    if T < 2 or np.isnan(np.diag(acc)).all():
        return float("nan")
    return float(np.mean([acc[-1, j] - acc[j, j] for j in range(T - 1)]))


def mean_ci(values, level=0.95):
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    m = v.mean()
    if len(v) < 2:
        return m, m, m
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


def paired_test(a, b):
    """Paired t-test across seeds (same seed = same data order and init). Returns (mean diff, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if len(d) < 2 or np.allclose(d, d[0]):
        return float(d.mean()), float("nan")
    return float(d.mean()), float(stats.ttest_rel(a, b).pvalue)
