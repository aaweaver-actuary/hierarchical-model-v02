from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss


def report_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "logloss": float(log_loss(y_true, y_prob)),
        "base_rate": float(np.mean(y_true)),
    }


def calibration_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 20
) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, qs))
    if len(edges) - 1 < n_bins:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, y_prob, side="right") - 1, 0, len(edges) - 2)
    table = []
    for b in range(len(edges) - 1):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            row = [edges[b], edges[b + 1], np.nan, np.nan, 0]
        else:
            mean_p = float(y_prob[mask].mean())
            rate = float(y_true[mask].mean())
            row = [edges[b], edges[b + 1], mean_p, rate, count]
        table.append(row)
    return np.asarray(table)


def plot_reliability_curve(y_true, y_prob, n_bins=20, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    frac_pos, mean_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.plot(mean_pred, frac_pos, marker="o")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical rate")
    ax.set_title("Reliability Curve")
    ax.grid(True, linestyle=":")
    return ax


def plot_cumulative_gain(y_true, y_prob, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    order = np.argsort(-y_prob)
    y_sorted = np.asarray(y_true)[order]
    cum_pos = np.cumsum(y_sorted)
    total_pos = max(int(y_sorted.sum()), 1)
    x = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
    y = cum_pos / total_pos
    ax.plot(x, y)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("Fraction of population (sorted by score)")
    ax.set_ylabel("Fraction of positives captured")
    ax.set_title("Cumulative Gain")
    ax.grid(True, linestyle=":")
    return ax


def plot_decile_lift(y_true, y_prob, ax=None, n_deciles: int = 10):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    base = np.mean(y_true)
    qs = np.linspace(0, 1, n_deciles + 1)
    edges = np.asarray(np.quantile(y_prob, qs))
    # ensure edges is monotonic and has at least two elements
    if edges.ndim != 1 or edges.size < 2:
        edges = np.linspace(0.0, 1.0, n_deciles + 1)
    idx = np.clip(np.searchsorted(edges, y_prob, side="right") - 1, 0, len(edges) - 2)
    lifts = []
    labels = []
    for d in range(n_deciles):
        mask = idx == d
        rate = np.mean(y_true[mask]) if mask.any() else np.nan
        lifts.append(rate / base if base > 0 and not np.isnan(rate) else np.nan)
        labels.append(f"D{n_deciles - d}")
    ax.bar(labels[::-1], lifts[::-1])
    ax.set_ylabel("Lift vs base rate")
    ax.set_title("Decile Lift (higher is better)")
    ax.grid(axis="y", linestyle=":")
    return ax
