import numpy as np
import matplotlib

# Use a non-interactive backend for tests
matplotlib.use("Agg")

from hierarchical_model_v02 import diagnostics


def test_report_metrics_simple():
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2, 0.6])
    metrics = diagnostics.report_metrics(y_true, y_prob)
    assert set(metrics.keys()) == {"auc", "brier", "logloss", "base_rate"}
    assert metrics["base_rate"] == float(np.mean(y_true))


def test_calibration_table_edge_bins():
    # all identical probabilities -> quantile collapse triggers fallback
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.5, 0.5, 0.5, 0.5])
    table = diagnostics.calibration_table(y_true, y_prob, n_bins=4)
    # table should have shape (n_bins, 5)
    assert table.shape == (4, 5)


def test_plot_functions_smoke():
    y_true = np.array([0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.8, 0.2, 0.6])
    ax1 = diagnostics.plot_reliability_curve(y_true, y_prob)
    assert hasattr(ax1, "plot")
    ax2 = diagnostics.plot_cumulative_gain(y_true, y_prob)
    assert hasattr(ax2, "plot")
    ax3 = diagnostics.plot_decile_lift(y_true, y_prob, n_deciles=5)
    assert hasattr(ax3, "bar")
