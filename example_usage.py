import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDClassifier
from hierarchical_model_v02.hierarchical_encoder import (
    HierarchicalBetaBinomialEncoder,
    LevelSpec,
)
from hierarchical_model_v02.diagnostics import (
    report_metrics,
    calibration_table,
    plot_reliability_curve,
    plot_cumulative_gain,
    plot_decile_lift,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
log.setLevel(logging.INFO)

stdout_handler = logging.StreamHandler()
stdout_handler.setLevel(logging.INFO)
log.addHandler(stdout_handler)


def synth(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    naics2 = rng.integers(10, 99, size=n).astype(str)
    naics = [s + "".join(rng.integers(0, 10, size=4).astype(str)) for s in naics2]
    zip1 = rng.integers(0, 9, size=n).astype(str)
    zips = [s + "".join(rng.integers(0, 10, size=4).astype(str)) for s in zip1]

    good_naics2 = set(list(naics2)[:8])
    naics_effect = np.array([1.0 if s[:2] in good_naics2 else 0.0 for s in naics])
    good_zip1 = set(list(zip1)[:3])
    zip_effect = np.array([0.5 if z[:1] in good_zip1 else 0.0 for z in zips])

    x_cont = rng.normal(0, 1, size=n)
    logits = -2.0 + 0.8 * naics_effect + 0.4 * zip_effect + 0.5 * x_cont
    p = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"naics": naics, "zip": zips, "x_cont": x_cont})
    return df, y


def main():
    log.info("Generating synthetic data...")
    X, y = synth(n=50000, seed=42)

    log.info("Splitting data into train and test sets...")
    n = len(y)
    idx = np.arange(n)
    np.random.default_rng(1).shuffle(idx)
    train = idx[: int(0.8 * n)]
    test = idx[int(0.8 * n) :]
    X_tr, y_tr = X.iloc[train].reset_index(drop=True), y[train]
    X_te, y_te = X.iloc[test].reset_index(drop=True), y[test]

    log.info("Fitting Hierarchical Beta-Binomial Encoder...")
    enc = HierarchicalBetaBinomialEncoder(
        [
            LevelSpec("naics", [2, 3, 4, 5, 6], m_strengths=[1000, 400, 200, 100, 50]),
            LevelSpec("zip", [1, 2, 3, 4, 5], m_strengths=[1000, 400, 200, 100, 50]),
        ]
    )
    enc.fit(X_tr[["naics", "zip"]], y_tr)

    log.info("Transforming data and training SGDClassifier...")
    Xtr_enc = enc.transform(X_tr[["naics", "zip"]])
    Xte_enc = enc.transform(X_te[["naics", "zip"]])
    Xtr_all = np.c_[Xtr_enc, X_tr["x_cont"].values]
    Xte_all = np.c_[Xte_enc, X_te["x_cont"].values]

    log.info("Training classifier and evaluating...")
    clf = SGDClassifier(loss="log_loss", random_state=0, max_iter=2000, tol=1e-3)
    clf.fit(Xtr_all, y_tr)
    p_te = clf.predict_proba(Xte_all)[:, 1]

    log.info("Evaluation metrics:")
    print("Metrics:", report_metrics(y_te, p_te))

    log.info("Generating calibration table and plots...")
    tbl = calibration_table(y_te, p_te, n_bins=20)
    print("Calibration table (first 5 rows):")
    print(tbl[:5])

    log.info("Plotting reliability curve, cumulative gain, and decile lift...")
    plot_reliability_curve(y_te, p_te, n_bins=20)
    plt.show()
    plot_cumulative_gain(y_te, p_te)
    plt.show()
    plot_decile_lift(y_te, p_te)
    plt.show()

    log.info("SGD Classifier coefficients:")
    print("SGD coefficients:", clf.coef_)


if __name__ == "__main__":
    main()
