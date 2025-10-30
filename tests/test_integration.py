import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from hierarchical_model_v02.preprocess import prepare_codes
from hierarchical_model_v02.hierarchical_encoder import (
    LevelSpec,
    HierarchicalBetaBinomialEncoder,
)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_synthetic_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    # create 10 two-digit naics codes
    top_naics = [f"{i:02d}" for i in range(10, 20)]
    # create 100 zip codes (5-digit strings)
    zips = [f"{10000 + i:05d}" for i in range(100)]

    # assign effects
    naics_effects = {code: rng.normal(0, 0.7) for code in top_naics}
    # make a few naics have stronger effects
    naics_effects[top_naics[0]] += 1.0
    naics_effects[top_naics[1]] -= 0.8

    zip_effects = {z: rng.normal(0, 0.2) for z in zips}
    # strong zip outlier
    zip_effects[zips[0]] += 0.5

    ids = np.arange(n)
    naics = rng.choice(top_naics, size=n)
    # create some deeper naics codes by appending a digit
    deeper = [a + str(rng.integers(0, 10)) for a in naics]
    naics_full = deeper  # these are strings like '12'+'3' -> '123'

    z = rng.choice(zips, size=n)

    intercept = -1.5

    log_odds = np.array(
        [
            intercept + naics_effects[a[:2]] + zip_effects[zi]
            for a, zi in zip(naics_full, z)
        ]
    )
    probs = sigmoid(log_odds)
    y = rng.binomial(1, probs)

    df = pd.DataFrame({"id": ids, "y": y, "naics": naics_full, "zip": z})
    return df


def test_integration_reproducible_and_batch_equivalence():
    df = generate_synthetic_data(n=5000, seed=42)

    # preprocess
    dfc = prepare_codes(df, code_columns=["naics", "zip"], zero_pad={"zip": 5})
    X = dfc[["naics", "zip"]]
    y = dfc["y"].values

    specs = [LevelSpec("naics", [2, 3]), LevelSpec("zip", [2, 5])]

    # Fit in one batch
    enc_full = HierarchicalBetaBinomialEncoder(specs, min_count=2)
    enc_full.fit(X, y)
    Z_full = enc_full.transform(X)

    # Fit in multiple batches via partial_fit
    enc_batch = HierarchicalBetaBinomialEncoder(specs, min_count=2)
    batch_size = 500
    for i in range(0, len(df), batch_size):
        Xi = X.iloc[i : i + batch_size]
        yi = y[i : i + batch_size]
        enc_batch.partial_fit(Xi, yi)
    Z_batch = enc_batch.transform(X)

    # transforms should match closely (floating small differences possible)
    assert Z_full.shape == Z_batch.shape
    np.testing.assert_allclose(Z_full, Z_batch, atol=1e-6)

    # Train logistic regression on Z_full twice with same seed and confirm reproducible coefficients
    clf1 = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42)
    clf1.fit(Z_full, y)
    coef1 = np.hstack([clf1.intercept_, clf1.coef_.ravel()])

    clf2 = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42)
    clf2.fit(Z_full, y)
    coef2 = np.hstack([clf2.intercept_, clf2.coef_.ravel()])

    # coefficients should be identical (within very tight tolerance) when seed is fixed
    np.testing.assert_allclose(coef1, coef2, atol=1e-6)

    # Train on batch-transformed features and ensure coefficients similar
    clf_batch = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42)
    clf_batch.fit(Z_batch, y)
    coef_batch = np.hstack([clf_batch.intercept_, clf_batch.coef_.ravel()])

    # coefficients from batch and full should be very close
    np.testing.assert_allclose(coef1, coef_batch, rtol=1e-6, atol=1e-8)
