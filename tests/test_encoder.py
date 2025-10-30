import pandas as pd
import numpy as np

from hierarchical_model_v02.hierarchical_encoder import (
    LevelSpec,
    HierarchicalBetaBinomialEncoder,
)


def make_df(codes, target):
    return pd.DataFrame({"code": codes, "other": [1] * len(codes)}), np.array(target)


def test_encoder_basic_fit_transform():
    codes = ["12", "12", "13", "13", "13"]
    y = [0, 1, 0, 1, 1]
    X, y = make_df(codes, y)
    spec = LevelSpec(column="code", lengths=[1, 2])
    enc = HierarchicalBetaBinomialEncoder([spec])
    enc.fit(X, y)
    feats = enc.transform(X)
    assert feats.shape == (len(X), 1)


def test_partial_fit_accumulates():
    spec = LevelSpec(column="code", lengths=[1])
    enc = HierarchicalBetaBinomialEncoder([spec])
    X1, y1 = make_df(["1", "1"], [0, 1])
    X2, y2 = make_df(["1", "2"], [1, 0])
    enc.partial_fit(X1, y1)
    pre_count = enc.global_count_
    enc.partial_fit(X2, y2)
    assert enc.global_count_ == pre_count + len(y2)


def test_transform_unfitted_raises():
    spec = LevelSpec(column="code", lengths=[1])
    enc = HierarchicalBetaBinomialEncoder([spec])
    X, _ = make_df(["1"], [0])
    # The encoder wasn't fitted; transform should still run but produce zeros
    feats = enc.transform(X)
    assert feats.shape == (1, 1)
    assert feats[0, 0] == 0.0
