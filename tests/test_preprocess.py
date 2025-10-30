import pandas as pd
import pytest

from hierarchical_model_v02.preprocess import prepare_codes


def test_prepare_codes_basic():
    df = pd.DataFrame(
        {"id": [1, 2], "y": [0, 1], "naics": ["12", None], "zip": [2139, "02140"]}
    )
    out = prepare_codes(df, code_columns=["naics", "zip"], zero_pad={"zip": 5})
    assert out["y"].dtype == int
    assert out["naics"].iloc[1] == "<MISSING>"
    assert out["zip"].iloc[0] == "02139"


def test_prepare_codes_missing_target():
    df = pd.DataFrame({"id": [1], "naics": ["12"]})
    with pytest.raises(KeyError):
        prepare_codes(df, code_columns=["naics"], target_column="y")


def test_prepare_codes_bad_target_values():
    df = pd.DataFrame({"y": [2, 3], "naics": ["12", "13"]})
    with pytest.raises(ValueError):
        prepare_codes(df, code_columns=["naics"])


def test_prepare_codes_missing_code_column():
    df = pd.DataFrame({"y": [0], "naics": ["12"]})
    with pytest.raises(KeyError):
        prepare_codes(df, code_columns=["zip"])
