from __future__ import annotations

from typing import Sequence
import pandas as pd


def prepare_codes(
    df: pd.DataFrame,
    code_columns: Sequence[str],
    target_column: str = "y",
    id_column: str | None = "id",
    sentinel: str = "<MISSING>",
    zero_pad: dict | None = None,
) -> pd.DataFrame:
    """
    Prepare a DataFrame for use with HierarchicalBetaBinomialEncoder.

    Steps performed:
    - Ensures target column exists and is integer 0/1.
    - Optionally preserves an id column if present.
    - Converts listed code_columns to strings, strips whitespace, fills missing with sentinel,
      and optionally zero-pads columns by width provided in `zero_pad`.

    Parameters
    ----------
    df: pd.DataFrame
        Input DataFrame (not modified in-place).
    code_columns: list[str]
        Names of the hierarchical code columns to prepare.
    target_column: str
        Name of the binary target column. Values will be cast to int.
    id_column: str or None
        Optional id column to preserve. If None, id is not required.
    sentinel: str
        String to use to fill missing codes.
    zero_pad: dict or None
        Mapping from column name to integer width for zero-padding, e.g. {"zip": 5}.

    Returns
    -------
    pd.DataFrame
        A copy of the DataFrame with normalized code columns and target cast to int.
    """
    df = df.copy()

    # target
    if target_column not in df.columns:
        raise KeyError(f"target column '{target_column}' not found in DataFrame")
    # map booleans to int, then verify values
    df[target_column] = df[target_column].astype(int)
    if set(df[target_column].dropna().unique()) - {0, 1}:
        raise ValueError("target column must contain only 0 and 1 values")

    # id column optional
    if id_column is not None and id_column in df.columns:
        # preserve as-is
        pass

    zero_pad = zero_pad or {}

    for col in code_columns:
        if col not in df.columns:
            raise KeyError(f"code column '{col}' not found in DataFrame")
        # convert to string, strip
        df[col] = df[col].fillna(sentinel).astype(str).str.strip()
        if col in zero_pad:
            width = int(zero_pad[col])
            df[col] = df[col].str.zfill(width)

    return df
