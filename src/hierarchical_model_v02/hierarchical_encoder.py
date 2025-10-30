from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Iterable
import numbers

import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _logit(p: float) -> float:
    """Numerically safe logit."""
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1 - p))


@dataclass
class LevelSpec:
    """
    Specification for a hierarchical prefix-coded categorical feature.

    Parameters
    ----------
    column : str
        Name of the column in the input DataFrame.
    lengths : list[int]
        Monotonically increasing prefix lengths (e.g., [2,3,4,5,6] for NAICS).
    m_strengths : list[float] or None, optional
        Pseudo-counts per level used in Beta-Binomial smoothing.
        Larger values imply stronger shrinkage toward the parent level mean.
        If None, defaults roughly to [500, 200, 100, 50, 25][:len(lengths)].
    """

    column: str
    lengths: List[int]
    m_strengths: Optional[List[float]] = None

    def __post_init__(self) -> None:
        # column must be a string
        if not isinstance(self.column, str):
            raise TypeError("column must be a string")
        # empty string is not allowed
        if self.column == "":
            raise ValueError("column must be non-empty")

        # lengths must be a list/tuple of ints
        if not isinstance(self.lengths, (list, tuple)):
            raise TypeError("lengths must be a list or tuple of ints")
        # each length must be an int and > 0
        for L in self.lengths:
            if not isinstance(L, int):
                raise TypeError("each length must be an int")
            if L <= 0:
                raise ValueError("lengths must be positive integers")

        # check monotonicity (non-decreasing)
        if len(self.lengths) >= 2:
            for a, b in zip(self.lengths, self.lengths[1:]):
                if b < a:
                    raise ValueError("lengths must be monotonically increasing")

        # m_strengths must be None or list-like of numbers. If provided and non-empty,
        # its length must match lengths.
        if self.m_strengths is not None:
            if not isinstance(self.m_strengths, (list, tuple)):
                raise TypeError(
                    "m_strengths must be a list or tuple of numbers or None"
                )
            # element types
            for v in self.m_strengths:
                if not isinstance(v, numbers.Number):
                    raise TypeError("m_strengths elements must be numeric")
            if len(self.m_strengths) > 0 and len(self.m_strengths) != len(self.lengths):
                raise ValueError(
                    "m_strengths must either be empty or match lengths in size"
                )


class HierarchicalBetaBinomialEncoder(BaseEstimator, TransformerMixin):
    """
    Hierarchical Empirical-Bayes encoder for binary targets (streaming-friendly).

    This encoder builds parent→child Beta-Binomial posteriors level-by-level for
    prefix-coded categorical hierarchies (e.g., NAICS and ZIP). Each child's prior
    mean is its parent's posterior mean; the prior strength is a tunable pseudo-count.

    The encoded value for a row/column is the *log-odds deviation* from the global
    log-odds, i.e., `logit(p_level) - logit(p_global)`. This makes the features act
    like interpretable "offset-like" nudges around a global intercept in a logistic
    regression.
    """

    def __init__(self, level_specs: List[LevelSpec], min_count: int = 1):
        self.level_specs = level_specs
        self.min_count = min_count
        self.global_count_: int = 0
        self.global_success_: int = 0
        self._counts: Dict[Tuple[str, int, str], List[int]] = {}
        self._post: Dict[Tuple[str, int, str], float] = {}
        self._fitted = False

    # ---------------- internal helpers ----------------

    def _update_counts(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> None:
        for spec in self.level_specs:
            col = spec.column
            vals = X[col].astype(str).values
            for v, t in zip(vals, y):
                t_int = int(t)
                for L in spec.lengths:
                    prefix = v[:L]
                    key = (col, L, prefix)
                    if key not in self._counts:
                        self._counts[key] = [0, 0]
                    self._counts[key][0] += 1
                    self._counts[key][1] += t_int
        self.global_count_ += len(y)
        self.global_success_ += int(np.sum(y))

    def _compute_posteriors(self) -> None:
        self._post = {}
        global_p = self.global_success_ / max(self.global_count_, 1)

        for spec in self.level_specs:
            if spec.m_strengths is None:
                spec.m_strengths = [500.0, 200.0, 100.0, 50.0, 25.0][
                    : len(spec.lengths)
                ]

            for idx, L in enumerate(spec.lengths):
                m = spec.m_strengths[idx]
                keys = [k for k in self._counts if k[0] == spec.column and k[1] == L]
                for col, lev, prefix in keys:
                    n, s = self._counts[(col, lev, prefix)]
                    if n < self.min_count:
                        continue

                    parent_L = 0
                    for prevL in spec.lengths[:idx][::-1]:
                        if len(prefix) >= prevL:
                            parent_L = prevL
                            break

                    if parent_L == 0:
                        p_parent = global_p
                    else:
                        p_parent = self._post.get(
                            (spec.column, parent_L, prefix[:parent_L]), global_p
                        )

                    p = (s + m * p_parent) / (n + m)
                    self._post[(col, lev, prefix)] = p

    # ---------------- public API ----------------

    def partial_fit(self, X: pd.DataFrame, y: Iterable[int]):
        y = np.asarray(list(y))
        if y.ndim != 1:
            raise ValueError("y must be 1D binary vector")
        if set(np.unique(y)) - {0, 1}:
            raise ValueError("y must be binary in {0,1}")

        self._update_counts(X, y)
        self._compute_posteriors()
        self._fitted = True
        return self

    def fit(self, X: pd.DataFrame, y: Iterable[int]):
        self._counts = {}
        self.global_count_ = 0
        self.global_success_ = 0
        return self.partial_fit(X, y)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "_fitted")
        global_p = self.global_success_ / max(self.global_count_, 1)
        g_logit = _logit(global_p)
        feats = np.zeros((len(X), len(self.level_specs)))
        for i, row in enumerate(X.itertuples(index=False)):
            for j, spec in enumerate(self.level_specs):
                code = str(getattr(row, spec.column))
                enc = 0.0
                for L in reversed(spec.lengths):
                    key = (spec.column, L, code[:L])
                    if key in self._post:
                        enc = _logit(self._post[key]) - g_logit
                        break
                feats[i, j] = enc
        return feats
