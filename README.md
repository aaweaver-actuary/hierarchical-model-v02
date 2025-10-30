# Hierarchical Beta–Binomial Encoder — rigorous reference

This repository implements a hierarchical empirical-Bayes encoder for prefix-coded categorical features (e.g., NAICS, ZIP). The encoder computes closed-form Beta–Binomial posterior means at each node of a hierarchy, then expresses each observation's encoding as the log-odds deviation from the global log-odds. The result is a compact, interpretable numeric feature per hierarchical column that behaves like a hierarchical random effect in logistic models, but with deterministic, streaming-friendly updates.

This README explains the mathematical foundations, algorithm, defaults, API, diagnostics, and practical guidance to reproducibly use and test the implementation.

## Quick summary

- Input: binary target y \in {0,1} and one or more prefix-coded categorical columns.
- Output: numeric features z_j for each hierarchical column j, where
  \[ z^{(j)}_i = \operatorname{logit}(p^{(j)}_{L_i,s_i}) - \operatorname{logit}(p_{\mathrm{global}}) \]
  (log-odds deviation of the deepest level posterior mean available for the observation.)
- Supports incremental updates via `partial_fit`.
- Default pseudo-counts (prior strengths) per level: [500, 200, 100, 50, 25] (truncated to number of levels).
- Production-ready behavior: backing off to parent levels when counts are insufficient, deterministic, and fast.

## Data requirements

This project expects input data to already be in a clean, canonical tabular form so it can be used directly with `LevelSpec` and `HierarchicalBetaBinomialEncoder`. Below are the exact expectations — column names, order, and types — so you can pre-process your data to slot smoothly into the encoder.

Exact required columns (in order):

1. `id` (optional but recommended): a unique identifier for the row. Type: string or integer. The encoder does not use `id` internally, but having a stable identifier helps join encoded outputs back to original data.
2. `y` (required): binary target. Type: integer 0 or 1. Values must be exactly 0 or 1. Missing values in `y` are not allowed.
3. One or more hierarchical code columns (required): each is a prefix-encoded string column representing a hierarchy. Example names: `naics`, `zip`, `industry_code`. Type: string-like; codes must be representable as Python strings. The encoder will slice prefixes using standard Python string slicing (code[:L]).

Ordering rules and rationale

- `y` must be present and can appear in any column position in your DataFrame, but the above list is the recommended canonical ordering (`id`, then `y`, then hierarchies). The encoder identifies `y` via the argument passed to `fit`/`partial_fit`, and identifies code columns via `LevelSpec.column` strings — so column order in the DataFrame is not strictly required. Still, following the canonical order makes data pipelines consistent.
- Each hierarchical code column should be normalized (no leading/trailing whitespace, consistent zero-padding if codes have fixed width, use of uppercase/lowercase as appropriate). The encoder treats codes as literal strings; different string forms are distinct prefixes.

Type and missing-value handling

- `y`:
  - Allowed values: exactly 0 or 1. If your labels are `True/False` or `yes/no`, map to 1/0 before fitting.
  - No missing values allowed. Drop or impute rows without labels prior to calling `fit`.
- code columns:
  - Missing codes should be coerced to an explicit sentinel string (e.g., `"<MISSING>"`) rather than left as NA. This ensures deterministic prefix behavior.
  - If codes have mixed types (some integers, some strings), convert the entire column to strings: `df[col] = df[col].astype(str)`.

Practical preprocessing checklist (recommended)

1. Ensure your target `y` is binary integer 0/1: `df['y'] = df['y'].astype(int)` after mapping any textual labels.
1. Normalize each code column: strip whitespace, zero-pad if necessary, convert to string:

```python
df['zip'] = df['zip'].astype(str).str.strip().str.zfill(5)
```

1. Replace missing codes with an explicit sentinel:

```python
df['naics'] = df['naics'].fillna('<MISSING>').astype(str)
```

1. If you intend to compute cross-fold (out-of-fold) encodings, ensure you compute per-fold encodings and apply them to the hold-out fold to avoid target leakage.

Example minimal DataFrame shape

| id | y | naics | zip |
|----|---|-------|-----|
| 1  | 0 | 12    | 02139 |
| 2  | 1 | 123   | 02140 |

In code:

```python
>>> df = pd.DataFrame({'id':[1,2], 'y':[0,1], 'naics':['12','123'], 'zip':['02139','02140']})
```

How `LevelSpec` maps to DataFrame columns

When you create a `LevelSpec(column='naics', lengths=[2,3])`, the encoder will refer to `df['naics']` and compute prefixes `code[:2]` and `code[:3]`. The `column` string must exactly match a column in the DataFrame passed to `fit`/`partial_fit`/`transform`.

Summary of do's and don'ts

- DO normalize codes to canonical string form and replace missing values with a sentinel.
- DO ensure `y` is convertible to integer 0/1 and has no nulls in rows used for fitting.
- DO use `LevelSpec.column` values that literally match the DataFrame's column names.
- DON'T pass mixed-typed code columns without converting to strings first.

If you'd like, I can add a small preprocessor helper function (e.g., `prepare_codes(df, columns, sentinel='<MISSING>')`) to this repository to make these steps reproducible; would you like that added?

## Notation and data

- Observations i = 1..N with binary targets $y_i\in\{0,1\}$.  
- For hierarchy j, each observation has a prefix-coded string $c^{(j)}_i$ (e.g., a ZIP string or NAICS code).
- Each hierarchy j defines prefix lengths $\mathcal{L}^{(j)} = \{L_1 < L_2 < \dots < L_K\}$.

Define the sufficient statistics for prefix s at level L:
\[ n_{j,L,s} = \sum_{i: c^{(j)}_i[1{:}L] = s} 1, \qquad s_{j,L,s} = \sum_{i: c^{(j)}_i[1{:}L] = s} y_i. \]

Global base-rate:
\[ p_{\mathrm{global}} = \frac{\sum_i y_i}{N}. \]

We write logit(p) = ln(p/(1-p)). Implementations clamp probabilities to a numerically safe interval when computing logits.

## Model: Beta–Binomial hierarchical shrinkage

At each node (j, L, s), we place a conjugate Beta prior whose mean equals the parent's posterior mean and whose strength is a pseudo-count m_{j,L}. Concretely, if the parent's mean is p_{parent}, then the prior is
\[ \mathrm{Beta}(\alpha = m_{j,L} p_{parent},\; \beta = m_{j,L} (1-p_{parent})). \]

With observed counts (n, s) the posterior mean for the node is the Beta–Binomial posterior mean (closed form):
\[ p_{j,L,s} = \frac{s_{j,L,s} + m_{j,L} p_{parent}}{n_{j,L,s} + m_{j,L}}. \]

Parent is defined as the longest prefix of s with a smaller level L' in the same LevelSpec. If there is no parent, p_{parent} = p_{\mathrm{global}}.

Properties:

- If n_{j,L,s} \gg m_{j,L} the posterior mean is dominated by empirical frequency s/n (data-driven).  
- If n_{j,L,s} is small the posterior shrinks toward p_{parent}.
- Choosing m_{j,L} controls the degree of shrinkage; larger m means stronger pull to the parent.

## Encoding used as feature

For an observation i and hierarchy j, we locate the deepest level L for which we computed a reliable posterior mean p_{j,L,s}. The encoder emits:
\[ z^{(j)}_i = \operatorname{logit}(p_{j,L,s}) - \operatorname{logit}(p_{\mathrm{global}}). \]

These values are naturally centered around zero and can be used as offset-like features in logistic regression. A positive value means the node's posterior mean is above the global rate on the log-odds scale; negative means below.

Important implementation detail: logits are computed in a numerically safe way using clipping to [1e-12, 1-1e-12] before applying the logit transform.

## Implementation notes & API

Code lives under `src/hierarchical_model_v02` and exposes the following core pieces:

- `LevelSpec(column: str, lengths: List[int], m_strengths: Optional[List[float]] = None)`
  - Declarative specification for one hierarchical column.
  - Validation: column must be non-empty string; lengths must be a sequence of positive integers and monotonically increasing; `m_strengths` if provided must be numeric and either empty or match the number of levels.
  - Default `m_strengths`: set inside the encoder when `None` to `[500.0, 200.0, 100.0, 50.0, 25.0][:len(lengths)]`.

- `HierarchicalBetaBinomialEncoder(level_specs: List[LevelSpec], min_count: int = 1)`
  - Methods:
    - `partial_fit(X: pd.DataFrame, y: Iterable[int])`: incrementally updates sufficient statistics and recomputes posteriors. Requires `y` to be binary and 1-D.
    - `fit(X, y)`: resets counts and calls `partial_fit`.
    - `transform(X) -> np.ndarray`: returns a 2D array (n_samples, n_level_specs) of encodings. For each row it picks the deepest posterior available for that code and computes logit(p_level) - logit(p_global).
  - `min_count` controls the minimum n required before a node's posterior is created and used. Nodes with fewer samples are skipped and the encoder will back off to parent/global.

Notes about `transform` and fitted state:

- The encoder stores counts and computed posterior means internally. The attribute `_fitted` is set after `partial_fit`/`fit`. The `transform` method uses the available `_post` map and will produce zeros for codes with no computed posterior (i.e., fallback to parent/global log-odds), so calling `transform` prior to adding any data will return zeros.

Numerical safety

- The internal `_logit` clamps probabilities to [1e-12, 1-1e-12] before applying logit, avoiding infinities.

## Usage example

```python
import pandas as pd
from hierarchical_model_v02.hierarchical_encoder import LevelSpec, HierarchicalBetaBinomialEncoder

X = pd.DataFrame({"naics": ["12", "12", "123", "1234"], "zip": ["02139", "02139", "02140", "02140"]})
y = [0, 1, 1, 0]

specs = [LevelSpec("naics", [2, 3, 4]), LevelSpec("zip", [2, 3, 5])]
enc = HierarchicalBetaBinomialEncoder(specs, min_count=2)
enc.fit(X, y)
Z = enc.transform(X)  # shape (n_samples, 2)
```

Interpreting `Z`:

- Positive entries indicate the corresponding prefix's posterior mean is higher than global on log-odds scale.

Short preprocessing example using the helper:

```python
from hierarchical_model_v02.preprocess import prepare_codes

# assume df has columns id, y, naics, zip
df_clean = prepare_codes(df, code_columns=['naics','zip'], zero_pad={'zip':5})
X = df_clean[['naics','zip']]
y = df_clean['y']
enc.fit(X, y)
```

## Diagnostics & visualization

Utilities for calibration, reliability, decile lift, and cumulative gain are in `diagnostics.py`:

- `report_metrics(y_true, y_prob)` returns `{"auc","brier","logloss","base_rate"}`.
- `calibration_table(y_true, y_prob, n_bins=20)` returns an (n_bins, 5) array of bin ranges, mean predicted probability, empirical rate, and counts. The implementation defends against degenerate quantile bins (e.g., all equal probabilities) and falls back to uniform bin edges.
- `plot_reliability_curve`, `plot_cumulative_gain`, `plot_decile_lift` produce matplotlib axes (safe for headless use via non-interactive backend).

## Tests and quality gates

This repository includes an extensive pytest suite under `tests/` that exercises edge cases (validation, numeric behavior, plotting smoke tests, encoder fit/partial_fit/transform). The project also contains a `Makefile` with the following targets:

- `make lint` — run `ruff` (auto-fix and format).
- `make ty` — run the type checker (your environment provides `uv run ty` wrapper).
- `make test` — run `pytest`.
- `make coverage` — run coverage with a fallback to `coverage.py` if pytest-cov isn't present. Coverage gate is set to 95% for the `src/` package.
- `make check` — run `lint`, `ty`, and `coverage` sequentially.

To run locally (recommended inside your `uv` venv):

```bash
make check
```

or run the pieces manually:

```bash
make lint
make ty
make test
make coverage
```

The test suite currently aims for >=95% coverage and includes checks for the `LevelSpec` validation behavior implemented in this release.

## Design decisions and assumptions

- Conjugacy: we use Beta prior + Binomial likelihood for closed-form posterior means.
- Pseudo-counts (`m_strengths`) are a pragmatic control for shrinkage strength per level. Reasonable defaults target stronger shrinkage at high-level (broad) prefixes and weaker shrinkage at deeper levels.
- Backoff semantics: when a node doesn't have enough observations (n < `min_count`) its posterior is not used and the encoder backs off to parent/global. This is deliberate: deeper nodes must earn their deviation with data.
- Deterministic and streaming-friendly: `partial_fit` updates counts and recomputes posteriors in O(total observed prefixes). No MCMC or sampling is required.

## Limitations and future work

- Correlated hierarchies: when multiple hierarchical columns are highly correlated, the encoder treats them independently; downstream models must absorb correlations.
- Hierarchical structure must be expressible as prefix codes (strings where prefixes map to parents). If your hierarchy is not prefix-encoded, you must map it into a prefix-coded representation.
- Cross-fitting: for unbiased out-of-sample encodings in predictive modeling, consider computing encodings in fold-wise fashion to avoid target leakage.

Planned extensions:

- Cross-fit encoders and fold-based aggregation utilities.
- Optional regularization or uncertainty estimates beyond posterior means.
- Database-backed prefix aggregation for very large corpora.

## References

- Gelman, A., et al., Bayesian Data Analysis — for hierarchical modeling fundamentals.
- Empirical Bayes literature on conjugate priors for binomial data.

## Contact

If you want help adapting the encoder to your production pipeline (SQL aggregation, cross-fit encoding, or different prior choices), open an issue or contact the maintainer.

---

This README has been updated to match the current implementation. If you want the README to be expanded with more examples (e.g., a full end-to-end notebook or performance benchmarks), tell me which example you'd like and I will add it.
