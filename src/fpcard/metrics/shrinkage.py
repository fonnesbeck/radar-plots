"""Empirical-Bayes shrinkage toward the positional mean.

Per-90 metrics are noisy for players with limited minutes. We shrink each player's
rate toward the mean of their positional cohort, with shrinkage strength set by a
method-of-moments estimate of the across-player variance.

Two conjugate models:
- **Gamma-Poisson** for count-rate stats where a count X is observed over exposure
  T (e.g. shots over minutes). The posterior mean for rate λ is
  `(α + X) / (β + T)` where (α, β) are fit from the cohort.
- **Beta-Binomial** for success-rate stats where S successes are observed out of
  N trials (e.g. passes completed out of passes attempted). Posterior mean is
  `(α + S) / (α + β + N)`.

Both estimators degrade gracefully: high-exposure players are nearly untouched,
low-exposure players are pulled strongly toward the cohort mean.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def fit_gamma_poisson(counts: np.ndarray, exposures: np.ndarray) -> tuple[float, float]:
    """Method-of-moments fit of a Gamma(α, β) prior on per-exposure rate."""
    counts = np.asarray(counts, dtype=float)
    exposures = np.asarray(exposures, dtype=float)
    mask = exposures > 0
    if mask.sum() < 3:
        return 1.0, 1.0
    rates = counts[mask] / exposures[mask]
    mu = rates.mean()
    var = rates.var(ddof=1)
    if mu <= 0 or var <= 0:
        return 1.0, 1.0
    # Gamma has mean α/β and variance α/β². Prior variance should reflect
    # between-player dispersion beyond Poisson sampling noise.
    mean_exposure = exposures[mask].mean()
    sampling_var = mu / mean_exposure  # Poisson contribution to observed rate variance
    between_var = max(var - sampling_var, var * 0.05)  # floor to avoid degenerate priors
    beta = mu / between_var
    alpha = mu * beta
    return float(alpha), float(beta)


def shrink_gamma_poisson(
    counts: np.ndarray, exposures: np.ndarray, alpha: float, beta: float
) -> np.ndarray:
    """Posterior mean rate under a Gamma(α, β) prior: (α + X) / (β + T)."""
    counts = np.asarray(counts, dtype=float)
    exposures = np.asarray(exposures, dtype=float)
    return (alpha + counts) / (beta + exposures)


def fit_beta_binomial(successes: np.ndarray, trials: np.ndarray) -> tuple[float, float]:
    """Method-of-moments fit of a Beta(α, β) prior on success probability."""
    successes = np.asarray(successes, dtype=float)
    trials = np.asarray(trials, dtype=float)
    mask = trials >= 5  # drop trivially-low-trial rows from prior fitting
    if mask.sum() < 3:
        return 1.0, 1.0
    p = successes[mask] / trials[mask]
    mu = p.mean()
    var = p.var(ddof=1)
    if mu <= 0 or mu >= 1 or var <= 0:
        return 1.0, 1.0
    # Binomial sampling variance floor
    mean_trials = trials[mask].mean()
    sampling_var = mu * (1 - mu) / mean_trials
    between_var = max(var - sampling_var, var * 0.05)
    # Method of moments for Beta: mu, var  →  α, β
    k = mu * (1 - mu) / between_var - 1
    if k <= 0:
        return 1.0, 1.0
    alpha = mu * k
    beta = (1 - mu) * k
    return float(alpha), float(beta)


def shrink_beta_binomial(
    successes: np.ndarray, trials: np.ndarray, alpha: float, beta: float
) -> np.ndarray:
    """Posterior mean success rate under a Beta(α, β) prior."""
    successes = np.asarray(successes, dtype=float)
    trials = np.asarray(trials, dtype=float)
    return (alpha + successes) / (alpha + beta + trials)


def shrink_count_rate_by_group(
    df: pl.DataFrame,
    count_col: str,
    exposure_col: str,
    group_col: str = "position",
    out_col: str | None = None,
) -> pl.DataFrame:
    """Add a shrunk-rate column fit independently within each group."""
    out_col = out_col or f"{count_col}_shrunk_rate"
    rates = np.full(len(df), np.nan)
    for group in df[group_col].unique().drop_nulls().to_list():
        idx = np.asarray(df[group_col] == group)
        counts = df[count_col].to_numpy()[idx]
        exposures = df[exposure_col].to_numpy()[idx]
        alpha, beta = fit_gamma_poisson(counts, exposures)
        rates[idx] = shrink_gamma_poisson(counts, exposures, alpha, beta)
    return df.with_columns(pl.Series(out_col, rates))


def shrink_success_rate_by_group(
    df: pl.DataFrame,
    successes_col: str,
    trials_col: str,
    group_col: str = "position",
    out_col: str | None = None,
) -> pl.DataFrame:
    """Add a shrunk-success-rate column fit independently within each group."""
    out_col = out_col or f"{successes_col}_shrunk_pct"
    rates = np.full(len(df), np.nan)
    for group in df[group_col].unique().drop_nulls().to_list():
        idx = np.asarray(df[group_col] == group)
        successes = df[successes_col].to_numpy()[idx]
        trials = df[trials_col].to_numpy()[idx]
        alpha, beta = fit_beta_binomial(successes, trials)
        rates[idx] = shrink_beta_binomial(successes, trials, alpha, beta)
    return df.with_columns(pl.Series(out_col, rates))
