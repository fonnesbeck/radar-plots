"""Tests for metrics.shrinkage.

The empirical-Bayes shrinkage estimators should:
- Pull low-exposure/low-trial rates toward the cohort mean.
- Leave high-exposure/high-trial rates nearly untouched.
- Produce estimates between the raw rate and the cohort mean.
- Handle degenerate cohorts (no variance, tiny sample) without crashing.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from fpcard.metrics.shrinkage import (
    fit_beta_binomial,
    fit_gamma_poisson,
    shrink_beta_binomial,
    shrink_count_rate_by_group,
    shrink_gamma_poisson,
    shrink_success_rate_by_group,
)


def _make_poisson_cohort(
    n_players: int = 200, mean_rate: float = 0.3, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    exposures = rng.uniform(300, 3000, n_players)
    true_rates = rng.gamma(shape=3.0, scale=mean_rate / 3.0, size=n_players)
    counts = rng.poisson(true_rates * exposures)
    return counts, exposures


def test_gamma_poisson_pulls_low_exposure_toward_mean() -> None:
    counts, exposures = _make_poisson_cohort()
    alpha, beta = fit_gamma_poisson(counts, exposures)
    shrunk = shrink_gamma_poisson(counts, exposures, alpha, beta)
    raw = counts / exposures
    cohort_mean = alpha / beta

    low = exposures < 500
    # The low-exposure raw rates should be noisier than the shrunk ones.
    assert raw[low].std() > shrunk[low].std()
    # Shrunk low-exposure estimates should sit between the raw value and the cohort mean.
    lo_side = np.minimum(raw[low], cohort_mean)
    hi_side = np.maximum(raw[low], cohort_mean)
    assert np.all(shrunk[low] >= lo_side - 1e-9)
    assert np.all(shrunk[low] <= hi_side + 1e-9)


def test_gamma_poisson_preserves_high_exposure() -> None:
    counts, exposures = _make_poisson_cohort()
    alpha, beta = fit_gamma_poisson(counts, exposures)
    shrunk = shrink_gamma_poisson(counts, exposures, alpha, beta)
    raw = counts / exposures
    high = exposures > 2500
    # High-exposure estimates should be within a few percent of the raw rate.
    np.testing.assert_allclose(shrunk[high], raw[high], rtol=0.15)


def test_gamma_poisson_degenerate_cohort_is_stable() -> None:
    counts = np.array([0.0, 0.0])
    exposures = np.array([100.0, 100.0])
    alpha, beta = fit_gamma_poisson(counts, exposures)
    shrunk = shrink_gamma_poisson(counts, exposures, alpha, beta)
    assert np.all(np.isfinite(shrunk))


def test_beta_binomial_pulls_low_trial_toward_mean() -> None:
    rng = np.random.default_rng(0)
    n = 200
    trials = rng.integers(5, 1000, n)
    true_p = rng.beta(8, 2, n)
    successes = rng.binomial(trials, true_p)
    alpha, beta = fit_beta_binomial(successes, trials)
    shrunk = shrink_beta_binomial(successes, trials, alpha, beta)
    raw = successes / trials
    cohort_mean = alpha / (alpha + beta)
    low = trials < 20
    assert raw[low].std() > shrunk[low].std()
    lo_side = np.minimum(raw[low], cohort_mean)
    hi_side = np.maximum(raw[low], cohort_mean)
    assert np.all(shrunk[low] >= lo_side - 1e-9)
    assert np.all(shrunk[low] <= hi_side + 1e-9)


def test_shrink_by_group_fits_independently() -> None:
    # Two cohorts with very different rates — each group should pull toward its own mean.
    rng = np.random.default_rng(1)
    cb_exp = rng.uniform(500, 2000, 50)
    cb_counts = rng.poisson(0.05 * cb_exp)  # CB: ~0.05 per 90
    cf_exp = rng.uniform(500, 2000, 50)
    cf_counts = rng.poisson(0.6 * cf_exp)  # CF: ~0.6 per 90

    df = pl.DataFrame(
        {
            "position": ["CB"] * 50 + ["CF"] * 50,
            "shots": np.concatenate([cb_counts, cf_counts]).astype(float),
            "minutes": np.concatenate([cb_exp, cf_exp]),
        }
    )
    out = shrink_count_rate_by_group(df, "shots", "minutes")
    cb_shrunk = out.filter(pl.col("position") == "CB")["shots_shrunk_rate"].to_numpy()
    cf_shrunk = out.filter(pl.col("position") == "CF")["shots_shrunk_rate"].to_numpy()
    assert cb_shrunk.mean() < cf_shrunk.mean() / 3  # order of magnitude separation preserved


def test_shrink_success_rate_by_group_stays_in_unit_interval() -> None:
    rng = np.random.default_rng(2)
    trials = rng.integers(5, 500, 80)
    succ = rng.binomial(trials, 0.7)
    df = pl.DataFrame(
        {
            "position": ["CM"] * 80,
            "passes_completed": succ.astype(float),
            "passes": trials.astype(float),
        }
    )
    out = shrink_success_rate_by_group(df, "passes_completed", "passes")
    vals = out["passes_completed_shrunk_pct"].to_numpy()
    assert np.all((vals > 0) & (vals < 1))
