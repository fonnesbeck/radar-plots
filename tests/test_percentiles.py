"""Tests for metrics.percentiles.

Percentile rank should:
- Lie in (0, 100) for every finite value.
- Be monotonic in the metric within each group.
- Treat ties via midrank (same percentile for equal values).
- Be computed independently within each group.
- Invert correctly when `higher_is_better=False`.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from fpcard.metrics.percentiles import rank_many, rank_within


def _make_df(values_by_group: dict[str, list[float]]) -> pl.DataFrame:
    rows = []
    for group, vals in values_by_group.items():
        rows.extend({"position": group, "metric": v} for v in vals)
    return pl.DataFrame(rows)


def test_percentiles_in_range() -> None:
    df = _make_df({"CF": [1.0, 2.0, 3.0, 4.0, 5.0]})
    pct = rank_within(df, "metric")
    arr = pct.to_numpy()
    assert np.all(arr > 0) and np.all(arr < 100)


def test_percentiles_monotonic() -> None:
    df = _make_df({"CF": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    pct = rank_within(df, "metric").to_numpy()
    assert np.all(np.diff(pct) > 0)


def test_percentiles_ties_midrank() -> None:
    df = _make_df({"CF": [1.0, 2.0, 2.0, 3.0]})
    pct = rank_within(df, "metric").to_numpy()
    assert pct[1] == pct[2]


def test_percentiles_independent_per_group() -> None:
    # Same three CF values, but drastically different CB cohorts.
    scenarios = [
        {"CF": [10.0, 20.0, 30.0], "CB": [1.0, 2.0, 3.0, 4.0, 5.0]},
        {"CF": [10.0, 20.0, 30.0], "CB": [100.0, 200.0, 300.0, 400.0, 500.0]},
    ]
    results = []
    for scenario in scenarios:
        df = _make_df(scenario)
        out = df.with_columns(rank_within(df, "metric").alias("p"))
        cf = out.filter(pl.col("position") == "CF").sort("metric")["p"].to_numpy()
        results.append(cf)
    # CF's percentiles must not change when CB's distribution changes.
    np.testing.assert_allclose(results[0], results[1])


def test_percentiles_lower_is_better_inverts() -> None:
    df = _make_df({"CF": [1.0, 2.0, 3.0, 4.0]})
    hi = rank_within(df, "metric", higher_is_better=True).to_numpy()
    lo = rank_within(df, "metric", higher_is_better=False).to_numpy()
    np.testing.assert_allclose(hi + lo, 100.0)


def test_rank_many_lower_is_better_defaults() -> None:
    df = pl.DataFrame(
        {
            "position": ["CF"] * 4,
            "goals": [0.0, 1.0, 2.0, 3.0],
            "dispossessed": [0.0, 1.0, 2.0, 3.0],
        }
    )
    out = rank_many(df, ["goals", "dispossessed"])
    # Best goal scorer (3.0) should be high percentile; best in dispossessed (fewest) is low value.
    assert out.filter(pl.col("goals") == 3.0)["goals_pct"][0] == 87.5
    assert out.filter(pl.col("dispossessed") == 0.0)["dispossessed_pct"][0] == 87.5
