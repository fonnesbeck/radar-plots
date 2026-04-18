"""Percentile ranking within a reference population.

Default reference population is same-position × same-competition-season, matching
Baseball Savant convention. Returns ranks on 0-100.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def rank_within(
    df: pl.DataFrame,
    metric_col: str,
    group_col: str = "position",
    *,
    higher_is_better: bool = True,
) -> pl.Series:
    """Return a 0-100 percentile rank of `metric_col` within each `group_col` cohort.

    Uses the midrank (average of tied ranks) convention so tied values land at the
    same percentile. Missing values stay missing. Output order matches `df`'s
    input order so the Series can be attached via `with_columns`.
    """
    vals = df[metric_col].to_numpy()
    groups = df[group_col].to_numpy()
    out = np.full(len(vals), np.nan)

    for g in np.unique(groups):
        if g is None:
            continue
        idx = np.where(groups == g)[0]
        g_vals = vals[idx]
        finite_mask = np.isfinite(g_vals)
        if finite_mask.sum() == 0:
            continue
        finite_idx = idx[finite_mask]
        v = g_vals[finite_mask]

        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), dtype=float)
        i = 0
        while i < len(v):
            j = i
            while j < len(v) and v[order[j]] == v[order[i]]:
                j += 1
            avg_rank = (i + j - 1) / 2 + 1  # 1-indexed midrank
            ranks[order[i:j]] = avg_rank
            i = j
        p = 100.0 * (ranks - 0.5) / len(v)
        if not higher_is_better:
            p = 100.0 - p
        out[finite_idx] = p

    return pl.Series(f"{metric_col}_pct", out)


def rank_many(
    df: pl.DataFrame,
    metric_cols: list[str],
    group_col: str = "position",
    *,
    lower_is_better: tuple[str, ...] = ("dispossessed", "miscontrols", "fouls_committed"),
) -> pl.DataFrame:
    """Attach a `{metric}_pct` column for every metric in `metric_cols`."""
    out = df
    for m in metric_cols:
        direction = not any(m.startswith(lb) for lb in lower_is_better)
        out = out.with_columns(
            rank_within(out, m, group_col, higher_is_better=direction).alias(f"{m}_pct")
        )
    return out
