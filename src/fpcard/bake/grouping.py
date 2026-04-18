"""Empirical grouping via exploratory factor analysis.

Takes the per-player-season rates, applies empirical-Bayes shrinkage to reduce
noise, standardizes within position, and fits a factor model with varimax
rotation. Each metric is assigned to the factor it loads most strongly on.

Position-specific metrics (GK saves/claims/punches) are handled as a separate
goalkeeping group rather than forced into the outfield factor space.

Outputs:
- `data/artifacts/grouping.json` — {factor_name: [metric_columns]} plus metadata.
- `data/artifacts/loadings.parquet` — the rotated factor loading matrix for audit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from factor_analyzer import FactorAnalyzer

from fpcard.metrics.shrinkage import (
    shrink_count_rate_by_group,
    shrink_success_rate_by_group,
)

# Candidate metrics for the outfield factor analysis. Expressed as per-90 rate
# columns produced by `bake.aggregate.build_player_season`.
_OUTFIELD_COUNT_METRICS: dict[str, str] = {
    # (count_col, exposure_col)  — rate columns derived via EB shrinkage
    "shots": "minutes",
    "goals": "minutes",
    "xg": "minutes",
    "xa": "minutes",
    "key_passes": "minutes",
    "progressive_passes": "minutes",
    "passes_into_final_third": "minutes",
    "passes_into_box": "minutes",
    "crosses": "minutes",
    "through_balls": "minutes",
    "progressive_carries": "minutes",
    "carries": "minutes",
    "tackles_won": "minutes",
    "interceptions": "minutes",
    "blocks": "minutes",
    "clearances": "minutes",
    "pressures": "minutes",
    "ball_recoveries": "minutes",
    "aerials_won": "minutes",
    "dribbles_completed": "minutes",
    "dispossessed": "minutes",
    "miscontrols": "minutes",
}

_OUTFIELD_SUCCESS_METRICS: dict[str, str] = {
    # (successes_col, trials_col) — shrinkage to Beta-Binomial
    "passes_completed": "passes",
    "dribbles_completed": "dribbles",
}

_GK_METRICS = ["gk_saves", "gk_claims", "gk_punches"]

# Positions included in outfield factor analysis.
_OUTFIELD_POSITIONS = ["CB", "FB", "DM", "CM", "AM", "W", "CF"]


def shrink_all_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """Add shrunk-rate columns for every candidate outfield metric."""
    out = df
    for count_col, exp_col in _OUTFIELD_COUNT_METRICS.items():
        out = shrink_count_rate_by_group(out, count_col, exp_col, out_col=f"{count_col}_sr")
    out = shrink_success_rate_by_group(out, "passes_completed", "passes", out_col="pass_pct_sb")
    # Multiply rate by 90 so numbers are intuitive per-90 rates
    out = out.with_columns(
        [(pl.col(f"{c}_sr") * 90).alias(f"{c}_sr90") for c in _OUTFIELD_COUNT_METRICS]
    )
    return out


def _standardize_within_position(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Z-score each column within its position cohort."""
    out = df
    for c in cols:
        out = out.with_columns(
            (
                (pl.col(c) - pl.col(c).mean().over("position")) / pl.col(c).std().over("position")
            ).alias(f"{c}_z")
        )
    return out


def _parallel_analysis(X: np.ndarray, n_iter: int = 100, pct: float = 95.0, seed: int = 0) -> int:  # noqa: N803
    """Parallel analysis: number of factors whose eigenvalues exceed the null
    distribution's `pct`-th percentile from permuted (random) matrices of the
    same shape.
    """
    rng = np.random.default_rng(seed)
    _n, p = X.shape
    # Observed eigenvalues
    obs = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))[::-1]
    # Null eigenvalues from shuffled-within-column data
    null = np.zeros((n_iter, p))
    for i in range(n_iter):
        shuffled = X.copy()
        for j in range(p):
            rng.shuffle(shuffled[:, j])
        null[i] = np.linalg.eigvalsh(np.corrcoef(shuffled, rowvar=False))[::-1]
    null_cut = np.percentile(null, pct, axis=0)
    k = int(np.sum(obs > null_cut))
    return max(1, k)


def fit_grouping(df: pl.DataFrame, min_minutes: int = 900) -> dict:
    """Run the full Phase-3 analysis and return a grouping dict.

    Restricts to outfield players above `min_minutes` to avoid low-cohort noise
    pulling the factor solution. Returns a dict with the committed grouping,
    the loading matrix, and audit metadata.
    """
    outfield = df.filter(
        pl.col("position").is_in(_OUTFIELD_POSITIONS) & (pl.col("minutes") >= min_minutes)
    )
    outfield = shrink_all_metrics(outfield)

    # Metric columns fed to the factor model: shrunk per-90 count rates + shrunk pass%.
    metric_cols = [f"{c}_sr90" for c in _OUTFIELD_COUNT_METRICS] + ["pass_pct_sb"]
    outfield = _standardize_within_position(outfield, metric_cols)
    z_cols = [f"{c}_z" for c in metric_cols]

    X = outfield.select(z_cols).drop_nulls().to_numpy()  # noqa: N806
    if X.shape[0] < 50:
        raise ValueError(f"not enough data for factor analysis: {X.shape}")

    k = _parallel_analysis(X)
    k = max(3, min(k, 6))  # clamp to a sensible factor-count range

    fa = FactorAnalyzer(n_factors=k, rotation="varimax")
    fa.fit(X)
    loadings = fa.loadings_  # (n_metrics, k)

    per_metric_factor = np.argmax(np.abs(loadings), axis=1)

    # Name factors by their strongest two metrics.
    groups: dict[str, list[str]] = {f"factor_{i + 1}": [] for i in range(k)}
    for m_idx, col in enumerate(metric_cols):
        bare = col.replace("_sr90", "").replace("_sb", "").replace("_", " ").strip()
        groups[f"factor_{per_metric_factor[m_idx] + 1}"].append(bare)

    return {
        "n_factors": int(k),
        "metric_cols": metric_cols,
        "loadings": loadings.tolist(),
        "groups": groups,
        "n_rows": int(X.shape[0]),
    }


def name_factors(grouping: dict) -> dict:
    """Label each factor by its three highest-loading metrics.

    Uses loading magnitude to pick each factor's signature, then maps that
    signature to a short label. Factors that don't match any rule keep a
    numeric name — factor analysis is meant to let data speak, not to force
    folk taxonomy.
    """
    rules = [
        ("finishing", {"xg", "shots", "goals"}),
        (
            "creation",
            {
                "xa",
                "key passes",
                "through balls",
                "crosses",
                "progressive passes",
                "passes into final third",
                "passes into box",
            },
        ),
        (
            "ball_carrying",
            {"progressive carries", "dribbles completed", "dispossessed", "miscontrols"},
        ),
        ("defending", {"tackles won", "interceptions", "blocks", "pressures", "ball recoveries"}),
        ("aerial", {"aerials won", "clearances"}),
        ("possession", {"pass pct", "carries"}),
    ]

    loadings = np.asarray(grouping["loadings"])
    metric_names = [
        c.replace("_sr90", "").replace("_sb", "").replace("_", " ").strip()
        for c in grouping["metric_cols"]
    ]
    top_per_factor: dict[int, set[str]] = {}
    for f in range(loadings.shape[1]):
        order = np.argsort(-np.abs(loadings[:, f]))[:3]
        top_per_factor[f] = {metric_names[i] for i in order}

    named: dict[str, list[str]] = {}
    for factor_key, metrics in grouping["groups"].items():
        f_idx = int(factor_key.split("_")[1]) - 1
        signature = top_per_factor[f_idx]
        label = factor_key
        best_score = 0
        for candidate, vocab in rules:
            score = len(signature & vocab)
            if score > best_score:
                best_score = score
                label = candidate
        orig = label
        i = 2
        while label in named:
            label = f"{orig}_{i}"
            i += 1
        named[label] = metrics
    return named


def write_grouping(grouping: dict, out_dir: Path = Path("data/artifacts")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    named = name_factors(grouping)
    to_write = {
        "schema_version": 1,
        "n_factors": grouping["n_factors"],
        "n_rows": grouping["n_rows"],
        "groups": named,
        "gk_metrics": _GK_METRICS,
        "metric_cols": grouping["metric_cols"],
    }
    (out_dir / "grouping.json").write_text(json.dumps(to_write, indent=2))

    loadings = np.asarray(grouping["loadings"])
    loadings_df = pl.DataFrame(
        {
            "metric": grouping["metric_cols"],
            **{f"factor_{i + 1}": loadings[:, i] for i in range(loadings.shape[1])},
        }
    )
    loadings_df.write_parquet(out_dir / "loadings.parquet")
    print(f"wrote grouping.json and loadings.parquet (k={grouping['n_factors']})")
    for g, ms in named.items():
        print(f"  {g}: {ms}")


def main() -> None:
    df = pl.read_parquet("data/artifacts/player_season.parquet")
    grouping = fit_grouping(df)
    write_grouping(grouping)


if __name__ == "__main__":
    main()
