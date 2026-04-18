"""Per-position PCA over the shrunk, z-scored metric matrix.

Each position cohort gets its own PCA fit, since stylistic similarity only makes
sense within a positional role. Goalkeeper metrics are handled separately with
a dedicated GK feature set.

Writes `pca_scores.parquet` (player_id, position, pc1..pcK) for runtime k-NN.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.decomposition import PCA

from fpcard.bake.grouping import (
    _OUTFIELD_COUNT_METRICS,
    _OUTFIELD_POSITIONS,
    shrink_all_metrics,
)

N_COMPONENTS = 5


def _z_within(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    out = df
    for c in cols:
        out = out.with_columns(
            (
                (pl.col(c) - pl.col(c).mean().over("position")) / pl.col(c).std().over("position")
            ).alias(f"{c}_z")
        )
    return out


def fit_and_score_positional_pca(df: pl.DataFrame, min_minutes: int = 450) -> pl.DataFrame:
    """Fit a PCA per position on the shrunk z-scored metric set; return scores."""
    df = df.filter(pl.col("minutes") >= min_minutes)
    outfield = df.filter(pl.col("position").is_in(_OUTFIELD_POSITIONS))
    outfield = shrink_all_metrics(outfield)

    metric_cols = [f"{c}_sr90" for c in _OUTFIELD_COUNT_METRICS] + ["pass_pct_sb"]
    outfield = _z_within(outfield, metric_cols)
    z_cols = [f"{c}_z" for c in metric_cols]

    parts: list[pl.DataFrame] = []
    for pos in _OUTFIELD_POSITIONS:
        cohort = outfield.filter(pl.col("position") == pos)
        if len(cohort) < N_COMPONENTS + 2:
            continue
        X = cohort.select(z_cols).to_numpy()  # noqa: N806
        # Replace residual NaNs with column means (z=0).
        col_means = np.nanmean(X, axis=0)
        mask = np.isnan(X)
        X = np.where(mask, col_means, X)  # noqa: N806
        k = min(N_COMPONENTS, X.shape[1], max(1, X.shape[0] - 1))
        pca = PCA(n_components=k, random_state=0)
        scores = pca.fit_transform(X)
        # Pad to N_COMPONENTS columns for a uniform schema across positions.
        if k < N_COMPONENTS:
            scores = np.hstack([scores, np.zeros((scores.shape[0], N_COMPONENTS - k))])
        parts.append(
            pl.DataFrame(
                {
                    "player_id": cohort["player_id"],
                    "player_name": cohort["player_name"],
                    "team": cohort["team"],
                    "position": cohort["position"],
                    "minutes": cohort["minutes"],
                    **{f"pc{i + 1}": scores[:, i] for i in range(N_COMPONENTS)},
                }
            )
        )
    return pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()


def write_pca_scores(df: pl.DataFrame, out_dir: Path = Path("data/artifacts")) -> None:
    scores = fit_and_score_positional_pca(df)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "pca_scores.parquet"
    scores.write_parquet(path)
    print(f"wrote {path} ({len(scores)} rows, {N_COMPONENTS} components)")


def main() -> None:
    df = pl.read_parquet("data/artifacts/player_season.parquet")
    write_pca_scores(df)


if __name__ == "__main__":
    main()
