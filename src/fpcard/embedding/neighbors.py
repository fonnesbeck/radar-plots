"""Nearest-neighbor lookup in the baked PCA space.

Cosine distance on same-position players only — cross-position similarity is
noise. Runtime-only (no sklearn.decomposition import; just numpy + polars).
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _pc_matrix(df: pl.DataFrame) -> np.ndarray:
    cols = [c for c in df.columns if c.startswith("pc")]
    return df.select(cols).to_numpy()


def nearest_neighbors(
    focal_player_id: int,
    pca_scores: pl.DataFrame,
    k: int = 5,
) -> pl.DataFrame:
    """Return the top-k nearest neighbors by cosine similarity within the same position."""
    focal = pca_scores.filter(pl.col("player_id") == focal_player_id)
    if focal.is_empty():
        # Position not covered by the PCA (e.g. GK). Return empty result —
        # Panel D handles this gracefully.
        return pca_scores.head(0).with_columns(pl.lit(0.0).alias("similarity"))
    focal_position = focal["position"][0]

    cohort = pca_scores.filter(
        (pl.col("position") == focal_position) & (pl.col("player_id") != focal_player_id)
    )
    if cohort.is_empty():
        return cohort

    focal_vec = _pc_matrix(focal)[0]
    cohort_mat = _pc_matrix(cohort)

    fnorm = np.linalg.norm(focal_vec)
    cnorms = np.linalg.norm(cohort_mat, axis=1)
    # Guard against zero vectors (degenerate).
    denom = np.where((fnorm == 0) | (cnorms == 0), 1.0, fnorm * cnorms)
    sim = cohort_mat @ focal_vec / denom

    top_idx = np.argsort(-sim)[:k]
    return cohort[top_idx.tolist()].with_columns(pl.Series("similarity", sim[top_idx]))
