"""Panel D: top-5 nearest neighbours from the baked PCA embedding.

Renders a ranked list with team, similarity score, and a "stylistic drift"
indicator when the similarity drop between consecutive neighbours exceeds a
threshold — so readers can see where the cohort thins out rather than trusting
the list uniformly.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from fpcard.embedding.neighbors import nearest_neighbors
from fpcard.render.theme import RULE, TEXT, TEXT_MUTED, configure_matplotlib

_DRIFT_THRESHOLD = 0.05  # similarity drop between consecutive rows that triggers "drift"


def load_pca_scores(path: Path = Path("data/artifacts/pca_scores.parquet")) -> pl.DataFrame:
    return pl.read_parquet(path)


def render_panel_d(
    focal_player_id: int,
    pca_scores: pl.DataFrame | None = None,
    *,
    k: int = 5,
    figsize: tuple[float, float] = (6.0, 2.2),
) -> Figure:
    configure_matplotlib()
    pca_scores = pca_scores if pca_scores is not None else load_pca_scores()
    neighbors = nearest_neighbors(focal_player_id, pca_scores, k=k)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")
    ax.text(
        0.0,
        1.0,
        "NEAREST NEIGHBOURS",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=TEXT,
        fontweight="semibold",
    )
    ax.text(
        1.0,
        1.0,
        f"PCA · cosine · {neighbors['position'][0] if len(neighbors) else ''}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=TEXT_MUTED,
    )

    if neighbors.is_empty():
        ax.text(
            0.5, 0.5, "no peers in cohort", transform=ax.transAxes, ha="center", color=TEXT_MUTED
        )
        return fig

    sims = neighbors["similarity"].to_numpy()
    # Format team names to a uniform width and truncate long player names.
    y0, y_step = 0.85, 0.18
    for i, row in enumerate(neighbors.iter_rows(named=True)):
        y = y0 - i * y_step
        rank = f"{i + 1}."
        name = row["player_name"]
        if len(name) > 24:
            name = name[:22] + "…"
        team = row["team"] or ""
        sim = row["similarity"]

        drift = i > 0 and (sims[i - 1] - sims[i]) > _DRIFT_THRESHOLD

        ax.text(
            0.0,
            y,
            rank,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=9,
            color=TEXT_MUTED,
            family="DejaVu Sans Mono",
        )
        ax.text(
            0.06, y, name, transform=ax.transAxes, ha="left", va="center", fontsize=10, color=TEXT
        )
        ax.text(
            0.58,
            y,
            team,
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=9,
            color=TEXT_MUTED,
        )
        ax.text(
            0.90,
            y,
            f"{sim:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=10,
            color=TEXT,
            fontweight="semibold",
            family="DejaVu Sans Mono",
        )
        if drift:
            ax.text(
                0.92,
                y,
                "← drift",
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=8,
                color=TEXT_MUTED,
                style="italic",
            )

    # Light top rule under the title.
    ax.plot([0, 1], [0.94, 0.94], color=RULE, linewidth=0.5, transform=ax.transAxes)
    return fig


__all__ = ["load_pca_scores", "render_panel_d"]
_ = np  # keep numpy import even if unused in future pruning
