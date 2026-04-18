"""Panel A — composite headline value + additive decomposition bars.

Displays `fp_value/90` for the focal player with its percentile rank on a thin
strip, then a horizontal stacked bar breaking the total into finishing,
creation, progression, and defending contributions. Categories match the
Phase-3 factor groups so A and B tell a consistent story.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure

from fpcard.metrics.percentiles import rank_within
from fpcard.render.theme import (
    RULE,
    TEXT,
    TEXT_MUTED,
    configure_matplotlib,
    percentile_color,
)

_CATEGORY_COLORS = {
    "finishing": percentile_color(92),
    "creation": percentile_color(78),
    "progression": percentile_color(60),
    "defending": percentile_color(30),
}
_CATEGORY_LABELS = {
    "finishing": "Finishing",
    "creation": "Creation",
    "progression": "Progression",
    "defending": "Defending",
}


def load_value(path: Path = Path("data/artifacts/value.parquet")) -> pl.DataFrame:
    return pl.read_parquet(path)


def render_panel_a(
    focal_player_id: int,
    value: pl.DataFrame | None = None,
    *,
    figsize: tuple[float, float] = (10.0, 1.4),
) -> Figure:
    configure_matplotlib()
    value = value if value is not None else load_value()
    value = value.with_columns(rank_within(value, "fp_value_p90", "position").alias("pct"))
    focal = value.filter(pl.col("player_id") == focal_player_id)
    if focal.is_empty():
        raise ValueError(f"player_id {focal_player_id} not in value frame")
    focal = focal.row(0, named=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    # ── Headline (left) ────────────────────────────────────────────────────
    ax.text(
        0.0, 0.78, "fpV / 90", transform=ax.transAxes, fontsize=9, color=TEXT_MUTED, va="bottom"
    )
    ax.text(
        0.0,
        0.10,
        f"{focal['fp_value_p90']:.2f}",
        transform=ax.transAxes,
        fontsize=36,
        color=TEXT,
        va="bottom",
        fontweight="bold",
        family="DejaVu Sans Mono",
    )
    pct = focal["pct"]
    if pct is not None:
        ax.text(
            0.18,
            0.20,
            f"{pct:.0f}",
            transform=ax.transAxes,
            fontsize=20,
            color=percentile_color(pct),
            va="bottom",
            fontweight="semibold",
            family="DejaVu Sans Mono",
        )
        ax.text(
            0.18,
            0.08,
            "pct vs pos",
            transform=ax.transAxes,
            fontsize=8,
            color=TEXT_MUTED,
            va="bottom",
        )

    # ── Stacked decomposition (right) ──────────────────────────────────────
    bar_left, bar_right = 0.30, 0.98
    bar_y, bar_h = 0.38, 0.18
    total = max(focal["fp_value_p90"], 1e-9)
    cursor = bar_left
    for cat in ("finishing", "creation", "progression", "defending"):
        v = float(focal[f"fp_{cat}"])
        width = (bar_right - bar_left) * (max(v, 0) / total)
        ax.add_patch(
            plt.Rectangle(
                (cursor, bar_y),
                width,
                bar_h,
                transform=ax.transAxes,
                facecolor=_CATEGORY_COLORS[cat],
                edgecolor="none",
            )
        )
        # Label inside the segment if wide enough.
        if width > 0.05:
            ax.text(
                cursor + width / 2,
                bar_y + bar_h / 2,
                f"{_CATEGORY_LABELS[cat]}  {v:+.2f}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#FFFFFF",
                fontweight="semibold",
            )
        cursor += width

    # Axis rule below the bar.
    ax.plot(
        [bar_left, bar_right],
        [bar_y - 0.04, bar_y - 0.04],
        transform=ax.transAxes,
        color=RULE,
        linewidth=0.5,
    )
    ax.text(
        bar_left,
        bar_y + bar_h + 0.05,
        "VALUE DECOMPOSITION",
        transform=ax.transAxes,
        fontsize=9,
        color=TEXT,
        fontweight="semibold",
        va="bottom",
    )
    return fig
