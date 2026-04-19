"""Panel A — headline composite value, decomposition, and player identity.

Left column: `fpV/90` with percentile, then the additive decomposition bar
directly below. Right column: player identity (name, position · team,
season · minutes) — absorbed into Panel A so we don't need a separate card
header row.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure

from fpcard.metrics.percentiles import rank_within
from fpcard.render.theme import (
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
    season_label: str | None = None,
    figsize: tuple[float, float] = (6.8, 1.8),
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

    _draw_score_and_decomposition(ax, focal)
    _draw_player_identity(ax, focal, season_label)
    return fig


def _draw_score_and_decomposition(ax, focal: dict) -> None:
    """Left column, top-to-bottom: label row, big number + percentile chip,
    decomposition caption, stacked bar, legend row. Every row has its own
    explicit y so adjacent elements don't collide at small panel heights.
    """
    # y positions (0 = bottom, 1 = top)
    y_label = 0.95
    y_number_base = 0.55  # baseline of the big number
    y_pct_label = 0.48  # "pct vs pos" baseline
    y_caption = 0.36
    y_bar_top = 0.30
    y_bar_bottom = 0.18
    y_legend = 0.08

    # Row 1: little label
    ax.text(
        0.0,
        y_label,
        "fpV / 90",
        transform=ax.transAxes,
        fontsize=9,
        color=TEXT_MUTED,
        va="top",
    )
    # Row 2: big number + percentile chip
    ax.text(
        0.0,
        y_number_base,
        f"{focal['fp_value_p90']:.2f}",
        transform=ax.transAxes,
        fontsize=20,
        color=TEXT,
        va="baseline",
        fontweight="bold",
        family="DejaVu Sans Mono",
    )
    pct = focal["pct"]
    if pct is not None:
        ax.text(
            0.20,
            y_number_base,
            f"{pct:.0f}",
            transform=ax.transAxes,
            fontsize=13,
            color=percentile_color(pct),
            va="baseline",
            fontweight="semibold",
            family="DejaVu Sans Mono",
        )
        ax.text(
            0.20,
            y_pct_label,
            "pct vs pos",
            transform=ax.transAxes,
            fontsize=7,
            color=TEXT_MUTED,
            va="top",
        )

    # Decomposition caption (bar spans most of the width since player info
    # is anchored to a single short row on the top half)
    bar_left, bar_right = 0.0, 0.95
    ax.text(
        bar_left,
        y_caption,
        "VALUE DECOMPOSITION",
        transform=ax.transAxes,
        fontsize=7,
        color=TEXT_MUTED,
        fontweight="semibold",
        va="top",
    )

    # Stacked bar
    bar_h = y_bar_top - y_bar_bottom
    total = max(focal["fp_value_p90"], 1e-9)
    cursor = bar_left
    segments = []
    for cat in ("finishing", "creation", "progression", "defending"):
        v = float(focal[f"fp_{cat}"])
        width = (bar_right - bar_left) * (max(v, 0) / total)
        ax.add_patch(
            plt.Rectangle(
                (cursor, y_bar_bottom),
                width,
                bar_h,
                transform=ax.transAxes,
                facecolor=_CATEGORY_COLORS[cat],
                edgecolor="none",
            )
        )
        segments.append((cat, v, cursor, width))
        cursor += width

    # Legend row: abbreviated labels so the row fits within the narrow bar width.
    legend_parts = [f"{_CATEGORY_LABELS[cat]} {v:+.2f}" for cat, v, *_ in segments]
    ax.text(
        bar_left,
        y_legend,
        "   ".join(legend_parts),
        transform=ax.transAxes,
        fontsize=7,
        color=TEXT,
        va="baseline",
        family="DejaVu Sans Mono",
    )


def _draw_player_identity(ax, focal: dict, season_label: str | None) -> None:
    """Right column: name (big), position · team, season · minutes.

    Y positions mirror the left column so the two sides read in sync.
    """
    name = focal.get("player_name") or ""
    position = focal.get("position") or ""
    team = focal.get("team") or ""
    minutes = focal.get("minutes")
    minutes_str = f"{minutes:.0f} min" if minutes is not None else ""

    # Sit the identity block immediately to the right of the "pct vs pos" label
    # — no empty column between the fpV cluster and the player info.
    id_x = 0.30
    ax.text(
        id_x,
        0.95,
        name.upper(),
        transform=ax.transAxes,
        fontsize=10,
        color=TEXT,
        fontweight="bold",
        va="top",
    )
    # Collapse the two sub-lines into one compact muted row.
    sub_parts = [f"{position} · {team}".strip(" ·")]
    if season_label:
        sub_parts.append(season_label)
    if minutes_str:
        sub_parts.append(minutes_str)
    ax.text(
        id_x,
        0.78,
        " · ".join(p for p in sub_parts if p),
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_MUTED,
        va="top",
    )
