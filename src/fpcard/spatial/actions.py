"""Action-location heatmap for CB focal players (and GK fallback)."""

from __future__ import annotations

import polars as pl
from matplotlib.figure import Figure
from mplsoccer import VerticalPitch

from fpcard.render.theme import DIVERGING, PANEL_BG, TEXT, TEXT_MUTED


def action_heatmap(events: pl.DataFrame, *, figsize: tuple[float, float] = (4.0, 5.5)) -> Figure:
    acts = events.drop_nulls(["start_x", "start_y"])
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        pitch_color=PANEL_BG,
        line_color=TEXT_MUTED,
        linewidth=0.8,
    )
    fig, ax = pitch.draw(figsize=figsize)

    if acts.is_empty():
        ax.set_title("ACTIONS · none", fontsize=10, color=TEXT, loc="left", pad=8)
        return fig

    bin_stat = pitch.bin_statistic(
        acts["start_x"].to_numpy(),
        acts["start_y"].to_numpy(),
        statistic="count",
        bins=(12, 8),
    )
    pitch.heatmap(bin_stat, ax=ax, cmap=DIVERGING, edgecolor=PANEL_BG, linewidth=0.5)

    ax.set_title(
        f"ACTION HEATMAP\n{len(acts)} ball actions",
        fontsize=9,
        color=TEXT,
        loc="left",
        pad=6,
    )
    return fig
