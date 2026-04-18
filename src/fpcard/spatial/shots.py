"""xG-weighted shot map for Panel C, for {CF, AM, W} focal players."""

from __future__ import annotations

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure
from mplsoccer import VerticalPitch

from fpcard.render.theme import PANEL_BG, TEXT, TEXT_MUTED, percentile_color

_GOAL_COLOR = percentile_color(95)  # blue
_OTHER_COLOR = "#BDBDBD"


def shot_map(events: pl.DataFrame, *, figsize: tuple[float, float] = (4.0, 5.5)) -> Figure:
    shots = events.filter(pl.col("type") == "Shot").drop_nulls(["start_x", "start_y"])
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color=PANEL_BG,
        line_color=TEXT_MUTED,
        linewidth=0.8,
        pad_bottom=2,
    )
    fig, ax = pitch.draw(figsize=figsize)

    if shots.is_empty():
        ax.set_title("SHOT MAP · no shots", fontsize=10, color=TEXT, loc="left", pad=8)
        return fig

    xs = shots["start_x"].to_numpy()
    ys = shots["start_y"].to_numpy()
    xgs = shots["shot_statsbomb_xg"].to_numpy()
    outcomes = shots["shot_outcome"].to_list()
    # Size scale: minimum 30, scale up to 300 for xG=1.
    sizes = 30 + xgs * 270
    colors = [_GOAL_COLOR if o == "Goal" else _OTHER_COLOR for o in outcomes]
    edge = ["#1E1E1E" if o == "Goal" else "#9A9A9A" for o in outcomes]

    pitch.scatter(
        xs, ys, s=sizes, c=colors, edgecolors=edge, linewidths=0.6, alpha=0.85, ax=ax, zorder=3
    )

    total_xg = float(xgs.sum())
    goals = sum(o == "Goal" for o in outcomes)
    subtitle = f"{len(shots)} shots · {total_xg:.1f} xG · {goals} goals"
    ax.set_title(
        f"SHOT MAP (xG-weighted)\n{subtitle}",
        fontsize=9,
        color=TEXT,
        loc="left",
        pad=6,
    )
    return fig


_ = plt  # keep import for fig layout side effects
