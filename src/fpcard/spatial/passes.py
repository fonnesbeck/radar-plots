"""Pass sonar + progressive-pass endpoint map for Panel C."""

from __future__ import annotations

import numpy as np
import polars as pl
from matplotlib.figure import Figure
from mplsoccer import VerticalPitch

from fpcard.render.theme import PANEL_BG, TEXT, TEXT_MUTED, percentile_color


def pass_map(events: pl.DataFrame, *, figsize: tuple[float, float] = (4.0, 5.5)) -> Figure:
    passes = events.filter(
        (pl.col("type") == "Pass") & pl.col("pass_outcome").is_null()  # successful passes
    ).drop_nulls(["start_x", "start_y", "pass_end_x", "pass_end_y"])
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        pitch_color=PANEL_BG,
        line_color=TEXT_MUTED,
        linewidth=0.8,
    )
    fig, ax = pitch.draw(figsize=figsize)

    if passes.is_empty():
        ax.set_title("PASSES · none", fontsize=10, color=TEXT, loc="left", pad=8)
        return fig

    progressive = passes.filter(pl.col("progressive_pass"))
    ordinary = passes.filter(~pl.col("progressive_pass"))

    if not ordinary.is_empty():
        pitch.lines(
            ordinary["start_x"].to_numpy(),
            ordinary["start_y"].to_numpy(),
            ordinary["pass_end_x"].to_numpy(),
            ordinary["pass_end_y"].to_numpy(),
            color="#DADADA",
            linewidth=0.4,
            alpha=0.35,
            ax=ax,
            zorder=1,
        )

    if not progressive.is_empty():
        pitch.lines(
            progressive["start_x"].to_numpy(),
            progressive["start_y"].to_numpy(),
            progressive["pass_end_x"].to_numpy(),
            progressive["pass_end_y"].to_numpy(),
            color=percentile_color(85),
            linewidth=1.0,
            alpha=0.75,
            comet=True,
            ax=ax,
            zorder=2,
        )
        pitch.scatter(
            progressive["pass_end_x"].to_numpy(),
            progressive["pass_end_y"].to_numpy(),
            color=percentile_color(85),
            s=16,
            alpha=0.85,
            ax=ax,
            zorder=3,
        )

    subtitle = f"{len(passes)} completed · {len(progressive)} progressive"
    ax.set_title(
        f"PASSES\n{subtitle}",
        fontsize=9,
        color=TEXT,
        loc="left",
        pad=6,
    )
    return fig


_ = np  # preserved for future sonar-density overlay
