"""Panel A — player identity + headline fpV/90 + per-category decomposition.

Design: mirror Panel B's grammar so the card reads as one grid. Panel B lays
out `label | ridge | value` rows with `left=0.28` and `right=0.86` figure
guides. Panel A uses the same guides, a header strip across the top, and one
row per decomposition category (bars scaled to the max category, not stacked),
so Finishing / Creation / Progression / Defending land on the same vertical
label axis as Panel B's metric rows below.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from fpcard.metrics.percentiles import rank_within
from fpcard.render.theme import (
    CARD_BG,
    RULE,
    TEXT,
    TEXT_MUTED,
    configure_matplotlib,
    percentile_color,
)

# Shared horizontal guides with Panel B: label column ends at LEFT, bar
# column spans LEFT..RIGHT, value column starts at RIGHT.
LEFT = 0.28
RIGHT = 0.86

_CATEGORIES = ("finishing", "creation", "progression", "defending")
_CATEGORY_COLORS = {
    "finishing": "#0072B2",
    "creation": "#E69F00",
    "progression": "#009E73",
    "defending": "#CC79A7",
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
    figsize: tuple[float, float] = (8.0, 2.6),
) -> Figure:
    configure_matplotlib()
    value = value if value is not None else load_value()
    value = value.with_columns(rank_within(value, "fp_value_p90", "position").alias("pct"))
    focal = value.filter(pl.col("player_id") == focal_player_id)
    if focal.is_empty():
        raise ValueError(f"player_id {focal_player_id} not in value frame")
    focal = focal.row(0, named=True)

    fig = plt.figure(figsize=figsize, facecolor=CARD_BG)

    # Vertical layout: stacked rows with guaranteed spacing via GridSpec.
    # Row 5 (decomposition) nests a 4-row subgrid, one bar per category.
    outer = fig.add_gridspec(
        nrows=6,
        ncols=1,
        height_ratios=[0.14, 0.04, 0.22, 0.08, 0.48, 0.04],
        hspace=0.30,
        left=0.02,
        right=0.98,
        top=0.97,
        bottom=0.03,
    )

    _draw_header(fig.add_subplot(outer[0]), focal, season_label)
    _draw_rule(fig.add_subplot(outer[1]))
    _draw_hero(fig.add_subplot(outer[2]), focal)
    _draw_decomp_caption(fig.add_subplot(outer[3]))
    _draw_decomp_rows(fig, outer[4], focal)

    return fig


def _draw_header(ax, focal: dict, season_label: str | None) -> None:
    ax.axis("off")
    name = (focal.get("player_name") or "").upper()
    ax.text(
        0.02,
        0.5,
        name,
        transform=ax.transAxes,
        fontsize=13,
        color=TEXT,
        fontweight="bold",
        va="center",
        ha="left",
    )

    position = focal.get("position") or ""
    team = focal.get("team") or ""
    minutes = focal.get("minutes")
    parts = [f"{position} · {team}".strip(" ·")]
    if season_label:
        parts.append(season_label)
    if minutes is not None:
        parts.append(f"{minutes:.0f} min")
    ax.text(
        0.98,
        0.5,
        " · ".join(p for p in parts if p),
        transform=ax.transAxes,
        fontsize=8.5,
        color=TEXT_MUTED,
        va="center",
        ha="right",
    )


def _draw_rule(ax) -> None:
    ax.axis("off")
    ax.add_line(
        Line2D(
            [0.02, 0.98],
            [0.5, 0.5],
            transform=ax.transAxes,
            color=RULE,
            linewidth=0.8,
        )
    )


def _draw_hero(ax, focal: dict) -> None:
    """Hero stat row on one horizontal baseline:
    'fpV / 90'  1.57  (99)  percentile vs position

    'fpV / 90' right-aligns to the same LEFT guide that anchors the
    decomposition labels below, so the label column is consistent.
    """
    ax.axis("off")
    pct = focal.get("pct")

    # Label column — snap to same fig-x as decomposition labels.
    # Outer gridspec runs fig-x 0.02..0.98; decomp labels land at fig-x ≈ 0.27,
    # which is axes-x (0.27 - 0.02) / 0.96 ≈ 0.260 in this full-width row.
    ax.text(
        0.260,
        0.5,
        "fpV / 90",
        transform=ax.transAxes,
        fontsize=10,
        color=TEXT_MUTED,
        fontweight="semibold",
        va="center",
        ha="right",
    )

    # Big number — starts at the bar column's left guide (fig-x ≈ 0.289 →
    # axes-x ≈ 0.280 in this full-width row).
    ax.text(
        0.280,
        0.5,
        f"{focal['fp_value_p90']:.2f}",
        transform=ax.transAxes,
        fontsize=26,
        color=TEXT,
        fontweight="bold",
        family="DejaVu Sans Mono",
        va="center",
        ha="left",
    )

    if pct is None:
        return

    # Percentile chip — text with a circular bbox scales with the number and
    # is guaranteed round regardless of axes aspect.
    chip_x = 0.430
    ax.text(
        chip_x,
        0.5,
        f"{pct:.0f}",
        transform=ax.transAxes,
        fontsize=12,
        color="white",
        fontweight="bold",
        ha="center",
        va="center",
        family="DejaVu Sans Mono",
        bbox={
            "boxstyle": "circle,pad=0.35",
            "facecolor": percentile_color(pct),
            "edgecolor": "none",
        },
    )

    ax.text(
        chip_x + 0.040,
        0.5,
        "percentile vs position",
        transform=ax.transAxes,
        fontsize=9.5,
        color=TEXT_MUTED,
        va="center",
        ha="left",
    )


def _draw_decomp_caption(ax) -> None:
    ax.axis("off")
    ax.text(
        0.260,
        0.5,
        "VALUE DECOMPOSITION",
        transform=ax.transAxes,
        fontsize=7.5,
        color=TEXT_MUTED,
        fontweight="semibold",
        va="center",
        ha="right",
    )


def _draw_decomp_rows(fig, outer_spec, focal: dict) -> None:
    """Four stacked rows, each: `label | horizontal bar | signed value`.
    Bars share a common scale: the widest category becomes full-width, so
    visual length encodes relative contribution without a stacked bar.
    """
    cat_values = {c: float(focal[f"fp_{c}"]) for c in _CATEGORIES}
    max_v = max(max(v, 0.0) for v in cat_values.values()) or 1e-9

    sub = outer_spec.subgridspec(
        nrows=4,
        ncols=3,
        width_ratios=[LEFT, RIGHT - LEFT, 1.0 - RIGHT],
        hspace=0.35,
        wspace=0.0,
    )

    for i, cat in enumerate(_CATEGORIES):
        v = cat_values[cat]
        color = _CATEGORY_COLORS[cat]

        ax_label = fig.add_subplot(sub[i, 0])
        ax_label.axis("off")
        ax_label.text(
            1.0 - (0.02 / LEFT),  # mirror Panel B's label offset (-0.01 at x=1.0)
            0.5,
            _CATEGORY_LABELS[cat],
            transform=ax_label.transAxes,
            fontsize=9.5,
            color=color,
            fontweight="semibold",
            va="center",
            ha="right",
        )

        ax_bar = fig.add_subplot(sub[i, 1])
        ax_bar.set_xlim(0, 1)
        ax_bar.set_ylim(0, 1)
        ax_bar.axis("off")
        # Track (faint full-width rectangle) to give the empty region weight.
        ax_bar.add_patch(
            Rectangle(
                (0, 0.35),
                1.0,
                0.30,
                transform=ax_bar.transAxes,
                facecolor=RULE,
                edgecolor="none",
                alpha=0.5,
            )
        )
        frac = max(v, 0.0) / max_v
        ax_bar.add_patch(
            Rectangle(
                (0, 0.25),
                frac,
                0.50,
                transform=ax_bar.transAxes,
                facecolor=color,
                edgecolor="none",
            )
        )

        ax_value = fig.add_subplot(sub[i, 2])
        ax_value.axis("off")
        ax_value.text(
            0.02 / (1.0 - RIGHT),  # mirror Panel B's value offset (+0.02 past right edge)
            0.5,
            f"{v:+.2f}",
            transform=ax_value.transAxes,
            fontsize=9.5,
            color=color,
            fontweight="semibold",
            family="DejaVu Sans Mono",
            va="center",
            ha="left",
        )
