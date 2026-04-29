"""Panel B: grouped per-metric density ridges with the focal player marked.

The replacement for the radar's polygon. Each row is a metric; the peer
distribution is drawn as a thin grey density ridge, and the focal player is a
filled dot at their raw per-90 value. Colour encodes percentile rank.

Metrics are sorted into the empirically-derived factor groups from
`data/artifacts/grouping.json`. Each group gets a header showing its mean
percentile across the group's metrics — the "fingerprint strap".
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from fpcard.metrics.peer_kde import gaussian_kde
from fpcard.metrics.percentiles import rank_within
from fpcard.render.theme import (
    DIST_STRIP,
    FOCAL,
    RULE,
    TEXT,
    TEXT_MUTED,
    configure_matplotlib,
    percentile_color,
)

# Map bare metric names (as stored in grouping.json) to the column name in
# player_season.parquet that we display and percentile.
_METRIC_COLUMN: dict[str, str] = {
    "xa": "xa_p90",
    "key passes": "key_passes_p90",
    "progressive passes": "progressive_passes_p90",
    "passes into final third": "passes_into_final_third_p90",
    "passes into box": "passes_into_box_p90",
    "crosses": "crosses_p90",
    "through balls": "through_balls_p90",
    "progressive carries": "progressive_carries_p90",
    "clearances": "clearances_p90",
    "ball recoveries": "ball_recoveries_p90",
    "dribbles completed": "dribbles_completed_p90",
    "dispossessed": "dispossessed_p90",
    "miscontrols": "miscontrols_p90",
    "tackles won": "tackles_won_p90",
    "interceptions": "interceptions_p90",
    "blocks": "blocks_p90",
    "pressures": "pressures_p90",
    "aerials won": "aerials_won_p90",
    "shots": "shots_p90",
    "goals": "goals_p90",
    "xg": "xg_p90",
    "carries": "carries_p90",
    "pass pct": "pass_pct",
}

# Metrics where lower raw values are better (displayed pct is still high-is-good).
_LOWER_IS_BETTER = {"dispossessed", "miscontrols"}

# Nicer short display labels.
_METRIC_LABEL: dict[str, str] = {
    "xa": "xA",
    "key passes": "Key passes",
    "progressive passes": "Prog. passes",
    "passes into final third": "Passes → final 3rd",
    "passes into box": "Passes → box",
    "crosses": "Crosses",
    "through balls": "Through balls",
    "progressive carries": "Prog. carries",
    "clearances": "Clearances",
    "ball recoveries": "Ball recoveries",
    "dribbles completed": "Dribbles",
    "dispossessed": "Dispossessed",
    "miscontrols": "Miscontrols",
    "tackles won": "Tackles won",
    "interceptions": "Interceptions",
    "blocks": "Blocks",
    "pressures": "Pressures",
    "aerials won": "Aerials won",
    "shots": "Shots",
    "goals": "Goals",
    "xg": "xG",
    "carries": "Carries",
    "pass pct": "Pass %",
}


# Top-to-bottom display order: offense → defense. Includes the current
# Bayesian-CFA labels (possession, progression) and the older classical
# labels they replaced (ball_carrying), so the order is stable across either
# grouping artifact.
_GROUP_ORDER = (
    "finishing",
    "creation",
    "progression",
    "possession",
    "ball_carrying",
    "defending",
)


def _load_grouping(path: Path = Path("data/artifacts/grouping.json")) -> dict:
    return json.loads(path.read_text())


def _ordered_groups(groups: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    """Return (name, metrics) pairs in the canonical offense→defense order.
    Groups not in `_GROUP_ORDER` are appended after, preserving their original order.
    """
    by_rank = {name: i for i, name in enumerate(_GROUP_ORDER)}
    return sorted(groups.items(), key=lambda kv: by_rank.get(kv[0], len(by_rank)))


def _percentile_frame(season: pl.DataFrame, metrics: list[str]) -> pl.DataFrame:
    """Attach a `{metric}_pct` column per displayed metric, ranked within position."""
    out = season
    for m in metrics:
        higher = m not in _LOWER_IS_BETTER
        col = _METRIC_COLUMN[m]
        out = out.with_columns(
            rank_within(out, col, "position", higher_is_better=higher).alias(f"{m}__pct")
        )
    return out


def _draw_metric_row(
    ax: Axes,
    peer_values: np.ndarray,
    focal_value: float,
    focal_pct: float,
    label: str,
    raw_formatter: str = "{:.2f}",
) -> None:
    """One metric row: KDE ridge + focal dot + percentile number."""
    ax.set_facecolor("none")
    finite = np.isfinite(peer_values)
    peers = peer_values[finite]
    if len(peers) < 3:
        ax.axis("off")
        return

    # Use the 1st/99th peer percentiles as the ridge axis, so single outliers
    # don't flatten the shape.
    lo, hi = np.percentile(peers, [1, 99])
    span = max(hi - lo, 1e-6)
    pad = span * 0.08
    lo, hi = lo - pad, hi + pad
    grid = np.linspace(lo, hi, 200)
    density = gaussian_kde(peers, grid)

    ax.fill_between(grid, 0, density, color=DIST_STRIP, alpha=0.75, linewidth=0)
    ax.plot(grid, density, color=DIST_STRIP, linewidth=0.5, alpha=0.9)

    # Focal marker placed at its height on the ridge so it looks planted.
    fv = float(np.clip(focal_value, lo, hi))
    fd = np.interp(fv, grid, density)
    focal_color = percentile_color(focal_pct)
    ax.plot([fv, fv], [0, fd], color=focal_color, linewidth=1.25, alpha=0.9, clip_on=False)
    ax.scatter(
        [fv],
        [fd],
        s=42,
        color=focal_color,
        edgecolor=FOCAL,
        linewidths=0.6,
        zorder=5,
        clip_on=False,
    )

    ax.set_xlim(lo, hi)
    ax.set_ylim(0, density.max() * 1.25)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Left label, right-hand percentile + raw value.
    ax.text(
        -0.01,
        0.5,
        label,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=9,
        color=TEXT,
    )
    ax.text(
        1.02,
        0.5,
        f"{focal_pct:.0f}",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=10,
        color=percentile_color(focal_pct),
        fontweight="semibold",
        family="DejaVu Sans Mono",
    )
    ax.text(
        1.08,
        0.5,
        raw_formatter.format(focal_value),
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8,
        color=TEXT_MUTED,
        family="DejaVu Sans Mono",
    )


def _row_formatter(metric: str) -> str:
    if metric in ("pass pct",):
        return "{:.0%}"
    if metric in (
        "goals",
        "shots",
        "key passes",
        "crosses",
        "tackles won",
        "interceptions",
        "blocks",
        "clearances",
        "pressures",
        "ball recoveries",
        "aerials won",
        "progressive passes",
        "progressive carries",
        "dribbles completed",
        "dispossessed",
        "miscontrols",
        "passes into final third",
        "passes into box",
        "carries",
        "through balls",
    ):
        return "{:.1f}"
    return "{:.2f}"


def render_panel_b(
    focal_player_id: int,
    season: pl.DataFrame,
    grouping: dict | None = None,
    *,
    figsize: tuple[float, float] = (6.0, 9.5),
) -> Figure:
    configure_matplotlib()
    grouping = grouping or _load_grouping()
    focal = season.filter(pl.col("player_id") == focal_player_id)
    if focal.is_empty():
        raise ValueError(f"player_id {focal_player_id} not in season frame")
    focal_position = focal["position"][0]

    # Drop any grouping metric we don't have a display column for, then order
    # groups offense→defense for top-to-bottom reading.
    displayed_groups: dict[str, list[str]] = {}
    for g, metrics in _ordered_groups(grouping["groups"]):
        keep = [m for m in metrics if m in _METRIC_COLUMN]
        if keep:
            displayed_groups[g] = keep

    flat_metrics = [m for ms in displayed_groups.values() for m in ms]
    scored = _percentile_frame(season, flat_metrics)
    focal_scored = scored.filter(pl.col("player_id") == focal_player_id).row(0, named=True)
    peers = scored.filter(pl.col("position") == focal_position)

    # Layout: one axis per metric plus a header row per group. Header rows are
    # taller, with the header text anchored low — that puts whitespace above
    # each header so it visually belongs to the group below, not above.
    height_ratios: list[float] = []
    for ms in displayed_groups.values():
        height_ratios.append(1.8)
        height_ratios.extend([1.0] * len(ms))
    total_rows = len(height_ratios)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        total_rows,
        1,
        hspace=0.2,
        left=0.28,
        right=0.86,
        top=0.97,
        bottom=0.02,
        height_ratios=height_ratios,
    )

    row = 0
    for g, metrics in displayed_groups.items():
        group_pcts = [
            float(focal_scored[f"{m}__pct"])
            for m in metrics
            if focal_scored[f"{m}__pct"] is not None
        ]
        group_mean = float(np.mean(group_pcts)) if group_pcts else float("nan")

        hax = fig.add_subplot(gs[row])
        hax.axis("off")
        hax.text(
            -0.01,
            0.18,
            g.replace("_", " ").upper(),
            transform=hax.transAxes,
            ha="right",
            va="center",
            fontsize=10,
            color=TEXT,
            fontweight="semibold",
        )
        hax.text(
            1.02,
            0.18,
            f"{group_mean:.0f}",
            transform=hax.transAxes,
            ha="left",
            va="center",
            fontsize=11,
            color=percentile_color(group_mean),
            fontweight="bold",
            family="DejaVu Sans Mono",
        )
        # Light horizontal rule under the group header, close to the metrics below.
        hax.axhline(0.05, color=RULE, linewidth=0.5)
        row += 1
        for m in metrics:
            ax = fig.add_subplot(gs[row])
            col = _METRIC_COLUMN[m]
            peer_vals = peers[col].to_numpy()
            fval = float(focal_scored[col]) if focal_scored[col] is not None else float("nan")
            fpct = (
                float(focal_scored[f"{m}__pct"])
                if focal_scored[f"{m}__pct"] is not None
                else float("nan")
            )
            _draw_metric_row(
                ax,
                peer_vals,
                fval,
                fpct,
                _METRIC_LABEL.get(m, m),
                raw_formatter=_row_formatter(m),
            )
            row += 1
    return fig
