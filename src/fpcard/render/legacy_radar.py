"""Pedagogical radar renderer — the thing the rest of this project replaces.

Used by the blog notebook to stage the critique: hand it percentiles, watch the
polygon change under axis permutations. Deliberately plain matplotlib — no theme
niceties, no peer distributions, no per-position shrinkage. This is what the bad
version looks like.
"""

from __future__ import annotations

from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

RADAR_FILL = "#2A60A8"
RADAR_EDGE = "#1B3E6F"
RADAR_GRID = "#D0D0D0"
RADAR_TEXT = "#333333"


def render_radar(
    labels: list[str],
    percentiles: list[float],
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (3.2, 3.2),
    dpi: int = 120,
    show_labels: bool = True,
    fill_color: str = RADAR_FILL,
    edge_color: str = RADAR_EDGE,
) -> Figure:
    """Render a polar-coordinate radar polygon for a sequence of percentiles.

    The spokes are drawn in the order given — swapping adjacent entries changes
    the polygon shape without changing any underlying number, which is the
    point. Values are clipped to [0, 100]. When ``show_labels=False`` both the
    axis labels and the title are suppressed, giving a Rorschach-style
    labelless polygon.
    """
    if len(labels) != len(percentiles):
        raise ValueError(
            f"labels and percentiles must be the same length "
            f"(got {len(labels)} labels, {len(percentiles)} values)"
        )
    n = len(labels)
    if n < 3:
        raise ValueError(f"radar needs at least 3 spokes (got {n})")

    values = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

    closed_angles = np.concatenate([angles, angles[:1]])
    closed_values = np.concatenate([values, values[:1]])

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.plot(closed_angles, closed_values, color=edge_color, linewidth=1.4)
    ax.fill(closed_angles, closed_values, color=fill_color, alpha=0.35)

    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75])
    ax.set_yticklabels([], fontsize=7, color=RADAR_TEXT)
    ax.set_xticks(angles)
    if show_labels:
        ax.set_xticklabels(labels, fontsize=8, color=RADAR_TEXT)
    else:
        ax.set_xticklabels([""] * n)
    ax.tick_params(axis="x", pad=4)
    ax.grid(color=RADAR_GRID, linewidth=0.5)
    ax.spines["polar"].set_color(RADAR_GRID)
    ax.spines["polar"].set_linewidth(0.5)

    if title and show_labels:
        ax.set_title(title, fontsize=10, color=RADAR_TEXT, pad=12)

    fig.tight_layout()
    return fig


def polygon_area(percentiles: list[float]) -> float:
    """Area of the closed polygon for the given radial values at equal angular steps.

    Useful for demonstrating that area depends on axis adjacency, not just the
    multiset of values. Uses the standard polar-polygon area formula
    A = ½ · sin(2π/n) · Σ r_i · r_{i+1}.
    """
    values = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
    n = len(values)
    if n < 3:
        return 0.0
    shifted = np.roll(values, -1)
    return 0.5 * np.sin(2 * np.pi / n) * float(np.sum(values * shifted))


def permutation_areas(percentiles: list[float]) -> np.ndarray:
    """Polygon area for every permutation of the given percentile multiset.

    Vectorized over all n! orderings. For n ≤ 9 this runs in well under a
    second even in pyodide; for n = 10 it allocates ~29M floats and should
    be sampled instead. Raises if n > 9.
    """
    values = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
    n = len(values)
    if n < 3:
        return np.zeros(1)
    if n > 9:
        raise ValueError(f"full enumeration of {n}! permutations is too expensive; sample instead")
    perm_index = np.array(list(permutations(range(n))), dtype=np.int64)
    permuted = values[perm_index]
    shifted = np.roll(permuted, -1, axis=1)
    return 0.5 * np.sin(2 * np.pi / n) * np.sum(permuted * shifted, axis=1)


def extreme_area_orderings(
    percentiles: list[float],
) -> tuple[list[int], list[int], float, float]:
    """Return (min-area perm indices, max-area perm indices, min-area, max-area).

    The index lists are positions into the input ``percentiles`` — caller can
    then line up labels and values without any float-equality matching.
    """
    values = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
    n = len(values)
    if n < 3:
        return list(range(n)), list(range(n)), 0.0, 0.0
    if n > 9:
        raise ValueError(f"full enumeration of {n}! permutations is too expensive; sample instead")
    perm_index = np.array(list(permutations(range(n))), dtype=np.int64)
    permuted = values[perm_index]
    shifted = np.roll(permuted, -1, axis=1)
    areas = 0.5 * np.sin(2 * np.pi / n) * np.sum(permuted * shifted, axis=1)
    i_min = int(np.argmin(areas))
    i_max = int(np.argmax(areas))
    return (
        perm_index[i_min].tolist(),
        perm_index[i_max].tolist(),
        float(areas[i_min]),
        float(areas[i_max]),
    )


def spoke_area_contributions(percentiles: list[float]) -> np.ndarray:
    """Per-spoke contribution to the polygon area, in the given ordering.

    Each spoke participates in exactly two adjacency terms, so its
    contribution is ½ · sin(2π/n) · r_i · (r_{i-1} + r_{i+1}) / 2 — the
    half comes from each adjacency being shared with a neighbour. Summed
    contributions equal ``polygon_area(percentiles)``.
    """
    values = np.clip(np.asarray(percentiles, dtype=float), 0, 100)
    n = len(values)
    if n < 3:
        return np.zeros(n)
    prev_vals = np.roll(values, 1)
    next_vals = np.roll(values, -1)
    return 0.25 * np.sin(2 * np.pi / n) * values * (prev_vals + next_vals)
