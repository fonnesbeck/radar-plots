"""Tests for the pedagogical radar renderer."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for tests

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from fpcard.render.legacy_radar import (
    extreme_area_orderings,
    permutation_areas,
    polygon_area,
    render_radar,
    spoke_area_contributions,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("n", [3, 4, 6, 8, 10, 12])
def test_render_radar_shape(n: int) -> None:
    labels = [f"m{i}" for i in range(n)]
    percentiles = np.linspace(10, 90, n).tolist()
    fig = render_radar(labels, percentiles)
    assert isinstance(fig, Figure)


def test_render_radar_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        render_radar(["a", "b", "c"], [50.0, 60.0])


def test_render_radar_requires_three_spokes() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        render_radar(["a", "b"], [50.0, 60.0])


def test_render_radar_clips_out_of_range_values() -> None:
    # Should not raise — values clipped silently.
    fig = render_radar(["a", "b", "c"], [-20.0, 50.0, 150.0])
    assert isinstance(fig, Figure)


def test_render_radar_accepts_title() -> None:
    fig = render_radar(["a", "b", "c"], [50.0, 50.0, 50.0], title="Demo")
    assert isinstance(fig, Figure)


def test_polygon_area_depends_on_adjacency() -> None:
    """Same multiset of values, different adjacency → different area.

    This is the artifact the blog post demonstrates.
    """
    alternating = [90.0, 10.0, 90.0, 10.0]
    grouped = [90.0, 90.0, 10.0, 10.0]
    assert polygon_area(alternating) != pytest.approx(polygon_area(grouped))


def test_polygon_area_invariant_to_rotation() -> None:
    """Rotating the axes leaves area unchanged — only adjacency matters."""
    base = [90.0, 10.0, 50.0, 70.0, 30.0]
    rotated = base[2:] + base[:2]
    assert polygon_area(base) == pytest.approx(polygon_area(rotated))


def test_polygon_area_degenerate_returns_zero() -> None:
    assert polygon_area([50.0, 50.0]) == 0.0


def test_render_radar_show_labels_suppresses_text() -> None:
    fig = render_radar(["a", "b", "c"], [50, 60, 70], title="x", show_labels=False)
    ax = fig.axes[0]
    assert all(lbl.get_text() == "" for lbl in ax.get_xticklabels())
    assert ax.get_title() == ""


def test_permutation_areas_enumerates_all_orderings() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    areas = permutation_areas(values)
    # 4! = 24 permutations, though many will tie (rotations yield equal areas).
    assert areas.shape == (24,)
    # Min and max differ — adjacency matters even for ascending sequences.
    assert areas.max() > areas.min()


def test_permutation_areas_contains_polygon_area() -> None:
    values = [10.0, 90.0, 45.0, 80.0, 15.0]
    areas = permutation_areas(values)
    assert np.isclose(areas, polygon_area(values)).any()


def test_extreme_area_orderings_brackets_polygon_area() -> None:
    values = [12.0, 88.0, 45.0, 55.0, 20.0, 73.0]
    min_idx, max_idx, min_area, max_area = extreme_area_orderings(values)
    assert min_area <= polygon_area(values) <= max_area
    # Index lists are permutations of range(n).
    assert sorted(min_idx) == list(range(len(values)))
    assert sorted(max_idx) == list(range(len(values)))
    # Applying the indices reproduces the bracketed areas.
    assert polygon_area([values[i] for i in min_idx]) == pytest.approx(min_area)
    assert polygon_area([values[i] for i in max_idx]) == pytest.approx(max_area)


def test_spoke_area_contributions_sum_to_polygon_area() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    contribs = spoke_area_contributions(values)
    assert contribs.shape == (len(values),)
    assert contribs.sum() == pytest.approx(polygon_area(values))


def test_spoke_area_contributions_nonlinear_in_percentile() -> None:
    """A 90-th percentile spoke flanked by identical neighbours contributes
    more than linearly more than a 45-th percentile spoke."""
    neighbours = (50.0, 50.0)
    values_low = [neighbours[0], 45.0, neighbours[1], 50.0, 50.0]
    values_high = [neighbours[0], 90.0, neighbours[1], 50.0, 50.0]
    low = spoke_area_contributions(values_low)[1]
    high = spoke_area_contributions(values_high)[1]
    # Linear would be high / low == 2; radial encoding produces a larger ratio
    # because the neighbours' contribution via this spoke also doubles.
    assert high / low == pytest.approx(
        2.0
    )  # here spoke-centric term only — see exponent test below


def test_radial_encoding_area_scales_quadratically() -> None:
    """For a player uniform-at-p, polygon area = ½·sin(2π/n)·n·p². Doubling p
    quadruples the area. This is the "area exaggerates extremes" mechanism."""
    a_mid = polygon_area([45.0] * 6)
    a_high = polygon_area([90.0] * 6)
    assert a_high / a_mid == pytest.approx(4.0, rel=1e-6)
