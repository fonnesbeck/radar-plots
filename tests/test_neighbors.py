"""Tests for embedding.neighbors."""

from __future__ import annotations

import numpy as np
import polars as pl

from fpcard.embedding.neighbors import nearest_neighbors


def _make_scores() -> pl.DataFrame:
    # Three CF-ish vectors: A and B are close (same style), C is far.
    # Plus one CB whose similarity should never be returned for a CF query.
    return pl.DataFrame(
        {
            "player_id": [1, 2, 3, 4],
            "player_name": ["A", "B", "C", "D"],
            "team": ["t1", "t2", "t3", "t4"],
            "position": ["CF", "CF", "CF", "CB"],
            "pc1": [1.0, 0.9, -1.0, 1.0],
            "pc2": [0.0, 0.1, 0.5, 0.0],
            "pc3": [0.2, 0.2, -0.3, 0.2],
        }
    )


def test_returns_same_position_only() -> None:
    scores = _make_scores()
    out = nearest_neighbors(1, scores, k=3)
    assert out["position"].to_list() == ["CF", "CF"]
    assert 4 not in out["player_id"].to_list()


def test_ranks_by_cosine() -> None:
    scores = _make_scores()
    out = nearest_neighbors(1, scores, k=2)
    # B is closer to A than C is.
    assert out["player_id"][0] == 2
    assert out["similarity"][0] > out["similarity"][1]


def test_excludes_focal() -> None:
    scores = _make_scores()
    out = nearest_neighbors(1, scores, k=5)
    assert 1 not in out["player_id"].to_list()


def test_empty_cohort() -> None:
    scores = _make_scores()
    # Remove all other CFs — only the focal remains.
    scores = scores.filter(pl.col("player_id").is_in([1, 4]))
    out = nearest_neighbors(1, scores, k=3)
    assert out.is_empty()


def test_cosine_values_in_unit_range() -> None:
    scores = _make_scores()
    out = nearest_neighbors(1, scores, k=2)
    sims = out["similarity"].to_numpy()
    assert np.all(sims >= -1.0) and np.all(sims <= 1.0)
