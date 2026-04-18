"""Panel C — spatial, dispatched by position bin.

- {CF, AM, W}: xG-weighted shot map.
- {CM, DM, FB}: completed passes with progressive passes highlighted.
- {CB, GK}: action-location heatmap.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from matplotlib.figure import Figure

from fpcard.render.theme import configure_matplotlib
from fpcard.spatial.actions import action_heatmap
from fpcard.spatial.passes import pass_map
from fpcard.spatial.shots import shot_map

_SHOT_POSITIONS = {"CF", "AM", "W"}
_PASS_POSITIONS = {"CM", "DM", "FB"}
_HEAT_POSITIONS = {"CB", "GK"}


def load_events(path: Path = Path("data/artifacts/events_slim.parquet")) -> pl.DataFrame:
    return pl.read_parquet(path)


def render_panel_c(
    focal_player_id: int,
    position: str,
    events: pl.DataFrame | None = None,
    *,
    figsize: tuple[float, float] = (4.0, 5.5),
) -> Figure:
    configure_matplotlib()
    events = events if events is not None else load_events()
    player_events = events.filter(pl.col("player_id") == focal_player_id)

    if position in _SHOT_POSITIONS:
        return shot_map(player_events, figsize=figsize)
    if position in _PASS_POSITIONS:
        return pass_map(player_events, figsize=figsize)
    if position in _HEAT_POSITIONS:
        return action_heatmap(player_events, figsize=figsize)
    # Fallback: heatmap of any actions we have.
    return action_heatmap(player_events, figsize=figsize)
