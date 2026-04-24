"""Composed player card: headline + decomposition + grouped percentile ridges.

The card replaces the radar, not a general-purpose player dashboard — so it
ships two panels:

- `render_panel_a` — headline fpV/90 with additive decomposition (left) and
  player identity (right). No separate card header; Panel A carries it.
- `render_panel_b` — grouped per-metric density ridges with the focal player
  marked.

`render_card(...)` returns a single matplotlib `Figure` with a GridSpec layout.
`render_card_panels(...)` returns the panel figures for external composition
(e.g. the marimo notebook with `mo.vstack`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure

from fpcard.render.panel_a import render_panel_a
from fpcard.render.panel_b import render_panel_b
from fpcard.render.theme import CARD_BG, configure_matplotlib

ARTIFACTS = Path("data/artifacts")


@dataclass(frozen=True)
class CardData:
    season: pl.DataFrame
    value: pl.DataFrame
    season_label: str


def load_card_data(artifacts: Path = ARTIFACTS, season_label: str = "La Liga 2015/16") -> CardData:
    return CardData(
        season=pl.read_parquet(artifacts / "player_season.parquet"),
        value=pl.read_parquet(artifacts / "value.parquet"),
        season_label=season_label,
    )


def render_card(
    focal_player_id: int,
    data: CardData | None = None,
    *,
    figsize: tuple[float, float] = (8.0, 11.0),
) -> Figure:
    configure_matplotlib()
    data = data if data is not None else load_card_data()

    if data.season.filter(pl.col("player_id") == focal_player_id).is_empty():
        raise ValueError(f"player_id {focal_player_id} not in season data")

    panel_a_h = 2.6
    panel_b_h = figsize[1] - panel_a_h

    fig = plt.figure(figsize=figsize, facecolor=CARD_BG)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=[panel_a_h, panel_b_h],
        hspace=0.04,
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.02,
    )

    panel_a_fig = render_panel_a(
        focal_player_id,
        data.value,
        season_label=data.season_label,
        figsize=(figsize[0], panel_a_h),
    )
    _blit_onto(fig, gs[0, 0], panel_a_fig)

    panel_b_fig = render_panel_b(focal_player_id, data.season, figsize=(figsize[0], panel_b_h))
    _blit_onto(fig, gs[1, 0], panel_b_fig)

    for sub in (panel_a_fig, panel_b_fig):
        plt.close(sub)
    return fig


def _blit_onto(target_fig: Figure, subplot_spec, source_fig: Figure) -> None:
    import io

    from PIL import Image

    buf = io.BytesIO()
    source_fig.savefig(buf, format="png", bbox_inches="tight", dpi=180, facecolor=CARD_BG)
    buf.seek(0)
    img = Image.open(buf)

    ax = target_fig.add_subplot(subplot_spec)
    ax.imshow(img)
    ax.axis("off")


def render_card_panels(focal_player_id: int, data: CardData | None = None) -> dict[str, Figure]:
    configure_matplotlib()
    data = data if data is not None else load_card_data()

    return {
        "a": render_panel_a(focal_player_id, data.value, season_label=data.season_label),
        "b": render_panel_b(focal_player_id, data.season),
    }
