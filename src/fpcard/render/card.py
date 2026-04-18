"""Composed player card: stacks panels A–D into a single layout.

This module provides two composition modes:
- `render_card(...)` returns a single matplotlib `Figure` with a GridSpec
  layout. Use this for static exports and for marimo's default figure rendering.
- `render_card_panels(...)` returns the four individual figures so callers
  (e.g. a marimo notebook using mo.vstack/hstack) can lay them out interactively.

Both modes consume the same runtime artifacts from `data/artifacts/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.figure import Figure

from fpcard.render.panel_a import render_panel_a
from fpcard.render.panel_b import render_panel_b
from fpcard.render.panel_c import render_panel_c
from fpcard.render.panel_d import render_panel_d
from fpcard.render.theme import CARD_BG, TEXT, TEXT_MUTED, configure_matplotlib

ARTIFACTS = Path("data/artifacts")


@dataclass(frozen=True)
class CardData:
    season: pl.DataFrame
    value: pl.DataFrame
    pca_scores: pl.DataFrame
    events: pl.DataFrame
    season_label: str


def load_card_data(artifacts: Path = ARTIFACTS, season_label: str = "La Liga 2015/16") -> CardData:
    return CardData(
        season=pl.read_parquet(artifacts / "player_season.parquet"),
        value=pl.read_parquet(artifacts / "value.parquet"),
        pca_scores=pl.read_parquet(artifacts / "pca_scores.parquet"),
        events=pl.read_parquet(artifacts / "events_slim.parquet"),
        season_label=season_label,
    )


def _header(fig: Figure, data: CardData, focal_row: dict) -> None:
    """Draw the top banner: player name, position, team, season, minutes."""
    fig.text(
        0.03,
        0.975,
        focal_row["player_name"].upper(),
        fontsize=16,
        color=TEXT,
        fontweight="bold",
        va="top",
    )
    subtitle = (
        f"{focal_row['position']} · {focal_row['team']} · "
        f"{data.season_label} · {focal_row['minutes']:.0f} min"
    )
    fig.text(0.03, 0.952, subtitle, fontsize=10, color=TEXT_MUTED, va="top")


def render_card(
    focal_player_id: int,
    data: CardData | None = None,
    *,
    figsize: tuple[float, float] = (13.0, 11.0),
) -> Figure:
    configure_matplotlib()
    data = data if data is not None else load_card_data()

    season = data.season
    focal = season.filter(pl.col("player_id") == focal_player_id)
    if focal.is_empty():
        raise ValueError(f"player_id {focal_player_id} not in season data")
    focal_row = focal.row(0, named=True)

    fig = plt.figure(figsize=figsize, facecolor=CARD_BG)
    # Rows: header, panel A, (B | C), panel D.
    gs = fig.add_gridspec(
        nrows=4,
        ncols=2,
        height_ratios=[0.06, 0.10, 0.66, 0.18],
        width_ratios=[0.58, 0.42],
        hspace=0.08,
        wspace=0.04,
        left=0.02,
        right=0.98,
        top=0.96,
        bottom=0.02,
    )

    # Header (uses fig.text, no axes needed — reserve the row in gs for spacing only)

    # Panel A spans both columns.
    panel_a_fig = render_panel_a(focal_player_id, data.value, figsize=(figsize[0], 1.2))
    _blit_onto(fig, gs[1, :], panel_a_fig)

    # Panel B (left) and Panel C (right) in the middle row.
    panel_b_fig = render_panel_b(
        focal_player_id, season, figsize=(figsize[0] * 0.6, figsize[1] * 0.66)
    )
    _blit_onto(fig, gs[2, 0], panel_b_fig)

    panel_c_fig = render_panel_c(
        focal_player_id,
        focal_row["position"],
        data.events,
        figsize=(figsize[0] * 0.4, figsize[1] * 0.66),
    )
    _blit_onto(fig, gs[2, 1], panel_c_fig)

    panel_d_fig = render_panel_d(focal_player_id, data.pca_scores, figsize=(figsize[0], 2.0))
    _blit_onto(fig, gs[3, :], panel_d_fig)

    _header(fig, data, focal_row)

    # Close the sub-figures so we don't leak memory.
    for sub in (panel_a_fig, panel_b_fig, panel_c_fig, panel_d_fig):
        plt.close(sub)
    return fig


def _blit_onto(target_fig: Figure, subplot_spec, source_fig: Figure) -> None:
    """Render `source_fig` into `target_fig` at the given GridSpec slot.

    matplotlib doesn't natively compose figures, so we save the source to an
    in-memory buffer and show it as an image in the target. Coarse, but keeps
    the per-panel renderers independent and WASM-friendly.
    """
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
    """Return the four panel figures as a dict for external composition."""
    configure_matplotlib()
    data = data if data is not None else load_card_data()
    season = data.season
    focal = season.filter(pl.col("player_id") == focal_player_id).row(0, named=True)

    return {
        "a": render_panel_a(focal_player_id, data.value),
        "b": render_panel_b(focal_player_id, season),
        "c": render_panel_c(focal_player_id, focal["position"], data.events),
        "d": render_panel_d(focal_player_id, data.pca_scores),
    }
