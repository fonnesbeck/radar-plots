"""Extract narrow per-event spatial slices used by Panel C.

Filters to only the event types the panel consumes (Shot, Pass, Carry, Goal
Keeper) and to only players above the minutes threshold. Writes
`events_slim.parquet` — one row per event, with explicit start/end xy columns
and pre-computed progressive-pass/carry flags.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from fpcard.bake.statsbomb import find_season, load_season_events

_EVENT_TYPES = ["Shot", "Pass", "Carry", "Goal Keeper"]


def _decode_xy(series: pl.Series) -> tuple[pl.Series, pl.Series]:
    xs, ys = np.full(len(series), np.nan), np.full(len(series), np.nan)
    for i, v in enumerate(series):
        if v is None:
            continue
        try:
            arr = json.loads(v)
            xs[i] = float(arr[0])
            ys[i] = float(arr[1])
        except (TypeError, ValueError, IndexError):
            continue
    return pl.Series(xs), pl.Series(ys)


def _progressive(sx: pl.Expr, ex: pl.Expr) -> pl.Expr:
    dist = ex - sx
    entered_box = (ex >= 102) & (sx < 102)
    own_to_mid = (sx < 60) & (ex >= 80) & (dist >= 20)
    far_forward = dist >= 30
    return entered_box | own_to_mid | far_forward


def build_events_slim(
    competition_id: int,
    season_id: int,
    qualifying_player_ids: list[int],
) -> pl.DataFrame:
    events = load_season_events(competition_id, season_id, progress_every=0)
    events = events.filter(
        pl.col("type").is_in(_EVENT_TYPES) & pl.col("player_id").is_in(qualifying_player_ids)
    )

    # Decode location, pass_end_location, carry_end_location, shot_end_location
    sx, sy = _decode_xy(events["location"])
    pex, pey = _decode_xy(events["pass_end_location"])
    cex, cey = _decode_xy(events["carry_end_location"])

    # shot_end_location in StatsBomb is a 3-element list [x, y, z]; we only use x,y
    shot_end = events["shot_end_location"] if "shot_end_location" in events.columns else None
    sex, sey = (
        _decode_xy(shot_end)
        if shot_end is not None
        else (
            pl.Series([np.nan] * len(events)),
            pl.Series([np.nan] * len(events)),
        )
    )

    out = events.with_columns(
        sx.alias("start_x"),
        sy.alias("start_y"),
        pex.alias("pass_end_x"),
        pey.alias("pass_end_y"),
        cex.alias("carry_end_x"),
        cey.alias("carry_end_y"),
        sex.alias("shot_end_x"),
        sey.alias("shot_end_y"),
    )

    out = out.with_columns(
        (
            (pl.col("type") == "Pass")
            & pl.col("pass_outcome").is_null()
            & _progressive(pl.col("start_x"), pl.col("pass_end_x"))
        ).alias("progressive_pass"),
        (
            (pl.col("type") == "Carry") & _progressive(pl.col("start_x"), pl.col("carry_end_x"))
        ).alias("progressive_carry"),
    )

    keep_cols = [
        "player_id",
        "match_id",
        "type",
        "minute",
        "second",
        "start_x",
        "start_y",
        "pass_end_x",
        "pass_end_y",
        "pass_outcome",
        "pass_length",
        "pass_angle",
        "carry_end_x",
        "carry_end_y",
        "shot_end_x",
        "shot_end_y",
        "shot_outcome",
        "shot_statsbomb_xg",
        "shot_body_part",
        "goalkeeper_type",
        "goalkeeper_outcome",
        "progressive_pass",
        "progressive_carry",
    ]
    keep_cols = [c for c in keep_cols if c in out.columns]
    return out.select(keep_cols)


def write_events_slim(out_dir: Path = Path("data/artifacts")) -> None:
    season = pl.read_parquet("data/artifacts/player_season.parquet")
    qualifying = season["player_id"].to_list()
    comp_id, season_id = find_season("La Liga", "2015/2016")
    slim = build_events_slim(comp_id, season_id, qualifying)
    path = out_dir / "events_slim.parquet"
    slim.write_parquet(path)
    print(f"wrote {path} ({len(slim)} rows, {len(slim.columns)} cols)")


def main() -> None:
    write_events_slim()


if __name__ == "__main__":
    main()
