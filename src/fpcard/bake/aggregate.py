"""Aggregate StatsBomb events + lineups into a per-player-season frame.

Produces one row per (player_id, season) with minutes played, primary position
bin, per-match event counts, and per-90 rates. The output is the input to every
downstream panel in the card.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import polars as pl

from fpcard.bake.statsbomb import load_season_events, load_season_lineups

PITCH_LENGTH = 120.0  # StatsBomb coordinate space
PITCH_WIDTH = 80.0

# Map StatsBomb position strings to our 8 position bins.
_POSITION_BINS: dict[str, str] = {
    # GK
    "Goalkeeper": "GK",
    # CB
    "Center Back": "CB",
    "Left Center Back": "CB",
    "Right Center Back": "CB",
    # FB
    "Left Back": "FB",
    "Right Back": "FB",
    "Left Wing Back": "FB",
    "Right Wing Back": "FB",
    # DM
    "Center Defensive Midfield": "DM",
    "Left Defensive Midfield": "DM",
    "Right Defensive Midfield": "DM",
    # CM
    "Center Midfield": "CM",
    "Left Center Midfield": "CM",
    "Right Center Midfield": "CM",
    # AM
    "Center Attacking Midfield": "AM",
    "Left Attacking Midfield": "AM",
    "Right Attacking Midfield": "AM",
    # W
    "Left Midfield": "W",
    "Right Midfield": "W",
    "Left Wing": "W",
    "Right Wing": "W",
    # CF
    "Center Forward": "CF",
    "Left Center Forward": "CF",
    "Right Center Forward": "CF",
    "Secondary Striker": "CF",
}


def classify_position(position_name: str | None) -> str | None:
    if position_name is None:
        return None
    return _POSITION_BINS.get(position_name)


_TIME_RE = re.compile(r"^(\d+):(\d+)(?:\.\d+)?$")


def _time_to_seconds(t: str | None) -> float | None:
    if t is None:
        return None
    m = _TIME_RE.match(t)
    if not m:
        return None
    return int(m.group(1)) * 60.0 + int(m.group(2))


def _match_final_seconds(events: pl.DataFrame) -> float:
    """Return the match end time in seconds (minute*60 + second of the last event)."""
    last = events.select(
        (pl.col("minute").cast(pl.Float64) * 60 + pl.col("second").cast(pl.Float64)).max()
    ).item()
    return float(last) if last is not None else 90 * 60.0


def _player_segments(positions_json: str | None) -> list[dict] | None:
    if positions_json is None:
        return None
    try:
        return json.loads(positions_json)
    except (TypeError, ValueError):
        return None


def compute_match_participation(lineups: pl.DataFrame, events: pl.DataFrame) -> pl.DataFrame:
    """Per (match_id, player_id): minutes played and primary position bin.

    Minutes = sum of position-segment durations (handling None-to-end as match end).
    Primary position = position with the largest cumulative seconds.
    """
    final_s = _match_final_seconds(events)
    match_id = events["match_id"][0]

    rows = []
    for r in lineups.iter_rows(named=True):
        segs = _player_segments(r.get("positions"))
        if not segs:
            continue
        total_s = 0.0
        bin_seconds: dict[str, float] = {}
        for seg in segs:
            start_s = _time_to_seconds(seg.get("from"))
            end_s = _time_to_seconds(seg.get("to"))
            if start_s is None:
                continue
            if end_s is None:
                end_s = final_s
            dur = max(0.0, end_s - start_s)
            total_s += dur
            bin_name = classify_position(seg.get("position"))
            if bin_name is not None:
                bin_seconds[bin_name] = bin_seconds.get(bin_name, 0.0) + dur
        if total_s <= 0:
            continue
        primary_bin = max(bin_seconds.items(), key=lambda kv: kv[1])[0] if bin_seconds else None
        rows.append(
            {
                "match_id": int(match_id),
                "player_id": int(r["player_id"]),
                "player_name": r["player_name"],
                "team": r["team"],
                "minutes": total_s / 60.0,
                "primary_position": primary_bin,
            }
        )
    return pl.DataFrame(rows)


def _decode_xy(series: pl.Series) -> pl.DataFrame:
    """Decode JSON-string '[x, y]' location columns into two float columns."""
    xs, ys = [], []
    for v in series:
        if v is None:
            xs.append(None)
            ys.append(None)
            continue
        try:
            arr = json.loads(v)
            xs.append(float(arr[0]))
            ys.append(float(arr[1]))
        except (TypeError, ValueError, IndexError):
            xs.append(None)
            ys.append(None)
    return pl.DataFrame({"_x": xs, "_y": ys})


def _add_xy(events: pl.DataFrame, src_col: str, prefix: str) -> pl.DataFrame:
    decoded = _decode_xy(events[src_col])
    return events.with_columns(
        decoded["_x"].alias(f"{prefix}_x"), decoded["_y"].alias(f"{prefix}_y")
    )


def _progressive_mask(sx: pl.Expr, sy: pl.Expr, ex: pl.Expr, ey: pl.Expr) -> pl.Expr:
    """Simplified FBref-ish progressive pass/carry heuristic in StatsBomb coords."""
    _ = sy, ey  # y unused in this heuristic
    dist = ex - sx
    entered_box = (ex >= 102) & (sx < 102)
    own_to_mid = (sx < 60) & (ex >= 80) & (dist >= 20)
    far_forward = dist >= 30
    return entered_box | own_to_mid | far_forward


def compute_match_metrics(events: pl.DataFrame) -> pl.DataFrame:
    """Per (match_id, player_id): event counts and xG/xA."""
    e = _add_xy(events, "location", "start")
    e = _add_xy(e, "pass_end_location", "pass_end")
    e = _add_xy(e, "carry_end_location", "carry_end")

    is_pass = pl.col("type") == "Pass"
    pass_success = is_pass & pl.col("pass_outcome").is_null()
    pass_into_box = pass_success & (pl.col("pass_end_x") >= 102) & (pl.col("start_x") < 102)
    pass_into_f3 = pass_success & (pl.col("pass_end_x") >= 80) & (pl.col("start_x") < 80)

    prog_pass = pass_success & _progressive_mask(
        pl.col("start_x"), pl.col("start_y"), pl.col("pass_end_x"), pl.col("pass_end_y")
    )

    is_carry = pl.col("type") == "Carry"
    prog_carry = is_carry & _progressive_mask(
        pl.col("start_x"), pl.col("start_y"), pl.col("carry_end_x"), pl.col("carry_end_y")
    )

    is_shot = pl.col("type") == "Shot"
    is_goal = is_shot & (pl.col("shot_outcome") == "Goal")
    shot_on_target = is_shot & pl.col("shot_outcome").is_in(["Goal", "Saved", "Saved to Post"])

    # Key pass = a pass with pass_shot_assist or pass_goal_assist flag
    key_pass = is_pass & (
        pl.col("pass_shot_assist").cast(pl.Boolean, strict=False).fill_null(False)
        | pl.col("pass_goal_assist").cast(pl.Boolean, strict=False).fill_null(False)
    )

    is_cross = is_pass & pl.col("pass_cross").cast(pl.Boolean, strict=False).fill_null(False)
    is_through = is_pass & (pl.col("pass_type") == "Through Ball")

    is_tackle = pl.col("type") == "Duel"  # StatsBomb codes tackles under Duel with duel_type
    tackle_won = is_tackle & (
        pl.col("duel_outcome").is_in(["Won", "Success In Play", "Success Out"])
    )

    is_interception = pl.col("type") == "Interception"
    is_block = pl.col("type") == "Block"
    is_clearance = pl.col("type") == "Clearance"
    is_pressure = pl.col("type") == "Pressure"
    is_recovery = pl.col("type") == "Ball Recovery"
    is_dispossessed = pl.col("type") == "Dispossessed"
    is_miscontrol = pl.col("type") == "Miscontrol"

    is_dribble = pl.col("type") == "Dribble"
    dribble_complete = is_dribble & (pl.col("dribble_outcome") == "Complete")

    aerial_won_pass = is_pass & pl.col("pass_aerial_won").cast(pl.Boolean, strict=False).fill_null(
        False
    )
    aerial_won_clear = is_clearance & pl.col("clearance_aerial_won").cast(
        pl.Boolean, strict=False
    ).fill_null(False)
    aerial_won_shot = is_shot & pl.col("shot_aerial_won").cast(pl.Boolean, strict=False).fill_null(
        False
    )
    aerial_won = aerial_won_pass | aerial_won_clear | aerial_won_shot

    is_fouled = pl.col("type") == "Foul Won"
    is_foul = pl.col("type") == "Foul Committed"

    is_gk = pl.col("type") == "Goal Keeper"
    gk_save = is_gk & pl.col("goalkeeper_type").is_in(
        ["Shot Saved", "Shot Saved To Post", "Shot Saved Off Target"]
    )
    gk_claim = is_gk & (pl.col("goalkeeper_type") == "Collected")
    gk_punch = is_gk & (pl.col("goalkeeper_type") == "Punch")

    # xA: shots' xG credited to the player who made the assisted pass.
    shots = e.filter(is_shot).select(["id", "player_id", "shot_statsbomb_xg"])
    assisted = e.filter(is_pass & pl.col("pass_assisted_shot_id").is_not_null()).select(
        pl.col("player_id").alias("passer_id"),
        pl.col("match_id"),
        pl.col("pass_assisted_shot_id").alias("id"),
    )
    xa = (
        assisted.join(shots, on="id", how="left")
        .group_by(["match_id", "passer_id"])
        .agg(pl.col("shot_statsbomb_xg").sum().alias("xa"))
        .rename({"passer_id": "player_id"})
    )

    agg = e.group_by(["match_id", "player_id"]).agg(
        pl.col("id").filter(is_shot).len().alias("shots"),
        pl.col("id").filter(shot_on_target).len().alias("shots_on_target"),
        pl.col("id").filter(is_goal).len().alias("goals"),
        pl.col("shot_statsbomb_xg").filter(is_shot).sum().alias("xg"),
        pl.col("id").filter(is_pass).len().alias("passes"),
        pl.col("id").filter(pass_success).len().alias("passes_completed"),
        pl.col("id").filter(key_pass).len().alias("key_passes"),
        pl.col("id").filter(prog_pass).len().alias("progressive_passes"),
        pl.col("id").filter(pass_into_box).len().alias("passes_into_box"),
        pl.col("id").filter(pass_into_f3).len().alias("passes_into_final_third"),
        pl.col("id").filter(is_cross).len().alias("crosses"),
        pl.col("id").filter(is_through).len().alias("through_balls"),
        pl.col("id").filter(is_carry).len().alias("carries"),
        pl.col("id").filter(prog_carry).len().alias("progressive_carries"),
        pl.col("id").filter(tackle_won).len().alias("tackles_won"),
        pl.col("id").filter(is_interception).len().alias("interceptions"),
        pl.col("id").filter(is_block).len().alias("blocks"),
        pl.col("id").filter(is_clearance).len().alias("clearances"),
        pl.col("id").filter(is_pressure).len().alias("pressures"),
        pl.col("id").filter(is_recovery).len().alias("ball_recoveries"),
        pl.col("id").filter(is_dispossessed).len().alias("dispossessed"),
        pl.col("id").filter(is_miscontrol).len().alias("miscontrols"),
        pl.col("id").filter(is_dribble).len().alias("dribbles"),
        pl.col("id").filter(dribble_complete).len().alias("dribbles_completed"),
        pl.col("id").filter(aerial_won).len().alias("aerials_won"),
        pl.col("id").filter(is_fouled).len().alias("fouls_won"),
        pl.col("id").filter(is_foul).len().alias("fouls_committed"),
        pl.col("id").filter(gk_save).len().alias("gk_saves"),
        pl.col("id").filter(gk_claim).len().alias("gk_claims"),
        pl.col("id").filter(gk_punch).len().alias("gk_punches"),
    )

    out = agg.join(xa, on=["match_id", "player_id"], how="left").with_columns(
        pl.col("xa").fill_null(0.0)
    )
    return out.with_columns(pl.col("player_id").cast(pl.Int64))


_COUNT_COLS = [
    "shots",
    "shots_on_target",
    "goals",
    "xg",
    "passes",
    "passes_completed",
    "key_passes",
    "progressive_passes",
    "passes_into_box",
    "passes_into_final_third",
    "crosses",
    "through_balls",
    "carries",
    "progressive_carries",
    "tackles_won",
    "interceptions",
    "blocks",
    "clearances",
    "pressures",
    "ball_recoveries",
    "dispossessed",
    "miscontrols",
    "dribbles",
    "dribbles_completed",
    "aerials_won",
    "fouls_won",
    "fouls_committed",
    "gk_saves",
    "gk_claims",
    "gk_punches",
    "xa",
]


def build_player_season(
    competition_id: int,
    season_id: int,
    season_label: str,
    min_minutes: int = 450,
) -> pl.DataFrame:
    """Main entry: produce the per-player-season polars frame."""
    print(f"loading lineups for competition={competition_id} season={season_id}")
    lineups = load_season_lineups(competition_id, season_id)
    print(f"loading events for competition={competition_id} season={season_id}")
    events = load_season_events(competition_id, season_id)

    # Per-match participation
    participation_frames: list[pl.DataFrame] = []
    for match_id, m_events in events.group_by("match_id"):
        m_id = int(match_id[0])
        m_lineups = lineups.filter(pl.col("match_id") == m_id)
        participation_frames.append(compute_match_participation(m_lineups, m_events))
    participation = pl.concat(participation_frames, how="diagonal_relaxed")

    # Per-match event metrics
    metrics = compute_match_metrics(events)

    # Join participation × metrics
    per_match = participation.join(metrics, on=["match_id", "player_id"], how="left").with_columns(
        [pl.col(c).fill_null(0.0) for c in _COUNT_COLS]
    )

    # Aggregate to player-season; primary position is the one with most total minutes
    # across the season (not per match).
    pos_totals = per_match.group_by(["player_id", "primary_position"]).agg(
        pl.col("minutes").sum().alias("pos_minutes")
    )
    season_position = (
        pos_totals.sort("pos_minutes", descending=True)
        .group_by("player_id")
        .agg(pl.col("primary_position").first().alias("position"))
    )

    season = (
        per_match.group_by("player_id")
        .agg(
            pl.col("player_name").first(),
            pl.col("team").mode().first().alias("team"),
            pl.col("minutes").sum().alias("minutes"),
            *[pl.col(c).sum().alias(c) for c in _COUNT_COLS],
        )
        .join(season_position, on="player_id", how="left")
    )

    season = season.with_columns(
        pl.lit(competition_id).alias("competition_id"),
        pl.lit(season_id).alias("season_id"),
        pl.lit(season_label).alias("season"),
    )

    # Per-90 rates
    rate_exprs = [(pl.col(c) * 90.0 / pl.col("minutes")).alias(f"{c}_p90") for c in _COUNT_COLS]
    season = season.with_columns(rate_exprs)

    # Success-rate metrics
    season = season.with_columns(
        (pl.col("passes_completed") / pl.col("passes").clip(lower_bound=1)).alias("pass_pct"),
        (pl.col("dribbles_completed") / pl.col("dribbles").clip(lower_bound=1)).alias(
            "dribble_pct"
        ),
        (pl.col("goals") / pl.col("shots").clip(lower_bound=1)).alias("conversion_pct"),
        (pl.col("shots_on_target") / pl.col("shots").clip(lower_bound=1)).alias(
            "shot_on_target_pct"
        ),
    )

    return season.filter(pl.col("minutes") >= min_minutes).sort("minutes", descending=True)


def write_player_season(
    df: pl.DataFrame, path: Path = Path("data/artifacts/player_season.parquet")
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    print(f"wrote {path} ({len(df)} rows, {len(df.columns)} cols)")
