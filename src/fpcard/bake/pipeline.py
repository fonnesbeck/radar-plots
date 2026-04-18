"""Bake pipeline entry point: `pixi run -e bake bake`.

Downloads StatsBomb Open Data, computes per-player-season metrics, and writes the
runtime artifacts the marimo app consumes.
"""

from __future__ import annotations

from fpcard.bake.aggregate import build_player_season, write_player_season
from fpcard.bake.statsbomb import find_season

COMPETITION = "La Liga"
SEASON = "2015/2016"
SEASON_LABEL = "La Liga 2015/16"


def main() -> None:
    comp_id, season_id = find_season(COMPETITION, SEASON)
    print(f"{SEASON_LABEL}: competition_id={comp_id} season_id={season_id}")

    season = build_player_season(comp_id, season_id, SEASON_LABEL)
    write_player_season(season)
    print(
        season.select(["player_name", "team", "position", "minutes", "goals", "xg", "xa"]).head(10)
    )


if __name__ == "__main__":
    main()
