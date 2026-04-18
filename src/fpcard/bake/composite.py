"""Composite value metric + additive decomposition for Panel A.

We deliberately avoid full VAEP for v1: socceraction's VAEP pipeline requires
a trained two-model XGBoost on labelled SPADL actions, which is heavy for a
single-season open-data build and adds a lot of surface area. Instead we ship a
transparent proxy that decomposes into the Phase-3 factor categories:

    fpV/90 = xG/90
           + xA/90
           + 0.05 · progressive_actions/90   (progressive passes + carries)
           + 0.01 · defensive_actions/90     (tackles won + interceptions + blocks)

Weights were picked so that each contribution scales to a roughly similar
magnitude at league-average. The decomposition is deliberately additive so
Panel A's headline and breakdown agree to the decimal.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

W_PROGRESSION = 0.05
W_DEFENDING = 0.01


def compute_value(season: pl.DataFrame) -> pl.DataFrame:
    """Return one row per player with the composite and its decomposition."""
    minutes = pl.col("minutes")
    scale = 90 / minutes

    progression = (pl.col("progressive_passes") + pl.col("progressive_carries")) * scale
    defending = (pl.col("tackles_won") + pl.col("interceptions") + pl.col("blocks")) * scale
    finishing = pl.col("xg") * scale
    creation = pl.col("xa") * scale

    finishing_contrib = finishing
    creation_contrib = creation
    progression_contrib = progression * W_PROGRESSION
    defending_contrib = defending * W_DEFENDING
    total = finishing_contrib + creation_contrib + progression_contrib + defending_contrib

    return season.with_columns(
        finishing_contrib.alias("fp_finishing"),
        creation_contrib.alias("fp_creation"),
        progression_contrib.alias("fp_progression"),
        defending_contrib.alias("fp_defending"),
        total.alias("fp_value_p90"),
    )


def write_value(
    season_path: Path = Path("data/artifacts/player_season.parquet"),
    out_path: Path = Path("data/artifacts/value.parquet"),
) -> None:
    season = pl.read_parquet(season_path)
    scored = compute_value(season).select(
        [
            "player_id",
            "player_name",
            "team",
            "position",
            "minutes",
            "fp_finishing",
            "fp_creation",
            "fp_progression",
            "fp_defending",
            "fp_value_p90",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored.write_parquet(out_path)
    print(f"wrote {out_path} ({len(scored)} rows)")
    print(scored.sort("fp_value_p90", descending=True).head(10))


def main() -> None:
    write_value()


if __name__ == "__main__":
    main()
