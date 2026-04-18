"""CLI for rendering a static player card to PNG.

Usage:
    pixi run card --search "Messi" --out dist/messi.png
    pixi run card --player-id 5503
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from fpcard.render.card import load_card_data, render_card


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a player card to PNG.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--player-id", type=int, help="Exact StatsBomb player_id.")
    group.add_argument("--search", type=str, help="Case-insensitive substring of player_name.")
    parser.add_argument("--out", type=Path, default=Path("dist/card.png"))
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args(argv)

    data = load_card_data()

    if args.player_id is not None:
        focal_id = args.player_id
    else:
        hits = data.season.filter(
            pl.col("player_name").str.to_lowercase().str.contains(args.search.lower())
        ).sort("minutes", descending=True)
        if hits.is_empty():
            raise SystemExit(f"no player matches: {args.search!r}")
        focal_id = int(hits["player_id"][0])
        print(f"matched {hits['player_name'][0]} (id={focal_id})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig = render_card(focal_id, data)
    fig.savefig(args.out, bbox_inches="tight", dpi=args.dpi)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
