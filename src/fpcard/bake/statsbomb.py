"""StatsBomb Open Data loader with parquet-backed caching.

Fetches competitions, matches, events, and lineups directly from the
statsbomb/open-data GitHub raw endpoint, bypassing `statsbombpy`'s sqlite cache
(which serializes parallel requests and was the bake bottleneck). Caches each
response locally as parquet. Nested list/dict fields (locations, freeze frames,
tactics) are serialized to JSON strings so parquet round-trips cleanly.

Not importable from the runtime app — pulls pandas.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import polars as pl
import requests

_MAX_WORKERS = 16
_OPEN_DATA_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "radar-plots-must-die/0.1"})


def _retry[T](fn: Callable[[], T], *, attempts: int = 6, base_delay: float = 1.0) -> T:
    """Retry a network call on transient connection errors with exponential backoff."""
    for i in range(attempts):
        try:
            return fn()
        except (requests.ConnectionError, requests.Timeout, ConnectionResetError):
            if i == attempts - 1:
                raise
            time.sleep(base_delay * (2**i))
    raise RuntimeError("unreachable")


def _fetch_json(path: str) -> object:
    def _get() -> object:
        r = _HTTP.get(f"{_OPEN_DATA_BASE}/{path}", timeout=30)
        r.raise_for_status()
        return r.json()

    return _retry(_get)


CACHE_DIR = Path("data/cache")
EVENTS_DIR = CACHE_DIR / "events"
LINEUPS_DIR = CACHE_DIR / "lineups"
MATCHES_DIR = CACHE_DIR / "matches"
COMPS_PATH = CACHE_DIR / "competitions.parquet"

_EVENT_DROP_COLUMNS = {
    "shot_freeze_frame",
    "tactics",
    "related_events",
}


def _ensure_dirs() -> None:
    for d in (EVENTS_DIR, LINEUPS_DIR, MATCHES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _serialize_nested(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype != "object":
            continue
        sample = df[col].dropna()
        if sample.empty:
            continue
        first = sample.iloc[0]
        if isinstance(first, (list, dict)):
            df[col] = df[col].apply(
                lambda v: json.dumps(v) if isinstance(v, (list, dict)) else None
            )
    return df


def _flatten_events(raw: list[dict]) -> pd.DataFrame:
    """Flatten StatsBomb's nested event JSON into a wide pandas DataFrame.

    StatsBomb's schema nests per-event-type details (pass.*, shot.*, goalkeeper.*,
    etc.) under a single key. We promote the scalar leaves to top-level columns
    named `{type}_{leaf}` (e.g. `shot.statsbomb_xg` → `shot_statsbomb_xg`) to
    match what `statsbombpy` used to give us.
    """
    records: list[dict] = []
    for e in raw:
        row: dict[str, object] = {}
        for k, v in e.items():
            if isinstance(v, dict):
                # Nested scalar leaves and identifying id/name pairs.
                if "id" in v or "name" in v:
                    row[k] = v.get("name")
                    if "id" in v:
                        row[f"{k}_id"] = v["id"]
                for nk, nv in v.items():
                    if nk in ("id", "name"):
                        continue
                    if isinstance(nv, dict):
                        if "id" in nv or "name" in nv:
                            row[f"{k}_{nk}"] = nv.get("name")
                            if "id" in nv:
                                row[f"{k}_{nk}_id"] = nv["id"]
                        else:
                            row[f"{k}_{nk}"] = nv
                    else:
                        row[f"{k}_{nk}"] = nv
            else:
                row[k] = v
        records.append(row)
    return pd.DataFrame.from_records(records)


def load_competitions() -> pl.DataFrame:
    _ensure_dirs()
    if COMPS_PATH.exists():
        return pl.read_parquet(COMPS_PATH)
    raw = _fetch_json("competitions.json")
    df = pl.from_pandas(pd.DataFrame(raw))
    df.write_parquet(COMPS_PATH)
    return df


def find_season(competition_name: str, season_name: str) -> tuple[int, int]:
    comps = load_competitions()
    row = comps.filter(
        (pl.col("competition_name") == competition_name) & (pl.col("season_name") == season_name)
    )
    if row.is_empty():
        raise ValueError(f"Season not found: {competition_name} {season_name}")
    return int(row["competition_id"][0]), int(row["season_id"][0])


def load_matches(competition_id: int, season_id: int) -> pl.DataFrame:
    _ensure_dirs()
    path = MATCHES_DIR / f"{competition_id}_{season_id}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    raw = _fetch_json(f"matches/{competition_id}/{season_id}.json")
    df = pd.json_normalize(raw, sep="_")
    df = _serialize_nested(df)
    out = pl.from_pandas(df)
    out.write_parquet(path)
    return out


def load_events(match_id: int) -> pl.DataFrame:
    _ensure_dirs()
    path = EVENTS_DIR / f"{match_id}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    raw = _fetch_json(f"events/{match_id}.json")
    df = _flatten_events(raw)
    df["match_id"] = match_id
    df = df.drop(columns=[c for c in _EVENT_DROP_COLUMNS if c in df.columns])
    df = _serialize_nested(df)
    out = pl.from_pandas(df)
    out.write_parquet(path)
    return out


def load_lineups(match_id: int) -> pl.DataFrame:
    _ensure_dirs()
    path = LINEUPS_DIR / f"{match_id}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    raw = _fetch_json(f"lineups/{match_id}.json")
    frames = []
    for team in raw:  # list of {team_id, team_name, lineup: [...]}
        for p in team.get("lineup", []):
            p = dict(p)
            p["team"] = team.get("team_name")
            p["team_id"] = team.get("team_id")
            p["match_id"] = match_id
            frames.append(p)
    df = pd.DataFrame(frames)
    df = _serialize_nested(df)
    out = pl.from_pandas(df)
    out.write_parquet(path)
    return out


def _iter_match_ids(competition_id: int, season_id: int) -> list[int]:
    return load_matches(competition_id, season_id)["match_id"].to_list()


def _parallel_load(
    ids: list[int],
    loader: Callable[[int], pl.DataFrame],
    label: str,
    progress_every: int = 40,
) -> dict[int, pl.DataFrame]:
    results: dict[int, pl.DataFrame] = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as pool:
        futures = {pool.submit(loader, mid): mid for mid in ids}
        for fut in as_completed(futures):
            mid = futures[fut]
            results[mid] = fut.result()
            completed += 1
            if progress_every and completed % progress_every == 0:
                print(f"  {label}: {completed}/{len(ids)}", flush=True)
    return results


def load_season_events(
    competition_id: int,
    season_id: int,
    match_ids: Iterable[int] | None = None,
    progress_every: int = 40,
) -> pl.DataFrame:
    ids = list(match_ids) if match_ids is not None else _iter_match_ids(competition_id, season_id)
    results = _parallel_load(ids, load_events, "events", progress_every)
    return pl.concat([results[mid] for mid in ids], how="diagonal_relaxed")


def load_season_lineups(
    competition_id: int,
    season_id: int,
    match_ids: Iterable[int] | None = None,
    progress_every: int = 40,
) -> pl.DataFrame:
    ids = list(match_ids) if match_ids is not None else _iter_match_ids(competition_id, season_id)
    results = _parallel_load(ids, load_lineups, "lineups", progress_every)
    return pl.concat([results[mid] for mid in ids], how="diagonal_relaxed")
