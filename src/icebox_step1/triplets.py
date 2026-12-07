"""Scene names, pass and triplet tables: loading, validation and pass lookup per triplet."""

from pathlib import Path

import pandas as pd

NAME_PARTS = 9
KEY_PARTS = 8
DATATAKE_INDEX = 7
MIN_OVERLAP_KM2 = 102.4**2
TRIPLET_TIME_COLUMNS = ("t_minus_24", "t", "t_plus_24")
TRIPLET_COLUMNS = (
    *TRIPLET_TIME_COLUMNS,
    "satellites",
    "overlap_km2",
    "in_box_km2",
    "max_chips",
    "n_slices",
    "names",
    "overlap_wkt_3413",
)
PASS_COLUMNS = ("satellite", "datatake", "start", "end", "n_slices", "pass_km2", "names")
PASS_ROLES = ("minus", "zero", "plus")
PILOT_PASSES_FILE = "passes_2014-01_to_2026_11.csv"
PILOT_TRIPLETS_FILE = "triplets_2014-01_to_2026_11.csv"


def split_name(name: str) -> list[str]:
    """Split a slice name (with or without `.SAFE`/`.zip`) into its underscore parts.
    """
    stem = name.removesuffix(".SAFE").removesuffix(".zip")
    parts = stem.split("_")
    assert len(parts) == NAME_PARTS, f"slice name {name!r} has {len(parts)} parts, expected 9"
    return parts


def scene_key(name: str) -> str:
    return "_".join(split_name(name)[:KEY_PARTS])


def datatake_id(name: str) -> str:
    return split_name(name)[DATATAKE_INDEX]


def load_passes(path: Path) -> pd.DataFrame:
    """Read a pass table and parse its times.

    Args:
        path: Pass CSV.

    Returns:
        Pass table with UTC timestamps and `names` kept as a `;`-joined string.
    """
    frame = pd.read_csv(path)
    missing = [c for c in PASS_COLUMNS if c not in frame.columns]
    assert not missing, f"{path} lacks columns {missing}"
    for column in ("start", "end"):
        frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed")
    return frame


def load_triplets(path: Path) -> pd.DataFrame:
    """Read a triplet table and parse its times.

    Args:
        path: Triplet CSV.

    Returns:
        Triplet table with UTC timestamps.
    """
    frame = pd.read_csv(path)
    missing = [c for c in TRIPLET_COLUMNS if c not in frame.columns]
    assert not missing, f"{path} lacks columns {missing}"
    for column in TRIPLET_TIME_COLUMNS:
        frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed")
    return frame


def find_pass(passes: pd.DataFrame, satellite: str, start: pd.Timestamp) -> pd.Series | None:
    """Find the pass of a satellite starting at a given time.

    Args:
        passes: Pass table.
        satellite: Satellite id, e.g. `S1B`.
        start: Pass start time.

    Returns:
        The pass row, or None if there is not exactly one match.
    """
    hits = passes[(passes["satellite"] == satellite) & (passes["start"] == start)]
    return hits.iloc[0] if len(hits) == 1 else None


def validate_triplet(
    row: pd.Series,
    passes: pd.DataFrame,
    scene_keys: set[str],
    period: tuple[pd.Timestamp, pd.Timestamp],
    dt_h: float = 24.0,
    tol_h: float = 1.0,
    min_overlap_km2: float = MIN_OVERLAP_KM2,
) -> tuple[list[str], list[pd.Series]]:
    problems: list[str] = []
    times = [row[c] for c in TRIPLET_TIME_COLUMNS]
    if not period[0] <= row["t"] < period[1]:
        problems.append(f"t={row['t']} outside period")
    for first, second in zip(times[:-1], times[1:], strict=True):
        gap_h = (second - first).total_seconds() / 3600
        if abs(gap_h - dt_h) > tol_h:
            problems.append(f"gap {gap_h:.2f} h not {dt_h} +- {tol_h} h")
    sats = row["satellites"].split("-")
    looked_up = (
        [find_pass(passes, sat, t) for sat, t in zip(sats, times, strict=True)]
        if len(sats) == 3
        else []
    )
    found = [p for p in looked_up if p is not None]
    if len(found) != 3:
        problems.append("pass not found exactly once in the pass table")
        return problems, []
    names = row["names"].split(";")
    pass_names = [n for p in found for n in p["names"].split(";")]
    if sorted(names) != sorted(pass_names):
        problems.append("triplet slices differ from the slices of its three passes")
    if len(names) != row["n_slices"]:
        problems.append(f"n_slices={row['n_slices']} but {len(names)} names")
    keys = [scene_key(n) for n in names]
    if len(set(keys)) != len(keys):
        problems.append("repeated scene key")
    unknown = [k for k in keys if k not in scene_keys]
    if unknown:
        problems.append(f"{len(unknown)} scene keys not in the scene catalogue")
    if row["overlap_km2"] < min_overlap_km2:
        problems.append(f"overlap {row['overlap_km2']} km2 < {min_overlap_km2:.0f}")
    return problems, found
