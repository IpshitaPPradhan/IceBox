"""Locate raw Sentinel-1 SAFE files by scene key (copy codes may differ)."""

import math
import os
from pathlib import Path

import pandas as pd

from icebox_step1.triplets import scene_key, split_name

RAW_SUFFIXES = (".zip", ".SAFE")
NBS_SATELLITE_DIRS = ("S1A", "S1B", "S1C", "S1D")
SIZE_TOLERANCE = 0.05
MANIFEST_COLUMNS = (
    "slice_name",
    "scene_key",
    "found_path",
    "source",
    "size_MB_found",
    "size_MB_catalogue",
    "note",
)


def index_raw_dir(folder: Path) -> dict[str, list[Path]]:
    """Index a flat raw folder by scene key (one shallow listing, never recursive).

    Args:
        folder: Folder holding `*.zip` or `*.SAFE` entries.

    Returns:
        Mapping scene key -> paths of all copies. Entries with unparsable names are ignored.
    """
    index: dict[str, list[Path]] = {}
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.name.endswith(RAW_SUFFIXES):
                continue
            try:
                key = scene_key(entry.name)
            except AssertionError:
                continue
            index.setdefault(key, []).append(Path(entry.path))
    return index


def is_nbs_archive(folder: Path, satellites: tuple[str, ...] = NBS_SATELLITE_DIRS) -> bool:
    """Whether a folder is an NBS archive root (`<root>/<sat>/<YYYY>/<MM>/<DD>/EW`).

    Args:
        folder: Raw folder from the configuration.
        satellites: Satellite subfolder names that mark an archive root.

    Returns:
        True if at least one satellite subfolder exists.
    """
    return any((folder / sat).is_dir() for sat in satellites)


def nbs_day_folder(root: Path, name: str) -> Path:
    """Return the NBS archive folder of a slice: `<root>/<sat>/<YYYY>/<MM>/<DD>/EW`.

    Args:
        root: NBS archive root.
        name: Slice name; its start date (5th part) selects the day.

    Returns:
        Day folder (may not exist).
    """
    parts = split_name(name)
    day = parts[4]
    return root / parts[0] / day[:4] / day[4:6] / day[6:8] / parts[1]


def index_nbs_days(root: Path, names: list[str]) -> dict[str, list[Path]]:
    """Index only the NBS day folders needed for the given slices (shallow, one listing each).

    Args:
        root: NBS archive root.
        names: Slice names to look for.

    Returns:
        Merged mapping scene key -> paths; missing day folders are skipped.
    """
    index: dict[str, list[Path]] = {}
    for folder in sorted({nbs_day_folder(root, n) for n in names}):
        if not folder.is_dir():
            continue
        for key, paths in index_raw_dir(folder).items():
            index.setdefault(key, []).extend(paths)
    return index


def describe_copy(copies: list[Path], name: str, expected_mb: float) -> tuple[Path, float, str]:
    path = sorted(copies)[0]
    size_mb = round(path.stat().st_size / 1e6) if path.is_file() else float("nan")
    notes = []
    if len(copies) > 1:
        notes.append(f"{len(copies)} copies")
    if path.stem != Path(name).stem:
        notes.append("different copy code")
    if (
        not (math.isnan(size_mb) or math.isnan(expected_mb))
        and abs(size_mb - expected_mb) > SIZE_TOLERANCE * expected_mb
    ):
        notes.append(f"size {size_mb} MB vs catalogue {expected_mb} MB")
    return path, size_mb, "; ".join(notes)


def locate_slices(
    slice_names: list[str],
    indexes: list[tuple[str, dict[str, list[Path]]]],
    catalogue_sizes_mb: dict[str, float],
) -> pd.DataFrame:
    rows = []
    for name in slice_names:
        key = scene_key(name)
        expected_mb = catalogue_sizes_mb.get(key, float("nan"))
        row: dict[str, object] = {
            "slice_name": name,
            "scene_key": key,
            "found_path": "",
            "source": "",
            "size_MB_found": float("nan"),
            "size_MB_catalogue": expected_mb,
            "note": "",
        }
        for label, index in indexes:
            if key in index:
                path, size_mb, note = describe_copy(index[key], name, expected_mb)
                row.update(found_path=str(path), source=label, size_MB_found=size_mb, note=note)
                break
        rows.append(row)
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
