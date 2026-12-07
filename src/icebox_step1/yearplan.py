"""Run configurations and bookkeeping for a whole year split into monthly runs."""

import os
from pathlib import Path

import pandas as pd

from icebox_step1.wind import GRIB_NAME_PATTERN

MONTHS = tuple(range(1, 13))
PASSES_FOLDER = "04_passes"
DEFAULT_STACK_GB = 1.1
DEFAULT_CHIP_MB = 37.7
DEFAULT_CHIPS_PER_TRIPLET = 6.6
DEFAULT_PASS_GB = 0.23
GB = 1e9


def month_period(year: int, month: int) -> tuple[str, str]:
    """First day of a month and first day of the next month.

    Args:
        year: Year.
        month: Month 1..12.

    Returns:
        (`YYYY-MM-01`, first day of the next month), as used for `period_start` / `period_end`.
    """
    assert month in MONTHS, f"month must be 1..12, got {month}"
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthBegin(1)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def carra2_has_day(folder: Path, day: str) -> bool:
    """Whether the CARRA2 folder holds a file covering the given day.

    Args:
        folder: CARRA2 folder.
        day: Day `YYYY-MM-DD`.

    Returns:
        True if a `carra2_<YYYY-MM>-<D1>_<D2>.grib` file covers the day.
    """
    wanted = pd.Timestamp(day)
    for path in folder.glob("*.grib"):
        match = GRIB_NAME_PATTERN.search(path.name)
        if match and (
            pd.Timestamp(f"{match.group(1)}-{match.group(2)}")
            <= wanted
            <= pd.Timestamp(f"{match.group(1)}-{match.group(3)}")
        ):
            return True
    return False


def year_configs(
    template: dict, year: int, raw_dirs: list[str], next_year_wind: bool
) -> dict[str, dict]:
    """Build the year configuration and the twelve month configurations.
    """
    assert raw_dirs, "at least one raw folder is needed"
    shared = {key: value for key, value in template.items() if key != "exclude_t_from"}
    shared["raw_dirs"] = list(raw_dirs)
    shared["passes_dir"] = template.get("precomputed_passes_dir") or str(
        Path(template["output_root"]) / str(year) / PASSES_FOLDER
    )
    cutoff = {} if next_year_wind else {"exclude_t_from": f"{year}-12-31"}
    configs = {
        str(year): shared
        | {
            "run_name": str(year),
            "period_start": f"{year}-01-01",
            "period_end": f"{year + 1}-01-01",
        }
        | cutoff
    }
    for month in MONTHS:
        start, end = month_period(year, month)
        run_name = start[:7]
        configs[run_name] = shared | {
            "run_name": run_name,
            "period_start": start,
            "period_end": end,
        }
    configs[f"{year}-12"] |= cutoff
    return configs


def month_of(times: pd.Series) -> pd.Series:
    """Run name `YYYY-MM` of each middle pass time t (a triplet belongs to the month of t).
    """
    return pd.to_datetime(times, utc=True).dt.strftime("%Y-%m")


def slice_coverage(triplets: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Raw slice coverage per month: slices needed, found, and triplets with all slices.

    Args:
        triplets: Year triplet table (columns `t`, `names`).
        manifest: Raw manifest of task 03 (columns `slice_name`, `found_path`, `source`).

    Returns:
        One row per month with `slices_needed`, `slices_found`, `slices_missing`,
        `triplets_all_slices` and the number of slices per source folder (`found_in_<n>`).
    """
    found = dict(
        zip(manifest["slice_name"], manifest["found_path"].fillna("") != "", strict=True)
    )
    source = dict(zip(manifest["slice_name"], manifest["source"].fillna(""), strict=True))
    missing = [n for names in triplets["names"] for n in names.split(";") if n not in found]
    assert not missing, f"{len(missing)} slices of the triplets are not in the manifest"
    rows = []
    for month, group in triplets.groupby(month_of(triplets["t"])):
        slices = sorted({n for names in group["names"] for n in names.split(";")})
        ok = [n for n in slices if found[n]]
        sources = pd.Series([source[n] for n in ok], dtype="object").value_counts()
        rows.append(
            {
                "month": month,
                "slices_needed": len(slices),
                "slices_found": len(ok),
                "slices_missing": len(slices) - len(ok),
                "triplets_all_slices": int(
                    group["names"].apply(lambda s: all(found[n] for n in s.split(";"))).sum()
                ),
            }
            | {f"found_in_{Path(str(k)).name}": int(v) for k, v in sources.items()}
        )
    return pd.DataFrame(rows)


def storage_estimate(
    triplets_per_month: pd.Series,
    passes_to_make: int,
    stack_gb: float = DEFAULT_STACK_GB,
    chips_per_triplet: float = DEFAULT_CHIPS_PER_TRIPLET,
    chip_mb: float = DEFAULT_CHIP_MB,
    pass_gb: float = DEFAULT_PASS_GB,
) -> pd.DataFrame:
    """Disk space needed per month for stacks and chips, plus the new SNAP passes.
    """
    frame = pd.DataFrame(
        {
            "month": triplets_per_month.index,
            "triplets": triplets_per_month.to_numpy(),
            "stacks_GB": triplets_per_month.to_numpy() * stack_gb,
            "chips_GB": triplets_per_month.to_numpy() * chips_per_triplet * chip_mb / 1000,
            "passes_GB": 0.0,
        }
    )
    passes = pd.DataFrame(
        [{"month": "passes", "triplets": 0, "stacks_GB": 0.0, "chips_GB": 0.0,
          "passes_GB": passes_to_make * pass_gb}]
    )
    frame = pd.concat([frame, passes], ignore_index=True)
    frame["total_GB"] = frame[["stacks_GB", "chips_GB", "passes_GB"]].sum(axis=1)
    return frame.round(1)


def folder_size_gb(folder: Path) -> float:
    """Total size of all files below a folder (0 if it does not exist).
    """
    if not folder.is_dir():
        return 0.0
    total = 0
    for root, _, files in os.walk(folder):
        total += sum(os.path.getsize(os.path.join(root, name)) for name in files)
    return total / GB
