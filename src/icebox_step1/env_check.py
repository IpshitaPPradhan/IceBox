"""Environment and data-location checks used by task 00."""

import importlib
import importlib.metadata
import os
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import xarray as xr

from icebox_step1.snap import find_pass, pass_name
from icebox_step1.triplets import PILOT_PASSES_FILE, PILOT_TRIPLETS_FILE
from icebox_step1.wind import files_for_period

REQUIRED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "xarray",
    "netCDF4",
    "cfgrib",
    "eccodes",
    "rasterio",
    "pyproj",
    "shapely",
    "requests",
    "cdsapi",
    "opencv-python-headless",
    "loguru",
    "tqdm",
)
ICECHART_VARIABLES = ("sic", "lat", "lon", "time")
CARRA2_GLOB = "*.grib"
CARRA1_EAST_PROBE_FILE = "2019/an_10u_201904.nc"
DRIFT_CODE_FILES = ("src/sea_ice_drift/adapted_dualPol.py",)
CATALOGUE_FILES = (PILOT_PASSES_FILE, PILOT_TRIPLETS_FILE)
GB = 1024**3


class Check(NamedTuple):
    """Result of one environment check."""

    name: str
    ok: bool
    essential: bool
    detail: str


def check_python() -> list[Check]:
    version = sys.version.split()[0]
    cv_version = importlib.metadata.version("opencv-python-headless")
    cv_ok = int(cv_version.split(".")[0]) < 5
    return [
        Check("python", sys.version_info >= (3, 12), True, f"{version} at {sys.executable}"),
        Check("opencv<5", cv_ok, True, f"opencv-python-headless {cv_version}"),
    ]


def check_packages(packages: tuple[str, ...] = REQUIRED_PACKAGES) -> list[Check]:
    checks = []
    for package in packages:
        try:
            detail = importlib.metadata.version(package)
            ok = True
        except importlib.metadata.PackageNotFoundError:
            detail, ok = "not installed", False
        checks.append(Check(f"package {package}", ok, True, detail))
    return checks


def check_eccodes() -> Check:
    try:
        import eccodes  # pylint: disable=import-outside-toplevel

        return Check("eccodes library", True, True, f"ecCodes {eccodes.codes_get_api_version()}")
    except (RuntimeError, OSError, ImportError) as error:
        return Check("eccodes library", False, True, str(error).replace("\n", " "))


def count_missing_passes(passes_csv: Path, search_dirs: list[Path]) -> int:
    names = pd.read_csv(passes_csv)["names"]
    return sum(find_pass(pass_name(n.split(";")), search_dirs) is None for n in names)


def check_snap(gpt: Path, essential: bool = True) -> list[Check]:
    exists = gpt.is_file() and os.access(gpt, os.X_OK)
    checks = [Check("snap gpt", exists, essential, str(gpt))]
    if not exists:
        return checks
    version_file = gpt.parent.parent / "VERSION.txt"
    version = version_file.read_text(encoding="utf-8").strip() if version_file.is_file() else ""
    checks.append(Check("snap version", bool(version), essential, version or "VERSION.txt missing"))
    options = gpt.with_suffix(".vmoptions")
    heap = (
        [
            ln.strip()
            for ln in options.read_text(encoding="utf-8").splitlines()
            if ln.startswith("-Xmx")
        ]
        if options.is_file()
        else []
    )
    checks.append(Check("snap heap", len(heap) == 1, False, ", ".join(heap) or "no -Xmx set"))
    return checks


def check_readable_dir(name: str, path: Path, essential: bool = True) -> Check:
    try:
        with os.scandir(path) as entries:
            count = sum(1 for _ in entries)
    except OSError as error:
        return Check(name, False, essential, f"{path}: {error}")
    return Check(name, True, essential, f"{path}: {count} top-level entries")


def check_drift_code(repo: Path) -> list[Check]:
    return [
        Check(f"drift code {rel}", (repo / rel).is_file(), True, str(repo / rel))
        for rel in DRIFT_CODE_FILES
    ]


def check_output(output_dir: Path, keep_free_gb: float) -> list[Check]:
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        probe = output_dir / ".write_probe.part"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = Check("output writable", True, True, str(output_dir))
    except OSError as error:
        return [Check("output writable", False, True, f"{output_dir}: {error}")]
    free_gb = shutil.disk_usage(output_dir).free / GB
    return [
        writable,
        Check(
            "free disk",
            free_gb > keep_free_gb,
            True,
            f"{free_gb:.1f} GB free, keep_free_gb={keep_free_gb}",
        ),
    ]


def check_icechart(path: Path) -> list[Check]:
    if not path.is_file():
        return [Check("icechart file", False, True, f"{path} not found")]
    try:
        with xr.open_dataset(path) as ds:
            missing = [v for v in ICECHART_VARIABLES if v not in ds.variables]
            n_time = ds.sizes.get("time", 0)
            span = f"{ds.time.values[0]} .. {ds.time.values[-1]}" if n_time else "empty"
            detail = f"{path.name}: dims={dict(ds.sizes)}, time {span}"
    except (OSError, ValueError) as error:
        return [Check("icechart file", False, True, f"{path}: {error}")]
    return [
        Check(
            "icechart file",
            not missing and n_time > 0,
            True,
            detail if not missing else f"missing variables {missing}; {detail}",
        )
    ]


def check_carra2(folder: Path, start: str, end: str) -> Check:
    files = sorted(folder.glob(CARRA2_GLOB)) if folder.is_dir() else []
    used = [p.name for p in files_for_period(files, start, end)]
    return Check(
        "carra2 grib files",
        len(used) > 0,
        True,
        f"{folder}: {len(used)} of {len(files)} files overlap {start} .. {end}: {used}",
    )


def check_carra1_east(folder: Path) -> Check:
    probe = folder / CARRA1_EAST_PROBE_FILE
    return Check("carra1-east", probe.is_file(), False, str(probe))


def check_catalogue(folder: Path, names: tuple[str, ...] = CATALOGUE_FILES) -> list[Check]:
    return [
        Check(f"catalogue {name}", (folder / name).is_file(), True, str(folder / name))
        for name in names
    ]
