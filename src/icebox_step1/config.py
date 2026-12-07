"""Run configuration and logging shared by all numbered tasks."""

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
# NetCDF/HDF5 files on read-only network file systems fail to open when HDF5 tries to lock them
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
REQUIRED_KEYS = (
    "run_name",
    "drift_code_dir",
    "period_start",
    "period_end",
    "raw_dirs",
    "output_root",
    "snap_gpt",
    "catalogue_dir",
    "icechart_file",
    "carra2_dir",
    "carra1_east_dir",
    "keep_free_gb",
)
TMP_ENV_VAR = "ICEBOX_TMP"
LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}"


def load_config(path: Path) -> dict:
    """Load a run configuration JSON file and check that the essential keys exist.
    """
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    assert not missing, f"config {path} lacks required keys: {missing}"
    assert isinstance(config["raw_dirs"], list) and config["raw_dirs"], "raw_dirs must be a list"
    return config


def drift_code_dir(config: dict) -> Path:
    """Folder holding the dual-polarisation drift code (`src/sea_ice_drift/adapted_dualPol.py`).
    """
    return resolve_path(config["drift_code_dir"])


def resolve_path(value: str, base: Path = REPO_ROOT) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def run_dir(config: dict) -> Path:
    return resolve_path(config["output_root"]) / config["run_name"]


def setup_logging(config: dict, task_name: str, suffix: str = "") -> Path:
    log_dir = run_dir(config) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y_%m_%dT%H_%M_%S")
    log_file = log_dir / f"{task_name}_{stamp}{suffix}.log"
    logger.remove()
    logger.add(sys.stderr, format=LOG_FORMAT, colorize=False)
    logger.add(log_file, format=LOG_FORMAT, enqueue=False)
    return log_file


def parse_shard(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    first, _, second = text.partition("/")
    assert first.isdigit() and second.isdigit(), f"shard must look like K/N, got {text!r}"
    shard, count = int(first), int(second)
    assert 0 <= shard < count, f"shard index must satisfy 0 <= K < N, got {text!r}"
    return shard, count


def in_shard(position: int, shard: tuple[int, int] | None) -> bool:
    return shard is None or position % shard[1] == shard[0]


def passes_dir(config: dict) -> Path:
    """Folder where task 04 writes new pass GeoTIFFs.
    """
    if config.get("passes_dir"):
        return resolve_path(config["passes_dir"])
    return run_dir(config) / "04_passes"


def pass_search_dirs(config: dict) -> list[Path]:
    """Folders searched for pass GeoTIFFs, in priority order.
    """
    dirs = [passes_dir(config)]
    if config.get("precomputed_passes_dir"):
        extra = resolve_path(config["precomputed_passes_dir"])
        if extra not in dirs:
            dirs.append(extra)
    return dirs


def scratch_dir(config: dict, out_dir: Path) -> Path:
    if os.environ.get(TMP_ENV_VAR):
        tmp = resolve_path(os.environ[TMP_ENV_VAR])
    elif config.get("tmp_dir"):
        tmp = resolve_path(config["tmp_dir"])
    else:
        tmp = out_dir / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return tmp
