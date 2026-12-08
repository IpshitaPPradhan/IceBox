"""Experiment configuration and logging for the U-Net scripts."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_KEYS = (
    "experiment",
    "output_dir",
    "chips_root",
    "runs",
    "split",
    "sar_db_bounds",
    "model",
    "train",
)
SPLITS = ("train", "val", "test")
LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}"


def resolve_path(value: str) -> Path:
    """Expand `~` and resolve a path given relative to the repository."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def load_config(path: Path) -> dict:
    """Read an experiment configuration and check its keys."""
    with open(path, encoding="utf-8") as handle:
        config = json.load(handle)
    missing = [key for key in REQUIRED_KEYS if key not in config]
    assert not missing, f"{path}: missing keys {missing}"
    split = config["split"]
    if split.get("mode") == "blocks":
        names = set(split["fractions"])
        assert names <= set(SPLITS) and "train" in names, f"{path}: block fractions {sorted(names)}"
        assert abs(sum(split["fractions"].values()) - 1) < 1e-6, (
            f"{path}: block fractions must sum to 1"
        )
    else:
        unknown = set(split) - set(SPLITS)
        assert not unknown, f"{path}: unknown split names {sorted(unknown)}"
    return config


def experiment_dir(config: dict) -> Path:
    """Folder of one experiment, created if missing."""
    folder = resolve_path(config["output_dir"]) / config["experiment"]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def setup_logging(config: dict, task: str) -> Path:
    """Log to stderr and to a timestamped file in the experiment folder."""
    folder = experiment_dir(config) / "logs"
    folder.mkdir(exist_ok=True)
    path = folder / f"{task}_{datetime.now(UTC):%Y_%m_%dT%H_%M_%S}.log"
    logger.remove()
    logger.add(sys.stderr, format=LOG_FORMAT, level="INFO")
    logger.add(path, format=LOG_FORMAT, level="DEBUG")
    return path
