"""Task 01: scene catalogue for the run period (reuse an existing CSV or query CDSE).
"""

# %%
import sys
from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm

from icebox_step1 import catalogue as cat
from icebox_step1.config import REPO_ROOT, load_config, resolve_path, run_dir, setup_logging

TASK_NAME = "01_scene_catalogue"
TASK_FOLDER = "01_catalogue"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
DEFAULT_SEARCH_BOX = [27.0, 81.6, 46.0, 83.95]


# %%
def reuse_existing(config: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame | None:
    """Look for an existing catalogue CSV covering the window.

    Returns:
        The scenes inside the window, or None if no existing file covers it.
    """
    folder = resolve_path(config["catalogue_dir"])
    candidates = [folder / f"scenes_{config['run_name']}.csv"]
    candidates += sorted(p for p in folder.glob("scenes_*_to_*.csv"))
    for path in candidates:
        if not path.is_file():
            logger.info(f"candidate catalogue not found: {path}")
            continue
        frame = cat.load_scene_csv(path)
        logger.info(f"candidate {path.name}: {len(frame)} scenes, "
                    f"first={frame['start'].min()}, last={frame['start'].max()}")
        covered, reason = cat.covers_window(frame, start, end)
        logger.info(f"candidate {path.name}: {reason}")
        if covered:
            logger.info(f"reusing {path}")
            return cat.select_window(frame, start, end)
    return None


def query_cdse(config: dict, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Query the CDSE catalogue month by month.

    Returns:
        Scene table.
    """
    search_box = config.get("search_box_lonlat", DEFAULT_SEARCH_BOX)
    items: list[dict] = []
    for t0, t1 in tqdm(cat.month_windows(start, end), desc="CDSE months", leave=False):
        got = cat.query_window(t0, t1, search_box)
        items += got
        logger.info(f"CDSE {t0} .. {t1}: {len(got)} products")
    return cat.items_to_dataframe(items, search_box)


def main(config_path: Path, force_query: bool = False) -> int:
    """Run task 01 and write `scenes_<run_name>.csv` into the task folder.

    Args:
        config_path: Path to the run configuration.
        force_query: Query CDSE even if an existing catalogue covers the window.

    Returns:
        Exit code.
    """
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 01 start, config={config_path}, log={log_file}, force_query={force_query}")
    start, end = cat.search_window(config["period_start"], config["period_end"])
    logger.info(f"query window {start} .. {end} (period plus {cat.MARGIN_DAYS} day margin)")
    frame = None if force_query else reuse_existing(config, start, end)
    if frame is None:
        logger.info("no usable existing catalogue: querying CDSE")
        frame = query_cdse(config, start, end)
    if frame.empty:
        logger.error("no scenes found")
        return 1
    n_dup_names = int(frame["name"].duplicated().sum())
    logger.info(f"final catalogue: {cat.coverage_summary(frame)}")
    logger.info(f"duplicate names={n_dup_names}, total size={frame['size_MB'].sum() / 1000:.1f} GB")
    out_dir = run_dir(config) / TASK_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"scenes_{config['run_name']}.csv"
    cat.write_csv_atomic(frame, out_file)
    logger.info(f"wrote {out_file}")
    return 0


# %%
if __name__ == "__main__":
    ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(Path(ARGS[0]) if ARGS else DEFAULT_CONFIG, force_query="--query" in sys.argv))

# %%
