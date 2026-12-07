"""Task 02: passes and triplets for the run period, taken from the pilot lists and validated.

Usage: python 02_passes_triplets.py [config.json]
Reads `passes_2014-01_to_2026_11.csv` and `triplets_2014-01_to_2026_11.csv` from `catalogue_dir`
(chosen by the user), keeps the triplets whose middle pass t lies in the run period, checks every
triplet and writes the triplets (with the slices of each of the three passes) and the needed passes.
Exit code 0 on success, 1 if no valid triplet remains.
"""

# %%
import sys
from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm

from icebox_step1 import triplets as trp
from icebox_step1.catalogue import load_scene_csv, write_csv_atomic
from icebox_step1.config import REPO_ROOT, load_config, resolve_path, run_dir, setup_logging

TASK_NAME = "02_passes_triplets"
TASK_FOLDER = "02_triplets"
SCENES_FOLDER = "01_catalogue"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"


# %%
def main(config_path: Path) -> int:
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 02 start, config={config_path}, log={log_file}")
    folder = resolve_path(config["catalogue_dir"])
    period = (pd.Timestamp(config["period_start"], tz="UTC"),
              pd.Timestamp(config["period_end"], tz="UTC"))
    scenes = load_scene_csv(run_dir(config) / SCENES_FOLDER / f"scenes_{config['run_name']}.csv")
    scene_keys = {trp.scene_key(n) for n in scenes["name"]}
    passes = trp.load_passes(folder / trp.PILOT_PASSES_FILE)
    all_triplets = trp.load_triplets(folder / trp.PILOT_TRIPLETS_FILE)
    triplets = all_triplets[(all_triplets["t"] >= period[0]) & (all_triplets["t"] < period[1])]
    if config.get("exclude_t_from"):
        cutoff = pd.Timestamp(config["exclude_t_from"], tz="UTC")
        dropped = triplets[triplets["t"] >= cutoff]
        triplets = triplets[triplets["t"] < cutoff]
        logger.warning(f"exclude_t_from={cutoff}: dropped {len(dropped)} triplets "
                       f"(CARRA2 analyses missing), t={[str(t) for t in dropped['t']]}")
    logger.info(f"scene keys={len(scene_keys)}, passes in file={len(passes)}, "
                f"triplets in file={len(all_triplets)}, triplets to validate={len(triplets)}")

    kept, failed, pass_rows = [], [], {}
    for _, row in tqdm(triplets.iterrows(), total=len(triplets), desc="triplets", leave=False):
        problems, found = trp.validate_triplet(
            row, passes, scene_keys, period,
            dt_h=config["triplet_dt_h"], tol_h=config["triplet_tol_h"])
        if problems:
            failed.append(row["t"])
            logger.error(f"triplet t={row['t']} rejected: {'; '.join(problems)}")
            continue
        entry = row.to_dict()
        for role, pass_row in zip(trp.PASS_ROLES, found, strict=True):
            entry[f"names_{role}"] = pass_row["names"]
            entry[f"datatake_{role}"] = pass_row["datatake"]
            pass_rows[(pass_row["satellite"], pass_row["start"])] = pass_row
        kept.append(entry)
    if not kept:
        logger.error("no valid triplet")
        return 1
    out_triplets = pd.DataFrame(kept)
    out_passes = pd.DataFrame(pass_rows.values()).sort_values("start").reset_index(drop=True)
    days = out_triplets["t"].dt.strftime("%m-%d").value_counts().sort_index().to_dict()
    logger.info(f"valid triplets={len(out_triplets)}, rejected={len(failed)}, "
                f"needed passes={len(out_passes)}, slices={int(out_passes['n_slices'].sum())}")
    logger.info(f"triplets per day (t): {days}")
    logger.info(f"satellite combinations: {out_triplets['satellites'].value_counts().to_dict()}")
    logger.info(f"overlap_km2 min/median/max: {out_triplets['overlap_km2'].min()}/"
                f"{out_triplets['overlap_km2'].median()}/{out_triplets['overlap_km2'].max()}, "
                f"max_chips total={int(out_triplets['max_chips'].sum())}")
    out_dir = run_dir(config) / TASK_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(out_triplets, out_dir / f"triplets_{config['run_name']}.csv")
    write_csv_atomic(out_passes, out_dir / f"passes_{config['run_name']}.csv")
    logger.info(f"wrote triplets and passes to {out_dir}")
    return 0


# %%
if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG))

# %%
