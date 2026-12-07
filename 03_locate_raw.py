"""Task 03: locate the raw SAFE file of every slice needed by the triplets (no download).
"""

# %%
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

from icebox_step1 import rawdata as raw
from icebox_step1.catalogue import load_scene_csv, write_csv_atomic
from icebox_step1.config import REPO_ROOT, load_config, resolve_path, run_dir, setup_logging
from icebox_step1.triplets import load_triplets, scene_key

TASK_NAME = "03_locate_raw"
TASK_FOLDER = "03_raw"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"


# %%
def main(config_path: Path) -> int:
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 03 start, config={config_path}, log={log_file}")
    base = run_dir(config)
    triplets = load_triplets(base / "02_triplets" / f"triplets_{config['run_name']}.csv")
    scenes = load_scene_csv(base / "01_catalogue" / f"scenes_{config['run_name']}.csv")
    sizes = {scene_key(n): float(s) for n, s in zip(scenes["name"], scenes["size_MB"], strict=True)}
    slices = sorted({n for names in triplets["names"] for n in names.split(";")})
    logger.info(f"triplets={len(triplets)}, unique slices needed={len(slices)}")

    indexes = []
    remaining = slices
    for folder in (resolve_path(d) for d in config["raw_dirs"]):
        if raw.is_nbs_archive(folder):
            index = raw.index_nbs_days(folder, remaining)
            kind = "NBS archive (day folders of the slices still missing)"
        else:
            index = raw.index_raw_dir(folder)
            kind = "flat folder"
        indexes.append((str(folder), index))
        remaining = [n for n in remaining if scene_key(n) not in index]
        logger.info(f"indexed {folder} as {kind}: {len(index)} scene keys, "
                    f"{len(remaining)} slices still missing")
    manifest = raw.locate_slices(slices, indexes, sizes)

    found = manifest["found_path"] != ""
    logger.info(f"found {int(found.sum())} of {len(manifest)} slices; per source: "
                f"{manifest.loc[found, 'source'].value_counts().to_dict()}")
    n_copy = int(manifest["note"].str.contains("different copy code").sum())
    logger.info(f"{n_copy} slices found under a different copy code (matched by scene key)")
    other_notes = manifest["note"].str.replace("different copy code", "").str.strip("; ") != ""
    for _, row in manifest[other_notes].iterrows():
        logger.warning(f"slice {row['slice_name']}: {row['note']}")
    ready = triplets["names"].apply(lambda names: all(
        found[manifest["slice_name"] == n].iloc[0] for n in names.split(";")))
    logger.info(f"triplets with all slices present: {int(ready.sum())} of {len(triplets)}")
    for _, row in triplets[~ready].iterrows():
        missing = [n for n in row["names"].split(";")
                   if not found[manifest["slice_name"] == n].iloc[0]]
        logger.warning(f"triplet t={row['t']} lacks {len(missing)} slices: {missing}")
    out_dir = base / TASK_FOLDER
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(manifest, out_dir / "raw_manifest.csv")
    write_csv_atomic(manifest[~found], out_dir / "missing_slices.csv")
    write_csv_atomic(pd.DataFrame({"t": triplets["t"], "all_slices_present": ready}),
                     out_dir / "triplet_readiness.csv")
    logger.info(f"wrote manifest, missing_slices and triplet_readiness to {out_dir}")
    return 0


# %%
if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG))

# %%
