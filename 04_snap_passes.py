"""Task 04: SNAP processing of every pass needed by the triplets (each pass once, cached).

Usage: python 04_snap_passes.py [config.json] [--limit N] [--shard K/N] [--qc-only]
`--limit N` processes at most N new passes (one batch) and stops; rerun to continue.
`--shard K/N` handles passes number K, K+N, ... of the run's sorted pass list (the full list, so
every shard of an array job picks the same passes however far the others are); the shared QC table
is then left to a later `--qc-only` call. New passes go to `passes_dir` (default `<run>/04_passes`).
Per pass: noise removal per slice -> SliceAssembly -> gamma0 + terrain correction (EPSG:3413, 100 m)
-> tidy GeoTIFF `<sat>_<first-slice-start>_<datatake>_g0_3413.tif`, QC JSON, quick-look PNG.
One SNAP process per job. Exit code 0 if no pass failed, 1 otherwise.
"""

# %%
import argparse
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm

from icebox_step1 import snap
from icebox_step1.catalogue import write_csv_atomic
from icebox_step1.config import (
    REPO_ROOT,
    in_shard,
    load_config,
    parse_shard,
    pass_search_dirs,
    passes_dir,
    resolve_path,
    run_dir,
    scratch_dir,
    setup_logging,
)
from icebox_step1.triplets import load_passes, split_name

TASK_NAME = "04_snap_passes"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
GRAPH_NOISE = REPO_ROOT / "graphs" / "s1_slice_noise.xml"
GRAPH_GEO = REPO_ROOT / "graphs" / "s1_pass_gamma0_3413.xml"
QC_FOLDER = "04_passes"
TMP_ESTIMATE_GB = 15.0  # SNAP intermediates of the largest pass


# %%
def process_one(
    config: dict, pass_row: pd.Series, raw_paths: dict[str, Path], out_dir: Path
) -> dict:
    """Process one pass and return its QC dictionary.
    """
    names = sorted(pass_row["names"].split(";"), key=lambda n: split_name(n)[4])
    name = snap.pass_name(names)
    out_tif = out_dir / f"{name}_g0_3413.tif"
    start = time.time()
    snap_tif = snap.snap_pass(
        resolve_path(config["snap_gpt"]),
        GRAPH_NOISE,
        GRAPH_GEO,
        [raw_paths[n] for n in names],
        name,
        scratch_dir(config, out_dir),
        out_dir / "snap_logs",
    )
    qc = snap.tidy_pass(snap_tif, out_tif)
    qc["source"] = "snap"
    snap_tif.unlink()
    snap.quicklook(out_tif, name, out_dir / f"{name}_g0_3413_look.png")
    qc.update(
        name=name, n_slices=len(names), minutes=round((time.time() - start) / 60, 2), status="ok"
    )
    snap.write_qc(qc, out_dir / f"{name}_qc.json")
    logger.info(f"{name}: done {qc}")
    return qc


def write_qc_table(passes: pd.DataFrame, search_dirs: list[Path], out_dir: Path) -> None:
    """Collect the QC JSON of every pass of the run into one table.
    """
    needed = [snap.pass_name(n.split(";")) for n in passes["names"]]
    qc = snap.collect_qc_for(needed, search_dirs)
    if qc.empty:
        logger.warning("no QC JSON found for any pass of the run")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv_atomic(qc, out_dir / "passes_qc.csv")
    logger.info(
        f"QC: {len(qc)} of {len(set(needed))} passes, HV below -35 dB share median/max="
        f"{qc['hv_below_noise_share'].median():.3f}/"
        f"{qc['hv_below_noise_share'].max():.3f}, "
        f"all on grid={bool(qc['centres_on_grid'].all())}, "
        f"passes per folder={qc['folder'].value_counts().to_dict()}, "
        f"size={qc['file_MB'].sum() / 1000:.1f} GB"
    )


def select_passes(
    passes: pd.DataFrame,
    shard: tuple[int, int] | None,
    search_dirs: list[Path],
    raw_paths: dict[str, Path],
) -> tuple[list[pd.Series], list[str]]:
    todo, no_raw = [], []
    for position, (_, row) in enumerate(passes.iterrows()):
        if not in_shard(position, shard):
            continue
        name = snap.pass_name(row["names"].split(";"))
        found = snap.find_pass(name, search_dirs)
        lacking = [n for n in row["names"].split(";") if n not in raw_paths]
        if found is not None:
            logger.info(f"{name}: available in {found.parent}")
        elif lacking:
            logger.warning(f"{name}: skipped, raw slices missing: {lacking}")
            no_raw.append(name)
        else:
            todo.append(row)
    return todo, no_raw


def main(
    config_path: Path,
    limit: int | None = None,
    shard_text: str | None = None,
    qc_only: bool = False,
) -> int:
    config = load_config(config_path)
    shard = parse_shard(shard_text)
    log_file = setup_logging(config, TASK_NAME, f"_shard{shard[0]}of{shard[1]}" if shard else "")
    logger.info(
        f"task 04 start, config={config_path}, log={log_file}, limit={limit}, "
        f"shard={shard_text}, qc_only={qc_only}"
    )
    base = run_dir(config)
    passes = load_passes(base / "02_triplets" / f"passes_{config['run_name']}.csv")
    passes = passes.sort_values("start").reset_index(drop=True)
    out_dir = passes_dir(config)
    (out_dir / "snap_logs").mkdir(parents=True, exist_ok=True)
    search_dirs = pass_search_dirs(config)
    if qc_only:
        write_qc_table(passes, search_dirs, base / QC_FOLDER)
        return 0
    manifest = pd.read_csv(base / "03_raw" / "raw_manifest.csv")
    manifest["found_path"] = manifest["found_path"].fillna("")
    raw_paths = {
        n: Path(p)
        for n, p in zip(manifest["slice_name"], manifest["found_path"], strict=True)
        if p
    }
    logger.info(f"raw manifest: {len(raw_paths)} of {len(manifest)} slices found")
    todo, no_raw = select_passes(passes, shard, search_dirs, raw_paths)
    in_this_shard = sum(in_shard(i, shard) for i in range(len(passes)))
    logger.info(
        f"passes in run={len(passes)}, in this shard={in_this_shard}, SNAP to do={len(todo)}, "
        f"skipped for missing raw slices={len(no_raw)}, searched {[str(d) for d in search_dirs]}, "
        f"new passes go to {out_dir}"
    )
    batch = todo[:limit] if limit is not None else todo
    failures = []
    for row in tqdm(batch, desc="passes", leave=False):
        free_gb = shutil.disk_usage(out_dir).free / 1024**3
        if free_gb < config["keep_free_gb"] + TMP_ESTIMATE_GB:
            logger.error(
                f"stopping: only {free_gb:.1f} GB free (keep_free_gb="
                f"{config['keep_free_gb']} + {TMP_ESTIMATE_GB} GB working space)"
            )
            return 1
        try:
            process_one(config, row, raw_paths, out_dir)
        except (RuntimeError, AssertionError, OSError, KeyError, ValueError) as error:
            name = row["names"].split(";")[0]
            logger.error(f"pass of {name} FAILED: {error}")
            failures.append((name, str(error)))
        finally:
            shutil.rmtree(scratch_dir(config, out_dir), ignore_errors=True)
    if shard is None:
        write_qc_table(passes, search_dirs, base / QC_FOLDER)
    logger.info(
        f"batch finished: processed={len(batch) - len(failures)}, failed={len(failures)}, "
        f"remaining={len(todo) - len(batch) + len(failures)}"
    )
    for name, message in failures:
        logger.error(f"failed: {name}: {message}")
    return 1 if failures else 0


# %%
if __name__ == "__main__":
    PARSER = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    PARSER.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    PARSER.add_argument("--limit", type=int, default=None, help="max new passes in this batch")
    PARSER.add_argument("--shard", type=str, default=None, help="K/N (0-based) for array jobs")
    PARSER.add_argument("--qc-only", action="store_true", help="only rebuild passes_qc.csv")
    PARSED = PARSER.parse_args()
    sys.exit(main(PARSED.config, PARSED.limit, PARSED.shard, PARSED.qc_only))

# %%
