# %%
"""Task 09: year overview of the monthly runs (coverage, progress, storage).
"""

# %%
import json
import os
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from loguru import logger
from tqdm import tqdm

from icebox_step1 import yearplan as yp
from icebox_step1.config import (
    REPO_ROOT,
    load_config,
    pass_search_dirs,
    resolve_path,
    run_dir,
    setup_logging,
)
from icebox_step1.snap import find_pass, pass_name
from icebox_step1.triplets import load_passes, load_triplets

TASK_NAME = "09_year_summary"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"
INTERACTIVE = bool(os.environ.get("DISPLAY"))
if not INTERACTIVE:
    matplotlib.use("Agg")
# pylint: disable-next=wrong-import-position,wrong-import-order,ungrouped-imports
import matplotlib.pyplot as plt  # noqa: E402


# %%
def month_progress(month_dir: Path) -> dict:
    stacks_csv = month_dir / "06_stacks" / "stacks_index.csv"
    chips_csv = month_dir / "07_chips" / "chips_index.csv"
    summary_json = month_dir / "08_summary" / "summary.json"
    stacks = pd.read_csv(stacks_csv) if stacks_csv.is_file() else pd.DataFrame()
    chips = pd.read_csv(chips_csv) if chips_csv.is_file() else pd.DataFrame()
    row: dict = {
        "stacks_done": len(stacks),
        "stack_MB_median": float(stacks["stack_MB"].median()) if len(stacks) else float("nan"),
        "stack_MB_mean": float(stacks["stack_MB"].mean()) if len(stacks) else float("nan"),
        "stack_minutes_median": float(stacks["minutes"].median()) if len(stacks) else float("nan"),
        "stacks_with_chips": int(chips["trip_id"].nunique()) if len(chips) else 0,
        "chip_candidates": len(chips),
        "chips_kept": int(chips["kept"].sum()) if len(chips) else 0,
        "stacks_GB_used": yp.folder_size_gb(month_dir / "06_stacks"),
        "chips_GB_used": yp.folder_size_gb(month_dir / "07_chips" / "chips"),
    }
    if summary_json.is_file():
        result = json.loads(summary_json.read_text(encoding="utf-8"))
        row["triplets_failed"] = len(result["triplets"]["failed_detail"])
        row["wind_drift_ratio_pct_median"] = result["wind_drift_ratio_pct"]["median"]
        row["turning_right_deg_median"] = result["wind_drift_turning_right_deg"]["median"]
    return row


def passes_to_make(config: dict, base: Path) -> tuple[int, int]:
    passes = load_passes(base / "02_triplets" / f"passes_{config['run_name']}.csv")
    dirs = pass_search_dirs(config)
    names = [pass_name(n.split(";")) for n in passes["names"]]
    missing = sum(find_pass(n, dirs) is None for n in tqdm(names, desc="passes", mininterval=10))
    return len(names), missing


def measured_sizes(months: pd.DataFrame) -> dict[str, float]:
    """Stack size, chips per triplet and chip size from the finished months, else the defaults.
    """
    done = months[months["stacks_done"] > 0]
    if done.empty:
        return {}
    sizes = {
        "stack_gb": float((done["stack_MB_mean"] * done["stacks_done"]).sum())
        / float(done["stacks_done"].sum())
        / 1000
    }
    if done["chips_kept"].sum():
        kept, processed = done["chips_kept"].sum(), done["stacks_with_chips"].sum()
        sizes["chips_per_triplet"] = float(kept / processed)
        sizes["chip_mb"] = float(done["chips_GB_used"].sum() * 1000 / done["chips_kept"].sum())
    return sizes


def figure(months: pd.DataFrame, path: Path) -> None:
    """Bar chart of triplets listed, stacks done and chips kept per month.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    x = range(len(months))
    ax1.bar([i - 0.2 for i in x], months["triplets"], width=0.4, label="triplets listed")
    ax1.bar([i + 0.2 for i in x], months["stacks_done"], width=0.4, label="stacks done")
    ax1.set_ylabel("triplets")
    ax1.legend()
    ax2.bar(x, months["chips_kept"], color="tab:green")
    ax2.set_ylabel("chips kept")
    ax2.set_xticks(list(x), months["month"], rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def markdown_table(frame: pd.DataFrame) -> list[str]:
    cells = frame.astype(object).where(frame.notna(), "")
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |"]
    lines.append("|" + "---|" * len(frame.columns))
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in cells.itertuples(index=False)]
    return lines


def write_report(path: Path, months: pd.DataFrame, storage: pd.DataFrame, header: dict) -> None:
    lines = [f"# Year summary {header['year']}", ""]
    lines += [f"- {key}: {value}" for key, value in header.items() if key != "year"]
    lines += ["", "## Per month", "", *markdown_table(months)]
    lines += ["", "## Storage for the full year (GB)", "", *markdown_table(storage), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# %%
def main(config_path: Path) -> int:
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 09 start, config={config_path}, log={log_file}")
    base = run_dir(config)
    triplets_csv = base / "02_triplets" / f"triplets_{config['run_name']}.csv"
    manifest_csv = base / "03_raw" / "raw_manifest.csv"
    if not (triplets_csv.is_file() and manifest_csv.is_file()):
        logger.error(f"missing {triplets_csv} or {manifest_csv}: run tasks 01-03 of the year run")
        return 1
    triplets = load_triplets(triplets_csv)
    coverage = yp.slice_coverage(triplets, pd.read_csv(manifest_csv))
    counts = yp.month_of(triplets["t"]).value_counts().sort_index()
    months = coverage.merge(
        pd.DataFrame({"month": counts.index, "triplets": counts.to_numpy()}), on="month"
    )
    root = resolve_path(config["output_root"])
    progress = [month_progress(root / m) for m in months["month"]]
    months = pd.concat([months, pd.DataFrame(progress)], axis=1)
    for _, row in months.iterrows():
        logger.info(f"month {row['month']}: {row.dropna().to_dict()}")
    n_passes, n_missing = passes_to_make(config, base)
    sizes = measured_sizes(months)
    logger.info(f"passes of the year={n_passes}, still to make={n_missing}, sizes used={sizes}")
    storage = yp.storage_estimate(months.set_index("month")["triplets"], n_missing, **sizes)
    header = {
        "year": config["run_name"],
        "triplets": int(months["triplets"].sum()),
        "slices_missing": int(months["slices_missing"].sum()),
        "passes_needed": n_passes,
        "passes_still_to_make": n_missing,
        "stacks_done": int(months["stacks_done"].sum()),
        "chips_kept": int(months["chips_kept"].sum()),
        "storage_full_year_GB": float(storage["total_GB"].sum()),
        "storage_used_GB": round(float(months[["stacks_GB_used", "chips_GB_used"]].sum().sum()), 1),
        "size_assumptions": {k: round(v, 3) for k, v in sizes.items()} or "April 2019 defaults",
    }
    logger.info(f"year: {json.dumps(header)}")
    out_dir = base / TASK_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    months = months.round(2)
    months.to_csv(out_dir / "year_summary.csv", index=False)
    storage.to_csv(out_dir / "storage.csv", index=False)
    (out_dir / "year_summary.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    write_report(out_dir / "year_report.md", months, storage, header)
    figure(months, out_dir / "09p01_progress_per_month.png")
    logger.info(f"wrote year summary to {out_dir}")
    if INTERACTIVE:
        plt.show()
    return 0


# %%
if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG))

# %%
