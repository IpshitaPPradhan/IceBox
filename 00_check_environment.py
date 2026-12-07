"""Task 00: check the environment and the data locations of a run.

Usage: python 00_check_environment.py [config.json]
Exit code 0 if all essential checks pass, 1 otherwise.
"""

# %%
import sys
from pathlib import Path

from loguru import logger

from icebox_step1 import env_check as ec
from icebox_step1.config import (
    REPO_ROOT,
    drift_code_dir,
    load_config,
    pass_search_dirs,
    resolve_path,
    run_dir,
    setup_logging,
)

TASK_NAME = "00_check_environment"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.json"


# %%
def snap_is_needed(config: dict) -> tuple[bool, str]:
    table = run_dir(config) / "02_triplets" / f"passes_{config['run_name']}.csv"
    if not table.is_file():
        return True, f"no pass table {table} yet (task 02 has not run)"
    missing = ec.count_missing_passes(table, pass_search_dirs(config))
    return missing > 0, f"{missing} passes of {table} are in neither pass folder"


def run_checks(config: dict) -> list[ec.Check]:
    checks = ec.check_python() + ec.check_packages() + [ec.check_eccodes()]
    snap_needed, snap_reason = snap_is_needed(config)
    logger.info(f"SNAP essential: {snap_needed} ({snap_reason})")
    checks += ec.check_snap(resolve_path(config["snap_gpt"]), essential=snap_needed)
    repo = drift_code_dir(config)
    checks += [ec.check_readable_dir("drift code", repo)] + ec.check_drift_code(repo)
    for index, raw_dir in enumerate(config["raw_dirs"]):
        checks.append(
            ec.check_readable_dir(f"raw_dir[{index}]", resolve_path(raw_dir), essential=index == 0)
        )
    checks += ec.check_output(run_dir(config), config["keep_free_gb"])
    checks += ec.check_icechart(resolve_path(config["icechart_file"]))
    checks.append(
        ec.check_carra2(
            resolve_path(config["carra2_dir"]), config["period_start"], config["period_end"]
        )
    )
    checks.append(ec.check_carra1_east(resolve_path(config["carra1_east_dir"])))
    checks.append(
        ec.check_readable_dir(
            "catalogue dir", resolve_path(config["catalogue_dir"]), essential=False
        )
    )
    checks += ec.check_catalogue(resolve_path(config["catalogue_dir"]))
    return checks


def main(config_path: Path) -> int:
    config = load_config(config_path)
    log_file = setup_logging(config, TASK_NAME)
    logger.info(f"task 00 start, config={config_path}, log={log_file}")
    checks = run_checks(config)
    for check in checks:
        status = "OK" if check.ok else ("FAIL" if check.essential else "WARN")
        logger.log(
            "INFO" if check.ok else ("ERROR" if check.essential else "WARNING"),
            f"[{status}] {check.name}: {check.detail}",
        )
    failed = [c.name for c in checks if not c.ok and c.essential]
    warned = [c.name for c in checks if not c.ok and not c.essential]
    logger.info(f"summary: {len(checks)} checks, essential failures={failed}, warnings={warned}")
    return 1 if failed else 0


# %%
if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG))

# %%
