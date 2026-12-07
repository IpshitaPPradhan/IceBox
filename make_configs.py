# %%
"""Write the year configuration and the twelve month configurations of one year.
"""

# %%
import argparse
import json
import sys
from pathlib import Path

from icebox_step1.config import REPO_ROOT, resolve_path
from icebox_step1.yearplan import carra2_has_day, year_configs


# %%
def next_year_wind(choice: str, carra2_dir: Path, year: int) -> bool | None:
    """Decide whether CARRA2 covers 1 January of the next year.
    """
    if choice != "auto":
        return choice == "yes"
    if not carra2_dir.is_dir():
        return None
    return carra2_has_day(carra2_dir, f"{year + 1}-01-01")


def main(
    template_path: Path,
    year: int,
    out_dir: Path,
    raw_dirs: list[str] | None,
    wind: str,
    suffix: str = "",
) -> int:
    template = json.loads(template_path.read_text(encoding="utf-8"))
    has_wind = next_year_wind(wind, resolve_path(template["carra2_dir"]), year)
    if has_wind is None:
        print(f"cannot read {template['carra2_dir']}: pass --next-year-wind yes or no")
        return 1
    if not has_wind:
        print(f"no CARRA2 for {year + 1}-01-01: triplets with t on {year}-12-31 are excluded")
    out_dir.mkdir(parents=True, exist_ok=True)
    folders = raw_dirs or template["raw_dirs"]
    for run_name, config in year_configs(template, year, folders, has_wind).items():
        path = out_dir / f"config_{run_name}{suffix}.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}: {config['period_start']} .. {config['period_end']}")
    return 0


# %%
if __name__ == "__main__":
    PARSER = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    PARSER.add_argument("template", type=Path)
    PARSER.add_argument("year", type=int)
    PARSER.add_argument("--out", type=Path, default=None, help="default: config/<YEAR>")
    PARSER.add_argument("--raw-dir", action="append", default=None, help="default: from TEMPLATE")
    PARSER.add_argument("--suffix", default="", help="appended to the file names, e.g. _cluster")
    PARSER.add_argument("--next-year-wind", choices=("auto", "yes", "no"), default="auto")
    ARGS = PARSER.parse_args()
    sys.exit(
        main(
            ARGS.template,
            ARGS.year,
            ARGS.out or REPO_ROOT / "config" / str(ARGS.year),
            ARGS.raw_dir,
            ARGS.next_year_wind,
            ARGS.suffix,
        )
    )

# %%
