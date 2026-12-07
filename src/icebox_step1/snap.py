"""SNAP processing of one Sentinel-1 pass: noise, slice assembly, gamma0, terrain correction."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from loguru import logger
from rasterio.windows import Window

from icebox_step1.triplets import datatake_id, split_name

BAND_NAMES = ("gamma0_HH", "gamma0_HV", "local_incidence_angle")
PIXEL_M = 100.0
HV_NOISE_FLOOR_DB = -35.0
BLOCK_PX = 512
LOOK_DECIMATION = 8
LOOK_LIMITS_DB = ((-18.88, -7.12), (-34.88, -17.88))
GRID_TOLERANCE_M = 1e-3


def pass_name(slice_names: list[str]) -> str:
    """Return the pass name `<sat>_<first-slice-start>_<datatake>`.

    Args:
        slice_names: Names of the slices of one pass.

    Returns:
        E.g. `S1B_20190405T083939_01D642`.

    Raises:
        AssertionError: If the slices do not share satellite and datatake.
    """
    ordered = sorted(slice_names, key=lambda n: split_name(n)[4])
    assert len({datatake_id(n) for n in ordered}) == 1, f"slices of several datatakes: {ordered}"
    assert len({split_name(n)[0] for n in ordered}) == 1, f"slices of several satellites: {ordered}"
    parts = split_name(ordered[0])
    return f"{parts[0]}_{parts[4]}_{parts[7]}"


def run_gpt(command: list[str], log_file: Path) -> float:
    """Run a SNAP `gpt` command, writing its output to a log file.

    Args:
        command: Command and arguments.
        log_file: File receiving stdout and stderr.

    Returns:
        Elapsed seconds.

    Raises:
        RuntimeError: If SNAP exits with an error or its output mentions an error.
    """
    start = time.time()
    with open(log_file, "w", encoding="utf-8") as handle:
        result = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, check=False, stdin=subprocess.DEVNULL
        )
    if result.returncode != 0:
        raise RuntimeError(f"gpt failed (exit {result.returncode}), see {log_file}")
    return time.time() - start


def remove_dim(path: Path) -> None:
    """Delete a BEAM-DIMAP product (`.dim` file and `.data` folder).

    Args:
        path: The `.dim` file.
    """
    path.unlink(missing_ok=True)
    shutil.rmtree(path.with_suffix(".data"), ignore_errors=True)


def snap_pass(
    gpt: Path,
    graph_noise: Path,
    graph_geo: Path,
    slice_files: list[Path],
    name: str,
    tmp_dir: Path,
    log_dir: Path,
) -> Path:
    """Run the SNAP chain for one pass and return the raw SNAP GeoTIFF.

    Steps: noise removal per slice, `SliceAssembly` if more than one slice (noise removal must come
    first), gamma0 calibration + terrain correction to EPSG:3413 at 100 m on the standard grid.

    Args:
        gpt: Path of the `gpt` launcher.
        graph_noise: Per-slice noise graph.
        graph_geo: Per-pass calibration and terrain-correction graph.
        slice_files: Raw slice zips, sorted by acquisition time.
        name: Pass name.
        tmp_dir: Folder for SNAP intermediates.
        log_dir: Folder for SNAP logs (kept).

    Returns:
        Path of the SNAP GeoTIFF in `tmp_dir`.
    """
    cleaned = []
    for slice_file in slice_files:
        stem = slice_file.stem
        dim = tmp_dir / f"{stem}_noise.dim"
        seconds = run_gpt(
            [str(gpt), str(graph_noise), f"-Pinput={slice_file}", f"-Poutput={dim}"],
            log_dir / f"{stem}_noise.log",
        )
        logger.info(f"{name}: noise removal {stem} {seconds:.0f} s")
        cleaned.append(dim)
    if len(cleaned) > 1:
        source = tmp_dir / f"{name}_assembled.dim"
        seconds = run_gpt(
            [str(gpt), "SliceAssembly", "-t", str(source), "-f", "BEAM-DIMAP", *map(str, cleaned)],
            log_dir / f"{name}_assembly.log",
        )
        logger.info(f"{name}: slice assembly of {len(cleaned)} slices {seconds:.0f} s")
    else:
        source = cleaned[0]
    snap_tif = tmp_dir / f"{name}_snap.tif"
    seconds = run_gpt(
        [str(gpt), str(graph_geo), f"-Pinput={source}", f"-Poutput={snap_tif}"],
        log_dir / f"{name}_geo.log",
    )
    logger.info(f"{name}: calibration + terrain correction {seconds:.0f} s")
    for dim in {*cleaned, source}:
        remove_dim(dim)
    return snap_tif


def centres_on_grid(transform: rasterio.Affine, pixel_m: float = PIXEL_M) -> bool:
    """Check that pixel centres are multiples of `pixel_m` in x and y.

    Args:
        transform: Raster affine transform (north-up).
        pixel_m: Pixel size and grid spacing in metres.

    Returns:
        True if the first pixel centre lies on the grid in both directions.
    """
    half = pixel_m / 2
    off_x = min((transform.c + half) % pixel_m, pixel_m - (transform.c + half) % pixel_m)
    off_y = min((transform.f - half) % pixel_m, pixel_m - (transform.f - half) % pixel_m)
    return bool(
        off_x < GRID_TOLERANCE_M
        and off_y < GRID_TOLERANCE_M
        and abs(transform.a - pixel_m) < GRID_TOLERANCE_M
        and abs(transform.e + pixel_m) < GRID_TOLERANCE_M
    )


def tidy_pass(snap_tif: Path, out_tif: Path) -> dict:
    """Crop the empty margin, name the bands, set nodata 0 and write a compressed tiled GeoTIFF.

    Args:
        snap_tif: GeoTIFF written by SNAP (3 bands).
        out_tif: Final path (written to `*.part` first, then renamed).

    Returns:
        QC dictionary: size, footprint share, grid check, HV share below the noise floor.
    """
    with rasterio.open(snap_tif) as src:
        assert src.count == len(BAND_NAMES), f"{snap_tif}: {src.count} bands, expected 3"
        assert src.crs is not None and src.crs.to_epsg() == 3413, f"{snap_tif}: CRS {src.crs}"
        footprint = src.read(3) != 0
        assert footprint.any(), f"{snap_tif}: empty footprint (incidence angle is 0 everywhere)"
        rows, cols = np.where(footprint.any(axis=1))[0], np.where(footprint.any(axis=0))[0]
        window = Window(
            int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)
        )
        data = src.read(window=window)
        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            width=int(window.width),
            height=int(window.height),
            transform=src.window_transform(window),
            nodata=0,
            compress="deflate",
            predictor=3,
            tiled=True,
            blockxsize=BLOCK_PX,
            blockysize=BLOCK_PX,
            BIGTIFF="IF_SAFER",
        )
    on_grid = centres_on_grid(profile["transform"])
    assert on_grid, f"{snap_tif}: pixel centres are not on the {PIXEL_M} m grid"
    part = out_tif.with_name(out_tif.name + ".part")
    with rasterio.open(part, "w", **profile) as dst:
        dst.write(data)
        for index, band in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(index, band)
    part.rename(out_tif)
    inside = data[2] != 0
    hv_db = 10 * np.log10(np.maximum(data[1][inside], 1e-30))
    return {
        "width_px": int(window.width),
        "height_px": int(window.height),
        "footprint_share": float(inside.mean()),
        "centres_on_grid": on_grid,
        "hv_below_noise_share": float((hv_db < HV_NOISE_FLOOR_DB).mean()),
        "file_MB": round(out_tif.stat().st_size / 1e6),
    }


def quicklook(tif: Path, title: str, out_png: Path) -> None:
    """Save a quick-look PNG of HH and HV in dB (every 8th pixel).

    Args:
        tif: Tidy pass GeoTIFF with bands (HH, HV, angle).
        title: Figure title prefix.
        out_png: Output PNG path.
    """
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    with rasterio.open(tif) as src:
        shape = (2, max(1, src.height // LOOK_DECIMATION), max(1, src.width // LOOK_DECIMATION))
        small = src.read([1, 2], out_shape=shape).astype("float64")
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for axis, band, label, (low, high) in zip(
        axes, small, ("HH", "HV"), LOOK_LIMITS_DB, strict=True
    ):
        with np.errstate(divide="ignore"):
            image = np.where(band > 0, 10 * np.log10(band), np.nan)
        shown = axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        axis.set_title(f"{title} gamma0 {label} [dB]")
        axis.axis("off")
        fig.colorbar(shown, ax=axis, shrink=0.6)
    fig.tight_layout()
    fig.savefig(out_png, dpi=80)
    plt.close(fig)


def write_qc(qc: dict, path: Path) -> None:
    """Write a QC dictionary as JSON.

    Args:
        qc: Values to write.
        path: Output file.
    """
    path.write_text(json.dumps(qc, indent=1), encoding="utf-8")


def collect_qc(folder: Path) -> pd.DataFrame:
    """Gather all per-pass QC JSON files of a folder into one table.

    Args:
        folder: Folder with `*_qc.json` files.

    Returns:
        QC table sorted by pass name (empty if there are none).
    """
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*_qc.json"))]
    return pd.DataFrame(rows)


def find_pass(name: str, search_dirs: list[Path]) -> Path | None:
    """Find the tidy pass GeoTIFF in the first folder that holds it.

    Args:
        name: Pass name from `pass_name`.
        search_dirs: Folders in priority order (run folder first, then precomputed).

    Returns:
        Path of `<name>_g0_3413.tif`, or None if no folder has it.
    """
    for folder in search_dirs:
        candidate = folder / f"{name}_g0_3413.tif"
        if candidate.exists():
            return candidate
    return None


def collect_qc_for(names: list[str], search_dirs: list[Path]) -> pd.DataFrame:
    """QC table of the given passes, each read from the folder where its TIFF lives.

    Args:
        names: Pass names.
        search_dirs: Folders in priority order, as for `find_pass`.

    Returns:
        QC rows with an added `folder` column (passes without TIFF or QC JSON are skipped).
    """
    rows = []
    for name in sorted(set(names)):
        tif = find_pass(name, search_dirs)
        qc_file = tif.parent / f"{name}_qc.json" if tif else None
        if tif is None or qc_file is None or not qc_file.exists():
            continue
        row = json.loads(qc_file.read_text(encoding="utf-8"))
        row["folder"] = str(tif.parent)
        rows.append(row)
    return pd.DataFrame(rows)
