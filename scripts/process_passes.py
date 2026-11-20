"""Noise removal per slice -> join slices -> gamma0 + terrain correction -> one tidy GeoTIFF per pass."""
import glob
import os
import shutil
import subprocess
import time
from collections import defaultdict

import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GPT = os.path.expanduser("~/esa-snap/bin/gpt")
GRAPH_NOISE = "graphs/s1_slice_noise.xml"           # per slice: border + thermal noise
GRAPH_GEO = "graphs/s1_pass_gamma0_3413.xml"         # per pass: gamma0 + terrain correction
TMP = "tmp"          # SNAP's intermediate files and log files
OUT = "passes"       # final result: one GeoTIFF (+ picture) per pass
BAND_NAMES = ["gamma0_HH", "gamma0_HV", "local_incidence_angle"]

os.makedirs(TMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)


def run(cmd, log):
    """Run a SNAP command, write everything it prints into a log file, stop if it fails."""
    with open(log, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"SNAP failed - read {log}")


def remove_dim(path):
    """Delete a SNAP BEAM-DIMAP product: the .dim file and its .data folder."""
    if os.path.exists(path):
        os.remove(path)
    shutil.rmtree(path[:-4] + ".data", ignore_errors=True)


# Group the slice zips by datatake (8th part of the name): one group = one pass
groups = defaultdict(list)
for z in sorted(glob.glob("safe/*.zip")):
    groups[os.path.basename(z).split("_")[7]].append(z)

for dtk, zips in groups.items():
    p = os.path.basename(zips[0]).split("_")
    name = f"{p[0]}_{p[4]}_{dtk}"                     # e.g. S1B_20190405T083939_01D642
    out_tif = os.path.join(OUT, f"{name}_g0_3413.tif")
    if os.path.exists(out_tif):
        print(f"{name}: already done, skipping")
        continue
    t0 = time.time()
    print(f"{name}: {len(zips)} slice(s)")

    # 1) Remove border and thermal noise from EACH slice (SNAP requires this before joining)
    cleaned = []
    for z in zips:
        slice_name = os.path.basename(z).replace(".zip", "")
        dim = os.path.join(TMP, f"{slice_name}_noise.dim")
        run([GPT, GRAPH_NOISE, f"-Pinput={z}", f"-Poutput={dim}"], os.path.join(TMP, f"{slice_name}_noise.log"))
        cleaned.append(dim)
    print(f"   noise removed from {len(cleaned)} slice(s)")

    # 2) Join the cleaned slices of this pass (same acquisition, so no seam)
    if len(cleaned) > 1:
        src = os.path.join(TMP, f"{name}_assembled.dim")
        run([GPT, "SliceAssembly", "-t", src, "-f", "BEAM-DIMAP", *cleaned],
            os.path.join(TMP, f"{name}_assembly.log"))
        print("   slices joined")
    else:
        src = cleaned[0]

    # 3) Gamma0 calibration and terrain correction to EPSG:3413, 100 m
    snap_tif = os.path.join(TMP, f"{name}_snap.tif")
    run([GPT, GRAPH_GEO, f"-Pinput={src}", f"-Poutput={snap_tif}"], os.path.join(TMP, f"{name}_geo.log"))
    print("   calibration and terrain correction done")

    # 4) Tidy: cut away the empty margin, name the bands, mark 0 as no-data, compress
    with rasterio.open(snap_tif) as s:
        assert s.count == 3, f"expected 3 bands, got {s.count} - check graphs/s1_pass_gamma0_3413.xml"
        footprint = s.read(3) != 0                    # incidence angle exists wherever the scene has data
        rows = np.where(footprint.any(axis=1))[0]
        cols = np.where(footprint.any(axis=0))[0]
        win = Window(int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))
        data = s.read(window=win)
        profile = s.profile.copy()
        profile.update(driver="GTiff", width=int(win.width), height=int(win.height),
                       transform=s.window_transform(win), nodata=0, compress="deflate", predictor=3,
                       tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    with rasterio.open(out_tif, "w", **profile) as d:
        d.write(data)
        for i, band_name in enumerate(BAND_NAMES, start=1):
            d.set_band_description(i, band_name)

    # 5) Report
    t = profile["transform"]
    centres_on_grid = (t.c + 50) % 100 == 0 and (t.f - 50) % 100 == 0
    inside = data[2] != 0
    hv_db = 10 * np.log10(np.maximum(data[1][inside], 1e-30))
    print(f"   size {data.shape[2]} x {data.shape[1]} px, footprint {inside.mean():.0%} of the rectangle, "
          f"pixel centres on 100 m grid: {centres_on_grid}")
    print(f"   HV below -35 dB (under the noise floor): {(hv_db < -35).mean():.1%} of the footprint")
    print(f"   file {os.path.getsize(out_tif) / 1e6:.0f} MB, took {(time.time() - t0) / 60:.1f} min")

    # 6) Picture: HH and HV in dB, every 8th pixel
    small = data[:2, ::8, ::8].astype("float64")
    fig, ax = plt.subplots(1, 2, figsize=(14, 8))
    for a, b, title, (lo, hi) in zip(ax, small, ["gamma0 HH [dB]", "gamma0 HV [dB]"],
                                     [(-18.88, -7.12), (-34.88, -17.88)]):
        with np.errstate(divide="ignore"):
            img = np.where(b > 0, 10 * np.log10(b), np.nan)
        im = a.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        a.set_title(f"{name}  {title}")
        a.axis("off")
        fig.colorbar(im, ax=a, shrink=0.6)
    fig.tight_layout()
    fig.savefig(out_tif.replace(".tif", "_look.png"), dpi=80)
    plt.close(fig)

    # 7) Delete SNAP's big intermediate files (logs are kept)
    os.remove(snap_tif)
    for dim in set(cleaned + [src]):
        remove_dim(dim)

print("\nAll passes done. Results are in ./passes/")
