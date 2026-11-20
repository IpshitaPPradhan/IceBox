"""Run feature tracking (FT) + pattern matching (PM) on the whole common area of the triplet.
   past drift  : t -> t-24  ("backward past drift")
   future drift: t -> t+24
Both fields therefore live on the pixel grid of the image at t, like the SAR channels."""
import multiprocessing
multiprocessing.set_start_method("fork", force=True)   

import os
import sys
import time
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath("../SAR-Sea-Ice-Prediction")    
sys.path.insert(0, REPO)
from src.sea_ice_drift.adapted_dualPol import SeaIceDriftFromTiff

from scipy import ndimage as nd
import src.sea_ice_drift.adapted_dualPol as adp


def get_template_centred(img, c, r, a, s, rot_order=0, **kwargs):
    """Same as pmlib.get_template, but centred: for an odd size s the centre index is int(s/2), not int(s/2)+1.
    The original cuts the template 1 pixel up-left of (r, c), making every PM vector 1 pixel too short."""
    tc = np.array([int(s / 2.)] * 2)
    a = np.radians(a)
    transform = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    offset = np.array([r, c]) - tc.dot(transform)
    return nd.affine_transform(img, transform.T, order=rot_order, offset=offset,
                               output_shape=(s, s), cval=0.0, output=np.uint8)


adp.get_template = get_template_centred      # fix the 1-pixel offset in pattern matching

TRIP_ID = "20190406T0742"
POL_MODE = "HV+HH"                       # FT+PM on HV and HH separately, keep the better vector
GRID_STEP, IMG_SIZE, MIN_BORDER, MAX_BORDER = 25, 25, 40, 80      
THREADS = max(1, min(8, (os.cpu_count() or 2) - 1))                 # leave one core free
CHIP = 1024
OUT = f"drift/{TRIP_ID}"
os.makedirs(OUT, exist_ok=True)

chips = pd.read_csv(f"chips/chips_{TRIP_ID}.csv",
                    parse_dates=["time_t_minus_24", "time_t", "time_t_plus_24"])
roles = ["t_minus_24", "t", "t_plus_24"]
times = {r: chips[f"time_{r}"].iloc[0] for r in roles}
files = {r: f"chips/{TRIP_ID}/{TRIP_ID}_overlap_{r}.tif" for r in roles}
print(f"Using {THREADS} parallel workers for pattern matching")


def run_pair(start, end, label):
    """FT + PM from image `start` to image `end`; returns the sparse PM results and saves everything."""
    t0 = time.time()
    print(f"\n=== {label}: {times[start]} -> {times[end]} ===")
    sid = SeaIceDriftFromTiff(files[start], files[end],
                              time1=times[start].to_pydatetime(), time2=times[end].to_pydatetime(),
                              pixel_size_m=100.0, pol_mode=POL_MODE)
    c1, r1, du, dv = sid.get_drift_FT()
    print(f"Feature-tracking vectors: {len(c1)}")
    u, v, a, r, h, pm_cols, pm_rows = sid.get_drift_PM(grid_step_pix=GRID_STEP, img_size=IMG_SIZE,
                                                       min_border=MIN_BORDER, max_border=MAX_BORDER,
                                                       threads=THREADS)
    good = (r * h) > 4                                  # thesis quality criterion
    print(f"Pattern-matching grid points: {pm_cols.size}, good (r*h > 4): {int(np.nansum(good))}")
    print("Interpolating to every pixel (this takes a few minutes for the full area) ...")
    u_d, v_d = sid.interpolate_to_dense_image_grid(pm_cols, pm_rows, u, v, good_mask=good,
                                                   img_shape=sid.n1[1].shape,
                                                   method="linear", fill_method="nearest")
    # Check: FT vectors minus the PM field at the same places (about +1.00, +1.00 = the PM offset is real)
    rr = np.clip(np.round(r1).astype(int), 0, u_d.shape[0] - 1)
    cc = np.clip(np.round(c1).astype(int), 0, u_d.shape[1] - 1)
    print(f"FT minus PM at FT points (median, pixels): cols {np.median(du - u_d[rr, cc]):+.2f}, "
          f"rows {np.median(dv - v_d[rr, cc]):+.2f}")
    dt_s = (times[end] - times[start]).total_seconds()
    np.savez_compressed(f"{OUT}/{TRIP_ID}_{label}_dense.npz", u=u_d.astype("float32"), v=v_d.astype("float32"),
                        dt_seconds=dt_s, start=str(times[start]), end=str(times[end]), pol_mode=POL_MODE)
    np.savez_compressed(f"{OUT}/{TRIP_ID}_{label}_pm.npz", u=u, v=v, a=a, r=r, h=h, good=good,
                        pm_cols=pm_cols, pm_rows=pm_rows, n_ft=len(c1), dt_seconds=dt_s)
    print(f"Saved {OUT}/{TRIP_ID}_{label}_*.npz  ({(time.time() - t0) / 60:.1f} min)")
    return dict(u=u, v=v, good=good, cols=pm_cols, rows=pm_rows, dt=dt_s)


res = {"past": run_pair("t", "t_minus_24", "past"),          # backward: t -> t-24
       "future": run_pair("t", "t_plus_24", "future")}       # forward : t -> t+24

# ---------- per chip: number of good PM vectors (at least 400 in BOTH pairs) ----------
with rasterio.open(files["t"]) as ov:
    T = ov.transform
rows = []
for _, ch in chips.iterrows():
    with rasterio.open(ch["t"]) as c:
        r0 = int(round((T.f - c.transform.f) / 100)); c0 = int(round((c.transform.c - T.c) / 100))
    row = {"chip_id": ch["chip_id"]}
    for label, R in res.items():
        inside = (R["rows"] >= r0) & (R["rows"] < r0 + CHIP) & (R["cols"] >= c0) & (R["cols"] < c0 + CHIP)
        g = inside & R["good"]
        speed_kmday = np.hypot(R["u"][g], R["v"][g]) * 0.1 / (abs(R["dt"]) / 86400)
        row[f"good_{label}"] = int(g.sum())
        row[f"median_speed_{label}_km_per_day"] = round(float(np.median(speed_kmday)), 2) if g.any() else np.nan
    row["keep (>=400 both)"] = row["good_past"] >= 400 and row["good_future"] >= 400
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(f"{OUT}/chip_quality_{TRIP_ID}.csv", index=False)
print("\nGrid points per chip: about", (CHIP // GRID_STEP + 1) ** 2)
print(summary.to_string(index=False))
print(f"\nChips kept: {summary['keep (>=400 both)'].sum()} of {len(summary)}")

# ---------- picture: good PM vectors on top of HH at t ----------
f = 8
with rasterio.open(files["t"]) as s:
    hh = s.read(1, out_shape=(s.height // f, s.width // f)).astype("float64")
with np.errstate(divide="ignore"):
    bg = np.where(hh > 0, 10 * np.log10(hh), np.nan)
fig, ax = plt.subplots(1, 2, figsize=(14, 14 * bg.shape[0] / bg.shape[1] / 2 + 1))
for a, (label, R) in zip(ax, res.items()):
    a.imshow(bg, cmap="gray", vmin=-18.88, vmax=-7.12)
    sel = R["good"].copy(); sel[::2, :] = False; sel[:, ::2] = False      # every 2nd vector, to stay readable
    speed = np.hypot(R["u"], R["v"]) * 0.1 / (abs(R["dt"]) / 86400)
    q = a.quiver(R["cols"][sel] / f, R["rows"][sel] / f, R["u"][sel] / f, R["v"][sel] / f, speed[sel],
                 angles="xy", scale_units="xy", scale=0.25, cmap="plasma", width=0.002)
    a.set_title(f"{label} drift ({'t -> t-24' if label == 'past' else 't -> t+24'}), arrows x4")
    a.axis("off")
    fig.colorbar(q, ax=a, shrink=0.5, label="speed [km/day]")
fig.tight_layout()
fig.savefig(f"{OUT}/drift_{TRIP_ID}.png", dpi=80)
print(f"Saved picture: {OUT}/drift_{TRIP_ID}.png")
