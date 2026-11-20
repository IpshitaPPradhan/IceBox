"""Step 1.20: cut training chips from EVERY finished stack of the month, with Alessio's sample rules.
For each stack (one per triplet): place non-overlapping 1024 x 1024 squares that are fully valid in all three
images, then keep a chip only if
  - it has at least 400 good pattern-matching vectors (r*h > 4) in BOTH the past and the future pair, and
  - the ice chart says SIC > 25 at all three times in every pixel (pixels without a chart value also fail).
Each kept chip is written as one 9-band GeoTIFF: 7 inputs + 2 targets. All candidates go into one index CSV,
with the reason when a chip was rejected. Resumable: stacks already in the index are skipped."""
import glob
import json
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHIP, STEP = 1024, 128
MIN_VECTORS = 400                              # Alessio's rule, per pair
STACK_DIR = "stacks"
OUT_DIR = "samples"
INDEX = os.path.join(OUT_DIR, "samples_index.csv")
INPUTS = ["sar_hh_gamma0", "sar_hv_gamma0", "incidence_angle_deg", "past_drift_u_m_s", "past_drift_v_m_s",
          "future_wind_u_m_s", "future_wind_v_m_s"]
TARGETS = ["future_drift_u_m_s", "future_drift_v_m_s"]
to_lonlat = Transformer.from_crs("EPSG:3413", "EPSG:4326", always_xy=True)
os.makedirs(OUT_DIR, exist_ok=True)
done = set(pd.read_csv(INDEX)["trip_id"].astype(str)) if os.path.exists(INDEX) else set()


def vectors_in_chip(pm, r, c):
    """Number of good pattern-matching vectors (r*h > 4) whose position lies inside the chip."""
    rows, cols, good = pm["pm_rows"], pm["pm_cols"], pm["good"]
    inside = (rows >= r) & (rows < r + CHIP) & (cols >= c) & (cols < c + CHIP)
    return int((good & inside).sum())


stacks = sorted(glob.glob(os.path.join(STACK_DIR, "*_stack.tif")))
print(f"{len(stacks)} stacks found, {len(done)} already cut")
for path in stacks:
    trip_id = os.path.basename(path).replace("_stack.tif", "")
    if trip_id in done:
        continue
    with rasterio.open(path) as s:
        names = list(s.descriptions)
        band = lambda n: s.read(names.index(n) + 1)
        valid = band("valid_sar") > 0
        ice_ok = band("icechart_ok") > 0
        T, crs = s.transform, s.crs
        times = json.loads(s.tags().get("times", "{}"))
        H, W = s.height, s.width
        layers = np.stack([band(n) for n in INPUTS + TARGETS])          # 9 x H x W
        hh_small = layers[0][::8, ::8]
    pm = {lab: np.load(os.path.join(STACK_DIR, "pm", f"{trip_id}_{lab}_pm.npz")) for lab in ["past", "future"]}

    taken = np.zeros((H, W), bool)
    rows = []
    for r in range(0, H - CHIP + 1, STEP):
        for c in range(0, W - CHIP + 1, STEP):
            if not valid[r:r + CHIP, c:c + CHIP].all() or taken[r:r + CHIP, c:c + CHIP].any():
                continue
            taken[r:r + CHIP, c:c + CHIP] = True
            n_past, n_future = vectors_in_chip(pm["past"], r, c), vectors_in_chip(pm["future"], r, c)
            ice_frac = float(ice_ok[r:r + CHIP, c:c + CHIP].mean())
            reasons = ([f"past vectors {n_past} < {MIN_VECTORS}"] if n_past < MIN_VECTORS else []) + \
                      ([f"future vectors {n_future} < {MIN_VECTORS}"] if n_future < MIN_VECTORS else []) + \
                      ([f"ice chart OK on only {ice_frac:.0%}"] if ice_frac < 1 else [])
            chip_id = f"{trip_id}_c{len(rows):02d}"
            x, y = T.c + (c + CHIP / 2) * 100, T.f - (r + CHIP / 2) * 100
            lon, lat = to_lonlat.transform(x, y)
            out = os.path.join(OUT_DIR, trip_id, f"{chip_id}.tif") if not reasons else ""
            if out:
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with rasterio.open(out, "w", driver="GTiff", width=CHIP, height=CHIP, count=len(INPUTS + TARGETS),
                                   dtype="float32", crs=crs, transform=rasterio.windows.transform(Window(c, r, CHIP, CHIP), T),
                                   compress="deflate", predictor=3, tiled=True) as d:
                    d.write(layers[:, r:r + CHIP, c:c + CHIP].astype("float32"))
                    for i, n in enumerate(INPUTS + TARGETS, 1):
                        d.set_band_description(i, n)
                    d.update_tags(trip_id=trip_id, times=json.dumps(times), inputs=",".join(INPUTS),
                                  targets=",".join(TARGETS))
            rows.append({"trip_id": trip_id, "chip_id": chip_id, "row": r, "col": c,
                         "centre_lon": round(lon, 3), "centre_lat": round(lat, 3),
                         "time_t": times.get("t", ""), "vectors_past": n_past, "vectors_future": n_future,
                         "icechart_ok_fraction": round(ice_frac, 4), "kept": not reasons,
                         "reject_reason": "; ".join(reasons), "file": out})
    if not rows:                                                   # stack too small for any full chip
        rows.append({"trip_id": trip_id, "chip_id": "", "kept": False, "reject_reason": "no fully valid square"})
    table = pd.DataFrame(rows)
    table.to_csv(INDEX, mode="a", header=not os.path.exists(INDEX), index=False)

    # quick look: kept chips green, rejected red
    fig, ax = plt.subplots(figsize=(6, 6 * H / W + 0.4))
    with np.errstate(divide="ignore", invalid="ignore"):
        ax.imshow(10 * np.log10(np.where(hh_small > 0, hh_small, np.nan)), cmap="gray", vmin=-18.88, vmax=-7.12)
    ax.contour(valid[::8, ::8], levels=[0.5], colors="yellow", linewidths=0.8)
    for _, t in table.dropna(subset=["row"]).iterrows():
        ax.add_patch(plt.Rectangle((t["col"] / 8, t["row"] / 8), CHIP / 8, CHIP / 8, fill=False,
                                   ec="lime" if t["kept"] else "red", lw=1.5))
    ax.set_title(f"{trip_id}: {int(table['kept'].sum())} kept (green), {int((~table['kept']).sum())} rejected (red)", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.join(OUT_DIR, "looks"), exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, "looks", f"{trip_id}_chips.png"), dpi=70)
    plt.close(fig)
    print(f"{trip_id}: {len(table)} candidate squares, {int(table['kept'].sum())} kept")

idx = pd.read_csv(INDEX)
print(f"\nAll stacks: {int(idx['kept'].sum())} training samples kept out of {idx['chip_id'].notna().sum()} candidate squares")
r = idx.loc[~idx["kept"] & idx["reject_reason"].notna(), "reject_reason"].str.split("; ").explode().str.split(" ").str[0]
if len(r):
    print("Rejections by rule:", r.value_counts().to_dict())
print(f"Index: {INDEX}")
