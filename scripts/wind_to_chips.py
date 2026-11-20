"""Future-mean wind on every chip from CARRA2 (pan-Arctic successor of CARRA).
  - 8 analyses: the one closest to t, plus the next 7 (= 24 h), averaged
  - CARRA2 u/v are given relative to its own polar-stereographic grid -> rotate into our EPSG:3413 x/y axes
  - interpolate linearly onto every chip pixel; same image convention as the drift:
      u = along image columns (+x), v = along image rows (downwards, -y)
  - physics check per chip: speed ratio and turning angle between wind and future drift"""
import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator
from shapely.geometry import Polygon, box
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRIP_ID = "20190406T0742"
CARRA_FILE = "carra2_2019-04-06_07.grib"
N_STEPS = 8
CHIP = 1024


def wrap(deg):
    return (np.asarray(deg) + 180) % 360 - 180


samples = pd.read_csv(f"chips/samples_{TRIP_ID}.csv", parse_dates=["time_t"])
t0 = samples["time_t"].iloc[0]

# ---------- 1) grid information straight from the GRIB file ----------
ds = xr.open_dataset(CARRA_FILE, engine="cfgrib" if CARRA_FILE.endswith(".grib") else None)
KEYS = ["gridType", "orientationOfTheGridInDegrees", "iScansNegatively", "jScansPositively", "uvRelativeToGrid"]
if CARRA_FILE.endswith(".grib"):
    import eccodes
    grib = {}
    with open(CARRA_FILE, "rb") as fh:
        h = eccodes.codes_grib_new_from_file(fh)
        for k in KEYS:
            try:
                grib[k] = eccodes.codes_get(h, k)
            except Exception:
                grib[k] = None
        eccodes.codes_release(h)
else:                                                    # test files keep the same keys as attributes
    grib = {k: ds["u10"].attrs.get("GRIB_" + k) for k in KEYS}
print("GRIB grid information:", grib)

# ---------- 2) the 8 analyses starting at the one closest to t, averaged ----------
times = ds["time"].values
i0 = int(np.argmin(np.abs(times - np.datetime64(t0))))
assert i0 + N_STEPS <= len(times), "the CARRA file does not contain all 8 time steps - download one more day"
print(f"t = {t0} | analyses used: {str(times[i0])[:16]} ... {str(times[i0 + N_STEPS - 1])[:16]} ({N_STEPS} steps)")
ug = ds["u10"].isel(time=slice(i0, i0 + N_STEPS)).mean("time").values.astype("float64")
vg = ds["v10"].isel(time=slice(i0, i0 + N_STEPS)).mean("time").values.astype("float64")
lat = ds["latitude"].values
lon = wrap(ds["longitude"].values)

# ---------- 3) rotate the wind into EPSG:3413 x/y ----------
to_3413 = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
X, Y = to_3413.transform(lon, lat)
ex = np.stack([np.gradient(X, axis=1), np.gradient(Y, axis=1)])        # direction of the grid's x axis
ex /= np.hypot(ex[0], ex[1])
if int(grib.get("iScansNegatively") or 0):
    ex = -ex
ey = np.stack([-ex[1], ex[0]])                                          # y axis = x axis turned 90 deg left
if grib.get("uvRelativeToGrid") == 0:                                   # components already east/north
    with np.errstate(invalid="ignore", divide="ignore"):
        north = np.nan_to_num(-np.stack([X, Y]) / np.hypot(X, Y))     # (undefined exactly at the pole)
    east = np.stack([north[1], -north[0]])
    Wx = ug * east[0] + vg * north[0]; Wy = ug * east[1] + vg * north[1]
    print("Wind components are earth-relative (east/north)")
else:                                                                   # components along the grid axes
    Wx = ug * ex[0] + vg * ey[0]; Wy = ug * ex[1] + vg * ey[1]
    print("Wind components are grid-relative -> rotated with the grid's own axes")

# ---------- 4) which chips lie inside the domain; data points near the chips ----------
ring = np.concatenate([np.stack([X[0, :], Y[0, :]], 1), np.stack([X[:, -1], Y[:, -1]], 1),
                       np.stack([X[-1, ::-1], Y[-1, ::-1]], 1), np.stack([X[::-1, 0], Y[::-1, 0]], 1)])
domain = Polygon(ring)
chip_tr = {}
for _, s in samples.iterrows():
    with rasterio.open(s["t"]) as src:
        chip_tr[s["chip_id"]] = (src.transform, src.crs)
xs = [tr.c for tr, _ in chip_tr.values()]; ys = [tr.f for tr, _ in chip_tr.values()]
margin = 50_000
near = ((X > min(xs) - margin) & (X < max(xs) + CHIP * 100 + margin) &
        (Y > min(ys) - CHIP * 100 - margin) & (Y < max(ys) + margin))

# rotation check: a polar-stereographic grid is a plane grid, so on our (also polar-stereographic) map
# its x axis must point the SAME way everywhere, and that direction follows from its orientation angle
alpha = np.angle(ex[0][near] + 1j * ex[1][near])
mean_alpha = np.degrees(np.angle(np.mean(np.exp(1j * alpha))))
spread = np.degrees(np.max(np.abs(np.angle(np.exp(1j * (alpha - np.radians(mean_alpha)))))))
print(f"Check 1: grid x axis on our map: {mean_alpha:+.2f} deg, varies by at most {spread:.2f} deg near the chips (expect ~0)")
if grib.get("gridType") == "polar_stereographic" and grib.get("orientationOfTheGridInDegrees") is not None:
    implied = wrap(mean_alpha - 45.0)
    print(f"Check 2: orientation implied by the grid {implied:+.2f} deg, GRIB says "
          f"{wrap(grib['orientationOfTheGridInDegrees']):+.2f} deg (must match)")

interp = LinearNDInterpolator(np.stack([X[near], Y[near]], 1), np.stack([Wx[near], Wy[near]], 1))

# ---------- 5) wind on every chip pixel, saved as GeoTIFF; physics check against the future drift ----------
centres = (np.arange(CHIP) + 0.5) * 100.0
rows, paths, covered = [], [], []
for _, s in samples.iterrows():
    tr, crs = chip_tr[s["chip_id"]]
    inside = domain.contains(box(tr.c, tr.f - CHIP * 100, tr.c + CHIP * 100, tr.f))
    path = s["t"].replace("_t.tif", "_future_wind.tif")
    if not inside:
        covered.append(False); paths.append("")
        rows.append({"chip_id": s["chip_id"], "inside_domain": False})
        continue
    gx, gy = np.meshgrid(tr.c + centres, tr.f - centres)
    w = interp(gx, gy)                                   # (1024, 1024, 2) = Wx, Wy
    assert np.isfinite(w).all(), s["chip_id"]
    u_img, v_img = w[..., 0], -w[..., 1]                 # image convention: v points down the rows
    with rasterio.open(path, "w", driver="GTiff", width=CHIP, height=CHIP, count=2, dtype="float32",
                       crs=crs, transform=tr, compress="deflate", predictor=3, tiled=True) as d:
        d.write(np.stack([u_img, v_img]).astype("float32"))
        d.set_band_description(1, "future_mean_wind_u_m_per_s (image columns)")
        d.set_band_description(2, "future_mean_wind_v_m_per_s (image rows, downwards)")
    covered.append(True); paths.append(path)

    with rasterio.open(s["future_drift"]) as src:
        du, dv = src.read()
    W = np.array([u_img.mean(), -v_img.mean()])          # back to x/y (y up) for angles
    D = np.array([du.mean(), -dv.mean()])
    turn_right = -np.degrees(np.arctan2(W[0] * D[1] - W[1] * D[0], W @ D))
    rows.append({"chip_id": s["chip_id"], "inside_domain": True,
                 "wind_m_s": round(float(np.hypot(*W)), 2),
                 "drift_km_day": round(float(np.hypot(*D)) * 86.4, 2),
                 "drift/wind_%": round(100 * float(np.hypot(*D) / np.hypot(*W)), 2),
                 "drift_turned_right_of_wind_deg": round(float(turn_right), 1)})

samples["future_wind"] = paths
samples["inside_wind_domain"] = covered
samples = samples.drop(columns=[c for c in ["inside_CARRA"] if c in samples.columns])
samples.to_csv(f"chips/samples_{TRIP_ID}.csv", index=False)
check = pd.DataFrame(rows)
print("\n" + check.to_string(index=False))
ok = check[check["inside_domain"]]
if len(ok):
    print(f"\nAll chips: drift/wind median {ok['drift/wind_%'].median():.2f} %, "
          f"turned right of the wind median {ok['drift_turned_right_of_wind_deg'].median():.1f} deg")
print(f"Chips with wind: {sum(covered)} of {len(samples)}  (list updated: chips/samples_{TRIP_ID}.csv)")

# ---------- 6) picture: chips with mean wind (white) and mean drift (gold) directions ----------
fig, ax = plt.subplots(figsize=(8, 10))
for (_, s), okc in zip(samples.iterrows(), covered):
    tr, _ = chip_tr[s["chip_id"]]
    bx = box(tr.c, tr.f - CHIP * 100, tr.c + CHIP * 100, tr.f)
    ax.plot(*bx.exterior.xy, color="tab:blue" if okc else "tab:red", lw=1)
    cx, cy = bx.centroid.x, bx.centroid.y
    if okc:
        with rasterio.open(s["future_wind"]) as src:
            wu, wv = src.read()
        with rasterio.open(s["future_drift"]) as src:
            du, dv = src.read()
        for (u, v, col) in [(wu.mean(), -wv.mean(), "white"), (du.mean(), -dv.mean(), "gold")]:
            n = np.hypot(u, v)
            ax.annotate("", xy=(cx + 40_000 * u / n, cy + 40_000 * v / n), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="->", color=col, lw=2))
ax.set_facecolor("0.35")
pad = 150_000
ax.set_xlim(min(xs) - pad, max(xs) + CHIP * 100 + pad); ax.set_ylim(min(ys) - CHIP * 100 - pad, max(ys) + pad)
ax.set_aspect("equal")
ax.set_title(f"Triplet {TRIP_ID}: white = mean wind direction, gold = mean future drift direction\n(EPSG:3413 map coordinates, m)")
fig.tight_layout()
fig.savefig(f"chips/wind_{TRIP_ID}.png", dpi=80)
print(f"Saved picture: chips/wind_{TRIP_ID}.png")
