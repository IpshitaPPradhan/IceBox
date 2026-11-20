"""Month pipeline. Every triplet of the month -> one whole-area stack (GeoTIFF) + one row in an index CSV.

Per triplet:
  1. SNAP: noise removal per slice, slice assembly, gamma0 + terrain correction (EPSG:3413, 100 m). Passes are cached.
  2. Common area of the three passes (valid data in all three images).
  3. Feature tracking + pattern matching, past (t -> t-24) and future (t -> t+24).
  4. Rogue-vector filter on the pattern-matching vectors, then interpolation to every pixel.
  5. Confidence: distance from every pixel to the nearest kept vector (km), for past and future drift.
  6. CARRA2 future-mean wind (8 analyses from the one closest to t), rotated to the map axes.
  7. Per-pixel ice-chart mask (SIC > 25).
  8. Everything written as one multi-band GeoTIFF on the image-t grid + a quick-look picture.
Run in the background:  nohup python month_pipeline.py > pipeline.log 2>&1 &"""
import multiprocessing
multiprocessing.set_start_method("fork", force=True)        

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.windows import Window, from_bounds
from pyproj import Transformer
from scipy import ndimage as nd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================== settings ==============================
TRIPLETS_CSV = "triplets_2019-04.csv"
INDEX_CSV = "stacks/stacks_2019-04.csv"
SAFE_DIR, PASS_DIR, STACK_DIR, TMP = "safe", "passes", "stacks", "tmp"
GPT = os.path.expanduser("~/esa-snap/bin/gpt")
GRAPH_NOISE = "graphs/s1_slice_noise.xml"
GRAPH_GEO = "graphs/s1_pass_gamma0_3413.xml"
REPO = os.path.abspath("../SAR-Sea-Ice-Prediction")
CARRA_GLOB = "carra2/carra2_*.grib"
CHART = "data/icecharts_2011-2022.nc"

PIXEL_M = 100.0
POL_MODE = "HV+HH"                                           
GRID_STEP, IMG_SIZE, MIN_BORDER, MAX_BORDER = 25, 25, 40, 80  
THREADS = max(1, min(8, (os.cpu_count() or 2) - 1))
ROGUE = dict(half=2, min_neigh=3, eps=1.0, thresh=3.0, max_spread=10.0)   # pixels per pair
WIND_STEPS = 8
CONF_KM = 5.0                                                # "usable" = within 5 km of a kept vector
DELETE_SAFE_AFTER_PASS = False      # True: delete the raw .zip slices once their pass GeoTIFF exists (saves ~100 GB)
BANDS = ["sar_hh_gamma0", "sar_hv_gamma0", "incidence_angle_deg",
         "past_drift_u_m_s", "past_drift_v_m_s", "future_wind_u_m_s", "future_wind_v_m_s",
         "future_drift_u_m_s", "future_drift_v_m_s",
         "valid_sar", "icechart_ok", "past_dist_to_vector_km", "future_dist_to_vector_km"]
# ======================================================================

sys.path.insert(0, REPO)
import src.sea_ice_drift.adapted_dualPol as adp                     # noqa: E402


def get_template_centred(img, c, r, a, s, rot_order=0, **kwargs):
    """pmlib.get_template with the centre fix: for odd s the centre index is int(s/2), not int(s/2)+1."""
    tc = np.array([int(s / 2.)] * 2)
    a = np.radians(a)
    transform = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    offset = np.array([r, c]) - tc.dot(transform)
    return nd.affine_transform(img, transform.T, order=rot_order, offset=offset,
                               output_shape=(s, s), cval=0.0, output=np.uint8)


adp.get_template = get_template_centred
for d in [PASS_DIR, STACK_DIR, TMP]:
    os.makedirs(d, exist_ok=True)
to_3413 = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, logfile):
    with open(logfile, "w") as f:
        if subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode != 0:
            raise RuntimeError(f"SNAP failed - read {logfile}")


def remove_dim(path):
    if os.path.exists(path):
        os.remove(path)
    shutil.rmtree(path[:-4] + ".data", ignore_errors=True)


# ------------------------------ 1) SNAP passes (cached) ------------------------------
def make_pass(zips):
    p = os.path.basename(zips[0]).split("_")
    name = f"{p[0]}_{p[4]}_{p[7]}"
    out = os.path.join(PASS_DIR, f"{name}_g0_3413.tif")
    if os.path.exists(out):
        return out, name
    log(f"   SNAP pass {name} ({len(zips)} slice(s))")
    cleaned = []
    for z in zips:
        sl = os.path.basename(z).replace(".zip", "")
        dim = os.path.join(TMP, f"{sl}_noise.dim")
        run([GPT, GRAPH_NOISE, f"-Pinput={z}", f"-Poutput={dim}"], os.path.join(TMP, f"{sl}_noise.log"))
        cleaned.append(dim)
    if len(cleaned) > 1:
        src = os.path.join(TMP, f"{name}_assembled.dim")
        run([GPT, "SliceAssembly", "-t", src, "-f", "BEAM-DIMAP", *cleaned], os.path.join(TMP, f"{name}_assembly.log"))
    else:
        src = cleaned[0]
    snap_tif = os.path.join(TMP, f"{name}_snap.tif")
    run([GPT, GRAPH_GEO, f"-Pinput={src}", f"-Poutput={snap_tif}"], os.path.join(TMP, f"{name}_geo.log"))
    with rasterio.open(snap_tif) as s:                       # crop empty margin, name bands, compress
        fp = s.read(3) != 0
        rows, cols = np.where(fp.any(1))[0], np.where(fp.any(0))[0]
        win = Window(int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1))
        data = s.read(window=win)
        prof = s.profile.copy()
        prof.update(driver="GTiff", width=int(win.width), height=int(win.height), transform=s.window_transform(win),
                    nodata=0, compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512,
                    BIGTIFF="IF_SAFER")
    with rasterio.open(out, "w", **prof) as d:
        d.write(data)
        for i, b in enumerate(["gamma0_HH", "gamma0_HV", "local_incidence_angle"], 1):
            d.set_band_description(i, b)
    os.remove(snap_tif)
    for dim in set(cleaned + [src]):
        remove_dim(dim)
    if DELETE_SAFE_AFTER_PASS:
        for z in zips:
            os.remove(z)
    return out, name


# ------------------------------ 3-5) drift with rogue filter and confidence ------------------------------
def rogue_filter(u, v, good, half=2, min_neigh=3, eps=1.0, thresh=3.0, max_spread=10.0, n_iter=3):
    """Normalized median test on the PM grid (pixels): drop vectors that disagree with their neighbours,
    vectors with too few neighbours, and vectors in incoherent neighbourhoods (noise patches)."""
    keep = good.copy()
    ny, nx = u.shape
    offs = [(dy, dx) for dy in range(-half, half + 1) for dx in range(-half, half + 1) if (dy, dx) != (0, 0)]
    for _ in range(n_iter):
        U = np.where(keep, u, np.nan); V = np.where(keep, v, np.nan)
        pu = np.pad(U, half, constant_values=np.nan); pv = np.pad(V, half, constant_values=np.nan)
        nu = np.stack([pu[half + dy:half + dy + ny, half + dx:half + dx + nx] for dy, dx in offs])
        nv = np.stack([pv[half + dy:half + dy + ny, half + dx:half + dx + nx] for dy, dx in offs])
        count = np.isfinite(nu).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, mv = np.nanmedian(nu, 0), np.nanmedian(nv, 0)
            spread = np.nanmedian(np.hypot(nu - mu, nv - mv), 0)
        residual = np.hypot(U - mu, V - mv)
        bad = keep & ((count < min_neigh) | ~(residual / (spread + eps) <= thresh) | ~(spread <= max_spread))
        if not bad.any():
            break
        keep &= ~bad
    return keep


def drift_pair(f_start, f_end, t_start, t_end, label, trip_id):
    sid = adp.SeaIceDriftFromTiff(f_start, f_end, time1=t_start.to_pydatetime(), time2=t_end.to_pydatetime(),
                                  pixel_size_m=PIXEL_M, pol_mode=POL_MODE)
    u, v, a, r, h, cols, rows = sid.get_drift_PM(grid_step_pix=GRID_STEP, img_size=IMG_SIZE,
                                                 min_border=MIN_BORDER, max_border=MAX_BORDER, threads=THREADS)
    good = np.nan_to_num(r * h) > 4                          # thesis quality criterion
    keep = rogue_filter(np.nan_to_num(u), np.nan_to_num(v), good, **ROGUE)
    np.savez_compressed(os.path.join(STACK_DIR, "pm", f"{trip_id}_{label}_pm.npz"), u=u, v=v, a=a, r=r, h=h,
                        good=good, keep=keep, pm_cols=cols, pm_rows=rows,
                        dt_seconds=(t_end - t_start).total_seconds())
    shape = sid.n1[1].shape
    du, dv = sid.interpolate_to_dense_image_grid(cols, rows, u, v, good_mask=keep, img_shape=shape,
                                                 method="linear", fill_method="nearest")
    seeds = np.ones(shape, bool)                             # distance to the nearest kept vector (km)
    rr = np.clip(np.round(rows[keep]).astype(int), 0, shape[0] - 1)
    cc = np.clip(np.round(cols[keep]).astype(int), 0, shape[1] - 1)
    seeds[rr, cc] = False
    dist_km = (nd.distance_transform_edt(seeds) * PIXEL_M / 1000).astype("float32")
    return du.astype("float32"), dv.astype("float32"), dist_km, int(good.sum()), int((good & ~keep).sum())


# ------------------------------ 6) CARRA2 wind ------------------------------
class Wind:
    def __init__(self, pattern):
        files = sorted(glob.glob(pattern))
        if not files:
            raise SystemExit(f"No CARRA2 files found ({pattern})")
        engine = "cfgrib" if files[0].endswith(".grib") else None
        self.ds = [xr.open_dataset(f, engine=engine) for f in files]
        seen, self.index = set(), []
        for t, k, i in sorted((pd.Timestamp(t), k, i) for k, d in enumerate(self.ds) for i, t in enumerate(d["time"].values)):
            if t not in seen:                                 # the same analysis in two files counts once
                seen.add(t); self.index.append((t, k, i))
        d0 = self.ds[0]
        lat, lon = d0["latitude"].values, (d0["longitude"].values + 180) % 360 - 180
        self.X, self.Y = to_3413.transform(lon, lat)
        ex = np.stack([np.gradient(self.X, axis=1), np.gradient(self.Y, axis=1)])
        ex /= np.hypot(ex[0], ex[1])
        self.ex, self.ey = ex, np.stack([-ex[1], ex[0]])    # grid-relative u/v (checked in Step 1.14c)
        log(f"CARRA2: {len(files)} file(s), {self.index[0][0]} ... {self.index[-1][0]}")

    def future_mean(self, t0, T, H, W):
        times = pd.DatetimeIndex([x[0] for x in self.index])
        t0 = t0.tz_convert("UTC").tz_localize(None) if t0.tzinfo else t0          # CARRA times are naive UTC
        i0 = int(np.argmin(np.abs((times - t0).total_seconds())))
        sel = self.index[i0:i0 + WIND_STEPS]
        if len(sel) < WIND_STEPS or sel[-1][0] - sel[0][0] != pd.Timedelta(hours=3 * (WIND_STEPS - 1)):
            raise RuntimeError(f"CARRA2 does not contain {WIND_STEPS} consecutive analyses from {times[i0]}")
        ug = sum(self.ds[k]["u10"].isel(time=i).values.astype("float64") for _, k, i in sel) / WIND_STEPS
        vg = sum(self.ds[k]["v10"].isel(time=i).values.astype("float64") for _, k, i in sel) / WIND_STEPS
        Wx, Wy = ug * self.ex[0] + vg * self.ey[0], ug * self.ex[1] + vg * self.ey[1]
        x0, x1, y1, y0 = T.c, T.c + W * PIXEL_M, T.f, T.f - H * PIXEL_M
        near = (self.X > x0 - 50e3) & (self.X < x1 + 50e3) & (self.Y > y0 - 50e3) & (self.Y < y1 + 50e3)
        f = LinearNDInterpolator(np.c_[self.X[near], self.Y[near]], np.c_[Wx[near], Wy[near]])
        k = 5                                                 # evaluate every 5th pixel (500 m), then upsample
        rc = np.minimum(np.arange(int(np.ceil(H / k))) * k + k // 2, H - 1)
        cc = np.minimum(np.arange(int(np.ceil(W / k))) * k + k // 2, W - 1)
        gx, gy = np.meshgrid(x0 + (cc + 0.5) * PIXEL_M, y1 - (rc + 0.5) * PIXEL_M)
        w = f(gx, gy)
        if not np.isfinite(w).all():
            raise RuntimeError("wind interpolation produced NaN (area outside the CARRA2 domain?)")
        up = lambda a: nd.zoom(a, k, order=1)[:H, :W]
        return (up(w[..., 0]).astype("float32"), (-up(w[..., 1])).astype("float32"),   # image convention: v down
                str(sel[0][0]), str(sel[-1][0]))


# ------------------------------ 7) ice charts ------------------------------
class IceChart:
    def __init__(self, path):
        self.ds = xr.open_dataset(path)
        lat, lon = self.ds["lat"].values, self.ds["lon"].values
        if lat.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        self.X, self.Y = to_3413.transform(lon, lat)

    def mask(self, days, T, H, W):
        """1 where every chosen chart has SIC > 25 (nearest chart pixel), else 0 (incl. land / no chart)."""
        x0, x1, y1, y0 = T.c, T.c + W * PIXEL_M, T.f, T.f - H * PIXEL_M
        near = (self.X > x0 - 20e3) & (self.X < x1 + 20e3) & (self.Y > y0 - 20e3) & (self.Y < y1 + 20e3)
        k = 10                                                # 1 km evaluation grid
        rc = np.minimum(np.arange(int(np.ceil(H / k))) * k + k // 2, H - 1)
        cc = np.minimum(np.arange(int(np.ceil(W / k))) * k + k // 2, W - 1)
        gx, gy = np.meshgrid(x0 + (cc + 0.5) * PIXEL_M, y1 - (rc + 0.5) * PIXEL_M)
        ok = np.ones(gx.shape, bool)
        used = []
        if near.any():
            dist, idx = cKDTree(np.c_[self.X[near], self.Y[near]]).query(np.c_[gx.ravel(), gy.ravel()],
                                                                          distance_upper_bound=5000)
            found = np.isfinite(dist)
        for day in days:                                      # Alessio's rule: date at midnight -> nearest chart
            sel = self.ds["sic"].sel(time=day.tz_localize(None).normalize(), method="nearest")
            used.append(str(sel.time.values)[:10])
            if not near.any():
                ok[:] = False
                continue
            vals = np.full(gx.size, np.nan)
            vals[found] = sel.values.astype(float)[near][idx[found]]
            ok &= (vals > 25).reshape(gx.shape)               # NaN (land / no chart) -> not ok
        full = np.repeat(np.repeat(ok, k, 0), k, 1)[:H, :W]
        return full.astype("float32"), used


# ------------------------------ one triplet ------------------------------
def process_triplet(row, wind, chart):
    names = row["names"].split(";")
    groups = defaultdict(list)
    for n in names:
        groups[n.split("_")[7]].append(os.path.join(SAFE_DIR, n.replace(".SAFE", ".zip")))
    passes = sorted(groups.values(), key=lambda z: os.path.basename(sorted(z)[0]).split("_")[4])
    roles = ["t_minus_24", "t", "t_plus_24"]
    times = {r: pd.Timestamp(row[r]) for r in roles}
    times = {r: (t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")) for r, t in times.items()}
    trip_id = times["t"].strftime("%Y%m%dT%H%M")
    out_tif = os.path.join(STACK_DIR, f"{trip_id}_stack.tif")
    if os.path.exists(out_tif):
        return None
    def pass_file(zs):
        p = os.path.basename(sorted(zs)[0]).split("_")
        return os.path.join(PASS_DIR, f"{p[0]}_{p[4]}_{p[7]}_g0_3413.tif")
    missing = [z for zs in passes if not os.path.exists(pass_file(zs)) for z in zs if not os.path.exists(z)]
    if missing:
        log(f"{trip_id}: waiting for {len(missing)} slice(s) to be downloaded - skipped")
        return None
    t0 = time.time()
    log(f"{trip_id}: start")

    # 1) passes
    pfiles, pnames = zip(*[make_pass(sorted(z)) for z in passes])
    srcs = {r: rasterio.open(f) for r, f in zip(roles, pfiles)}

    # 2) common area
    left = max(s.bounds.left for s in srcs.values()); right = min(s.bounds.right for s in srcs.values())
    bottom = max(s.bounds.bottom for s in srcs.values()); top = min(s.bounds.top for s in srcs.values())
    if right <= left or top <= bottom:
        raise RuntimeError("the three passes do not overlap")
    win = {}
    for r, s in srcs.items():
        w = from_bounds(left, bottom, right, top, s.transform)
        win[r] = Window(round(w.col_off), round(w.row_off), round(w.width), round(w.height))
    H, W = win["t"].height, win["t"].width
    T = srcs["t"].window_transform(win["t"])
    sar = {r: s.read(window=win[r]) for r, s in srcs.items()}
    valid = np.ones((H, W), bool)
    for r in roles:
        valid &= (sar[r][0] > 0) & (sar[r][1] > 0) & (sar[r][2] != 0)
    tmpf = {}
    for r in roles:                                           # inputs for the drift code (4 bands, mask last)
        tmpf[r] = os.path.join(TMP, f"{trip_id}_overlap_{r}.tif")
        with rasterio.open(tmpf[r], "w", driver="GTiff", width=W, height=H, count=4, dtype="float32",
                           crs=srcs[r].crs, transform=T, tiled=True, BIGTIFF="IF_SAFER") as d:
            d.write(np.concatenate([sar[r], valid[None].astype("float32")]))
    sar_t = sar["t"]
    del sar
    log(f"{trip_id}: common area {W} x {H} px, valid {valid.sum() / 100:,.0f} km2")

    # 3-5) drift (past backward on the t grid, future forward), rogue filter, confidence
    pdu, pdv, pdist, p_good, p_rogue = drift_pair(tmpf["t"], tmpf["t_minus_24"], times["t"], times["t_minus_24"],
                                                  "past", trip_id)
    fdu, fdv, fdist, f_good, f_rogue = drift_pair(tmpf["t"], tmpf["t_plus_24"], times["t"], times["t_plus_24"],
                                                  "future", trip_id)
    dt_p = abs((times["t"] - times["t_minus_24"]).total_seconds())
    dt_f = abs((times["t_plus_24"] - times["t"]).total_seconds())
    past_u, past_v = -pdu * PIXEL_M / dt_p, -pdv * PIXEL_M / dt_p    # forward velocity (t-24 -> t), image axes
    fut_u, fut_v = fdu * PIXEL_M / dt_f, fdv * PIXEL_M / dt_f
    del pdu, pdv, fdu, fdv
    for f in tmpf.values():
        os.remove(f)
    log(f"{trip_id}: drift done (good vectors past {p_good}, future {f_good}; rogue removed {p_rogue}, {f_rogue})")

    # 6-7) wind and ice chart
    wu, wv, w_first, w_last = wind.future_mean(times["t"], T, H, W)
    ice, chart_days = chart.mask([times[r] for r in roles], T, H, W)

    # 8) stack
    layers = [sar_t[0], sar_t[1], sar_t[2], past_u, past_v, wu, wv, fut_u, fut_v,
              valid.astype("float32"), ice, pdist, fdist]
    with rasterio.open(out_tif + ".part", "w", driver="GTiff", width=W, height=H, count=len(BANDS),
                       dtype="float32", crs=srcs["t"].crs, transform=T, compress="deflate", predictor=3,
                       tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER") as d:
        for i, (b, arr) in enumerate(zip(BANDS, layers), 1):
            d.write(arr.astype("float32"), i)
            d.set_band_description(i, b)
        d.update_tags(trip_id=trip_id, times=json.dumps({r: str(t) for r, t in times.items()}),
                      passes=";".join(pnames), wind=f"CARRA2 mean of {WIND_STEPS} analyses {w_first} .. {w_last}",
                      ice_charts=";".join(chart_days), pol_mode=POL_MODE, rogue_filter=json.dumps(ROGUE),
                      conventions="u = image columns (+x EPSG:3413), v = image rows (down, -y); "
                                  "past drift = forward velocity t-24 -> t at positions at t")
    os.rename(out_tif + ".part", out_tif)
    usable = valid & (ice > 0) & (pdist <= CONF_KM) & (fdist <= CONF_KM)

    # quick look
    f = 8
    fig, ax = plt.subplots(figsize=(7, 7 * H / W + 0.5))
    with np.errstate(divide="ignore"):
        ax.imshow(np.where(sar_t[0][::f, ::f] > 0, 10 * np.log10(sar_t[0][::f, ::f]), np.nan), cmap="gray",
                  vmin=-18.88, vmax=-7.12)
    ax.contour(usable[::f, ::f], levels=[0.5], colors="yellow", linewidths=1)
    s = 200
    yy, xx = np.mgrid[s // 2:H:s, s // 2:W:s]
    m = usable[yy, xx]
    ax.quiver(xx[m] / f, yy[m] / f, fut_u[yy, xx][m], fut_v[yy, xx][m], color="tab:red", angles="xy", width=0.003)
    ax.quiver(xx[m] / f, yy[m] / f, wu[yy, xx][m], wv[yy, xx][m], color="white", angles="xy", width=0.002)
    ax.set_title(f"{trip_id}: usable area (yellow), future drift (red), wind (white)", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_tif.replace("_stack.tif", "_look.png"), dpi=70)
    plt.close(fig)
    for s_ in srcs.values():
        s_.close()

    minutes = (time.time() - t0) / 60
    log(f"{trip_id}: stack written, usable {usable.sum() / 100:,.0f} km2 ({minutes:.1f} min)")
    return {"trip_id": trip_id, **{f"time_{r}": str(times[r]) for r in roles},
            "satellites": row.get("satellites", ""), "passes": ";".join(pnames),
            "dt_past_h": round(dt_p / 3600, 3), "dt_future_h": round(dt_f / 3600, 3),
            "width_px": W, "height_px": H, "valid_km2": round(valid.sum() / 100),
            "icechart_ok_km2": round(float((valid & (ice > 0)).sum()) / 100), "usable_km2": round(usable.sum() / 100),
            "pm_good_past": p_good, "pm_good_future": f_good, "rogue_removed_past": p_rogue,
            "rogue_removed_future": f_rogue, "wind_first": w_first, "wind_last": w_last,
            "ice_charts": ";".join(chart_days), "stack": out_tif, "minutes": round(minutes, 1)}


# ------------------------------ main ------------------------------
if __name__ == "__main__":
    os.makedirs(os.path.join(STACK_DIR, "pm"), exist_ok=True)
    trip = pd.read_csv(TRIPLETS_CSV).sort_values("t").reset_index(drop=True)
    log(f"{len(trip)} triplets in {TRIPLETS_CSV}; {THREADS} workers for pattern matching")
    wind, chart = Wind(CARRA_GLOB), IceChart(CHART)
    done = failed = skipped = 0
    for _, row in trip.iterrows():
        try:
            res = process_triplet(row, wind, chart)
            if res is None:
                skipped += 1
                continue
            pd.DataFrame([res]).to_csv(INDEX_CSV, mode="a", header=not os.path.exists(INDEX_CSV), index=False)
            done += 1
        except Exception:
            failed += 1
            tid = pd.Timestamp(row["t"]).strftime("%Y%m%dT%H%M")
            with open(os.path.join(TMP, f"{tid}_error.log"), "w") as fh:
                fh.write(traceback.format_exc())
            log(f"{tid}: FAILED - see {TMP}/{tid}_error.log")
            for f in glob.glob(os.path.join(TMP, f"{tid}_overlap_*.tif")):
                os.remove(f)
    log(f"Finished: {done} new stacks, {skipped} skipped (done before or waiting for downloads), {failed} failed")
