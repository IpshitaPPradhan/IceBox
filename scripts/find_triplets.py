"""Clean the scene list, join slices into passes, find t-24h / t / t+24h triplets.
All geometry is done in EPSG:3413 (polar stereographic north, metres)."""
import pandas as pd
import shapely
from shapely import wkt
from shapely.geometry import box
from shapely.ops import unary_union
from pyproj import Transformer

DT = pd.Timedelta(hours=24)       # time between images
TOL = pd.Timedelta(hours=1)       # +-1 h tolerance
CHIP_KM2 = 102.4 ** 2             # area of one 1024 x 1024 chip at 100 m (km2)

to_3413 = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)

def lonlat_to_3413(geom, densify=False):
    if densify:                    # only for the study box, whose edges follow lat/lon lines
        geom = geom.segmentize(0.05)
    return shapely.transform(geom, to_3413.transform, interleaved=False)

def km2(geom):
    return 0.0 if geom.is_empty else geom.area / 1e6

# Study box
BOX = lonlat_to_3413(box(27.0, 81.6, 46.0, 83.95), densify=True)


# ---------- 1) remove duplicates ----------
df = pd.read_csv("scenes_2014-01_to_2026-11.csv", parse_dates=["start", "end"])
print("Rows in scene list            :", len(df))

parts = df["name"].str.split("_")
df["scene_key"] = parts.str[:8].str.join("_")   # name without the final 4-character product ID
df["datatake"] = parts.str[7]
df = df.drop_duplicates("scene_key").reset_index(drop=True)
df["geom"] = df["footprint_wkt"].apply(lambda s: lonlat_to_3413(wkt.loads(s)))
size_of = dict(zip(df["name"], df["size_MB"]))
print(f"Unique scenes (no duplicates) : {len(df)}  ({df['size_MB'].sum() / 1000:.1f} GB)")


# ---------- 2) join slices of the same datatake into one pass ----------
rows = []
for (sat, dtk), g in df.groupby(["satellite", "datatake"]):
    geom = unary_union(list(g["geom"]))
    rows.append({
        "satellite": sat,
        "datatake": dtk,
        "start": g["start"].min(),
        "end": g["end"].max(),
        "n_slices": len(g),
        "pass_km2": round(km2(geom)),
        "names": ";".join(g["name"]),
        "geom": geom,
    })
passes = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
print("Passes (slices joined)        :", len(passes))
print(f"Pass area (km2)               : median {passes['pass_km2'].median():.0f}, "
      f"max {passes['pass_km2'].max():.0f}")


# ---------- 3) find triplets t-24h, t, t+24h: common area of the FULL swaths ----------
trips = []
for _, mid in passes.iterrows():
    before = passes[(passes["start"] - (mid["start"] - DT)).abs() <= TOL]
    after = passes[(passes["start"] - (mid["start"] + DT)).abs() <= TOL]
    best = None
    for _, b in before.iterrows():
        for _, a in after.iterrows():
            common = mid["geom"].intersection(b["geom"]).intersection(a["geom"])
            area = km2(common)
            if best is None or area > best["overlap_km2"]:
                names = ";".join([b["names"], mid["names"], a["names"]])
                best = {
                    "t_minus_24": b["start"],
                    "t": mid["start"],
                    "t_plus_24": a["start"],
                    "satellites": f"{b['satellite']}-{mid['satellite']}-{a['satellite']}",
                    "overlap_km2": round(area),
                    "in_box_km2": round(km2(common.intersection(BOX))),
                    "max_chips": int(area // CHIP_KM2),
                    "n_slices": len(names.split(";")),
                    "names": names,
                    "overlap_wkt_3413": common.wkt,
                }
    if best is not None and best["overlap_km2"] >= CHIP_KM2:
        trips.append(best)

trip = pd.DataFrame(trips)
print("Triplets found                :", len(trip))

if len(trip) > 0:
    needed = set(";".join(trip["names"]).split(";"))
    print(f"Slices needed for all triplets: {len(needed)}  ({sum(size_of[n] for n in needed) / 1000:.1f} GB)")
    print("Triplets per day (by t)       :", trip.groupby(trip["t"].dt.day).size().to_dict())
    print(f"Common area per triplet (km2) : median {trip['overlap_km2'].median():.0f}, "
          f"max {trip['overlap_km2'].max():.0f}")
    print(f"Upper bound on chips          : {trip['max_chips'].sum()} in total "
          f"({trip['in_box_km2'].sum() / trip['overlap_km2'].sum():.0%} of the area is inside Alessio's box)")
    print("\nBest 5 triplets:")
    cols = ["t_minus_24", "t", "t_plus_24", "satellites", "overlap_km2", "in_box_km2", "max_chips", "n_slices"]
    print(trip.sort_values("overlap_km2", ascending=False)[cols].head(30).to_string(index=False))

passes.drop(columns="geom").to_csv("passes_2014-01_to_2026_11.csv", index=False)
trip.to_csv("triplets_2014-01_to_2026_11.csv", index=False)
print("\nSaved passes_2014-01_to_2026_11.csv and triplets_2014-01_to_2026_11.csv")
