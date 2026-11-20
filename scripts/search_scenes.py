"""List Sentinel-1 EW GRDM dual-pol (HH+HV) scenes over the study area, 2014-2026."""
import time
import requests
import pandas as pd
from shapely.geometry import shape, box

# Box covering regions north-east of Svalbard
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = 27.0, 81.6, 46.0, 83.95 #Alessio's Bounding Box
AOI = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)
AOI_WKT = (f"POLYGON(({LON_MIN} {LAT_MIN},{LON_MAX} {LAT_MIN},{LON_MAX} {LAT_MAX},"
           f"{LON_MIN} {LAT_MAX},{LON_MIN} {LAT_MIN}))")

START = pd.Timestamp("2014-01-01")
END = pd.Timestamp("2026-11-10")

# Ask the catalogue one month at a time (follow extra pages if there are any)
items = []
for month_start in pd.date_range(START, END, freq="MS"):
    month_end = min(month_start + pd.offsets.MonthBegin(1), END)
    t0 = month_start.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    t1 = month_end.strftime("%Y-%m-%dT%H:%M:%S.000Z")

    FILTER = (
        "Collection/Name eq 'SENTINEL-1' "
        "and contains(Name,'EW_GRDM_1SDH') "                      # EW mode, medium res, HH+HV
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{AOI_WKT}') "
        f"and ContentDate/Start ge {t0} and ContentDate/Start lt {t1}"
    )
    url = ("https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
           f"?$filter={FILTER}&$orderby=ContentDate/Start asc&$top=1000")

    while url:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        js = r.json()
        items += js["value"]
        url = js.get("@odata.nextLink")
    print(month_start.strftime("%Y-%m"), "- products so far:", len(items), flush=True)

# Build the table ONCE, after all months are collected (no indentation)
rows = []
for it in items:
    name = it["Name"]
    if "COG" in name:            # skip cloud-optimised duplicates, keep original SAFE
        continue
    fp = shape(it["GeoFootprint"])
    rows.append({
        "start": pd.to_datetime(it["ContentDate"]["Start"]),     # field names in the catalogue's answer
        "end": pd.to_datetime(it["ContentDate"]["End"]),
        "satellite": name[:3],
        "size_MB": round(it.get("ContentLength", 0) / 1e6),
        "aoi_overlap_pct": round(100 * fp.intersection(AOI).area / AOI.area, 1),  # rough, in degrees
        "name": name,
        "id": it["Id"],
        "footprint_wkt": fp.wkt,
    })

df = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)

print(f"Scenes found: {len(df)}")
print(df["satellite"].value_counts().to_string())
print(f"Total download size: {df['size_MB'].sum() / 1000:.1f} GB")
print("\nFirst 10 scenes:")
print(df[["start", "satellite", "size_MB", "aoi_overlap_pct"]].head(10).to_string(index=False))

df.to_csv("scenes_2014-01_to_2026-11.csv", index=False)
print("\nSaved scenes_2014-01_to_2026-11.csv")