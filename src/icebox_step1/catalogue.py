"""Sentinel-1 scene catalogue: CDSE OData query, reuse of existing CSVs, coverage report."""

import time
from pathlib import Path

import pandas as pd
import requests
from loguru import logger
from shapely.geometry import box, shape

ODATA_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
PAGE_SIZE = 1000  # $top above 1000 gives HTTP 422
REQUEST_TIMEOUT_S = 120
N_RETRIES = 3
RETRY_WAIT_S = 10.0
MARGIN_DAYS = 1
EDGE_TOLERANCE_H = 24.0
SCENE_COLUMNS = (
    "start",
    "end",
    "satellite",
    "size_MB",
    "aoi_overlap_pct",
    "name",
    "id",
    "footprint_wkt",
)


def odata_time(stamp: pd.Timestamp) -> str:
    """
    Returns:
        String `YYYY-MM-DDTHH:MM:SS.000Z`.
    """
    return stamp.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def search_window(
    period_start: str, period_end: str, margin_days: int = MARGIN_DAYS
) -> tuple[pd.Timestamp, pd.Timestamp]:
   
    start = pd.Timestamp(period_start) - pd.Timedelta(days=margin_days)
    end = pd.Timestamp(period_end) + pd.Timedelta(days=margin_days)
    assert start < end, f"empty period {period_start} .. {period_end}"
    return start, end


def month_windows(
    start: pd.Timestamp, end: pd.Timestamp
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    
    windows = []
    t0 = start
    while t0 < end:
        t1 = min((t0 + pd.offsets.MonthBegin(1)).normalize(), end)
        windows.append((t0, t1))
        t0 = t1
    return windows


def build_url(t0: pd.Timestamp, t1: pd.Timestamp, search_box: list[float]) -> str:
    
    lon0, lat0, lon1, lat1 = search_box
    wkt = f"POLYGON(({lon0} {lat0},{lon1} {lat0},{lon1} {lat1},{lon0} {lat1},{lon0} {lat0}))"
    odata_filter = (
        "Collection/Name eq 'SENTINEL-1' and contains(Name,'EW_GRDM_1SDH') "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{wkt}') "
        f"and ContentDate/Start ge {odata_time(t0)} and ContentDate/Start lt {odata_time(t1)}"
    )
    return f"{ODATA_URL}?$filter={odata_filter}&$orderby=ContentDate/Start asc&$top={PAGE_SIZE}"


def get_json(url: str, n_retries: int = N_RETRIES, wait_s: float = RETRY_WAIT_S) -> dict:
    
    for attempt in range(1, n_retries + 1):
        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUT_S)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            logger.warning(f"catalogue request failed (attempt {attempt}/{n_retries}): {error}")
            if attempt == n_retries:
                raise
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def query_window(t0: pd.Timestamp, t1: pd.Timestamp, search_box: list[float]) -> list[dict]:

    items: list[dict] = []
    url: str | None = build_url(t0, t1, search_box)
    while url:
        page = get_json(url)
        items += page["value"]
        url = page.get("@odata.nextLink")
    return items


def items_to_dataframe(items: list[dict], search_box: list[float]) -> pd.DataFrame:
    
    aoi = box(*search_box)
    rows = []
    for item in items:
        name = item["Name"]
        if "COG" in name:
            continue
        footprint = shape(item["GeoFootprint"])
        rows.append(
            {
                "start": pd.to_datetime(item["ContentDate"]["Start"], utc=True),
                "end": pd.to_datetime(item["ContentDate"]["End"], utc=True),
                "satellite": name[:3],
                "size_MB": round(item.get("ContentLength", 0) / 1e6),
                "aoi_overlap_pct": round(100 * footprint.intersection(aoi).area / aoi.area, 1),
                "name": name,
                "id": item["Id"],
                "footprint_wkt": footprint.wkt,
            }
        )
    frame = pd.DataFrame(rows, columns=list(SCENE_COLUMNS))
    return frame.sort_values("start").reset_index(drop=True)


def load_scene_csv(path: Path) -> pd.DataFrame:
   
    frame = pd.read_csv(path)
    missing = [c for c in SCENE_COLUMNS if c not in frame.columns]
    assert not missing, f"{path} lacks columns {missing}"
    frame["start"] = pd.to_datetime(frame["start"], utc=True, format="mixed")
    frame["end"] = pd.to_datetime(frame["end"], utc=True, format="mixed")
    assert frame["start"].notna().all() and (frame["end"] >= frame["start"]).all(), (
        f"{path} has invalid start/end times"
    )
    return frame


def select_window(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
   
    t0, t1 = start.tz_localize("UTC"), end.tz_localize("UTC")
    keep = (frame["start"] >= t0) & (frame["start"] < t1) & ~frame["name"].str.contains("COG")
    return frame[keep].sort_values("start").reset_index(drop=True)


def covers_window(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    tolerance_h: float = EDGE_TOLERANCE_H,
) -> tuple[bool, str]:
    
    if frame.empty:
        return False, "no scenes"
    tol = pd.Timedelta(hours=tolerance_h)
    first, last = frame["start"].min(), frame["start"].max()
    if first > start.tz_localize("UTC") + tol:
        return False, f"first scene {first} is later than window start {start} + {tolerance_h} h"
    if last < end.tz_localize("UTC") - tol:
        return False, f"last scene {last} is earlier than window end {end} - {tolerance_h} h"
    per_month = frame["start"].dt.strftime("%Y-%m").value_counts()
    empty = [
        t0.strftime("%Y-%m")
        for t0, _ in month_windows(start, end)
        if per_month.get(t0.strftime("%Y-%m"), 0) == 0
    ]
    if empty:
        return False, f"no scenes in months {empty}"
    return True, "covers window"


def coverage_summary(frame: pd.DataFrame) -> str:
    
    per_month = frame["start"].dt.strftime("%Y-%m").value_counts().sort_index().to_dict()
    sats = frame["satellite"].value_counts().to_dict()
    return (
        f"{len(frame)} scenes, first={frame['start'].min()}, last={frame['start'].max()}, "
        f"rows_per_month={per_month}, satellites={sats}"
    )


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    
    part = path.with_name(path.name + ".part")
    frame.to_csv(part, index=False)
    part.rename(path)
