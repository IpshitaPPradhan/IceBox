"""Download every slice used by the triplets whose t falls in a chosen period (e.g. one month).

Examples:
  python download_raw_SAR.py --start 2019-05-01 --end 2019-06-01          # May 2019
  nohup python download_raw_SAR.py --start 2019-05-01 --end 2019-06-01 > download_2019-05.log 2>&1 &
  nohup python download_raw_SAR.py --start 2019-04-01 --end 2019-05-01 --triplets triplets_2019-04.csv --scenes scenes_2019-04.csv"""
import argparse
import os
import shutil
import time
import requests
import yaml
import pandas as pd

TRIPLETS = "triplets_2014-01_to_2026_11.csv"
SCENES = "scenes_2014-01_to_2026-11.csv"
OUT_DIR = "safe"
KEEP_FREE_GB = 50
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products({})/$value"

ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True, help="first day of the period (UTC), e.g. 2019-05-01")
ap.add_argument("--end", required=True, help="first day AFTER the period, e.g. 2019-06-01")
ap.add_argument("--triplets", default=TRIPLETS, help="triplet list (CSV) from find_triplets.py")   
ap.add_argument("--scenes", default=SCENES, help="scene list (CSV) from search_scenes.py")         
args = ap.parse_args()


def get_token(user, password):
    r = requests.post(TOKEN_URL, timeout=60, data={"client_id": "cdse-public", "grant_type": "password",
                                                   "username": user, "password": password})
    r.raise_for_status()
    return r.json()["access_token"]


def download(product_id, out_path, token):
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}"})
    url = DOWNLOAD_URL.format(product_id)
    r = session.get(url, allow_redirects=False, stream=True, timeout=120)
    while r.status_code in (301, 302, 303, 307, 308):
        url = r.headers["Location"]
        r = session.get(url, allow_redirects=False, stream=True, timeout=120)
    r.raise_for_status()
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
            f.write(chunk)
    os.rename(tmp, out_path)


with open("configs/cdse_login.yaml") as f:
    login = yaml.safe_load(f)
trip = pd.read_csv(args.triplets)
t = pd.to_datetime(trip["t"], format="ISO8601", utc=True)
start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
trip = trip[(t >= start) & (t < end)]
scenes = pd.read_csv(args.scenes)
id_of = dict(zip(scenes["name"], scenes["id"]))
size_of = dict(zip(scenes["name"], scenes["size_MB"]))

needed = sorted(set(";".join(trip["names"]).split(";")) - {""}, key=lambda n: n.split("_")[4])
os.makedirs(OUT_DIR, exist_ok=True)
path_of = {n: os.path.join(OUT_DIR, n.replace(".SAFE", ".zip")) for n in needed}
todo = [n for n in needed if not os.path.exists(path_of[n])]
gb_todo = sum(size_of[n] for n in todo) / 1000
free_gb = shutil.disk_usage(OUT_DIR).free / 1e9
print(f"Period {start:%Y-%m-%d} .. {end:%Y-%m-%d}: {len(trip)} triplets | slices needed: {len(needed)} | "
      f"already here: {len(needed) - len(todo)} | to download: {len(todo)} ({gb_todo:.1f} GB) | "
      f"free disk: {free_gb:.0f} GB", flush=True)
if gb_todo > free_gb - KEEP_FREE_GB:
    raise SystemExit(f"Not enough free disk space (keeping {KEEP_FREE_GB} GB spare) - stopping before starting.")

failed = []
for i, name in enumerate(todo, 1):
    if shutil.disk_usage(OUT_DIR).free / 1e9 < KEEP_FREE_GB:          # never fill the disk
        print("Free disk space fell below the safety margin - stopping. Run again when there is room.", flush=True)
        break
    t0 = time.time()
    for attempt in range(1, 4):                                         # up to 3 tries per file
        try:
            download(id_of[name], path_of[name], get_token(login["username"], login["password"]))
            print(f"[{i}/{len(todo)}] {name[:63]}  {os.path.getsize(path_of[name]) / 1e6:.0f} MB "
                  f"in {time.time() - t0:.0f} s", flush=True)
            break
        except Exception as e:
            print(f"[{i}/{len(todo)}] {name[:63]}  attempt {attempt} failed: {e}", flush=True)
            time.sleep(30 * attempt)
    else:
        failed.append(name)

print(f"\nFinished. Failed: {len(failed)} (run the same command again to retry them)", flush=True)
for n in failed:
    print("   ", n, flush=True)