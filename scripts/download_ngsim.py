"""Download NGSIM highway trajectories (US DOT, CC BY-SA 3.0), page by page.

Pages already on disk are skipped.
Usage: python scripts/download_ngsim.py i-80 us-101
"""
import gzip
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://data.transportation.gov/resource/8ect-6jqj.csv"
COLUMNS = (
    "vehicle_id,frame_id,total_frames,global_time,local_x,local_y,v_length,v_width,"
    "v_class,v_vel,v_acc,lane_id,preceding,following,space_headway,time_headway,location"
)
PAGE = 250_000
WORKERS = 6
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"


def fetch(location: str, offset: int) -> bytes:
    query = urllib.parse.urlencode({
        "$select": COLUMNS,
        "$where": f"location='{location}'",
        "$order": ":id",
        "$limit": PAGE,
        "$offset": offset,
    })
    request = urllib.request.Request(f"{URL}?{query}", headers={"Accept-Encoding": "gzip"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                body = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return body
        except Exception as error:
            print(f"  retry {attempt + 1}: {error}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed: {location} offset {offset}")


def count(location: str) -> int:
    query = urllib.parse.urlencode({"$select": "count(*) as n", "$where": f"location='{location}'"})
    with urllib.request.urlopen(f"{URL.removesuffix('csv')}json?{query}", timeout=300) as response:
        return int(json.load(response)[0]["n"])


def save_page(location: str, page: int) -> int:
    path = OUT / location / f"part_{page:03d}.csv.gz"
    if path.exists():
        return gzip.decompress(path.read_bytes()).count(b"\n") - 1
    start = time.time()
    body = fetch(location, page * PAGE)
    rows = body.count(b"\n") - 1
    partial = path.with_suffix(".tmp")
    partial.write_bytes(gzip.compress(body, 6))
    partial.rename(path)
    print(f"{location} page {page}: {rows} rows in {time.time() - start:.0f}s", flush=True)
    return rows


def main(locations: list[str]) -> None:
    for location in locations:
        (OUT / location).mkdir(parents=True, exist_ok=True)
        expected = count(location)
        with ThreadPoolExecutor(WORKERS) as pool:
            pages = range(math.ceil(expected / PAGE))
            total = sum(pool.map(lambda page: save_page(location, page), pages))
        print(f"{location}: {total} rows total (expected {expected})", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["i-80", "us-101"])
