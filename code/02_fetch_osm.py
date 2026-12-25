"""Download Ankara rail, university, amenity and boundary data from OpenStreetMap.

Usage:  python 02_fetch_osm.py
Files already downloaded are skipped, so it can be re-run after a server error.
"""
import json
import time
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "osm"
BBOX = "39.6,32.3,40.2,33.2"  # south, west, north, east: urban Ankara
SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
QUERIES = {
    # Tracks are needed to tell open stations from planned ones.
    "rail": f"""(
        nwr["station"~"subway|light_rail"]({BBOX});
        nwr["railway"~"^(station|halt)$"]({BBOX});
        node["railway"="subway_entrance"]({BBOX});
        way["railway"~"^(subway|light_rail|rail|construction|proposed)$"]({BBOX});
    );out geom tags;""",
    "university": f"""nwr["amenity"="university"]({BBOX});out center tags;""",
    "amenity": f"""(
        nwr["shop"~"^(supermarket|mall)$"]({BBOX});
        nwr["amenity"~"^(hospital|school|cafe|restaurant|pharmacy)$"]({BBOX});
        nwr["leisure"="park"]({BBOX});
        node["highway"="bus_stop"]({BBOX});
    );out center tags;""",
    "boundary": f"""relation["boundary"="administrative"]["admin_level"~"^(6|8)$"]({BBOX});out geom;""",
}


def fetch(name, body):
    path = OUT / f"{name}.json"
    if path.exists():
        print(f"{name}: already saved", flush=True)
        return
    query = f"[out:json][timeout:90];{body}"
    for attempt in range(6):
        server = SERVERS[attempt % len(SERVERS)]
        try:
            r = requests.post(server, data={"data": query}, timeout=100,
                              headers={"User-Agent": "student-data-project/1.0"})
            r.raise_for_status()
            data = r.json()
            if data["elements"] and "remark" not in data:
                path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                print(f"{name}: {len(data['elements'])} elements", flush=True)
                return
            print(f"{name}: incomplete answer {data.get('remark')}", flush=True)
        except (requests.RequestException, ValueError) as e:
            print(f"{name}: {type(e).__name__} from {server}", flush=True)
        time.sleep(8)
    print(f"{name}: FAILED after 6 attempts", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in QUERIES.items():
        fetch(name, body)
