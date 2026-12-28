"""Download OpenStreetMap streets as they were on a given date."""

from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import LineString, box

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "mapchange/0.1 (https://github.com/elkh27/map-change-detection)"

MAIN_ROADS = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "living_street",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}  # fmt: skip
# Visible as pavement or dirt, but often left out of OSM on purpose (driveways, parking aisles,
# farm tracks). They are kept apart so that they are not counted as map errors later.
AMBIGUOUS_ROADS = {"service", "track", "construction", "road"}

COLUMNS = ["osm_id", "highway", "role", "name", "surface", "service", "geometry"]
RETRY_STATUS = {429, 502, 503, 504}


class OverpassError(RuntimeError):
    """Overpass did not return a complete answer."""


def build_query(bbox: tuple[float, float, float, float], date: str) -> str:
    west, south, east, north = bbox
    classes = "|".join(sorted(MAIN_ROADS | AMBIGUOUS_ROADS))
    # Overpass wants south,west,north,east, which is not the GeoJSON order.
    return (
        f'[out:json][timeout:120][date:"{date}"];'
        f'way["highway"~"^({classes})$"]({south},{west},{north},{east});'
        "out tags geom;"
    )


def request_overpass(query: str, attempts: int = 3, wait_s: float = 30) -> dict:
    """Send one query. The server is shared and free, so wait a long time between retries."""
    for attempt in range(1, attempts + 1):
        response = requests.post(
            OVERPASS_URL, data={"data": query}, headers={"User-Agent": USER_AGENT}, timeout=180
        )
        if response.status_code not in RETRY_STATUS:
            break
        if attempt < attempts:
            time.sleep(wait_s * attempt)
    if response.status_code != 200:
        raise OverpassError(
            f"Overpass answered HTTP {response.status_code}. Wait a few minutes and run again."
        )
    payload = response.json()
    # Overpass reports timeouts with HTTP 200 and a remark. Ignoring it means silent missing roads.
    if "error" in payload.get("remark", "").lower():
        raise OverpassError(payload["remark"])
    return payload


def parse_ways(payload: dict, bbox: tuple[float, float, float, float]) -> gpd.GeoDataFrame:
    rows = []
    for way in payload["elements"]:
        points = [(p["lon"], p["lat"]) for p in way.get("geometry", []) if p]
        if way["type"] != "way" or len(points) < 2:
            continue
        tags = way.get("tags", {})
        rows.append(
            {
                "osm_id": way["id"],
                "highway": tags["highway"],
                "role": "main" if tags["highway"] in MAIN_ROADS else "ambiguous",
                "name": tags.get("name"),
                "surface": tags.get("surface"),
                "service": tags.get("service"),
                "geometry": LineString(points),
            }
        )
    if not rows:
        raise OverpassError("No streets found. Check the bbox and the date.")
    roads = gpd.GeoDataFrame(rows, columns=COLUMNS, crs="EPSG:4326")
    # Overpass returns whole ways, including the parts outside the study area.
    clipped = roads.clip(box(*bbox), keep_geom_type=True)
    return clipped.explode(ignore_index=True)


def fetch_osm(bbox: tuple[float, float, float, float], date: str, dest: Path) -> gpd.GeoDataFrame:
    if not dest.exists():
        roads = parse_ways(request_overpass(build_query(bbox, date)), bbox)
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".partial.gpkg")
        partial.unlink(missing_ok=True)
        roads.to_file(partial, driver="GPKG")
        partial.replace(dest)
    return gpd.read_file(dest)
