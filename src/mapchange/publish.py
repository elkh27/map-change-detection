"""Write the suggestions of all areas to the public map in docs/map."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from . import proposals as p
from .config import Config
from .suggest import Prediction, compare_with_map, predict
from .unet import load_model

# Planetary Computer draws map tiles from the exact photos that the model read.
TILES = (
    "https://planetarycomputer.microsoft.com/api/data/v1/collections/naip/items/{item}"
    "/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@2x.jpg?assets=image&asset_bidx=image%7C1,2,3"
)
MAPS = ("before", "after")


def _coordinates(line, digits: int = 6) -> list:
    return shapely.get_coordinates(line).round(digits).tolist()


def suggestion_id(kind: str, line) -> str:
    """The same line keeps its id when the list is made again. A changed line gets a new one, so
    an old decision is never moved to a place that nobody looked at."""
    text = kind + json.dumps(_coordinates(line, digits=5))
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def read_decisions(path: Path, lines: gpd.GeoDataFrame) -> list[dict]:
    """Decisions from a review page, one dict per line. A changed list gets no decisions."""
    empty = [{} for _ in range(len(lines))]
    if not path.exists():
        return empty
    with path.open(encoding="utf-8", newline="") as file:
        rows = {(row["kind"], int(row["rank"])): row for row in csv.DictReader(file)}
    result = []
    for line in lines.itertuples():
        row = rows.get((line.kind, line.rank))
        if row is None:
            result.append({})
        elif abs(float(row["length_m"]) - line.length_m) > 1:
            print(f"      {path} belongs to another version of the list, so it is not used")
            return empty
        else:
            wrong = row.get("age_wrong") == "yes"
            result.append({"decision": row["decision"], "age_wrong": wrong})
    return result


def to_geojson(seen: Prediction, confidence: p.Confidence, map_date: str) -> dict:
    config, scene = seen.config, seen.scene
    missing, unseen = compare_with_map(seen, confidence, map_date)
    if map_date == "before":
        missing["in_osm_today"] = p.is_street(missing, scene.streets["after"], scene)
    lines = pd.concat([missing, unseen], ignore_index=True)
    reviews = read_decisions(Path("labels") / f"{config.name}_review_{map_date}.csv", lines)
    places = lines.to_crs("EPSG:4326").geometry
    features = []
    for line, place, review in zip(lines.itertuples(), places, reviews, strict=True):
        properties = {
            "rank": line.rank,
            "kind": line.kind,
            "confidence": round(float(line.confidence), 3),
            "length_m": round(float(line.length_m), 1),
        }
        if map_date == "before" and line.kind != p.NOT_SEEN:
            properties["in_osm_today"] = bool(line.in_osm_today)
        features.append({
            "type": "Feature",
            "id": suggestion_id(line.kind, place),
            "properties": {**properties, **review},
            "geometry": {"type": "LineString", "coordinates": _coordinates(place)},
        })  # fmt: skip
    if len({f["id"] for f in features}) != len(features):
        raise ValueError(f"two suggestions in {config.name} have the same id")
    items = [config.naip_item]
    if seen.older is not None:
        items.insert(0, config.naip_item_before)
    known = scene.streets[map_date].to_crs("EPSG:4326").geometry
    west, south, east, north = config.bbox
    return {
        "type": "FeatureCollection",
        "list": {
            "id": f"{config.name}_{map_date}",
            "title": config.title or config.name,
            "map": map_date,
            "map_date": config.osm_dates[map_date][:10],
            "today": config.osm_dates["after"][:10],
            "bounds": [[south, west], [north, east]],
            "photos": [
                {"date": date, "tiles": TILES.format(item=item)}
                for (date, _), item in zip(seen.photos, items, strict=True)
            ],
            "credit": "Photos: USDA NAIP. Streets: © OpenStreetMap contributors, ODbL.",
        },
        "known": {"type": "MultiLineString", "coordinates": [_coordinates(g) for g in known]},
        "features": features,
    }


def write_lists_file(folder: Path) -> None:
    """The index for the page without a server. The API makes its own, with live counts."""
    lists = []
    for path in sorted(folder.glob("*.geojson")):
        content = json.loads(path.read_text(encoding="utf-8"))
        decisions = [f["properties"].get("decision") for f in content["features"]]
        counts = {
            "suggestions": len(decisions),
            "decided": int(np.sum([d is not None for d in decisions])),
            "accepted": decisions.count("accept"),
        }
        lists.append({**content["list"], **counts})
    text = json.dumps({"writable": False, "lists": lists}, indent=1, ensure_ascii=False)
    (folder / "lists.json").write_text(text + "\n", encoding="utf-8")


def publish(checkpoint: Path, confidence_path: Path, configs: list[Config], site_dir: Path) -> None:
    model, _, device = load_model(checkpoint)
    confidence = p.Confidence.load(confidence_path)
    folder = site_dir / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for number, config in enumerate(configs, 1):
        print(f"[{number}/{len(configs)}] {config.name}, device: {device}", flush=True)
        seen = predict(model, device, config)
        for map_date in MAPS:
            content = to_geojson(seen, confidence, map_date)
            dest = folder / f"{content['list']['id']}.geojson"
            text = json.dumps(content, separators=(",", ":"), ensure_ascii=False)
            dest.write_text(text + "\n", encoding="utf-8")
            print(f"      {len(content['features']):4d} suggestions, saved {dest}")
    write_lists_file(folder)
