"""Hand labels: is each new OSM street really visible in the photo?"""

from __future__ import annotations

import base64
import csv
import html
import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window
from shapely.ops import substring

LABELS = ("paved", "under_construction", "not_visible")
PIECE_M = 100
CHIP_M = 180
CHIP_PX = 600


def split_streets(roads: gpd.GeoDataFrame, piece_m: float = PIECE_M) -> gpd.GeoDataFrame:
    """Cut streets into short pieces, because one street can be half paved and half soil.

    The order is fixed, so a piece keeps the same id on every run.
    """
    rows = []
    ordered = roads.assign(_x=roads.bounds.minx, _y=roads.bounds.miny)
    ordered = ordered.sort_values(["osm_id", "_x", "_y"])
    counter: dict[int, int] = {}
    for osm_id, line in zip(ordered["osm_id"], ordered.geometry, strict=True):
        n = max(1, round(line.length / piece_m))
        for i in range(n):
            number = counter[osm_id] = counter.get(osm_id, 0) + 1
            piece = substring(line, i / n, (i + 1) / n, normalized=True)
            rows.append({"piece_id": f"{osm_id}-{number}", "geometry": piece})
    return gpd.GeoDataFrame(rows, columns=["piece_id", "geometry"], crs=roads.crs)


def load_labels(path: Path, pieces: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Join the CSV to the street pieces. Fail if they do not belong together."""
    with path.open(encoding="utf-8", newline="") as file:
        labels = {row["piece_id"]: row["label"] for row in csv.DictReader(file)}
    wrong = sorted(set(labels.values()) - set(LABELS))
    if wrong:
        raise ValueError(f"unknown labels in {path}: {wrong}")
    missing = [piece for piece in pieces["piece_id"] if piece not in labels]
    if missing:
        raise ValueError(f"{path}: {len(missing)} of {len(pieces)} street pieces have no label")
    return pieces.assign(label=pieces["piece_id"].map(labels))


def chip(
    src: rasterio.DatasetReader, center: tuple[float, float], size_m: float = CHIP_M
) -> tuple[str, Affine]:
    """Return a square JPEG data URL and the transform from map coordinates to its pixels."""
    size = round(size_m / src.res[0])
    row, col = src.index(*center)
    window = Window(col - size // 2, row - size // 2, size, size)
    pixels = src.read([3, 2, 1], window=window, boundless=True, fill_value=0)
    photo = cv2.resize(
        np.moveaxis(pixels, 0, -1), (CHIP_PX, CHIP_PX), interpolation=cv2.INTER_CUBIC
    )
    data = base64.b64encode(cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()
    to_pixel = Affine.scale(CHIP_PX / size) * ~src.window_transform(window)
    return f"data:image/jpeg;base64,{data}", to_pixel


def to_points(line, to_pixel: Affine) -> list[list[float]]:
    return [[round(v, 1) for v in to_pixel * xy] for xy in line.coords]


def write_label_page(image_path: Path, pieces: gpd.GeoDataFrame, csv_name: str, dest: Path) -> Path:
    """Write one HTML file that works offline by double-clicking it."""
    items = []
    with rasterio.open(image_path) as src:
        for piece_id, line in zip(pieces["piece_id"], pieces.geometry, strict=True):
            middle = line.interpolate(0.5, normalized=True)
            image, to_pixel = chip(src, (middle.x, middle.y))
            items.append({"id": piece_id, "image": image, "line": to_points(line, to_pixel)})
    page = (Path(__file__).parent / "label_page.html").read_text(encoding="utf-8")
    page = page.replace("__CSV_NAME__", html.escape(csv_name))
    page = page.replace("__SIZE__", str(CHIP_PX)).replace("__ITEMS__", json.dumps(items))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")
    return dest
