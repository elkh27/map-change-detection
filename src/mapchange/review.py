"""Make the page where a person accepts or rejects each suggestion."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.geometry import box

from .labels import CHIP_M, CHIP_PX, chip, to_points
from .proposals import NOT_SEEN

DECISIONS = ("accept", "reject", "unsure")
LINE_COLUMNS = ("rank", "kind", "confidence", "length_m", "group")


def _known_lines(streets: gpd.GeoDataFrame, center, size_m: float, to_pixel) -> list:
    half = size_m / 2
    window = box(center[0] - half, center[1] - half, center[0] + half, center[1] + half)
    near = streets.geometry.iloc[streets.sindex.query(window, predicate="intersects")]
    parts = near.intersection(window).explode()
    return [to_points(line, to_pixel) for line in parts if line.geom_type == "LineString"]


def write_review_page(
    lines: gpd.GeoDataFrame,
    known: gpd.GeoDataFrame,
    photos: list[tuple[str, Path]],
    title: str,
    csv_name: str,
    dest: Path,
) -> Path:
    """Write one HTML file that works offline. `photos` are (date, path), the oldest first."""
    items = [{**row, "photos": []} for row in lines[list(LINE_COLUMNS)].to_dict("records")]
    for _, path in photos:
        with rasterio.open(path) as src:
            for item, line in zip(items, lines.geometry, strict=True):
                x0, y0, x1, y1 = line.bounds
                center = ((x0 + x1) / 2, (y0 + y1) / 2)
                size = max(CHIP_M, 1.3 * max(x1 - x0, y1 - y0))
                image, to_pixel = chip(src, center, size)
                item["photos"].append({
                    "image": image,
                    "line": to_points(line, to_pixel),
                    "known": _known_lines(known, center, size, to_pixel),
                })  # fmt: skip
    # "<" is escaped, so no text in the data can close the script tag.
    data = json.dumps({"dates": [date for date, _ in photos], "items": items}, default=float)
    page = (Path(__file__).parent / "review_page.html").read_text(encoding="utf-8")
    page = page.replace("__TITLE__", html.escape(title)).replace("__SIZE__", str(CHIP_PX))
    page = page.replace("__CSV_NAME__", html.escape(csv_name))
    page = page.replace("__DATA__", data.replace("<", "\\u003c"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf-8")
    return dest


def review_summary(path: Path, top: tuple[int, ...] = (20, 50)) -> dict:
    """How many suggestions did the reviewer accept? "unsure" counts as not accepted."""
    with path.open(encoding="utf-8", newline="") as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["rank"]))
    wrong = sorted({row["decision"] for row in rows} - set(DECISIONS))
    if wrong:
        raise ValueError(f"unknown decisions in {path}: {wrong}")
    result = {}
    # Each direction has its own ranking.
    for name, unseen in (("missing_in_map", False), ("not_in_photo", True)):
        group = [row for row in rows if (row["kind"] == NOT_SEEN) == unseen]
        accepted = np.array([row["decision"] == "accept" for row in group], bool)
        result[name] = {"reviewed": len(group), "accepted": int(accepted.sum())}
        if any("age_wrong" in row for row in group):
            result[name]["age_wrong"] = sum(row["age_wrong"] == "yes" for row in group)
        for k in top:
            # Only a review without gaps says something about the first k.
            if [int(row["rank"]) for row in group[:k]] == list(range(1, k + 1)):
                result[name][f"accepted_in_top_{k}"] = float(accepted[:k].mean())
    return result
