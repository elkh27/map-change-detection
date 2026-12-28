"""Command line entry point: fetch the data, compare OSM dates and draw the overlay."""

from __future__ import annotations

import argparse
import sys

import rasterio
import requests

from .compare import added_roads, length_km
from .config import Config, load_config
from .imagery import fetch_imagery
from .osm import OverpassError, fetch_osm
from .overlay import draw_overlay


def run(config: Config) -> dict[str, float]:
    print(f"[1/3] Aerial photo {config.naip_item}")
    image = fetch_imagery(config.naip_item, config.bbox, config.imagery_path)
    with rasterio.open(image) as src:
        crs = src.crs
        print(f"      {src.width} x {src.height} px, {src.res[0]:.2f} m per pixel, {crs}")

    print("[2/3] OpenStreetMap streets")
    main_roads, stats = {}, {}
    for label, date in config.osm_dates.items():
        roads = fetch_osm(config.bbox, date, config.osm_path(label)).to_crs(crs)
        main_roads[label] = roads[roads["role"] == "main"]
        stats[f"{label}_km"] = length_km(main_roads[label])
        print(f"      {label:<8} {date[:10]}  {stats[f'{label}_km']:6.2f} km of main streets")
        if label == "after":
            ambiguous = roads[roads["role"] == "ambiguous"]

    tolerance = config.match_tolerance_m
    new = added_roads(main_roads["before"], main_roads["after"], tolerance)
    stats["added_km"] = length_km(new)
    new_before_photo = added_roads(main_roads["before"], main_roads["imagery"], tolerance)
    stats["added_by_imagery_km"] = length_km(new_before_photo)
    print(f"      new since 'before':           {stats['added_km']:6.2f} km")
    print(f"      of these, mapped by the photo date: {stats['added_by_imagery_km']:6.2f} km")

    print("[3/3] Overlay")
    out = draw_overlay(
        image,
        main_roads["before"],
        new,
        ambiguous,
        config.overlay_path,
        title=(
            f"Streets added to OpenStreetMap between {config.osm_dates['before'][:10]} "
            f"and {config.osm_dates['after'][:10]}"
        ),
        credit=(
            f"Imagery: USDA NAIP, {config.osm_dates['imagery'][:10]}. "
            "Map data © OpenStreetMap contributors, ODbL."
        ),
    )
    print(f"      saved {out}")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mapchange", description=__doc__)
    parser.add_argument("--config", default="configs/pilot.yaml", help="path to the YAML config")
    args = parser.parse_args(argv)
    try:
        run(load_config(args.config))
    except (OverpassError, ValueError, requests.RequestException, rasterio.RasterioIOError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
