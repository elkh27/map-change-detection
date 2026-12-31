"""Find streets that aerial imagery and OpenStreetMap disagree about."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pyogrio
import rasterio
import requests

from .compare import added_roads, length_km
from .config import Config, load_config, load_training
from .experiment import run_baseline
from .imagery import fetch_imagery
from .labels import split_streets, write_label_page
from .osm import OverpassError, fetch_osm
from .overlay import draw_overlay
from .training_data import check_separation, fetch_area
from .weights import download_weights

STEPS = (
    "data", "label", "baseline", "train-data", "train", "tune", "unet", "calibrate", "suggest",
    "model", "publish",
)  # fmt: skip
PUBLISHED_AREAS = ("configs/pilot.yaml", "configs/dev.yaml", "configs/test_san_antonio.yaml")
# No training area may be near any of these.
TEST_AREAS = ("configs/pilot.yaml", "configs/test_san_antonio.yaml")


def run(config: Config) -> dict[str, float]:
    if "before" not in config.osm_dates:
        raise ValueError("this area has no 'before' date to compare with")
    print(f"[1/3] Aerial photo {config.naip_item}")
    image = fetch_imagery(config.naip_item, config.bbox, config.imagery_path)
    with rasterio.open(image) as src:
        crs = src.crs
        print(f"      {src.width} x {src.height} px, {src.res[0]:.2f} m per pixel, {crs}")
    if config.naip_item_before:
        print(f"      older photo {config.naip_item_before}")
        fetch_imagery(config.naip_item_before, config.bbox, config.older_imagery_path)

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


def make_label_page(config: Config) -> None:
    with rasterio.open(config.imagery_path) as src:
        crs = src.crs
    streets = {}
    for date in ("before", "after"):
        roads = fetch_osm(config.bbox, config.osm_dates[date], config.osm_path(date)).to_crs(crs)
        streets[date] = roads[roads["role"] == "main"]
    new = added_roads(streets["before"], streets["after"], config.match_tolerance_m)
    pieces = split_streets(new)
    dest = config.output_dir / f"{config.name}_label.html"
    write_label_page(config.imagery_path, pieces, config.labels_path.name, dest)
    print(f"{len(pieces)} street pieces to label. Open {dest} in a browser.")
    print(f"Then move the downloaded CSV to {config.labels_path}")


def run_deep(args: argparse.Namespace, config: Config) -> None:
    try:
        from . import (
            publish,
            suggest,
            unet,
        )  # PyTorch is large, so the other steps must work without it.
    except ImportError as exc:
        raise ValueError(
            f"{exc}. Install the deep learning packages: uv sync --extra deep"
        ) from exc
    if args.step == "train":
        areas, dev = load_training(args.train), load_config(args.dev)
        held_out = [load_config(path) for path in TEST_AREAS]
        unet.train_unet(areas, dev, held_out, args.model, epochs=args.epochs)
    elif args.step == "tune":
        unet.tune_unet(args.model, load_config(args.dev))
    elif args.step == "calibrate":
        suggest.calibrate(args.model, load_config(args.dev), args.confidence)
    elif args.step == "suggest":
        suggest.suggest(args.model, args.confidence, config, args.map)
    elif args.step == "publish":
        areas = [load_config(path) for path in PUBLISHED_AREAS]
        publish.publish(args.model, args.confidence, areas, Path("docs/map"))
    else:
        unet.score_unet(args.model, config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mapchange", description=__doc__)
    parser.add_argument(
        "step",
        nargs="?",
        choices=STEPS,
        default="data",
        help="data: download and draw (default); label: make the labelling page; "
        "baseline: train on --dev and score on --config; "
        "train-data: download the areas in --train; train: train the U-Net; "
        "tune: choose the U-Net threshold again on --dev; "
        "unet: score the trained U-Net on --config; "
        "calibrate: learn the confidence of suggestions on --dev; "
        "suggest: write the ranked suggestions and the review page for --config; "
        "model: download the trained U-Net; "
        "publish: write the suggestions of all areas to the map in docs/map",
    )
    parser.add_argument("--config", default="configs/pilot.yaml", help="study area")
    parser.add_argument("--dev", default="configs/dev.yaml", help="area for tuning")
    parser.add_argument("--train", default="configs/train.yaml", help="training areas for U-Net")
    parser.add_argument(
        "--model", default="models/unet_center.pt", type=Path, help="U-Net weights file"
    )
    parser.add_argument(
        "--confidence", default="configs/confidence.json", type=Path, help="learned confidence"
    )
    parser.add_argument(
        "--map",
        default="after",
        choices=("before", "imagery", "after"),
        help="which OSM date to compare with: 'after' gives suggestions for the map of today, "
        "'before' is a test, because OSM of today has the answers",
    )
    parser.add_argument("--epochs", default=40, type=int)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.step == "data":
            run(config)
        elif args.step == "label":
            make_label_page(config)
        elif args.step == "baseline":
            run_baseline(load_config(args.dev), config)
        elif args.step == "train-data":
            areas, dev = load_training(args.train), load_config(args.dev)
            check_separation(areas, [dev, *(load_config(path) for path in TEST_AREAS)])
            for area in [*areas, dev]:
                print(f"{area.name}: photo and OSM", flush=True)
                fetch_area(area)
        elif args.step == "model":
            download_weights(args.model)
        else:
            if args.step != "train" and not args.model.exists():
                raise ValueError(f"no {args.model}. Get it first: uv run mapchange model")
            run_deep(args, config)
    except (rasterio.RasterioIOError, pyogrio.errors.DataSourceError) as exc:
        print(f"error: {exc}\nRun the data step for this area first.", file=sys.stderr)
        return 1
    except (OverpassError, OSError, ValueError, requests.RequestException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
