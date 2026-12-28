"""Train on one synthetic photo and find streets in another one."""

import cv2
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from conftest import CRS, LEFT, TO_LONLAT, TOP
from rasterio.transform import from_origin
from shapely.geometry import LineString

from mapchange import experiment, metrics
from mapchange.baseline import centerlines
from mapchange.config import Config

SIZE, RES = 1200, 0.6  # 720 m x 720 m
DATES = {"before": "2022-01-01", "imagery": "2024-01-01", "after": "2026-01-01"}


def make_area(root, name, seed, new_offset):
    """Grass with grey streets and square roofs of nearly the same grey."""
    rng = np.random.default_rng(seed)
    photo = np.empty((SIZE, SIZE, 4), "uint8")
    photo[:] = (70, 100, 60, 170)
    offsets = [120, 360, 600]
    for metres in offsets:
        at = round(metres / RES)
        cv2.line(photo, (0, at), (SIZE, at), (150, 150, 145, 140), 13)
        cv2.line(photo, (at, 0), (at, SIZE), (150, 150, 145, 140), 13)
    for x in range(180, 700, 60):
        for y in (60, 200, 290, 440, 520, 670):
            corner = (round(x / RES), round(y / RES))
            if all(abs(x + 6 - m) > 25 for m in offsets):
                cv2.rectangle(
                    photo, corner, (corner[0] + 20, corner[1] + 20), (160, 155, 150, 150), -1
                )
    photo = np.clip(photo + rng.normal(0, 6, photo.shape), 0, 255).astype("uint8")

    span = SIZE * RES
    west, south = TO_LONLAT.transform(LEFT + 15, TOP - span + 15)
    east, north = TO_LONLAT.transform(LEFT + span - 15, TOP - 15)
    config = Config(name, (west, south, east, north), name, DATES, 10, root / "data", root / "out")
    config.imagery_path.parent.mkdir(parents=True)
    with rasterio.open(
        config.imagery_path, "w", driver="GTiff", width=SIZE, height=SIZE, count=4,
        dtype="uint8", crs=CRS, transform=from_origin(LEFT, TOP, RES, RES),
    ) as dst:  # fmt: skip
        dst.write(np.moveaxis(photo, -1, 0))

    a, b = 15, span - 15
    streets = {("h", m): LineString([(LEFT + a, TOP - m), (LEFT + b, TOP - m)]) for m in offsets}
    streets |= {("v", m): LineString([(LEFT + m, TOP - a), (LEFT + m, TOP - b)]) for m in offsets}
    for label in DATES:
        kept = [g for key, g in streets.items() if label != "before" or key != ("h", new_offset)]
        roads = gpd.GeoDataFrame(
            {"osm_id": range(len(kept)), "role": "main"}, geometry=kept, crs=CRS
        )
        roads.to_file(config.osm_path(label), driver="GPKG")
    return config


def test_baseline_finds_a_street_removed_from_the_old_map(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # No hand labels here.
    dev = make_area(tmp_path, "dev", seed=1, new_offset=360)
    test = make_area(tmp_path, "test", seed=2, new_offset=600)
    report = experiment.run_baseline(dev, test)
    assert report["test_changes"]["recall_all_new"] > 0.9
    assert report["test_changes"]["precision"] > 0.9
    assert report["test_streets"]["precision"] > 0.9
    assert (test.output_dir / "test_baseline.json").exists()


def test_same_area_for_train_and_test_is_refused(tmp_path):
    area = make_area(tmp_path, "dev", seed=1, new_offset=360)
    with pytest.raises(ValueError, match="different"):
        experiment.run_baseline(area, area)


def test_recall_and_precision_count_metres():
    transform = from_origin(0, 1200, metrics.WORK_RES_M, metrics.WORK_RES_M)
    street = gpd.GeoDataFrame(geometry=[LineString([(0, 600), (1200, 600)])], crs=CRS)
    detected = np.zeros((1000, 1000), bool)
    detected[500, :500] = True  # Half of the street is found.
    detected[100, :500] = True  # A false street of the same length.
    to_truth = metrics.distance_to_roads(street, detected.shape, transform)
    assert metrics.recall(street, detected, transform) == pytest.approx(0.5, abs=0.01)
    nothing = np.zeros_like(detected)
    assert metrics.precision(detected, to_truth, nothing) == pytest.approx(0.5, abs=0.01)


def test_short_and_empty_detections_are_dropped():
    score = np.zeros((200, 200), "float32")
    assert not centerlines(score, 0.5).any()
    score[50:56, 20:35] = 1  # 18 m long: a driveway, not a street.
    score[120:126, 10:190] = 1
    lines = centerlines(score, 0.5)
    assert not lines[:100].any() and lines[100:].any()
