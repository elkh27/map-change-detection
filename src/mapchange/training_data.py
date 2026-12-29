"""Prepare photos and labels for the deep model. This file needs no deep learning library."""

from __future__ import annotations

import time
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
from scipy.ndimage import distance_transform_edt
from shapely.geometry import box

from .baseline import IGNORE, ROAD, UNSURE_HALF_WIDTH_M, road_target
from .compare import added_roads
from .config import Config
from .imagery import fetch_imagery
from .osm import fetch_osm

MIN_GAP_M = 1000
CENTER_SIGMA_M = (
    1.8  # OSM lines are often a metre or two off, so the target is soft, not a hard line.
)
CENTER_MAX = 254  # 255 is IGNORE.


@dataclass
class Sample:
    """One whole area. Crops are cut from it at random during training."""

    name: str
    image: np.ndarray  # (rows, cols, 4) uint8, 0.6 m pixels
    target: np.ndarray  # (rows, cols) uint8: ROAD, BACKGROUND or IGNORE
    center: np.ndarray  # (rows, cols) uint8: 0 to 254 near a centre line, or IGNORE


def check_separation(train: list[Config], held_out: list[Config], min_gap_m=MIN_GAP_M) -> None:
    """Stop if a training area touches or is very near an area that is used to judge the model."""

    def shape(config: Config):
        return gpd.GeoSeries([box(*config.bbox)], crs="EPSG:4326").to_crs("EPSG:26914").iloc[0]

    for a in train:
        for b in held_out:
            gap = shape(a).distance(shape(b))
            if gap < min_gap_m:
                raise ValueError(f"{a.name} is only {gap:.0f} m from {b.name}; choose another area")


def fetch_area(config: Config, pause_s: float = 5) -> None:
    fetch_imagery(config.naip_item, config.bbox, config.imagery_path)
    for label, date in config.osm_dates.items():
        path = config.osm_path(label)
        if not path.exists():
            fetch_osm(config.bbox, date, path)
            time.sleep(pause_s)  # Overpass is a free shared server.


def center_target(
    shape: tuple[int, int], transform, main: gpd.GeoDataFrame, *unsure: gpd.GeoDataFrame
) -> np.ndarray:
    """Soft centre lines: 1 on the OSM line, falling to about 0 four metres away.

    The road target ignores a wide ring around each line, so nothing tells the model that the
    space between the two sides of a divided road is not road. Here that space is background.
    """
    if main.empty:
        value = np.zeros(shape, "uint8")
    else:
        lines = rasterio.features.rasterize(main.geometry, out_shape=shape, transform=transform)
        distance = distance_transform_edt(lines == 0) * transform.a
        value = np.round(CENTER_MAX * np.exp(-(distance**2) / (2 * CENTER_SIGMA_M**2)))
        value = value.astype("uint8")
    for roads in unsure:
        if not roads.empty:
            shapes = roads.geometry.buffer(UNSURE_HALF_WIDTH_M)
            near = rasterio.features.rasterize(shapes, out_shape=shape, transform=transform) == 1
            value[near & (value < CENTER_MAX // 10)] = IGNORE
    return value


def load_sample(config: Config) -> Sample:
    with rasterio.open(config.imagery_path) as src:
        image = np.moveaxis(src.read(), 0, -1)
        transform, crs = src.transform, src.crs
    osm = {k: gpd.read_file(config.osm_path(k)).to_crs(crs) for k in config.osm_dates}
    main = {k: roads[roads["role"] == "main"] for k, roads in osm.items()}
    ambiguous = osm["after"][osm["after"]["role"] == "ambiguous"]
    # A street mapped after the photo may already be visible in it, or may not. Calling it
    # "background" would teach the model to miss exactly the streets we are looking for.
    mapped_later = added_roads(main["imagery"], main["after"], config.match_tolerance_m)
    shape = image.shape[:2]
    target = road_target(shape, transform, main["imagery"], ambiguous, mapped_later)
    center = center_target(shape, transform, main["imagery"], ambiguous, mapped_later)

    # The photo is a little larger than the study area, and OSM is cut at the border.
    border = gpd.GeoSeries([box(*config.bbox)], crs="EPSG:4326").to_crs(crs)
    outside = rasterio.features.geometry_mask(border, shape, transform)
    target[outside] = IGNORE
    center[outside] = IGNORE
    return Sample(config.name, image, target, center)


def random_crop(
    sample: Sample, size: int, rng: np.random.Generator, road_share: float = 0.6
) -> tuple[np.ndarray, np.ndarray]:
    """Return a photo crop and its two labels as (size, size, 2): road and centre line.

    Most squares contain a street; the rest teach what is not a street.
    """
    rows, cols = sample.target.shape
    row, col = rng.integers(rows), rng.integers(cols)
    if rng.random() < road_share:
        for _ in range(200):
            if sample.target[row, col] == ROAD:
                break
            row, col = rng.integers(rows), rng.integers(cols)
    # Move the square so that the chosen pixel is not always in the middle.
    top = int(np.clip(row - rng.integers(size), 0, rows - size))
    left = int(np.clip(col - rng.integers(size), 0, cols - size))
    window = np.s_[top : top + size, left : left + size]
    return sample.image[window], np.stack([sample.target[window], sample.center[window]], -1)


def augment(
    image: np.ndarray, target: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Turn, mirror and change the light. Asphalt can be dark or bright, north can be anywhere."""
    turns = rng.integers(4)
    image, target = np.rot90(image, turns), np.rot90(target, turns)
    if rng.random() < 0.5:
        image, target = image[:, ::-1], target[:, ::-1]
    gain = rng.uniform(0.75, 1.25) * rng.uniform(0.93, 1.07, size=4)
    shift = rng.uniform(-15, 15)
    image = np.clip(image.astype("float32") * gain + shift, 0, 255).astype("float32")
    return image, target.copy()
