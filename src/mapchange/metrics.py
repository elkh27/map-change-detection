"""Score detected centre lines against OSM streets, in metres of street."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import rasterize
from rasterio.transform import rowcol
from scipy.ndimage import distance_transform_edt

from .features import WORK_RES_M

MATCH_M = 6.0  # A detection this close to the OSM centre line is the same street.


def distance_to_mask(mask: np.ndarray) -> np.ndarray:
    """Distance in metres from every pixel to the nearest True pixel."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return distance_transform_edt(~mask) * WORK_RES_M


def distance_to_roads(roads: gpd.GeoDataFrame, shape: tuple, transform: Affine) -> np.ndarray:
    mask = np.zeros(shape, bool)
    if len(roads):
        rows, cols, _ = sample_lines(roads, shape, transform, step_m=WORK_RES_M / 2)
        mask[rows, cols] = True
    return distance_to_mask(mask)


def sample_lines(
    roads: gpd.GeoDataFrame, shape: tuple, transform: Affine, step_m: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Put a point every step_m along the streets. Return rows, cols and the street index."""
    xs, ys, owner = [], [], []
    for i, line in enumerate(roads.geometry):
        for distance in np.arange(step_m / 2, line.length, step_m):
            point = line.interpolate(distance)
            xs.append(point.x)
            ys.append(point.y)
            owner.append(i)
    rows, cols = (np.asarray(v, dtype=int) for v in rowcol(transform, xs, ys))
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    return rows[inside], cols[inside], np.asarray(owner)[inside]


def recall(roads: gpd.GeoDataFrame, detected: np.ndarray, transform: Affine) -> float:
    """Share of street length that has a detection within MATCH_M."""
    if roads.empty:
        return float("nan")
    rows, cols, _ = sample_lines(roads, detected.shape, transform)
    return float((distance_to_mask(detected)[rows, cols] <= MATCH_M).mean())


def precision(detected: np.ndarray, to_truth: np.ndarray, skip: np.ndarray) -> float:
    """Share of detected length within MATCH_M of a true street. Pixels in skip do not count."""
    counted = detected & ~skip
    return float((to_truth[counted] <= MATCH_M).mean()) if counted.any() else float("nan")


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def scoring_area(
    bounds_polygon, shape: tuple, transform: Affine, margin_m: float = 12
) -> np.ndarray:
    """True where detections can be judged fairly.

    OSM is cut at the study area border but the photo goes a few metres further, so a correct
    detection at the border would look like a false alarm.
    """
    inner = bounds_polygon.buffer(-margin_m)
    return rasterize([inner], out_shape=shape, transform=transform).astype(bool)
