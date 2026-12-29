"""Baseline without deep learning: classify each pixel, then keep long thin shapes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import rasterize
from skimage.measure import label as connected_parts
from skimage.measure import regionprops
from skimage.morphology import skeletonize
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import WORK_RES_M

ROAD, BACKGROUND, IGNORE = 1, 0, 255
ROAD_HALF_WIDTH_M = 3.0
UNSURE_HALF_WIDTH_M = 12.0
MIN_CENTERLINE_M = 40


@dataclass
class Area:
    """One study area, ready for training or prediction."""

    shape: tuple[int, int]
    transform: Affine
    main: gpd.GeoDataFrame  # streets that the photo should show
    ambiguous: gpd.GeoDataFrame  # driveways, parking aisles, tracks
    features: np.ndarray | None = None  # (rows, cols, n_features), only for the baseline


def road_target(
    shape: tuple[int, int],
    transform: Affine,
    main: gpd.GeoDataFrame,
    *unsure: gpd.GeoDataFrame,
) -> np.ndarray:
    """Turn OSM centre lines into pixel labels.

    OSM gives a line, not a width. Pixels near the line are road, pixels far away are not, and
    the ring between them is ignored instead of guessed. Streets in `unsure` are ignored too.
    """

    def near(roads: gpd.GeoDataFrame, distance: float) -> np.ndarray:
        if roads.empty:
            return np.zeros(shape, bool)
        shapes = roads.geometry.buffer(distance)
        return rasterize(shapes, out_shape=shape, transform=transform).astype(bool)

    target = np.full(shape, BACKGROUND, dtype="uint8")
    for roads in (main, *unsure):
        target[near(roads, UNSURE_HALF_WIDTH_M)] = IGNORE
    target[near(main, ROAD_HALF_WIDTH_M)] = ROAD
    return target


def training_target(area: Area) -> np.ndarray:
    return road_target(area.shape, area.transform, area.main, area.ambiguous)


def train(
    features: np.ndarray, target: np.ndarray, per_class: int = 150_000, seed: int = 0
) -> HistGradientBoostingClassifier:
    rng = np.random.default_rng(seed)
    picked = []
    for value in (ROAD, BACKGROUND):
        index = np.flatnonzero(target == value)
        if index.size == 0:
            raise ValueError("the training area needs both road and background pixels")
        picked.append(rng.choice(index, min(per_class, index.size), replace=False))
    index = np.concatenate(picked)
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
    )
    return model.fit(features.reshape(-1, features.shape[-1])[index], target.ravel()[index])


def predict(model: HistGradientBoostingClassifier, features: np.ndarray) -> np.ndarray:
    rows = [model.predict_proba(row_block.reshape(-1, features.shape[-1]))[:, 1]
            for row_block in np.array_split(features, 16)]  # fmt: skip
    score = np.concatenate(rows).reshape(features.shape[:2]).astype("float32")
    return cv2.GaussianBlur(score, (0, 0), 2.0 / WORK_RES_M)


def cross_predict(area: Area, folds: int = 4) -> np.ndarray:
    """Score every pixel with a model that never saw its part of the area.

    Folds are vertical strips. Random pixels would leak, because neighbours look the same.
    """
    target = training_target(area)
    strips = np.array_split(np.arange(area.shape[1]), folds)
    score = np.empty(area.shape, dtype="float32")
    for strip in strips:
        held_out = target.copy()
        held_out[:, strip] = IGNORE
        model = train(area.features, held_out)
        score[:, strip] = predict(model, area.features[:, strip])
    return score


def centerlines(score: np.ndarray, threshold: float, close_px: int = 7) -> np.ndarray:
    """Return a one-pixel-wide mask of street centre lines.

    close_px=7 (8 m) repairs broken road surfaces, but it also joins the two sides of a divided
    road. Use 3 when the score already describes centre lines.
    """
    mask = (score >= threshold).astype("uint8")
    # Close gaps from cars and shadows, then drop thin bridges to driveways.
    close, open_ = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s)) for s in (close_px, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_)
    skeleton = skeletonize(mask.astype(bool))

    parts = connected_parts(skeleton, connectivity=2)
    keep = np.zeros(parts.max() + 1, bool)
    for part in regionprops(parts):
        keep[part.label] = part.area * WORK_RES_M >= MIN_CENTERLINE_M
    return keep[parts]
