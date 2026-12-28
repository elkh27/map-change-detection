"""Hand-made image features for the baseline. No learning happens here."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling

WORK_RES_M = 1.2  # A local street is 6-8 pixels wide here, and there are 4x fewer pixels.
LINE_LENGTH_M = 30
ORIENTATIONS = 12


def read_image(path: Path) -> tuple[np.ndarray, Affine, object]:
    """Return a float32 (rows, cols, 4) image in 0-1 at WORK_RES_M, its transform and its CRS."""
    with rasterio.open(path) as src:
        factor = WORK_RES_M / src.res[0]
        height, width = round(src.height / factor), round(src.width / factor)
        image = src.read(out_shape=(src.count, height, width), resampling=Resampling.average)
        transform = src.transform * Affine.scale(src.width / width, src.height / height)
        return np.moveaxis(image, 0, -1).astype("float32") / 255, transform, src.crs


def _line_kernel(length_px: int, angle_deg: float) -> np.ndarray:
    size = length_px | 1
    kernel = np.zeros((size, size), dtype="float32")
    half = (size - 1) / 2
    dx, dy = np.cos(np.radians(angle_deg)) * half, np.sin(np.radians(angle_deg)) * half
    start = (round(half - dx), round(half - dy))
    end = (round(half + dx), round(half + dy))
    cv2.line(kernel, start, end, 1.0, 1)
    return kernel / kernel.sum()


def _mean_std(band: np.ndarray, filter_fn) -> tuple[np.ndarray, np.ndarray]:
    mean = filter_fn(band)
    variance = filter_fn(band * band) - mean * mean
    return mean, np.sqrt(np.maximum(variance, 0))


def compute_features(image: np.ndarray) -> np.ndarray:
    """Return (rows, cols, n_features).

    Roofs, soil and pavement have similar colours. What separates a street is its shape:
    along one direction it stays the same for tens of metres, and across it, it does not.
    """
    red, green, blue, nir = (image[..., i] for i in range(4))
    brightness = (red + green + blue) / 3
    ndvi = (nir - red) / (nir + red + 1e-3)
    redness = red - blue  # Bare soil is redder than asphalt or concrete.
    layers = [red, green, blue, nir, ndvi, redness]

    for radius_m in (4, 10, 25):
        size = int(2 * radius_m / WORK_RES_M) | 1
        for band in (brightness, ndvi):
            layers += _mean_std(band, lambda b, s=size: cv2.blur(b, (s, s)))

    length_px = int(LINE_LENGTH_M / WORK_RES_M)
    for band in (brightness, ndvi):
        means, stds = [], []
        for i in range(ORIENTATIONS):
            kernel = _line_kernel(length_px, 180 * i / ORIENTATIONS)
            mean, std = _mean_std(band, lambda b, k=kernel: cv2.filter2D(b, -1, k))
            means.append(mean)
            stds.append(std)
        means, stds = np.stack(means), np.stack(stds)
        layers += [stds.min(0), stds.max(0), means.min(0), means.max(0)]
        best = stds.argmin(0)[None]
        layers.append(np.take_along_axis(means, best, 0)[0])
    return np.stack(layers, axis=-1).astype("float32")
