"""Turn a one-pixel-wide mask of centre lines into clean street lines."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import shapely
from affine import Affine

SPUR_M = 15.0  # Shorter dead ends are driveways or skeleton noise.
SIMPLIFY_M = 1.0


def _pixel_links(mask: np.ndarray) -> np.ndarray:
    """Return an (n, 2, 2) array of links between neighbouring pixels, as (row, col) pairs."""
    links = []
    for down, right in ((0, 1), (1, 0), (1, 1), (1, -1)):
        rows, cols = np.nonzero(mask)
        r2, c2 = rows + down, cols + right
        ok = (r2 < mask.shape[0]) & (c2 >= 0) & (c2 < mask.shape[1])
        rows, cols, r2, c2 = rows[ok], cols[ok], r2[ok], c2[ok]
        ok = mask[r2, c2]
        if down and right:
            # Skip a diagonal that two straight steps already cover, or corners become triangles.
            ok &= ~(mask[rows, c2] | mask[r2, cols])
        links.append(np.stack([rows, cols, r2, c2], axis=1)[ok])
    return np.concatenate(links).reshape(-1, 2, 2)


def _merge(lines) -> np.ndarray:
    """Join lines that meet end to end. Junctions of three or more lines stay split."""
    merged = shapely.line_merge(shapely.multilinestrings(lines))
    return shapely.get_parts(merged)


def _drop_spurs(lines: np.ndarray, spur_m: float) -> np.ndarray:
    ends = np.concatenate([shapely.get_point(lines, 0), shapely.get_point(lines, -1)])
    _, which, count = np.unique(
        shapely.get_coordinates(ends).round(3), axis=0, return_inverse=True, return_counts=True
    )
    degree = count[which.ravel()].reshape(2, -1)
    # One free end and one end at a junction. A short line with two free ends is not a spur.
    is_spur = (degree.min(0) == 1) & (degree.max(0) > 1) & (shapely.length(lines) < spur_m)
    return lines[~is_spur]


def trace_lines(mask: np.ndarray, transform: Affine, crs, spur_m: float = SPUR_M):
    """Return one line per street section between junctions, in map coordinates."""
    links = _pixel_links(mask)
    if len(links) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    cols, rows = links[..., 1] + 0.5, links[..., 0] + 0.5
    points = np.stack([
        transform.a * cols + transform.b * rows + transform.c,
        transform.d * cols + transform.e * rows + transform.f,
    ], axis=-1)  # fmt: skip
    lines = _merge(shapely.linestrings(points))
    lines = _merge(_drop_spurs(lines, spur_m))
    return gpd.GeoDataFrame(geometry=shapely.simplify(lines, SIMPLIFY_M), crs=crs)
