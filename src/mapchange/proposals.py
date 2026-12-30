"""Turn model scores into a ranked list of map suggestions that a person can check."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from scipy import ndimage
from sklearn.linear_model import LogisticRegression

from . import metrics
from .baseline import centerlines
from .experiment import AMBIGUOUS_M, Scene
from .features import WORK_RES_M
from .labels import split_streets
from .vectorize import trace_lines

# Lower than the tuned threshold. A doubtful line costs little here, because it goes to the end of
# the list, but a line that is never proposed cannot be accepted.
CANDIDATE_THRESHOLD = 0.15
MIN_LENGTH_M = 20.0
SAMPLE_M = 2.0
MAX_WIDTH_M = 12.0
GROUP_GAP_M = 25.0

NEW = "new_street"  # in the photo, but not in the older photo
UNMAPPED = "old_unmapped"  # in both photos, so the map has missed it for years
MISSING = "missing_in_map"  # there is no older photo to tell the two apart
NOT_SEEN = "not_in_photo"  # in the map, but the photo shows no street


@dataclass
class Scores:
    """Model output for one photo on the 1.2 m grid."""

    center: np.ndarray
    surface: np.ndarray
    transform: Affine


@dataclass
class Confidence:
    """Logistic regression with two inputs that a reviewer can understand."""

    surface: float
    width: float
    intercept: float

    def __call__(self, lines: pd.DataFrame) -> np.ndarray:
        z = _inputs(lines) @ np.array([self.surface, self.width]) + self.intercept
        return 1 / (1 + np.exp(-z))

    def save(self, path: Path, **details) -> None:
        text = json.dumps({**asdict(self), **details}, indent=2)
        path.write_text(text + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Confidence:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return cls(saved["surface"], saved["width"], saved["intercept"])


def _inputs(lines: pd.DataFrame) -> np.ndarray:
    p = lines["surface_score"].to_numpy()
    return np.c_[np.log((p + 0.01) / (1.01 - p)), lines["width_m"].clip(0, MAX_WIDTH_M)]


def _mean_along(lines: gpd.GeoDataFrame, grid: np.ndarray, transform: Affine, how="mean"):
    """Average the grid values under each line. A line outside the grid gets NaN."""
    rows, cols, owner = metrics.sample_lines(lines, grid.shape, transform, SAMPLE_M)
    values = pd.Series(grid[rows, cols].astype(float)).groupby(owner).agg(how)
    return values.reindex(range(len(lines))).to_numpy()


def find_lines(scores: Scores, crs) -> gpd.GeoDataFrame:
    mask = centerlines(scores.center, CANDIDATE_THRESHOLD, close_px=3)
    return trace_lines(mask, scores.transform, crs)


def describe(lines: gpd.GeoDataFrame, scores: Scores) -> gpd.GeoDataFrame:
    """Add what the model saw under each line: how sure it is, and how wide the road is."""
    road = ndimage.distance_transform_edt(scores.surface > 0.5) * WORK_RES_M
    width = 2 * ndimage.maximum_filter(road, 3)  # The line can be one pixel beside the middle.
    return lines.assign(
        length_m=lines.length,
        surface_score=_mean_along(lines, scores.surface, scores.transform),
        width_m=_mean_along(lines, width, scores.transform, "median"),
    )


def _judgeable(lines: gpd.GeoDataFrame, scene: Scene) -> np.ndarray:
    """Leave out lines on the border and on service roads, as in every other score."""
    transform = scene.area.transform
    fair = _mean_along(lines, scene.fair, transform)
    service = _mean_along(lines, scene.to_ambiguous <= AMBIGUOUS_M, transform)
    return (lines.length >= MIN_LENGTH_M) & (fair > 0.9) & (service < 0.5)


def is_street(lines: gpd.GeoDataFrame, streets: gpd.GeoDataFrame, scene: Scene) -> np.ndarray:
    """True if at least half of the line lies on one of the streets."""
    distance = metrics.distance_to_roads(streets, scene.area.shape, scene.area.transform)
    return _mean_along(lines, distance <= metrics.MATCH_M, scene.area.transform) >= 0.5


def fit_confidence(scene: Scene, scores: Scores) -> tuple[Confidence, dict]:
    """Learn the confidence on the development area.

    Every detected line is used, as if the map were empty. The lines that are really missing from
    the map are too few to learn from.
    """
    lines = describe(find_lines(scores, scene.streets["after"].crs), scores)
    lines = lines[_judgeable(lines, scene)].reset_index(drop=True)
    truth = is_street(lines, scene.streets["after"], scene)
    model = LogisticRegression().fit(_inputs(lines), truth)
    (surface, width), intercept = model.coef_[0], model.intercept_[0]
    details = {"fitted_on": scene.config.name, "lines": len(lines), "wrong": int((~truth).sum())}
    return Confidence(float(surface), float(width), float(intercept)), details


def _group(lines: gpd.GeoDataFrame) -> np.ndarray:
    """Number the clusters of nearby lines, so that one new estate reads as one place."""
    if lines.empty:
        return np.zeros(0, int)
    clusters = gpd.GeoSeries([lines.buffer(GROUP_GAP_M / 2).union_all()], crs=lines.crs).explode()
    clusters = gpd.GeoDataFrame(geometry=clusters.reset_index(drop=True), crs=lines.crs)
    found = lines[["geometry"]].sjoin(clusters, predicate="intersects")["index_right"]
    return found[~found.index.duplicated()].reindex(lines.index).to_numpy() + 1


def missing_streets(
    scene: Scene,
    known: gpd.GeoDataFrame,
    scores: Scores,
    confidence: Confidence,
    older: Scores | None = None,
) -> gpd.GeoDataFrame:
    """Streets in the photo that the known map does not have, most certain first."""
    lines = find_lines(scores, known.crs)
    if len(known):
        near = known.buffer(scene.config.match_tolerance_m).union_all()
        lines = lines.assign(geometry=lines.difference(near)).explode(ignore_index=True)
    lines = lines[~lines.is_empty].reset_index(drop=True)
    lines = lines[_judgeable(lines, scene)].reset_index(drop=True)
    lines = describe(lines, scores)
    lines["confidence"] = confidence(lines)
    lines["kind"] = MISSING if older is None else kind_from_older_photo(lines, older)
    lines["group"] = _group(lines)
    return lines


def kind_from_older_photo(lines: gpd.GeoDataFrame, older: Scores) -> np.ndarray:
    mask = centerlines(older.center, CANDIDATE_THRESHOLD, close_px=3)
    there = metrics.distance_to_mask(mask) <= metrics.MATCH_M
    share = _mean_along(lines, there, older.transform)
    # A line outside the older photo has share NaN, and nothing is known about its age.
    return np.select([share >= 0.5, share < 0.5], [UNMAPPED, NEW], MISSING)


def unseen_streets(scene: Scene, known: gpd.GeoDataFrame, scores: Scores) -> gpd.GeoDataFrame:
    """The other direction: streets in the map where the model sees no street."""
    pieces = split_streets(known)
    reach = 2 * round(metrics.MATCH_M / WORK_RES_M) + 1
    best = ndimage.maximum_filter(scores.center, reach)
    pieces["confidence"] = 1 - _mean_along(pieces, best, scores.transform)
    fair = _mean_along(pieces, scene.fair, scene.area.transform) > 0.9
    keep = fair & (pieces["confidence"] > 0.5) & (pieces.length >= MIN_LENGTH_M)
    pieces = pieces[keep].reset_index(drop=True)
    return pieces.assign(kind=NOT_SEEN, length_m=pieces.length, group=_group(pieces))


def precision_at(ranked: np.ndarray, k: int) -> float:
    """Share of correct answers in the first k. NaN if the list is shorter than k."""
    return float(np.mean(ranked[:k])) if len(ranked) >= k else float("nan")


def rank(lines: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    order = ["confidence", "length_m"]
    lines = lines.sort_values(order, ascending=False).reset_index(drop=True)
    lines.insert(0, "rank", lines.index + 1)
    return lines


def write_geojson(lines: gpd.GeoDataFrame, path: Path) -> None:
    columns = ["rank", "kind", "confidence", "length_m", "width_m", "group", "geometry"]
    result = lines.reindex(columns=columns).to_crs("EPSG:4326")
    result = result.round({"confidence": 3, "length_m": 1, "width_m": 1})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.to_json(drop_id=True), encoding="utf-8")
