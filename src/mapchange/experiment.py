"""Score street detections on an area that the model has never seen."""

from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import geopandas as gpd
import numpy as np
from shapely.geometry import box

from . import metrics
from .baseline import Area, centerlines, cross_predict, predict, train, training_target
from .compare import added_roads
from .config import Config
from .features import compute_features, read_image
from .labels import LABELS, load_labels, split_streets

# The steps are finer near 1, because a U-Net is usually very sure of its answers.
THRESHOLDS = [*np.round(np.arange(0.2, 0.91, 0.05), 2), 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
AMBIGUOUS_M = 10.0


@dataclass
class Scene:
    config: Config
    image: np.ndarray
    area: Area
    streets: dict[str, gpd.GeoDataFrame]  # main streets on each OSM date
    fair: np.ndarray  # pixels where detections can be scored
    to_ambiguous: np.ndarray


def load_scene(config: Config, with_features: bool = True) -> Scene:
    image, transform, crs = read_image(config.imagery_path)
    streets = {}
    for label in config.osm_dates:
        roads = gpd.read_file(config.osm_path(label)).to_crs(crs)
        streets[label] = roads[roads["role"] == "main"]
    ambiguous = roads[roads["role"] == "ambiguous"]
    features = compute_features(image) if with_features else None
    area = Area(image.shape[:2], transform, streets["imagery"], ambiguous, features)
    border = gpd.GeoSeries([box(*config.bbox)], crs="EPSG:4326").to_crs(crs).iloc[0]
    fair = metrics.scoring_area(border, area.shape, transform)
    to_ambiguous = metrics.distance_to_roads(ambiguous, area.shape, transform)
    return Scene(config, image, area, streets, fair, to_ambiguous)


def score_streets(scene: Scene, detected: np.ndarray, streets: gpd.GeoDataFrame) -> dict:
    """Ordinary road detection score, without the map change question."""
    to_truth = metrics.distance_to_roads(streets, scene.area.shape, scene.area.transform)
    on_ambiguous = (scene.to_ambiguous <= AMBIGUOUS_M) & (to_truth > metrics.MATCH_M)
    p = metrics.precision(detected, to_truth, on_ambiguous | ~scene.fair)
    r = metrics.recall(streets, detected, scene.area.transform)
    return {"precision": p, "recall": r, "f1": metrics.f1(p, r)}


def choose_threshold(
    scene: Scene, score: np.ndarray, verbose: bool = False, close_px: int = 7
) -> tuple[float, dict]:
    """Pick the threshold with the best F1. The score must come from pixels not trained on."""
    results = {
        float(t): score_streets(scene, centerlines(score, t, close_px), scene.streets["imagery"])
        for t in THRESHOLDS
    }
    best = max(results, key=lambda t: results[t]["f1"])
    if verbose:
        for t, values in results.items():
            mark = "  best" if t == best else ""
            print(score_line(f"  threshold {t}", values) + f"  F1 {values['f1']:.3f}{mark}")
    return best, results[best]


def score_changes(scene: Scene, detected: np.ndarray) -> tuple[dict, np.ndarray]:
    """Pretend that the map is still the old one. Are the new streets found?

    A candidate is a detection far from every street and driveway of the old map. It is correct
    if OSM has a street there today.
    """
    old, new_map = scene.streets["before"], scene.streets["after"]
    new = added_roads(old, new_map, scene.config.match_tolerance_m)
    shape, transform = scene.area.shape, scene.area.transform
    to_old = metrics.distance_to_roads(old, shape, transform)
    to_new_map = metrics.distance_to_roads(new_map, shape, transform)

    candidates = detected & (to_old > scene.config.match_tolerance_m)
    candidates &= scene.fair & (scene.to_ambiguous > AMBIGUOUS_M)
    result = {
        "precision": metrics.precision(candidates, to_new_map, np.zeros(shape, bool)),
        "recall_all_new": metrics.recall(new, detected, transform),
        "new_km": new.length.sum() / 1000,
        "candidate_km": candidates.sum() * metrics.WORK_RES_M / 1000,
    }
    if scene.config.labels_path.exists():
        pieces = load_labels(scene.config.labels_path, split_streets(new))
        for label in LABELS:
            group = pieces[pieces["label"] == label]
            result[f"{label}_km"] = group.length.sum() / 1000
            result[f"recall_{label}"] = metrics.recall(group, detected, transform)
    return result, candidates


def draw_result(scene: Scene, detected: np.ndarray, candidates: np.ndarray, method: str) -> None:
    """Photo with hits (blue), missed streets (pink) and false alarms (orange)."""
    shape, transform = scene.area.shape, scene.area.transform
    today = scene.streets["after"]
    to_today = metrics.distance_to_roads(today, shape, transform)
    rows, cols, _ = metrics.sample_lines(today, shape, transform)
    missed = np.zeros(shape, bool)
    far = metrics.distance_to_mask(detected)[rows, cols] > metrics.MATCH_M
    missed[rows[far], cols[far]] = True

    canvas = (np.clip(scene.image[..., 2::-1] * 0.75, 0, 1) * 255).astype("uint8").copy()
    hit = detected & (to_today <= metrics.MATCH_M)
    alarm = candidates & (to_today > metrics.MATCH_M)
    for mask, bgr in ((missed, (149, 45, 255)), (hit, (243, 211, 25)), (alarm, (0, 120, 255))):
        canvas[cv2.dilate(mask.astype("uint8"), np.ones((5, 5), "uint8")) > 0] = bgr
    path = scene.config.output_dir / f"{scene.config.name}_{method}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"      saved {path}  (blue: found, pink: missed, orange: false alarm)")


def score_line(name: str, values: dict) -> str:
    return f"      {name:<34} precision {values['precision']:.2f}  recall {values['recall']:.2f}"


def report_test(scene: Scene, detected: np.ndarray, method: str, details: dict) -> dict:
    """Print the test scores and save them with a picture. Every method uses this same code."""
    config = scene.config
    old = score_streets(scene, detected, scene.streets["after"])
    old["recall"] = metrics.recall(scene.streets["before"], detected, scene.area.transform)
    old.pop("f1")  # Precision and recall use different street sets here, so F1 has no meaning.
    changes, candidates = score_changes(scene, detected)
    print(score_line("all streets (recall: old ones)", old))
    print(score_line("map changes", {**changes, "recall": changes["recall_all_new"]}))
    for label in LABELS:
        if f"recall_{label}" in changes:
            km, value = changes[f"{label}_km"], changes[f"recall_{label}"]
            print(f"        new, {label:<20} {km:5.2f} km    recall {value:.2f}")

    print("[3/3] Result files")
    draw_result(scene, detected, candidates, method)
    report = {
        "method": method,
        "test_area": config.name,
        "match_m": metrics.MATCH_M,
        **details,
        "test_streets": old,
        "test_changes": changes,
    }
    path = config.output_dir / f"{config.name}_{method}.json"
    # NaN is not valid JSON, so an empty group is written as null.
    clean = json.loads(json.dumps(report, default=float), parse_constant=lambda _: None)
    path.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    print(f"      saved {path}")
    return clean


def run_baseline(dev: Config, test: Config) -> dict:
    if dev.name == test.name:
        raise ValueError("train and test areas must be different")
    print(f"[1/3] Train and tune on {dev.name}")
    scene = load_scene(dev)
    threshold, dev_score = choose_threshold(scene, cross_predict(scene.area))
    model = train(scene.area.features, training_target(scene.area))
    print(score_line("held-out strips", dev_score) + f"  threshold {threshold:.2f}")

    print(f"[2/3] Score once on {test.name}")
    scene = load_scene(test)
    detected = centerlines(predict(model, scene.area.features), threshold)
    details = {"train_area": dev.name, "threshold": threshold, "dev_held_out": dev_score}
    return report_test(scene, detected, "baseline", details)
