"""Run the model on an area and write the ranked suggestions, the review page and the scores."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from . import proposals as p
from .compare import added_roads
from .config import Config
from .experiment import Scene, load_scene
from .labels import LABELS, load_labels, split_streets
from .review import review_summary, write_review_page
from .unet import load_model, score_photo

TOP = (10, 20, 50, 100)
CONFIDENCE_BINS = [0, 0.5, 0.9, 1]


def calibrate(checkpoint: Path, dev: Config, out: Path) -> None:
    model, details, device = load_model(checkpoint)
    if dev.name != details["dev_area"]:
        raise ValueError(f"the confidence must be learned on {details['dev_area']}, not {dev.name}")
    print(f"[1/2] Predict {dev.name}, device: {device}")
    scene = load_scene(dev, with_features=False)
    confidence, facts = p.fit_confidence(scene, score_photo(model, device, dev.imagery_path))
    print(f"[2/2] Learned from {facts['lines']} lines, {facts['wrong']} of them wrong")
    out.parent.mkdir(parents=True, exist_ok=True)
    confidence.save(out, model=checkpoint.name, **facts)
    print(f"      saved {out}")


def backtest(scene: Scene, lines: gpd.GeoDataFrame) -> dict:
    """Pretend that the map is still the old one, and check the list against OSM of today."""
    correct = p.is_street(lines, scene.streets["after"], scene)
    bins = pd.cut(lines["confidence"], CONFIDENCE_BINS, include_lowest=True)
    table = lines.assign(correct=correct).groupby(bins, observed=False)
    return {
        "suggestions": len(lines),
        "correct": int(correct.sum()),
        # The score of a list in random order. The ranking is only useful if it beats this.
        "precision_random_order": float(correct.mean()) if len(lines) else float("nan"),
        **{f"precision_at_{k}": p.precision_at(correct, k) for k in TOP},
        "confidence_bins": [
            {
                "from": low,
                "to": high,
                "suggestions": len(group),
                "mean_confidence": float(group["confidence"].mean()),
                "share_correct": float(group["correct"].mean()),
            }
            for (_, group), low, high in zip(
                table, CONFIDENCE_BINS[:-1], CONFIDENCE_BINS[1:], strict=True
            )
        ],
    }


def check_ages(scene: Scene, scores: p.Scores, older: p.Scores) -> dict:
    """Streets that were on the old map existed at the older photo. Do they get that answer?"""
    lines = p.find_lines(scores, scene.streets["before"].crs)
    lines = lines[lines.length >= p.MIN_LENGTH_M].reset_index(drop=True)
    lines = lines[p.is_street(lines, scene.streets["before"], scene)].reset_index(drop=True)
    kinds = p.kind_from_older_photo(lines, older)
    return {
        "old_streets": len(lines),
        "share_called_old": float(np.average(kinds == p.UNMAPPED, weights=lines.length)),
    }


def check_unseen(scene: Scene, scores: p.Scores) -> dict:
    """Is "no street in the photo" right? The hand labels of the new streets have the answer."""
    streets = scene.streets
    new = added_roads(streets["before"], streets["after"], scene.config.match_tolerance_m)
    pieces = load_labels(scene.config.labels_path, split_streets(new))
    unseen = p.unseen_streets(scene, new, scores).merge(pieces[["piece_id", "label"]])
    counts = {label: int((unseen["label"] == label).sum()) for label in LABELS}
    return {"pieces": len(unseen), **counts}


@dataclass
class Prediction:
    """What the model saw in an area. It does not depend on the map that we compare with."""

    config: Config
    scene: Scene
    scores: p.Scores
    older: p.Scores | None
    photos: list[tuple[str, Path]]


def predict(model, device, config: Config) -> Prediction:
    scene = load_scene(config, with_features=False)
    scores = score_photo(model, device, config.imagery_path)
    photos = [(config.osm_dates["imagery"][:10], config.imagery_path)]
    older, older_path = None, config.older_imagery_path
    if older_path and older_path.exists():
        older = score_photo(model, device, older_path)
        photos.insert(0, (config.osm_dates["before"][:10], older_path))
    else:
        print("      no older photo, so new and old streets are not told apart")
    return Prediction(config, scene, scores, older, photos)


def compare_with_map(seen: Prediction, confidence: p.Confidence, map_date: str):
    """Return the ranked list of missing streets and the one of streets not in the photo."""
    if map_date not in seen.config.osm_dates:
        raise ValueError(f"{seen.config.name} has no '{map_date}' map")
    known = seen.scene.streets[map_date]
    missing = p.missing_streets(seen.scene, known, seen.scores, confidence, seen.older)
    return p.rank(missing), p.rank(p.unseen_streets(seen.scene, known, seen.scores))


def suggest(checkpoint: Path, confidence_path: Path, config: Config, map_date: str) -> dict:
    model, _, device = load_model(checkpoint)
    print(f"[1/3] Predict {config.name}, device: {device}")
    seen = predict(model, device, config)
    scene, scores, older = seen.scene, seen.scores, seen.older
    missing, unseen = compare_with_map(seen, p.Confidence.load(confidence_path), map_date)
    known = scene.streets[map_date]
    print(f"[2/3] Compare with OSM of {config.osm_dates[map_date][:10]}")
    lines = pd.concat([missing, unseen], ignore_index=True)
    report = {"area": config.name, "map": config.osm_dates[map_date][:10], "kinds": {}}
    for kind, group in lines.groupby("kind"):
        km = group["length_m"].sum() / 1000
        report["kinds"][kind] = {"count": len(group), "km": km}
        print(f"      {kind:<15} {len(group):4d} suggestions  {km:6.2f} km")
    if older is not None:
        report["age_check"] = check_ages(scene, scores, older)
        share = report["age_check"]["share_called_old"]
        print(f"      check: {share:.0%} of the streets on the old map are seen in the older photo")
    if map_date == "before":
        report["backtest"] = result = backtest(scene, missing)
        print(f"      backtest: {result['correct']} of {result['suggestions']} are in OSM today")
        for k in TOP:
            if len(missing) >= k:
                print(f"        precision of the first {k:<3} {result[f'precision_at_{k}']:.2f}")
        print(f"        precision in random order {result['precision_random_order']:.2f}")
        if config.labels_path.exists():
            report["not_in_photo_check"] = result = check_unseen(scene, scores)
            print(
                f"      new streets called 'not in photo': {result['pieces']} pieces, "
                f"{result['paved']} of them paved in the photo (wrong)"
            )

    print("[3/3] Result files")
    stem = config.output_dir / f"{config.name}_suggestions_{map_date}"
    p.write_geojson(lines, stem.with_suffix(".geojson"))
    review_csv = Path("labels") / f"{config.name}_review_{map_date}.csv"
    title = f"{config.name}: suggestions for the OSM map of {config.osm_dates[map_date][:10]}"
    write_review_page(lines, known, seen.photos, title, review_csv.name, stem.with_suffix(".html"))
    if review_csv.exists():
        report["review"] = review_summary(review_csv)
        print(f"      your review: {report['review']}")
    clean = json.loads(json.dumps(report, default=float), parse_constant=lambda _: None)
    stem.with_suffix(".json").write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    for suffix in (".html", ".geojson", ".json"):
        print(f"      saved {stem.with_suffix(suffix)}")
    return clean
