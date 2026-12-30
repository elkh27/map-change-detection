import json

import geopandas as gpd
import pytest
from conftest import CRS, LEFT, NEW_Y, ROAD_Y
from shapely.geometry import LineString

from mapchange import proposals as p
from mapchange.config import Config
from mapchange.features import read_image
from mapchange.imagery import crop_to_bbox

pytest.importorskip("torch")
from mapchange import suggest as module  # noqa: E402


def white_road(model, device, path):
    """A stand-in for the U-Net: the streets in the synthetic photo are white."""
    image, transform, _ = read_image(path)
    road = (image[..., 0] > 0.9).astype(float)
    return p.Scores(road, road, transform)


def test_suggestions_from_photo_to_files(tile, bbox, tmp_path, monkeypatch):
    dates = {"before": "2022-01-01", "imagery": "2024-01-01", "after": "2026-01-01"}
    config = Config("synthetic", bbox, "new", dates, 10, tmp_path, tmp_path / "out", "old")
    crop_to_bbox(tile, bbox, config.imagery_path)
    crop_to_bbox(tile, bbox, config.older_imagery_path)  # The same photo: nothing was built.
    for label, ys in (("before", [ROAD_Y]), ("imagery", [ROAD_Y]), ("after", [ROAD_Y, NEW_Y])):
        lines = [LineString([(LEFT + 100, y), (LEFT + 500, y)]) for y in ys]
        roads = gpd.GeoDataFrame({"osm_id": range(len(ys))}, geometry=lines, crs=CRS)
        roads["role"] = "main"
        roads.to_file(config.osm_path(label))
    monkeypatch.setattr(module, "load_model", lambda path: (None, {}, "cpu"))
    monkeypatch.setattr(module, "score_photo", white_road)
    p.Confidence(1.5, 0.4, -7).save(tmp_path / "c.json")

    report = module.suggest(tmp_path / "m.pt", tmp_path / "c.json", config, "before")
    assert report["kinds"][p.UNMAPPED]["count"] == 1
    assert report["backtest"]["correct"] == 1
    assert report["age_check"]["share_called_old"] == 1
    saved = json.loads((tmp_path / "out/synthetic_suggestions_before.geojson").read_text())
    (feature,) = saved["features"]
    lon, lat = feature["geometry"]["coordinates"][0]
    assert bbox[0] - 0.001 < lon < bbox[2] + 0.001 and bbox[1] < lat < bbox[3]
    assert (tmp_path / "out/synthetic_suggestions_before.html").stat().st_size > 10_000

    report = module.suggest(tmp_path / "m.pt", tmp_path / "c.json", config, "after")
    assert report["kinds"] == {}
