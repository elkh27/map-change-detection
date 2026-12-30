import json

import geopandas as gpd
import numpy as np
import pytest
from conftest import CRS, LEFT, NEW_Y, ROAD_Y, TOP
from rasterio.transform import from_origin
from shapely.geometry import LineString

from mapchange import proposals as p
from mapchange.baseline import Area
from mapchange.config import Config
from mapchange.experiment import Scene

SHAPE = (500, 500)
GRID = from_origin(LEFT, TOP, 1.2, 1.2)
PATH_Y = TOP - 420.0
SURE = p.Confidence(surface=1.5, width=0.4, intercept=-7.0)


def streets(*ys):
    lines = [LineString([(LEFT + 50, y), (LEFT + 550, y)]) for y in ys]
    return gpd.GeoDataFrame({"osm_id": range(len(ys))}, geometry=lines, crs=CRS)


def scores(*roads):
    """roads: (y, half width in pixels)"""
    center, surface = np.zeros(SHAPE), np.zeros(SHAPE)
    for y, half in roads:
        row = int((TOP - y) / 1.2)
        center[row - 1 : row + 2, 40:460] = 0.9
        surface[row - half : row + half + 1, 40:460] = 0.98
    return p.Scores(center, surface, GRID)


@pytest.fixture
def scene(bbox, tmp_path):
    dates = {"before": "2022-01-01", "imagery": "2024-01-01", "after": "2026-01-01"}
    config = Config("synthetic", bbox, "fake", dates, 10, tmp_path, tmp_path)
    maps = {"before": streets(ROAD_Y), "after": streets(ROAD_Y, NEW_Y)}
    area = Area(SHAPE, GRID, maps["before"], streets())
    return Scene(config, None, area, maps, np.ones(SHAPE, bool), np.full(SHAPE, np.inf))


def test_only_the_unmapped_street_is_suggested_and_a_narrow_path_ranks_last(scene):
    seen = scores((ROAD_Y, 6), (NEW_Y, 6), (PATH_Y, 1))
    lines = p.rank(p.missing_streets(scene, scene.streets["before"], seen, SURE))
    assert lines.geometry.centroid.y.tolist() == pytest.approx([NEW_Y, PATH_Y], abs=1.5)
    assert lines["confidence"].iloc[0] > 0.9 > lines["confidence"].iloc[1]
    assert lines["rank"].tolist() == [1, 2] and set(lines["kind"]) == {p.MISSING}
    assert p.is_street(lines, scene.streets["after"], scene).tolist() == [True, False]


def test_older_photo_tells_a_new_street_from_a_forgotten_one(scene):
    seen, older = scores((NEW_Y, 6), (PATH_Y, 6)), scores((PATH_Y, 6))
    lines = p.missing_streets(scene, scene.streets["before"], seen, SURE, older)
    tens = ((TOP - lines.geometry.centroid.y) / 10).round().astype(int)
    kinds = dict(zip(tens, lines["kind"], strict=True))
    assert kinds == {20: p.NEW, 42: p.UNMAPPED}


def test_a_line_outside_the_older_photo_has_no_age():
    far = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (50, 0)])], crs=CRS)
    assert p.kind_from_older_photo(far, scores((NEW_Y, 6))).tolist() == [p.MISSING]


def test_mapped_street_without_a_road_in_the_photo_is_reported(scene):
    unseen = p.unseen_streets(scene, scene.streets["after"], scores((ROAD_Y, 6)))
    assert set(unseen["kind"]) == {p.NOT_SEEN}
    assert unseen["length_m"].sum() == pytest.approx(500)
    assert unseen.geometry.centroid.y.tolist() == pytest.approx([NEW_Y] * len(unseen))


def test_no_road_in_the_photo_gives_an_empty_file(scene, tmp_path):
    lines = p.rank(p.missing_streets(scene, scene.streets["before"], scores(), SURE))
    p.write_geojson(lines, tmp_path / "x.geojson")
    assert json.loads((tmp_path / "x.geojson").read_text())["features"] == []


def test_confidence_is_saved_and_grows_with_width(tmp_path):
    SURE.save(tmp_path / "c.json", model="m")
    lines = gpd.GeoDataFrame({"surface_score": [0.9, 0.9], "width_m": [3.0, 9.0]})
    narrow, wide = p.Confidence.load(tmp_path / "c.json")(lines)
    assert narrow < wide


def test_precision_needs_a_long_enough_list():
    assert p.precision_at(np.array([True, True, False]), 2) == 1
    assert np.isnan(p.precision_at(np.array([True]), 2))
