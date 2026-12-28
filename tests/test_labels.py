import json
import re

import geopandas as gpd
import pytest
from conftest import LEFT, ROAD_Y
from shapely.geometry import LineString

from mapchange.labels import load_labels, split_streets, write_label_page


@pytest.fixture
def pieces():
    lines = [LineString([(LEFT + 100, ROAD_Y), (LEFT + 400, ROAD_Y)])]
    return split_streets(gpd.GeoDataFrame({"osm_id": [7]}, geometry=lines, crs="EPSG:26914"))


def test_long_street_is_cut_into_equal_pieces(pieces):
    assert pieces["piece_id"].tolist() == ["7-1", "7-2", "7-3"]
    assert pieces.length.tolist() == pytest.approx([100, 100, 100])


def test_two_parts_of_one_way_get_different_ids():
    lines = [LineString([(500, 0), (560, 0)]), LineString([(0, 0), (60, 0)])]
    streets = gpd.GeoDataFrame({"osm_id": [7, 7]}, geometry=lines, crs="EPSG:26914")
    result = split_streets(streets)
    assert result["piece_id"].tolist() == ["7-1", "7-2"]
    assert result.geometry.iloc[0].bounds[0] == 0  # Order comes from position, not from input.


def test_incomplete_labels_are_rejected(pieces, tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("piece_id,label\n7-1,paved\n7-2,not_visible\n")
    with pytest.raises(ValueError, match="1 of 3"):
        load_labels(path, pieces)
    path.write_text("piece_id,label\n7-1,paved\n7-2,not_visible\n7-3,maybe\n")
    with pytest.raises(ValueError, match="maybe"):
        load_labels(path, pieces)


def test_label_page_draws_the_line_in_the_middle(tile, pieces, tmp_path):
    page = write_label_page(tile, pieces, "x.csv", tmp_path / "page.html").read_text()
    items = json.loads(re.search(r"const items = (.*);\n", page).group(1))
    assert len(items) == 3
    (x0, y0), (x1, y1) = items[1]["line"]
    assert (x0 + x1) / 2 == pytest.approx(300, abs=3)
    assert y0 == pytest.approx(300, abs=3) and y1 == pytest.approx(300, abs=3)
