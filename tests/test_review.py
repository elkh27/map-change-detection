import json
import re

import geopandas as gpd
import pytest
from conftest import CRS, LEFT, NEW_Y, ROAD_Y
from shapely.geometry import LineString

from mapchange.review import review_summary, write_review_page


def frame(y, **columns):
    line = LineString([(LEFT + 100, y), (LEFT + 300, y)])
    return gpd.GeoDataFrame(columns, geometry=[line], crs=CRS)


def test_page_shows_both_photos_and_the_known_streets(tile, tmp_path):
    facts = {"rank": 1, "kind": "new_street", "confidence": 0.9, "length_m": 200.0, "group": 1}
    lines = frame(NEW_Y, **{k: [v] for k, v in facts.items()})
    photos = [("2022-01-01", tile), ("2024-01-01", tile)]
    dest = tmp_path / "page.html"
    title = "a </script> b"
    page = write_review_page(lines, frame(ROAD_Y), photos, title, "x.csv", dest).read_text()
    assert "a </script> b" not in page
    data = json.loads(re.search(r"const data = (.*);\n", page).group(1))
    assert data["dates"] == ["2022-01-01", "2024-01-01"]
    photo = data["items"][0]["photos"][1]
    # A 200 m street gets a 260 m photo, so 100 m is 231 of the 600 pixels.
    assert photo["line"][0][1] == pytest.approx(300, abs=3)
    assert photo["known"][0][0][1] == pytest.approx(531, abs=3)


def test_summary_ignores_the_top_k_of_a_review_with_gaps(tmp_path):
    path = tmp_path / "r.csv"
    head = "rank,kind,confidence,length_m,decision\n"
    path.write_text(head + "1,new_street,0.9,50,accept\n2,old_unmapped,0.8,50,unsure\n")
    assert review_summary(path, top=(2,))["missing_in_map"] == {
        "reviewed": 2, "accepted": 1, "accepted_in_top_2": 0.5,
    }  # fmt: skip
    path.write_text(head + "1,new_street,0.9,50,accept\n3,new_street,0.8,50,accept\n")
    assert "accepted_in_top_2" not in review_summary(path, top=(2,))["missing_in_map"]
    path.write_text(head.strip() + ",age_wrong\n1,new_street,0.9,50,accept,yes\n")
    assert review_summary(path)["missing_in_map"]["age_wrong"] == 1
    path.write_text(head + "1,new_street,0.9,50,yes\n")
    with pytest.raises(ValueError, match="yes"):
        review_summary(path)
