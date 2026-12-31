import hashlib
from types import SimpleNamespace

import geopandas as gpd
import pytest
from conftest import CRS, LEFT, NEW_Y, ROAD_Y
from shapely.geometry import LineString

from mapchange import weights

pytest.importorskip("torch")
from mapchange.publish import read_decisions, suggestion_id  # noqa: E402

HEAD = "rank,kind,confidence,length_m,decision,age_wrong\n"


def test_id_stays_for_the_same_line_only():
    line = LineString([(-97.5, 30.4), (-97.6, 30.5)])
    moved = LineString([(-97.5, 30.4), (-97.6, 30.501)])
    assert suggestion_id("new_street", line) == suggestion_id("new_street", line)
    assert suggestion_id("new_street", line) != suggestion_id("new_street", moved)
    assert suggestion_id("new_street", line) != suggestion_id("old_unmapped", line)


def test_decisions_are_not_used_for_a_changed_list(tmp_path):
    shapes = [LineString([(LEFT, y), (LEFT + 100, y)]) for y in (NEW_Y, ROAD_Y)]
    facts = {"rank": [1, 2], "kind": "new_street", "length_m": [100.0, 100.0]}
    lines = gpd.GeoDataFrame(facts, geometry=shapes, crs=CRS)
    path = tmp_path / "r.csv"
    assert read_decisions(path, lines) == [{}, {}]
    path.write_text(HEAD + "1,new_street,0.9,100.0,accept,yes\n")
    assert read_decisions(path, lines) == [{"decision": "accept", "age_wrong": True}, {}]
    path.write_text(HEAD + "1,new_street,0.9,100.0,accept,no\n2,new_street,0.9,60.0,reject,no\n")
    assert read_decisions(path, lines) == [{}, {}]


def test_a_damaged_download_is_not_kept(tmp_path, monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, size):
            return [b"mo", b"del"]

    monkeypatch.setattr(weights, "requests", SimpleNamespace(get=lambda *a, **k: Response()))
    dest = tmp_path / "models/m.pt"
    with pytest.raises(ValueError, match="not the expected file"):
        weights.download_weights(dest, sha256="0" * 64)
    assert list(dest.parent.iterdir()) == []
    good = hashlib.sha256(b"model").hexdigest()
    assert weights.download_weights(dest, sha256=good).read_bytes() == b"model"
