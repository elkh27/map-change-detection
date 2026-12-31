import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mapchange.api import SITE_DIR, create_app  # noqa: E402
from mapchange.review import review_summary  # noqa: E402


def feature(name, rank, confidence, kind="new_street", **more):
    facts = {"rank": rank, "kind": kind, "confidence": confidence, "length_m": 50.0, **more}
    line = {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}
    return {"type": "Feature", "id": name, "properties": facts, "geometry": line}


@pytest.fixture
def site(tmp_path):
    (tmp_path / "site/data").mkdir(parents=True)
    (tmp_path / "site/index.html").write_text("<title>map</title>")
    features = [
        feature("a", 1, 0.9),
        feature("b", 2, 0.4, "old_unmapped", decision="reject", age_wrong=False),
    ]
    content = {"type": "FeatureCollection", "list": {"id": "town"}, "features": features}
    (tmp_path / "site/data/town.geojson").write_text(json.dumps(content))
    return tmp_path


@pytest.fixture
def client(site):
    return TestClient(create_app(site / "site", site / "db/decisions.db"))


def test_filters(client):
    def ids(query):
        return [f["id"] for f in client.get(f"/data/town.geojson{query}").json()["features"]]

    assert ids("") == ["a", "b"]
    assert ids("?min_confidence=0.5") == ["a"]
    assert ids("?kind=old_unmapped") == ["b"]
    assert ids("?limit=1") == ["a"]
    assert client.get("/data/town.geojson?min_confidence=2").status_code == 422


def test_a_decision_survives_a_restart_and_replaces_the_earlier_one(client, site):
    url = "/data/town/decisions/b"
    assert client.put(url, json={"decision": "unsure"}).status_code == 200
    assert client.put(url, json={"decision": "accept", "age_wrong": True}).status_code == 200
    restarted = TestClient(create_app(site / "site", site / "db/decisions.db"))
    facts = restarted.get("/data/town.geojson").json()["features"][1]["properties"]
    assert (facts["decision"], facts["age_wrong"]) == ("accept", True)
    (town,) = restarted.get("/data/lists.json").json()["lists"]
    assert (town["suggestions"], town["decided"], town["accepted"]) == (2, 1, 1)


def test_wrong_requests_change_nothing(client):
    assert client.put("/data/town/decisions/a", json={"decision": "yes"}).status_code == 422
    assert client.put("/data/town/decisions/zz", json={"decision": "accept"}).status_code == 404
    assert client.put("/data/other/decisions/a", json={"decision": "accept"}).status_code == 404
    assert client.get("/data/..%2Fsecret.geojson").status_code == 404
    assert client.get("/data/lists.json").json()["lists"][0]["accepted"] == 0


def test_exported_csv_can_be_read_like_a_review_page_file(client, tmp_path):
    client.put("/data/town/decisions/a", json={"decision": "accept"})
    (tmp_path / "review.csv").write_bytes(client.get("/data/town/decisions.csv").content)
    summary = review_summary(tmp_path / "review.csv", top=(2,))["missing_in_map"]
    assert summary == {"reviewed": 2, "accepted": 1, "age_wrong": 0, "accepted_in_top_2": 0.5}


def test_the_server_needs_no_heavy_package():
    """The small image has only FastAPI, so an import of numpy here would break it."""
    code = (
        "import sys, mapchange.api; print([m for m in ('numpy', 'geopandas') if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ, check=True
    )
    assert done.stdout.strip() == "[]"


def test_the_published_files_work_with_the_api(tmp_path):
    client = TestClient(create_app(db_path=tmp_path / "decisions.db"))
    assert "<title>" in client.get("/").text
    lists = client.get("/data/lists.json").json()["lists"]
    offline = json.loads((SITE_DIR / "data/lists.json").read_text(encoding="utf-8"))["lists"]
    assert lists == offline and len(lists) >= 2
    for item in lists:
        content = client.get(f"/data/{item['id']}.geojson").json()
        assert len(content["features"]) == item["suggestions"]
        assert content["list"]["photos"] and content["known"]["coordinates"]
