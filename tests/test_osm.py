import pytest
from conftest import ROAD_Y, way

from mapchange import osm


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_query_uses_overpass_axis_order_and_date():
    query = osm.build_query((-97.5, 30.4, -97.4, 30.5), "2022-06-11T00:00:00Z")
    assert "(30.4,-97.5,30.5,-97.4)" in query
    assert '[date:"2022-06-11T00:00:00Z"]' in query


def test_ways_are_clipped_and_given_a_role(bbox):
    payload = {"elements": [way(1, ROAD_Y), way(2, ROAD_Y - 50, highway="service")]}
    roads = osm.parse_ways(payload, bbox).to_crs("EPSG:26914")
    assert dict(zip(roads.osm_id, roads.role, strict=True)) == {1: "main", 2: "ambiguous"}
    # Each way is 500 m long, but only about 400 m is inside the study area. The 2% margin is
    # real: a lon/lat rectangle is slightly rotated against the UTM grid.
    assert roads.length.tolist() == pytest.approx([400, 400], rel=0.02)


def test_timeout_hidden_in_a_200_answer_is_an_error(monkeypatch):
    payload = {"elements": [], "remark": "runtime error: Query timed out"}
    monkeypatch.setattr(osm.requests, "post", lambda *a, **k: FakeResponse(200, payload))
    with pytest.raises(osm.OverpassError, match="timed out"):
        osm.request_overpass("q")


def test_busy_server_is_retried_with_a_wait(monkeypatch):
    answers = [FakeResponse(429), FakeResponse(200, {"elements": []})]
    waits = []
    monkeypatch.setattr(osm.requests, "post", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(osm.time, "sleep", waits.append)
    assert osm.request_overpass("q") == {"elements": []}
    assert waits == [30]
