import matplotlib.image as mpimg
import numpy as np
import pytest
import rasterio
from conftest import NEW_Y, ROAD_Y, way

from mapchange import cli, imagery, osm
from mapchange.config import Config


@pytest.fixture
def config(bbox, tmp_path):
    return Config(
        name="synthetic",
        bbox=bbox,
        naip_item="fake",
        osm_dates={"before": "2022-01-01", "imagery": "2024-01-01", "after": "2026-01-01"},
        match_tolerance_m=10,
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
    )


def test_full_run_finds_the_added_street(config, tile, monkeypatch):
    calls = []

    def fake_overpass(query):
        calls.append(query)
        ways = [way(1, ROAD_Y)]
        if '[date:"2026' in query:
            ways.append(way(2, NEW_Y))
        return {"elements": ways}

    monkeypatch.setattr(imagery, "signed_image_url", lambda item: tile)
    monkeypatch.setattr(osm, "request_overpass", fake_overpass)

    stats = cli.run(config)
    assert stats["before_km"] == pytest.approx(0.4, rel=0.02)
    assert stats["added_km"] == pytest.approx(0.4, rel=0.02)
    assert stats["added_by_imagery_km"] == 0

    # The second run uses the cache and sends nothing to the server.
    assert cli.run(config) == stats
    assert len(calls) == 3

    # Streets land on the bright pavement in the photo, so the CRS handling is right.
    roads = osm.fetch_osm(config.bbox, "unused", config.osm_path("after"))
    with rasterio.open(config.imagery_path) as src:
        middles = [
            line.interpolate(0.5, normalized=True) for line in roads.to_crs(src.crs).geometry
        ]
        values = [v[0] for v in src.sample([(p.x, p.y) for p in middles])]
    assert values == [250, 250]

    # Both colours are drawn, and only in the right-hand panel.
    png = mpimg.imread(config.overlay_path)[..., :3]
    pink = np.linalg.norm(png - np.array([255, 45, 149]) / 255, axis=-1) < 0.05
    picture = pink[: int(pink.shape[0] * 0.9)]
    half = picture.shape[1] // 2
    assert picture[:, half:].any() and not picture[:, :half].any()
