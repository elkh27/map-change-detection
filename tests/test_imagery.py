import numpy as np
import pytest
import rasterio
from conftest import LEFT, RES, TOP

from mapchange.imagery import crop_to_bbox


def test_crop_keeps_original_pixels_and_grid(tile, bbox, tmp_path):
    out = crop_to_bbox(tile, bbox, tmp_path / "crop.tif")
    with rasterio.open(tile) as src, rasterio.open(out) as crop:
        assert crop.res == (RES, RES)
        # The crop must sit on the same pixel grid as the tile (no half-pixel shift).
        col = (crop.transform.c - LEFT) / RES
        row = (TOP - crop.transform.f) / RES
        assert col == pytest.approx(round(col), abs=1e-6)
        assert row == pytest.approx(round(row), abs=1e-6)
        c, r = round(col), round(row)
        expected = src.read()[:, r : r + crop.height, c : c + crop.width]
        np.testing.assert_array_equal(crop.read(), expected)


def test_bbox_outside_tile_fails_loudly(tile, bbox, tmp_path):
    west, south, east, north = bbox
    with pytest.raises(ValueError, match="not fully inside"):
        crop_to_bbox(tile, (west - 0.05, south, east, north), tmp_path / "crop.tif")
    assert not (tmp_path / "crop.tif").exists()
