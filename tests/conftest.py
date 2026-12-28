"""A tiny synthetic world, so that tests never use the network."""

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

CRS = "EPSG:26914"
LEFT, TOP, SIZE, RES = 640_000.0, 3_370_000.0, 1000, 0.6
ROAD_Y = TOP - 300.0  # A white east-west street through the middle of the photo.
NEW_Y = TOP - 200.0  # A second street, 100 m north of it.

TO_LONLAT = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def way(way_id, y, highway="residential", x0=LEFT + 50, x1=LEFT + 550):
    ends = [TO_LONLAT.transform(x, y) for x in (x0, x1)]
    return {
        "type": "way",
        "id": way_id,
        "tags": {"highway": highway},
        "geometry": [{"lon": lon, "lat": lat} for lon, lat in ends],
    }


@pytest.fixture
def tile(tmp_path):
    pixels = np.full((4, SIZE, SIZE), 60, dtype="uint8")
    for y in (ROAD_Y, NEW_Y):
        row = int((TOP - y) / RES)
        pixels[:, row - 6 : row + 6, :] = 250
    path = tmp_path / "tile.tif"
    with rasterio.open(
        path, "w", driver="GTiff", width=SIZE, height=SIZE, count=4, dtype="uint8",
        crs=CRS, transform=from_origin(LEFT, TOP, RES, RES),
    ) as dst:  # fmt: skip
        dst.write(pixels)
    return path


@pytest.fixture
def bbox():
    west, south = TO_LONLAT.transform(LEFT + 100, TOP - 500)
    east, north = TO_LONLAT.transform(LEFT + 500, TOP - 100)
    return (west, south, east, north)
