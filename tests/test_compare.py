import geopandas as gpd
import pytest
from shapely.geometry import LineString

from mapchange.compare import added_roads, length_km


def network(*lines, crs="EPSG:26914"):
    return gpd.GeoDataFrame(geometry=[LineString(line) for line in lines], crs=crs)


OLD = network([(0, 0), (500, 0)])


def test_redrawn_and_split_street_is_not_new():
    redrawn = network([(0, 4), (250, 4)], [(250, 4), (500, 4)])
    assert added_roads(OLD, redrawn, tolerance_m=10).empty


def test_new_side_street_is_found_without_the_junction():
    new = added_roads(OLD, network([(0, 0), (500, 0)], [(250, 0), (250, 300)]), tolerance_m=10)
    assert length_km(new) == pytest.approx(0.290, abs=0.001)


def test_degrees_are_rejected():
    with pytest.raises(ValueError, match="projected"):
        added_roads(OLD.to_crs(4326), OLD.to_crs(4326), tolerance_m=10)
