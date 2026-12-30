import numpy as np
import pytest
from rasterio.transform import from_origin

from mapchange.vectorize import trace_lines

GRID = from_origin(1000, 2000, 1.2, 1.2)
CRS = "EPSG:26914"


def test_crossing_gives_four_lines_in_map_coordinates():
    mask = np.zeros((101, 101), bool)
    mask[50, :] = mask[:, 50] = True
    lines = trace_lines(mask, GRID, CRS)
    assert lines.length.tolist() == pytest.approx([60, 60, 60, 60])
    assert lines.total_bounds.tolist() == pytest.approx([1000.6, 1879.4, 1120.6, 1999.4])


def test_corner_stays_one_line():
    mask = np.zeros((60, 60), bool)
    mask[10, 10:50] = mask[10:50, 10] = True
    assert len(trace_lines(mask, GRID, CRS)) == 1


def test_short_side_branch_is_dropped_and_the_street_is_whole_again():
    mask = np.zeros((101, 101), bool)
    mask[50, :] = True
    mask[44:50, 50] = True  # 7 m, like a driveway
    lines = trace_lines(mask, GRID, CRS)
    assert lines.length.tolist() == pytest.approx([120])


def test_empty_mask_gives_no_lines():
    assert trace_lines(np.zeros((9, 9), bool), GRID, CRS).empty
