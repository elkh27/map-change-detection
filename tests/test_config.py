import dataclasses

import pytest

from mapchange.config import load_config


def test_pilot_config_is_valid():
    config = load_config("configs/pilot.yaml")
    west, south, east, north = config.bbox
    assert west < east and south < north
    assert "2022-06-11" in config.osm_path("before").name


def test_swapped_bbox_is_rejected():
    config = load_config("configs/pilot.yaml")
    west, south, east, north = config.bbox
    with pytest.raises(ValueError, match="bbox"):
        dataclasses.replace(config, bbox=(south, west, north, east))
