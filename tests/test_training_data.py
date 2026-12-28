import dataclasses

import numpy as np
import pytest
from conftest import NEW_Y, ROAD_Y, way

from mapchange import cli
from mapchange.baseline import BACKGROUND, IGNORE, ROAD
from mapchange.config import Config, load_config, load_training
from mapchange.imagery import crop_to_bbox
from mapchange.osm import parse_ways
from mapchange.training_data import Sample, augment, check_separation, load_sample, random_crop


def test_real_training_areas_are_far_from_dev_and_pilot():
    train = load_training("configs/train.yaml")
    held_out = [load_config("configs/dev.yaml"), load_config("configs/pilot.yaml")]
    assert len({config.name for config in train}) == len(train) == 6
    check_separation(train, held_out)


def test_training_area_next_to_the_pilot_is_refused():
    pilot = load_config("configs/pilot.yaml")
    west, south, east, north = pilot.bbox
    neighbour = dataclasses.replace(pilot, name="next_door", bbox=(west, north, east, north + 0.02))
    with pytest.raises(ValueError, match="next_door is only 0 m"):
        check_separation([neighbour], [pilot])


def test_street_mapped_after_the_photo_is_ignored(tile, bbox, tmp_path):
    dates = {"imagery": "2024-01-01", "after": "2026-01-01"}
    config = Config("area", bbox, "item", dates, 10, tmp_path / "data", tmp_path / "out")
    crop_to_bbox(tile, bbox, config.imagery_path)
    for label, ways in {
        "imagery": [way(1, ROAD_Y)],
        "after": [way(1, ROAD_Y), way(2, NEW_Y), way(3, ROAD_Y - 80, highway="service")],
    }.items():
        roads = parse_ways({"elements": ways}, bbox)
        roads.to_file(config.osm_path(label), driver="GPKG")

    sample = load_sample(config)
    middle = sample.target[:, sample.target.shape[1] // 2]
    # The photo starts about 100 m below the top of the tile, so y offsets become rows here.
    row = {name: round((-100 - offset) / 0.6) for name, offset in
           {"new": -200, "old": -300, "service": -380, "field": -250}.items()}  # fmt: skip
    assert middle[row["old"]] == ROAD
    assert middle[row["new"]] == IGNORE
    assert middle[row["service"]] == IGNORE
    assert middle[row["field"]] == BACKGROUND


def test_crops_have_the_right_size_and_find_streets():
    target = np.zeros((300, 400), "uint8")
    target[150:155] = ROAD
    sample = Sample("a", np.zeros((300, 400, 4), "uint8"), target)
    rng = np.random.default_rng(0)
    crops = [random_crop(sample, 64, rng, road_share=1.0) for _ in range(50)]
    assert all(image.shape == (64, 64, 4) and label.shape == (64, 64) for image, label in crops)
    assert np.mean([(label == ROAD).any() for _, label in crops]) > 0.9


def test_augment_keeps_photo_and_labels_together():
    rng = np.random.default_rng(0)
    target = (rng.random((32, 32)) < 0.3).astype("uint8")
    image = np.repeat(target[..., None] * 200, 4, axis=-1).astype("uint8")
    for _ in range(20):
        new_image, new_target = augment(image, target, rng)
        assert ((new_image[..., 0] > 100) == (new_target == ROAD)).all()


def test_area_without_an_old_map_cannot_be_compared():
    config = load_training("configs/train.yaml")[0]
    with pytest.raises(ValueError, match="before"):
        cli.run(config)
