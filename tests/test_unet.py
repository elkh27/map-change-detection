"""Small and fast checks. They run without pretrained weights and without a GPU."""

import numpy as np
import pytest
from test_baseline import make_area

torch = pytest.importorskip("torch")
unet = pytest.importorskip("mapchange.unet")


class RedFilter(torch.nn.Module):
    """A fake model whose answer for each pixel depends only on that pixel."""

    def forward(self, x):
        return x[:, :1]


def test_tiles_are_blended_without_seams_or_shift():
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 255, (150, 217, 4), dtype="uint8")
    result = unet.predict_photo(RedFilter(), photo, torch.device("cpu"), tile=64)
    red = (photo[..., 0] - unet.MEAN[0]) / unet.STD[0]
    np.testing.assert_allclose(result[..., 0], 1 / (1 + np.exp(-red)), atol=1e-4)


def test_ignored_pixels_do_not_change_the_loss():
    target = torch.zeros((1, 8, 8), dtype=torch.uint8)
    target[0, 2] = unet.ROAD
    target[0, 5:] = unet.IGNORE
    logits = torch.zeros((1, 1, 8, 8))
    changed = logits.clone()
    changed[0, 0, 5:] = 9.0
    labels = torch.stack([target, target], -1)
    assert unet.total_loss(logits, labels) == unet.total_loss(changed, labels)
    right = torch.where(target == unet.ROAD, 6.0, -6.0).unsqueeze(1)
    assert unet.total_loss(right, labels) < 0.1 < unet.total_loss(-right, labels)


def test_soft_loss_is_smallest_at_the_truth():
    truth = torch.tensor([[[0.05, 0.3, 0.7, 0.95]]])
    known = torch.ones_like(truth, dtype=torch.bool)
    at_truth = unet.masked_loss(torch.logit(truth), truth, known, soft=True)
    for shift in (-0.7, 0.7):
        assert unet.masked_loss(torch.logit(truth) + shift, truth, known, soft=True) > at_truth


def test_same_seed_gives_the_same_crops():
    image = np.random.default_rng(0).integers(0, 255, (100, 100, 4), dtype="uint8")
    sample = unet.Sample("a", image, *np.zeros((2, 100, 100), "uint8"))
    first, second = (unet.Crops([sample], 4, 32, seed=1) for _ in range(2))
    assert torch.equal(first[2][0], second[2][0])
    second.epoch = 1
    assert not torch.equal(first[2][0], second[2][0])


@pytest.mark.parametrize("outputs", [1, 2])
def test_train_save_load_and_score(tmp_path, monkeypatch, outputs):
    monkeypatch.chdir(tmp_path)
    # The synthetic areas all lie in the same place, so the distance check is switched off here.
    monkeypatch.setattr(unet, "check_separation", lambda *args: None)
    train, dev, test = (make_area(tmp_path, n, i, 600) for i, n in enumerate(("a", "b", "c")))
    out = tmp_path / "unet.pt"
    # The centre line is a thinner target, so from random weights it needs more steps.
    details = unet.train_unet(
        [train], dev, [test], out, epochs=4, crops_per_epoch=24 * outputs**2, batch=4, size=128,
        pretrained=False, workers=0, outputs=outputs,
    )  # fmt: skip
    assert details["dev_score"]["f1"] > 0.8
    tuned = unet.tune_unet(out, dev)
    assert tuned["dev_score"]["f1"] >= details["dev_score"]["f1"] - 0.02
    with pytest.raises(ValueError, match="must be chosen on b"):
        unet.tune_unet(out, test)
    report = unet.score_unet(out, test)
    assert report["threshold"] == tuned["threshold"]
    assert report["method"] == "unet" and report["test_changes"]["recall_all_new"] > 0.7
    with pytest.raises(ValueError, match="was used to build"):
        unet.score_unet(out, dev)
