"""U-Net road model: train on several areas, tune on dev, and score once on the test area.

Needs the optional packages: uv sync --extra deep
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from rasterio.enums import Resampling
from torch.utils.data import DataLoader, Dataset

from .baseline import IGNORE, ROAD, centerlines
from .config import Config
from .experiment import choose_threshold, load_scene, report_test, score_line, score_streets
from .features import read_image
from .proposals import Scores
from .training_data import (
    CENTER_MAX,
    Sample,
    augment,
    check_separation,
    load_sample,
    random_crop,
)

ENCODER = "resnet34"
PHOTO_RES_M = 0.6
CROP_PX = 512  # 307 m: enough context to see that a field edge is not a street.
# ImageNet statistics for red, green, blue. Near infrared has none, so it uses the average.
MEAN = np.array([0.485, 0.456, 0.406, 0.449], "float32") * 255
STD = np.array([0.229, 0.224, 0.225, 0.226], "float32") * 255


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(pretrained: bool, outputs: int = 2) -> torch.nn.Module:
    """Output 0 is the road surface, output 1 (if any) is the centre line."""
    # smp repeats the red filter for the fourth channel, so ImageNet weights still help.
    weights = "imagenet" if pretrained else None
    return smp.Unet(ENCODER, encoder_weights=weights, in_channels=4, classes=outputs)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    scaled = (image.astype("float32") - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(scaled, -1, 0)))


class Crops(Dataset):
    """Random crops. Each epoch sees new ones, and the same seed gives the same ones."""

    def __init__(self, samples: list[Sample], per_epoch: int, size: int, seed: int = 0):
        self.samples, self.per_epoch, self.size, self.seed = samples, per_epoch, size, seed
        self.epoch = 0

    def __len__(self) -> int:
        return self.per_epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        sample = self.samples[index % len(self.samples)]  # Every area gets the same share.
        image, labels = augment(*random_crop(sample, self.size, rng), rng)
        return to_tensor(image), torch.from_numpy(labels)


def masked_loss(
    logits: torch.Tensor, truth: torch.Tensor, known: torch.Tensor, soft: bool = False
) -> torch.Tensor:
    """Cross entropy plus Dice on known pixels. Set soft for a truth between 0 and 1."""
    logits = logits.float()
    entropy = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    entropy = (entropy * known).sum() / known.sum().clamp(min=1)
    # Streets cover a few percent of the pixels. Dice stops "no street anywhere" from winning.
    probability, truth = torch.sigmoid(logits) * known, truth * known
    overlap = (probability * truth).sum()
    # With a soft truth, only the squared form is smallest when the prediction equals the truth.
    power = 2 if soft else 1
    size = (probability**power).sum() + (truth**power).sum()
    return entropy + 1 - (2 * overlap + 1) / (size + 1)


def total_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    road, center = labels[..., 0], labels[..., 1]
    loss = masked_loss(logits[:, 0], (road == ROAD).float(), road != IGNORE)
    if logits.shape[1] == 2:
        loss = loss + masked_loss(logits[:, 1], center.float() / CENTER_MAX, center != IGNORE, True)
    return loss


@torch.no_grad()
def predict_photo(
    model: torch.nn.Module, image: np.ndarray, device, tile: int = CROP_PX, batch: int = 8
) -> np.ndarray:
    """Predict a photo in overlapping tiles and blend them. Returns (rows, cols, outputs)."""
    model.eval()
    step = tile // 2
    rows, cols = image.shape[:2]
    # Pad so that every real pixel is covered by the centre part of some tile.
    pad = [(step, step + (-size) % step) for size in (rows, cols)]
    padded = np.pad(image, [*pad, (0, 0)], mode="reflect")
    ramp = np.hanning(tile + 2)[1:-1].astype("float32")
    weight = np.outer(ramp, ramp)
    total, norm = None, np.zeros(padded.shape[:2], "float32")
    corners = [
        (r, c)
        for r in range(0, padded.shape[0] - tile + 1, step)
        for c in range(0, padded.shape[1] - tile + 1, step)
    ]
    for start in range(0, len(corners), batch):
        group = corners[start : start + batch]
        tiles = torch.stack([to_tensor(padded[r : r + tile, c : c + tile]) for r, c in group])
        output = torch.sigmoid(model(tiles.to(device)).float()).cpu().numpy()
        if total is None:
            total = np.zeros((output.shape[1], *padded.shape[:2]), "float32")
        for (r, c), one in zip(group, output, strict=True):
            total[:, r : r + tile, c : c + tile] += one * weight
            norm[r : r + tile, c : c + tile] += weight
    result = total / np.maximum(norm, 1e-6)
    return np.moveaxis(result[:, step : step + rows, step : step + cols], 0, -1)


def line_score(probability: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    """Return the 1.2 m score for `centerlines` and its close_px.

    The last output is used: the centre line where the model has one, else the road surface.
    """
    outputs = probability.shape[-1]
    return to_work_grid(probability[..., -1], shape), 3 if outputs == 2 else 7


def train_unet(
    train: list[Config],
    dev: Config,
    held_out: list[Config],
    out: Path,
    epochs: int = 40,
    crops_per_epoch: int = 960,
    batch: int = 16,
    size: int = CROP_PX,
    pretrained: bool = True,
    workers: int = 2,
    seed: int = 0,
    outputs: int = 2,
) -> dict:
    """Train, keep the best epoch on dev, and choose the threshold on dev.

    The held-out test areas are only used to check that no training area is near them.
    """
    check_separation(train, [dev, *held_out])
    torch.manual_seed(seed)
    device = pick_device()
    print(f"[1/3] Load {len(train)} training areas, device: {device}")
    samples = [load_sample(config) for config in train]
    for s in samples:
        share = (s.target == ROAD).mean()
        print(f"      {s.name:<12} {s.image.shape[1]} x {s.image.shape[0]} px, road {share:.1%}")
    dev_sample, scene = load_sample(dev), load_scene(dev, with_features=False)

    model = build_model(pretrained, outputs).to(device)
    crops = Crops(samples, crops_per_epoch, size, seed)
    loader = DataLoader(crops, batch, num_workers=workers, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=5e-4, epochs=epochs, steps_per_epoch=len(loader)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    print(f"[2/3] Train {epochs} epochs")
    out.parent.mkdir(parents=True, exist_ok=True)
    # A soft centre line peaks below 1, so its useful threshold is lower.
    epoch_threshold = 0.35 if outputs == 2 else 0.5
    history, best_f1, best_score = [], -1.0, None
    for epoch in range(epochs):
        crops.epoch = epoch
        model.train()
        losses = []
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            loss = total_loss(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
        probability = predict_photo(model, dev_sample.image, device, size)
        # Judge each epoch by found street length, because pixel scores stop telling models apart.
        score, close_px = line_score(probability, scene.area.shape)
        f1 = score_streets(
            scene, centerlines(score, epoch_threshold, close_px), scene.streets["imagery"]
        )["f1"]
        history.append({"epoch": epoch + 1, "train_loss": np.mean(losses), "dev_street_f1": f1})
        mark = ""
        if f1 > best_f1:
            best_f1, best_score, mark = f1, score, "  best"
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"      {epoch + 1:3d}  loss {np.mean(losses):.3f}  dev F1 {f1:.3f}{mark}", flush=True
        )

    print("[3/3] Choose the threshold on dev")
    threshold, dev_score = choose_threshold(scene, best_score, close_px=close_px)
    print(score_line(f"dev area ({dev.name})", dev_score) + f"  threshold {threshold:.2f}")
    details = {
        "train_areas": [config.name for config in train],
        "dev_area": dev.name,
        "threshold": threshold,
        "dev_score": dev_score,
        "epochs": epochs,
        "encoder": ENCODER,
        "seed": seed,
        "outputs": outputs,
    }
    details = json.loads(json.dumps(details, default=float))
    torch.save({"weights": weights, "details": details}, out)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, history[0])
        writer.writeheader()
        writer.writerows(history)
    print(f"      saved {out}")
    return details


def to_work_grid(probability: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bring 0.6 m scores to the 1.2 m grid, so the baseline and U-Net are scored the same way."""
    return cv2.resize(probability, shape[::-1], interpolation=cv2.INTER_AREA)


def load_model(checkpoint: Path) -> tuple[torch.nn.Module, dict, torch.device]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    device = pick_device()
    # The first model was saved before "outputs" existed. It only has the road surface.
    model = build_model(pretrained=False, outputs=saved["details"].get("outputs", 1))
    model.load_state_dict(saved["weights"])
    return model.to(device), saved["details"], device


def score_photo(model, device, path: Path) -> Scores:
    """Run the two-output model on one photo and keep both outputs on the 1.2 m grid."""
    work, transform, _ = read_image(path)
    with rasterio.open(path) as src:
        # Some flights have finer pixels, and the model only knows streets at 0.6 m.
        scale = src.res[0] / PHOTO_RES_M
        size = (src.count, round(src.height * scale), round(src.width * scale))
        image = np.moveaxis(src.read(out_shape=size, resampling=Resampling.average), 0, -1)
    probability = predict_photo(model, image, device)
    if probability.shape[-1] != 2:
        raise ValueError("suggestions need the model with a centre-line output (unet_center.pt)")
    surface, center = (to_work_grid(probability[..., i], work.shape[:2]) for i in (0, 1))
    return Scores(center, surface, transform)


def tune_unet(checkpoint: Path, dev: Config) -> dict:
    """Choose the threshold again on dev, save it in the model file and draw the dev result."""
    model, details, device = load_model(checkpoint)
    if dev.name != details["dev_area"]:
        raise ValueError(f"the threshold must be chosen on {details['dev_area']}, not {dev.name}")
    print(f"[1/3] Predict {dev.name}, device: {device}")
    scene = load_scene(dev, with_features=False)
    probability = predict_photo(model, load_sample(dev).image, device)
    score, close_px = line_score(probability, scene.area.shape)
    print("[2/3] Try thresholds")
    details["threshold"], details["dev_score"] = choose_threshold(
        scene, score, verbose=True, close_px=close_px
    )
    details = json.loads(json.dumps(details, default=float))
    weights = {k: v.cpu() for k, v in model.state_dict().items()}
    partial = checkpoint.with_suffix(".partial")
    torch.save({"weights": weights, "details": details}, partial)
    partial.replace(checkpoint)
    lines = centerlines(score, details["threshold"], close_px)
    return report_test(scene, lines, checkpoint.stem, details)


def score_unet(checkpoint: Path, test: Config) -> dict:
    model, details, device = load_model(checkpoint)
    if test.name in [*details["train_areas"], details["dev_area"]]:
        raise ValueError(f"{test.name} was used to build this model")
    print(f"[1/3] Model {checkpoint}, trained on {', '.join(details['train_areas'])}")
    print(score_line("dev area", details["dev_score"]) + f"  threshold {details['threshold']}")
    print(f"[2/3] Score once on {test.name}, device: {device}")
    scene = load_scene(test, with_features=False)
    probability = predict_photo(model, load_sample(test).image, device)
    score, close_px = line_score(probability, scene.area.shape)
    lines = centerlines(score, details["threshold"], close_px)
    return report_test(scene, lines, checkpoint.stem, details)
