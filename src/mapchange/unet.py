"""U-Net road model: train on several areas, tune on dev, and score once on the test area.

Needs the optional packages: uv sync --extra deep
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset

from .baseline import IGNORE, ROAD, centerlines
from .config import Config
from .experiment import choose_threshold, load_scene, report_test, score_line
from .training_data import Sample, augment, check_separation, load_sample, random_crop

ENCODER = "resnet34"
CROP_PX = 512  # 307 m: enough context to see that a field edge is not a street.
# ImageNet statistics for red, green, blue. Near infrared has none, so it uses the average.
MEAN = np.array([0.485, 0.456, 0.406, 0.449], "float32") * 255
STD = np.array([0.229, 0.224, 0.225, 0.226], "float32") * 255


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build_model(pretrained: bool) -> torch.nn.Module:
    # smp repeats the red filter for the fourth channel, so ImageNet weights still help.
    weights = "imagenet" if pretrained else None
    return smp.Unet(ENCODER, encoder_weights=weights, in_channels=4, classes=1)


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
        image, target = augment(*random_crop(sample, self.size, rng), rng)
        return to_tensor(image), torch.from_numpy(target)


def masked_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross entropy plus Dice, on pixels that have a real label."""
    known = target != IGNORE
    truth = (target == ROAD).float()
    logits = logits.squeeze(1).float()
    entropy = torch.nn.functional.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    entropy = (entropy * known).sum() / known.sum().clamp(min=1)
    # Streets cover a few percent of the pixels. Dice stops "no street anywhere" from winning.
    probability = torch.sigmoid(logits) * known
    overlap = (probability * truth).sum()
    dice = 1 - (2 * overlap + 1) / (probability.sum() + truth.sum() + 1)
    return entropy + dice


@torch.no_grad()
def predict_photo(
    model: torch.nn.Module, image: np.ndarray, device, tile: int = CROP_PX, batch: int = 8
) -> np.ndarray:
    """Predict a whole photo in overlapping tiles and blend them, so that no seams appear."""
    model.eval()
    step = tile // 2
    rows, cols = image.shape[:2]
    # Pad so that every real pixel is covered by the centre part of some tile.
    pad = [(step, step + (-size) % step) for size in (rows, cols)]
    padded = np.pad(image, [*pad, (0, 0)], mode="reflect")
    ramp = np.hanning(tile + 2)[1:-1].astype("float32")
    weight = np.outer(ramp, ramp)
    total = np.zeros(padded.shape[:2], "float32")
    norm = np.zeros_like(total)
    corners = [
        (r, c)
        for r in range(0, padded.shape[0] - tile + 1, step)
        for c in range(0, padded.shape[1] - tile + 1, step)
    ]
    for start in range(0, len(corners), batch):
        group = corners[start : start + batch]
        tiles = torch.stack([to_tensor(padded[r : r + tile, c : c + tile]) for r, c in group])
        output = torch.sigmoid(model(tiles.to(device)).float()).squeeze(1).cpu().numpy()
        for (r, c), one in zip(group, output, strict=True):
            total[r : r + tile, c : c + tile] += one * weight
            norm[r : r + tile, c : c + tile] += weight
    result = total / np.maximum(norm, 1e-6)
    return result[step : step + rows, step : step + cols]


def pixel_f1(probability: np.ndarray, target: np.ndarray) -> float:
    known = target != IGNORE
    found, truth = (probability >= 0.5) & known, target == ROAD
    return float(2 * (found & truth).sum() / max(found.sum() + truth.sum(), 1))


def train_unet(
    train: list[Config],
    dev: Config,
    test: Config,
    out: Path,
    epochs: int = 40,
    crops_per_epoch: int = 960,
    batch: int = 16,
    size: int = CROP_PX,
    pretrained: bool = True,
    workers: int = 2,
    seed: int = 0,
) -> dict:
    """Train, keep the best epoch on dev, and choose the threshold on dev.

    The test area is only used to check that no training area is near it.
    """
    check_separation(train, [dev, test])
    torch.manual_seed(seed)
    device = pick_device()
    print(f"[1/3] Load {len(train)} training areas, device: {device}")
    samples = [load_sample(config) for config in train]
    for s in samples:
        share = (s.target == ROAD).mean()
        print(f"      {s.name:<12} {s.image.shape[1]} x {s.image.shape[0]} px, road {share:.1%}")
    dev_sample = load_sample(dev)

    model = build_model(pretrained).to(device)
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
    history, best_f1, best_probability = [], -1.0, None
    for epoch in range(epochs):
        crops.epoch = epoch
        model.train()
        losses = []
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            loss = masked_loss(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            losses.append(loss.item())
        probability = predict_photo(model, dev_sample.image, device, size)
        f1 = pixel_f1(probability, dev_sample.target)
        history.append({"epoch": epoch + 1, "train_loss": np.mean(losses), "dev_pixel_f1": f1})
        mark = ""
        if f1 > best_f1:
            best_f1, best_probability, mark = f1, probability, "  best"
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"      {epoch + 1:3d}  loss {np.mean(losses):.3f}  dev F1 {f1:.3f}{mark}", flush=True
        )

    print("[3/3] Choose the threshold on dev")
    scene = load_scene(dev, with_features=False)
    threshold, dev_score = choose_threshold(scene, to_work_grid(best_probability, scene.area.shape))
    print(score_line(f"dev area ({dev.name})", dev_score) + f"  threshold {threshold:.2f}")
    details = {
        "train_areas": [config.name for config in train],
        "dev_area": dev.name,
        "threshold": threshold,
        "dev_score": dev_score,
        "epochs": epochs,
        "encoder": ENCODER,
        "seed": seed,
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
    model = build_model(pretrained=False)
    model.load_state_dict(saved["weights"])
    return model.to(device), saved["details"], device


def tune_unet(checkpoint: Path, dev: Config) -> dict:
    """Choose the threshold again on dev, save it in the model file and draw the dev result."""
    model, details, device = load_model(checkpoint)
    if dev.name != details["dev_area"]:
        raise ValueError(f"the threshold must be chosen on {details['dev_area']}, not {dev.name}")
    print(f"[1/3] Predict {dev.name}, device: {device}")
    scene = load_scene(dev, with_features=False)
    score = to_work_grid(predict_photo(model, load_sample(dev).image, device), scene.area.shape)
    print("[2/3] Try thresholds")
    details["threshold"], details["dev_score"] = choose_threshold(scene, score, verbose=True)
    details = json.loads(json.dumps(details, default=float))
    weights = {k: v.cpu() for k, v in model.state_dict().items()}
    partial = checkpoint.with_suffix(".partial")
    torch.save({"weights": weights, "details": details}, partial)
    partial.replace(checkpoint)
    return report_test(scene, centerlines(score, details["threshold"]), "unet", details)


def score_unet(checkpoint: Path, test: Config) -> dict:
    model, details, device = load_model(checkpoint)
    if test.name in [*details["train_areas"], details["dev_area"]]:
        raise ValueError(f"{test.name} was used to build this model")
    print(f"[1/3] Model {checkpoint}, trained on {', '.join(details['train_areas'])}")
    print(score_line("dev area", details["dev_score"]) + f"  threshold {details['threshold']}")
    print(f"[2/3] Score once on {test.name}, device: {device}")
    scene = load_scene(test, with_features=False)
    score = to_work_grid(predict_photo(model, load_sample(test).image, device), scene.area.shape)
    return report_test(scene, centerlines(score, details["threshold"]), "unet", details)
