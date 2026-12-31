"""Get the trained model from the GitHub release, so that nobody has to train it again."""

from __future__ import annotations

import hashlib
from pathlib import Path

import requests

URL = "https://github.com/elkh27/map-change-detection/releases/download/v1.0/unet_center.pt"
SHA256 = "baf0e53f0d82f1d6c36c33fbaeee010c1d969de02ebcae2d2216766fd3e78758"


def download_weights(dest: Path, url: str = URL, sha256: str = SHA256) -> Path:
    if dest.exists():
        print(f"{dest} is already there")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with part.open("wb") as file:
            for block in response.iter_content(1 << 20):
                digest.update(block)
                file.write(block)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise ValueError(f"{url} is not the expected file, so it was deleted")
    part.rename(dest)  # Only a complete and correct file gets the real name.
    print(f"saved {dest}")
    return dest
