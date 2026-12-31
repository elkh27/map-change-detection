"""Load and validate the run configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REQUIRED_DATES = ("imagery", "after")  # "before" is only needed to look for map changes.


@dataclass(frozen=True)
class Config:
    name: str
    bbox: tuple[float, float, float, float]  # west, south, east, north (EPSG:4326)
    naip_item: str
    osm_dates: dict[str, str]
    match_tolerance_m: float
    data_dir: Path
    output_dir: Path
    naip_item_before: str | None = None  # An older photo of the same place, if there is one.
    title: str = ""  # The name of the place for people.

    def __post_init__(self) -> None:
        west, south, east, north = self.bbox
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError(f"bbox must be [west, south, east, north] in degrees, got {self.bbox}")
        missing = [key for key in REQUIRED_DATES if key not in self.osm_dates]
        if missing:
            raise ValueError(f"osm_dates is missing: {', '.join(missing)}")
        if self.match_tolerance_m <= 0:
            raise ValueError("match_tolerance_m must be positive")

    @property
    def imagery_path(self) -> Path:
        return self.data_dir / self.name / f"{self.naip_item}.tif"

    @property
    def older_imagery_path(self) -> Path | None:
        item = self.naip_item_before
        return self.data_dir / self.name / f"{item}.tif" if item else None

    def osm_path(self, label: str) -> Path:
        # The date is part of the file name, so changing the config never reuses stale data.
        return self.data_dir / self.name / f"osm_{label}_{self.osm_dates[label][:10]}.gpkg"

    @property
    def labels_path(self) -> Path:
        # Labels are small and made by hand, so they live in git, not in data/.
        return Path("labels") / f"{self.name}_new_streets.csv"

    @property
    def overlay_path(self) -> Path:
        return self.output_dir / f"{self.name}_overlay.png"


def load_training(path: str | Path) -> list[Config]:
    """Read the list of training areas. They have no "before" date."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        Config(
            name=area["name"],
            bbox=tuple(float(v) for v in area["bbox"]),
            naip_item=area["naip_item"],
            osm_dates={"imagery": str(area["photo_date"]), "after": str(raw["osm_after"])},
            match_tolerance_m=10.0,
            data_dir=Path(raw["data_dir"]),
            output_dir=Path(raw["output_dir"]),
        )
        for area in raw["areas"]
    ]


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Config(
        name=raw["name"],
        bbox=tuple(float(v) for v in raw["bbox"]),
        naip_item=raw["naip_item"],
        osm_dates={k: str(v) for k, v in raw["osm_dates"].items()},
        match_tolerance_m=float(raw["match_tolerance_m"]),
        data_dir=Path(raw["data_dir"]),
        output_dir=Path(raw["output_dir"]),
        naip_item_before=raw.get("naip_item_before"),
        title=raw.get("title", raw["name"]),
    )
