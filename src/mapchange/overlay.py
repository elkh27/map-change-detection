"""Draw streets on top of the aerial photo."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402

KNOWN, NEW, AMBIGUOUS = "#19D3F3", "#FF2D95", "#FFD23F"


def draw_overlay(
    image_path: Path,
    known: gpd.GeoDataFrame,
    new: gpd.GeoDataFrame,
    ambiguous: gpd.GeoDataFrame,
    dest: Path,
    title: str,
    credit: str,
    max_px: int = 2000,
) -> Path:
    """Save photo (left) and photo plus streets (right), so that lines never hide the evidence."""
    with rasterio.open(image_path) as src:
        scale = min(1.0, max_px / max(src.width, src.height))
        shape = (3, round(src.height * scale), round(src.width * scale))
        rgb = np.moveaxis(
            src.read([1, 2, 3], out_shape=shape, resampling=Resampling.average), 0, -1
        )
        left, bottom, right, top = src.bounds
        crs = src.crs

    fig, axes = plt.subplots(1, 2, figsize=(16, 8.8), dpi=150)
    for ax in axes:
        ax.imshow(rgb, extent=(left, right, bottom, top), interpolation="none")
        ax.set_axis_off()

    layers = [(ambiguous, AMBIGUOUS, 0.9), (known, KNOWN, 1.4), (new, NEW, 2.2)]
    for roads, color, width in layers:
        if not roads.empty:
            roads.to_crs(crs).plot(ax=axes[1], color=color, linewidth=width)
    axes[1].set_xlim(left, right)
    axes[1].set_ylim(bottom, top)

    fig.legend(
        handles=[
            Line2D([], [], color=KNOWN, lw=3, label="Street already in the older OSM"),
            Line2D([], [], color=NEW, lw=3, label="Street added to OSM since then"),
            Line2D([], [], color=AMBIGUOUS, lw=3, label="Service road or track (not scored)"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.5, 0.035),
    )
    fig.suptitle(title, fontsize=15, y=0.975)
    fig.text(0.5, 0.015, credit, ha="center", fontsize=9, color="#444444")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.085, wspace=0.02)

    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest)
    plt.close(fig)
    return dest
