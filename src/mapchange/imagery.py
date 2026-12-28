"""Read one small window of a NAIP aerial photo from the Planetary Computer."""

from __future__ import annotations

from pathlib import Path

import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

STAC_ITEM_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/naip/items/{item}"
SIGN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
TIMEOUT_S = 60


def signed_image_url(item_id: str) -> str:
    """Return a short-lived read URL for the item's Cloud Optimized GeoTIFF."""
    item = requests.get(STAC_ITEM_URL.format(item=item_id), timeout=TIMEOUT_S)
    item.raise_for_status()
    href = item.json()["assets"]["image"]["href"]
    signed = requests.get(SIGN_URL, params={"href": href}, timeout=TIMEOUT_S)
    signed.raise_for_status()
    return signed.json()["href"]


def crop_to_bbox(source: str | Path, bbox: tuple[float, float, float, float], dest: Path) -> Path:
    """Copy the pixels inside bbox to dest without resampling them.

    Only the needed blocks are read over HTTP, not the whole tile.
    """
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=3):
        with rasterio.open(source) as src:
            bounds = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
            exact = from_bounds(*bounds, transform=src.transform)

            # Snap to whole pixels. A fractional window would shift or resample the image.
            col0, row0 = int(exact.col_off // 1), int(exact.row_off // 1)
            col1 = int(-(-(exact.col_off + exact.width) // 1))
            row1 = int(-(-(exact.row_off + exact.height) // 1))
            if col0 < 0 or row0 < 0 or col1 > src.width or row1 > src.height:
                raise ValueError("bbox is not fully inside the image tile; move it or mosaic tiles")
            window = Window(col0, row0, col1 - col0, row1 - row0)

            pixels = src.read(window=window)
            profile = {
                "driver": "GTiff",
                "dtype": src.dtypes[0],
                "count": src.count,
                "width": window.width,
                "height": window.height,
                "crs": src.crs,
                "transform": src.window_transform(window),
                "tiled": True,
                "blockxsize": 512,
                "blockysize": 512,
                "compress": "deflate",
                "predictor": 2,
            }

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".partial.tif")
    with rasterio.open(partial, "w", **profile) as out:
        out.write(pixels)
    partial.replace(dest)  # An interrupted run never leaves a half-written cache file.
    return dest


def fetch_imagery(item_id: str, bbox: tuple[float, float, float, float], dest: Path) -> Path:
    if dest.exists():
        return dest
    return crop_to_bbox(signed_image_url(item_id), bbox, dest)
