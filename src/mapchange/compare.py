"""Compare two street networks by position, not by OSM id."""

from __future__ import annotations

import geopandas as gpd


def added_roads(
    old: gpd.GeoDataFrame, new: gpd.GeoDataFrame, tolerance_m: float, min_length_m: float = 20
) -> gpd.GeoDataFrame:
    """Return the parts of `new` farther than tolerance_m from every street in `old`.

    OSM ids are not used: editors split, merge and redraw ways, so the same street can
    get a new id. Both inputs must use the same CRS in metres.
    """
    if old.crs != new.crs or not new.crs.is_projected:
        raise ValueError("both networks need the same projected CRS")
    known_area = old.geometry.buffer(tolerance_m).union_all()
    result = new.copy()
    result["geometry"] = new.geometry.difference(known_area)
    result = result[~result.geometry.is_empty].explode(ignore_index=True)
    # Short leftovers come from small position edits and junctions, not from new streets.
    return result[result.length >= min_length_m].reset_index(drop=True)


def length_km(roads: gpd.GeoDataFrame) -> float:
    return float(roads.length.sum() / 1000)
