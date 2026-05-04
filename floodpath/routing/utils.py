"""Geometric helpers for the routing module."""

import math

import numpy as np
from rasterio.transform import Affine

from .constants import DEG_LAT_M


def cell_areas_m2(
    transform: Affine,
    shape: tuple[int, int],
    crs: str,
) -> np.ndarray:
    """Return per-cell areas in square metres for a raster grid.

    Supports two cases:

    * Geographic CRS in degrees (EPSG:4326 etc.): each row uses a
      latitude-dependent cosine factor — pixels shrink at higher
      latitudes. Pixel size on the X axis is multiplied by
      `cos(latitude)` because longitude lines converge toward the poles.
    * Projected CRS in metres: pixel area is just the absolute product
      of the transform's scale components.

    Args:
        transform: Rasterio Affine transform of the grid.
        shape: (rows, cols) of the raster.
        crs: CRS of the grid as a string (e.g. ``"EPSG:4326"``).

    Returns:
        Float64 array of shape `shape` with each cell's area in m^2.
    """
    pixel_x = abs(transform.a)
    pixel_y = abs(transform.e)
    rows, _ = shape

    is_geographic = ("4326" in crs) or ("WGS 84" in crs) or ("WGS84" in crs)
    if not is_geographic:
        # Projected CRS: pixel size is already in metres.
        return np.full(shape, pixel_x * pixel_y, dtype=np.float64)

    # Geographic CRS in degrees. Compute the latitude at every row centre
    # using the affine transform and apply the cos(lat) longitude
    # convergence factor.
    row_indices = np.arange(rows)
    # transform.f = top-edge latitude; transform.e = -pixel_y for north-up
    # rasters. Centre latitude of row r is f + (r + 0.5) * e.
    lat_centres = transform.f + (row_indices + 0.5) * transform.e
    cos_lat = np.cos(np.radians(lat_centres))

    cell_x_m = pixel_x * DEG_LAT_M * cos_lat  # m, per row
    cell_y_m = pixel_y * DEG_LAT_M             # m, constant
    areas_per_row = cell_x_m * cell_y_m        # m^2, per row

    return np.broadcast_to(
        areas_per_row[:, None],
        shape,
    ).astype(np.float64).copy()
