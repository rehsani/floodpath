"""Runoff module: rainfall-runoff parameterisations and (future) routing.

Currently provides the SCS Curve Number derivation that combines a
landuse raster (`floodpath.landuse`) with a hydrologic-soil-group raster
(`floodpath.soil`) into a per-cell CN suitable for the SCS-CN equation
Q = (P - 0.2 * S)^2 / (P + 0.8 * S), where S = 25400/CN - 254 (mm).
"""

from .constants import (
    CN_DEFAULT_FALLBACK,
    CN_MAX,
    CN_MIN,
    WORLDCOVER_NEH_CN,
)
from .curve_number import compute_curve_number
from .models import CurveNumberGrid

__all__ = [
    "CN_DEFAULT_FALLBACK",
    "CN_MAX",
    "CN_MIN",
    "CurveNumberGrid",
    "WORLDCOVER_NEH_CN",
    "compute_curve_number",
]
