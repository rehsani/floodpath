"""Routing module: hydrologic + (later) hydraulic routing of runoff.

Currently provides steady-state hydrologic routing — accumulation of
SCS-CN runoff along the DEM-derived flow direction grid, plus a
volume-to-peak-discharge conversion given an event duration.

Manning normal-depth (the hydraulic closure that converts discharge to
water level at stream cells) is the natural next addition; it lives in
this module's `manning.py` once shipped.
"""

from .accumulate import accumulate_runoff
from .constants import (
    DEFAULT_EVENT_DURATION_S,
    EARTH_RADIUS_M,
)
from .discharge import peak_discharge
from .models import (
    AccumulatedRunoffGrid,
    DischargeGrid,
)
from .utils import cell_areas_m2

__all__ = [
    "AccumulatedRunoffGrid",
    "DEFAULT_EVENT_DURATION_S",
    "DischargeGrid",
    "EARTH_RADIUS_M",
    "accumulate_runoff",
    "cell_areas_m2",
    "peak_discharge",
]
