"""Dataclasses for the interactive module."""

from dataclasses import dataclass

from floodpath.dem.models import DEM
from floodpath.hydrology.models import Basin, FlowGrid, StreamNetwork


@dataclass
class OutletSelection:
    """Result of an interactive outlet selection.

    Bundles the outlet pixel chosen by the user (snapped to the stream
    network) with the basin it drains and the terrain data computed for
    the picker session. Downstream pipeline stages (`compute_hand`,
    routing, damage) can be invoked directly from these fields without
    re-fetching or recomputing.
    """

    outlet: tuple[float, float]
    raw_click: tuple[float, float]
    pour_pixel: tuple[int, int]
    basin: Basin
    dem: DEM
    flow_grid: FlowGrid
    streams: StreamNetwork
