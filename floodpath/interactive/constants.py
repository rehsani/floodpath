"""Constants for the interactive module."""

# Initial leafmap zoom for the picker. 12 ≈ city scale, comfortable for the
# default DEM_BUFFER_DEG=0.1 (~22 km wide) patch.
DEFAULT_MAP_ZOOM: int = 12

# Default leafmap basemap. CartoDB.Positron is a near-monochrome light tile
# layer (pale gray + thin labels) — it pairs cleanly with the grayscale
# hillshade so the colored stream / basin / outlet overlays dominate.
# Override per-call via `pick_outlet(..., basemap=...)`. Other low-noise
# options worth trying: "Esri.WorldImagery" (satellite, ArcSWAT-style),
# "Esri.WorldGrayCanvas" (very neutral gray), "OpenTopoMap" (topo lines).
DEFAULT_BASEMAP: str = "CartoDB.Positron"

# Default leafmap widget size. None means leafmap's native default — the
# widget fills the notebook cell width. Override per-call by passing an
# explicit `width=` / `height=` (CSS strings like "700px" or "60%") when
# you want a compact inspector instead of a full-cell map.
DEFAULT_MAP_WIDTH: str | None = None
DEFAULT_MAP_HEIGHT: str | None = None

# Hillshade parameters — azimuth from N (315° = NW), altitude in degrees.
# Matches ArcMap's default hillshade for visual familiarity.
HILLSHADE_AZIMUTH_DEG: float = 315.0
HILLSHADE_ALTITUDE_DEG: float = 45.0

# Stream styling: width is scaled by Strahler order so trunk channels stand
# out from headwaters, mirroring the ArcSWAT visual convention. Widths are
# kept generous on purpose — clicks auto-snap downstream so the user does
# not need pixel-precise aim, but the network has to read clearly from a
# normal zoom level to be useful as a visual guide.
STREAM_COLOR: str = "#1f78b4"
STREAM_BASE_WIDTH: float = 3.0
STREAM_WIDTH_PER_ORDER: float = 1.2

# Basin polygon style. Fill is kept light so streams underneath remain
# visible after a basin is drawn.
BASIN_FILL_COLOR: str = "#33a02c"
BASIN_FILL_OPACITY: float = 0.15
BASIN_BORDER_COLOR: str = "#1b6f1b"
BASIN_BORDER_WIDTH: float = 2.0

# Outlet marker color (snapped pixel center).
OUTLET_MARKER_COLOR: str = "#e31a1c"
