"""ArcSWAT-style interactive outlet selection on a leafmap widget."""

from typing import Any

from floodpath.dem import get_dem
from floodpath.dem.constants import DEM_BUFFER_DEG
from floodpath.dem.models import DEM
from floodpath.hydrology import (
    build_flow_grid,
    delineate_basin,
    extract_streams,
    snap_to_stream,
)
from floodpath.hydrology.constants import STREAM_ACCUMULATION_THRESHOLD
from floodpath.hydrology.models import FlowGrid, StreamNetwork

from .constants import (
    BASIN_BORDER_COLOR,
    BASIN_BORDER_WIDTH,
    BASIN_FILL_COLOR,
    BASIN_FILL_OPACITY,
    DEFAULT_BASEMAP,
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    DEFAULT_MAP_ZOOM,
    OUTLET_MARKER_COLOR,
    STREAM_BASE_WIDTH,
    STREAM_COLOR,
    STREAM_WIDTH_PER_ORDER,
)
from .models import OutletSelection
from .rendering import (
    basin_to_geojson,
    dem_to_image_overlay_args,
    streams_to_geojson,
)

_INTERACTIVE_EXTRAS_HINT: str = (
    "The interactive module needs leafmap, ipyleaflet, and matplotlib. "
    "Install them with `pip install floodpath[interactive]`."
)


def _require_leafmap() -> Any:
    """Lazily import leafmap, raising a helpful error if extras aren't installed."""
    try:
        import leafmap  # type: ignore[import-untyped]
    except ImportError as e:
        raise ImportError(_INTERACTIVE_EXTRAS_HINT) from e
    return leafmap


def _require_ipyleaflet() -> Any:
    """Lazily import ipyleaflet, raising a helpful error if extras aren't installed."""
    try:
        import ipyleaflet  # type: ignore[import-untyped]
    except ImportError as e:
        raise ImportError(_INTERACTIVE_EXTRAS_HINT) from e
    return ipyleaflet


class OutletPicker:
    """Interactive Jupyter widget for ArcSWAT-style outlet selection.

    Wraps a `leafmap.Map` showing a hillshaded DEM and the derived stream
    network. Each map click is snapped to the nearest downstream stream
    cell and the upstream basin is delineated and overlaid. The most
    recent selection is exposed via the `selection` attribute and the
    raw map widget via `show()`.

    The picker can also be driven headlessly (no map widget) by calling
    `select(lat, lon)` directly — useful for tests and reproducible
    scripted runs.
    """

    def __init__(
        self,
        dem: DEM,
        flow_grid: FlowGrid,
        streams: StreamNetwork,
        zoom: int = DEFAULT_MAP_ZOOM,
        basemap: str = DEFAULT_BASEMAP,
        width: str | None = DEFAULT_MAP_WIDTH,
        height: str | None = DEFAULT_MAP_HEIGHT,
    ) -> None:
        self.dem: DEM = dem
        self.flow_grid: FlowGrid = flow_grid
        self.streams: StreamNetwork = streams
        self.zoom: int = zoom
        self.basemap: str = basemap
        self.width: str | None = width
        self.height: str | None = height
        self.selection: OutletSelection | None = None
        self._map: Any = None
        self._basin_layer: Any = None
        self._marker: Any = None

    def select(
        self,
        lat: float,
        lon: float,
    ) -> OutletSelection:
        """Snap a click to the stream network and delineate the upstream basin.

        Pure-data entry point — does not touch the map widget. Updates
        `self.selection` so the on-map handler and headless callers stay
        in sync.

        Args:
            lat: Latitude of the click in decimal degrees.
            lon: Longitude of the click in decimal degrees.

        Returns:
            The freshly computed `OutletSelection`.
        """
        (snap_lat, snap_lon), pour_pixel = snap_to_stream(
            self.flow_grid,
            self.streams,
            point=(lat, lon),
        )
        basin = delineate_basin(
            self.flow_grid,
            pour_point=(snap_lat, snap_lon),
        )
        selection = OutletSelection(
            outlet=(snap_lat, snap_lon),
            raw_click=(lat, lon),
            pour_pixel=pour_pixel,
            basin=basin,
            dem=self.dem,
            flow_grid=self.flow_grid,
            streams=self.streams,
        )
        self.selection = selection
        return selection

    def show(self) -> Any:
        """Return the leafmap widget. Builds it on first call.

        Display the returned object as the last expression of a Jupyter
        cell to render the map. Click any pixel inside the patch to set
        the outlet; the basin and outlet marker update in place.
        """
        if self._map is None:
            self._build_map()
        return self._map

    def _build_map(self) -> None:
        leafmap = _require_leafmap()
        ipyleaflet = _require_ipyleaflet()

        center_lat = 0.5 * (self.dem.bbox.min_lat + self.dem.bbox.max_lat)
        center_lon = 0.5 * (self.dem.bbox.min_lon + self.dem.bbox.max_lon)
        m = leafmap.Map(center=(center_lat, center_lon), zoom=self.zoom)
        # leafmap.Map silently ignores `basemap=` and always adds OSM as the
        # first tile layer. Clear it and add the requested basemap explicitly.
        m.layers = ()
        m.add_basemap(self.basemap)
        if self.width is not None:
            m.layout.width = self.width
        if self.height is not None:
            m.layout.height = self.height

        url, bounds = dem_to_image_overlay_args(self.dem)
        m.add(ipyleaflet.ImageOverlay(url=url, bounds=bounds, opacity=0.9))

        m.add(
            ipyleaflet.GeoJSON(
                data=streams_to_geojson(self.flow_grid, self.streams),
                style_callback=_stream_style,
                name="streams",
            )
        )

        m.on_interaction(self._on_map_interaction)
        self._map = m

    def _on_map_interaction(self, **kwargs: Any) -> None:
        if kwargs.get("type") != "click":
            return
        coords = kwargs.get("coordinates")
        if coords is None:
            return
        lat, lon = float(coords[0]), float(coords[1])
        try:
            self.select(lat, lon)
        except ValueError:
            # Click drained off-edge without crossing a stream — leave the
            # current selection untouched. A future iteration could surface
            # this in a status widget; for now the user just clicks again.
            return
        self._refresh_basin_layer()

    def _refresh_basin_layer(self) -> None:
        ipyleaflet = _require_ipyleaflet()
        if self._map is None or self.selection is None:
            return

        if self._basin_layer is not None:
            self._map.remove(self._basin_layer)
        if self._marker is not None:
            self._map.remove(self._marker)

        self._basin_layer = ipyleaflet.GeoJSON(
            data=basin_to_geojson(self.selection.basin),
            style={
                "color": BASIN_BORDER_COLOR,
                "weight": BASIN_BORDER_WIDTH,
                "fillColor": BASIN_FILL_COLOR,
                "fillOpacity": BASIN_FILL_OPACITY,
            },
            name="basin",
        )
        self._map.add(self._basin_layer)

        self._marker = ipyleaflet.Marker(
            location=self.selection.outlet,
            draggable=True,
            title="Drag to fine-tune; drops snap to the nearest stream cell.",
        )
        self._marker.observe(self._on_marker_drag, names="location")
        self._map.add(self._marker)

    def _on_marker_drag(self, change: dict[str, Any]) -> None:
        """Re-snap and re-delineate when the user drags the outlet marker."""
        new_loc = change.get("new")
        if new_loc is None or len(new_loc) < 2:
            return
        lat, lon = float(new_loc[0]), float(new_loc[1])
        # Ignore the "drop" event when the new location already matches the
        # snapped outlet — happens after _refresh_basin_layer re-creates the
        # marker, otherwise we'd recurse on every refresh.
        if self.selection is not None and (lat, lon) == self.selection.outlet:
            return
        try:
            self.select(lat=lat, lon=lon)
        except ValueError:
            return
        self._refresh_basin_layer()


def _stream_style(feature: dict[str, Any]) -> dict[str, Any]:
    """Style callback for stream GeoJSON: thicker line for higher Strahler order."""
    order = int(feature.get("properties", {}).get("strord", 1))
    return {
        "color": STREAM_COLOR,
        "weight": STREAM_BASE_WIDTH + STREAM_WIDTH_PER_ORDER * max(order - 1, 0),
        "opacity": 0.9,
    }


def pick_outlet(
    lat: float,
    lon: float,
    buffer_deg: float = DEM_BUFFER_DEG,
    stream_threshold: int = STREAM_ACCUMULATION_THRESHOLD,
    zoom: int = DEFAULT_MAP_ZOOM,
    basemap: str = DEFAULT_BASEMAP,
    width: str | None = DEFAULT_MAP_WIDTH,
    height: str | None = DEFAULT_MAP_HEIGHT,
    *,
    dem: DEM | None = None,
    flow_grid: FlowGrid | None = None,
    streams: StreamNetwork | None = None,
) -> OutletPicker:
    """Open an interactive map for ArcSWAT-style outlet selection.

    Fetches a DEM patch around `(lat, lon)`, computes flow direction and
    streams, and returns a picker. Display the picker's `show()` widget
    in a Jupyter cell, click the desired outlet, then read `.selection`
    from a follow-up cell to retrieve the snapped outlet + delineated
    upstream basin.

    Args:
        lat: Latitude of the patch center, decimal degrees.
        lon: Longitude of the patch center, decimal degrees.
        buffer_deg: Half-width of the patch around the center, degrees.
        stream_threshold: Minimum upstream cell count for a cell to be
            classified as a stream.
        zoom: Initial leafmap zoom level.
        basemap: leafmap basemap identifier (e.g. "CartoDB.Positron",
            "Esri.WorldImagery", "Esri.WorldGrayCanvas", "OpenTopoMap").
            Default is `CartoDB.Positron` — a near-monochrome light tile
            set that lets the colored overlays read clearly.
        width, height: Optional CSS sizes for the leafmap widget
            (e.g. "700px", "60%"). Default `None` lets leafmap fill the
            notebook cell — pass explicit values when you want a compact
            inspector instead.
        dem: Pre-computed DEM. If supplied, skips the network fetch.
        flow_grid: Pre-computed FlowGrid. If supplied, skips computation.
        streams: Pre-computed StreamNetwork. If supplied, skips
            computation. Must be derived from the same `flow_grid`.

    Returns:
        OutletPicker holding the terrain data and exposing the leafmap
        widget via `show()`.
    """
    if dem is None:
        dem = get_dem(lat=lat, lon=lon, buffer_deg=buffer_deg)
    if flow_grid is None:
        flow_grid = build_flow_grid(dem)
    if streams is None:
        streams = extract_streams(flow_grid, threshold=stream_threshold)

    return OutletPicker(
        dem=dem,
        flow_grid=flow_grid,
        streams=streams,
        zoom=zoom,
        basemap=basemap,
        width=width,
        height=height,
    )
