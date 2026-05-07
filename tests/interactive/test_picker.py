"""Tests for floodpath.interactive (DEM fixture, no network, no leafmap).

These exercise the headless code paths — data preparation, snap-and-delineate,
GeoJSON / hillshade conversions — without instantiating the leafmap widget,
so the suite stays runnable in environments that don't have the optional
`floodpath[interactive]` extras installed.
"""

import base64

import numpy as np
import pytest

from floodpath.dem.models import DEM
from floodpath.hydrology.models import FlowGrid, StreamNetwork
from floodpath.interactive import OutletPicker, OutletSelection, pick_outlet
from floodpath.interactive.rendering import (
    basin_to_geojson,
    dem_to_image_overlay_args,
    streams_to_geojson,
)


class TestPickOutletEntryPoint:
    def test_skips_recompute_when_inputs_supplied(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        picker = pick_outlet(
            lat=11.805,
            lon=37.5625,
            dem=robit_bata_dem,
            flow_grid=robit_bata_flow_grid,
            streams=robit_bata_streams,
        )
        assert isinstance(picker, OutletPicker)
        # Same identity proves the entry point did not refetch / recompute.
        assert picker.dem is robit_bata_dem
        assert picker.flow_grid is robit_bata_flow_grid
        assert picker.streams is robit_bata_streams
        assert picker.selection is None


class TestPickerSelect:
    def test_select_snaps_click_and_delineates_basin(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        # Click hillside cell (50, 50). snap_to_stream traces flow downhill
        # along D8 and lands on a small headwater stream cell; delineate_basin
        # then returns its upstream contributing area.
        from rasterio.transform import xy as rio_xy

        picker = OutletPicker(
            dem=robit_bata_dem,
            flow_grid=robit_bata_flow_grid,
            streams=robit_bata_streams,
        )
        click_lon, click_lat = rio_xy(robit_bata_flow_grid.transform, 50, 50)
        selection = picker.select(lat=click_lat, lon=click_lon)

        assert isinstance(selection, OutletSelection)
        assert selection.raw_click == (click_lat, click_lon)
        # Pinned: cell (50, 50) drains to stream pixel (43, 40) at threshold=200.
        assert selection.pour_pixel == (43, 40)
        assert selection.outlet[0] == pytest.approx(11.83041666666667, abs=1e-9)
        assert selection.outlet[1] == pytest.approx(37.53625, abs=1e-9)
        # Pinned: basin draining to (43, 40) contains 206 cells.
        assert selection.basin.cell_count == 206
        assert picker.selection is selection

    def test_select_rejects_off_edge_drain(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        from floodpath.hydrology import extract_streams
        from rasterio.transform import xy as rio_xy

        sparse_streams = extract_streams(robit_bata_flow_grid, threshold=20000)
        picker = OutletPicker(
            dem=robit_bata_dem,
            flow_grid=robit_bata_flow_grid,
            streams=sparse_streams,
        )
        lon, lat = rio_xy(robit_bata_flow_grid.transform, 0, 0)
        with pytest.raises(ValueError, match="drains off the patch edge"):
            picker.select(lat=lat, lon=lon)
        assert picker.selection is None


class TestRendering:
    def test_dem_image_overlay_args_returns_base64_png(
        self,
        robit_bata_dem: DEM,
    ) -> None:
        url, bounds = dem_to_image_overlay_args(robit_bata_dem)
        assert url.startswith("data:image/png;base64,")
        # Decode header + magic bytes to confirm it's a real PNG.
        payload = base64.b64decode(url.split(",", 1)[1])
        assert payload.startswith(b"\x89PNG\r\n\x1a\n")
        # Bounds must be ((min_lat, min_lon), (max_lat, max_lon)).
        (lat_min, lon_min), (lat_max, lon_max) = bounds
        assert lat_min == pytest.approx(robit_bata_dem.bbox.min_lat)
        assert lon_min == pytest.approx(robit_bata_dem.bbox.min_lon)
        assert lat_max == pytest.approx(robit_bata_dem.bbox.max_lat)
        assert lon_max == pytest.approx(robit_bata_dem.bbox.max_lon)

    def test_streams_geojson_one_linestring_per_segment(
        self,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        gj = streams_to_geojson(robit_bata_flow_grid, robit_bata_streams)
        assert gj["type"] == "FeatureCollection"
        assert len(gj["features"]) > 0
        for feat in gj["features"]:
            assert feat["geometry"]["type"] == "LineString"
            assert "strord" in feat["properties"]
            assert feat["properties"]["strord"] >= 1

    def test_basin_geojson_polygon(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        from rasterio.transform import xy as rio_xy

        picker = OutletPicker(
            dem=robit_bata_dem,
            flow_grid=robit_bata_flow_grid,
            streams=robit_bata_streams,
        )
        click_lon, click_lat = rio_xy(robit_bata_flow_grid.transform, 50, 50)
        selection = picker.select(lat=click_lat, lon=click_lon)
        gj = basin_to_geojson(selection.basin)
        assert gj["type"] == "FeatureCollection"
        assert len(gj["features"]) >= 1
        # Every feature is a polygon (or multipolygon for fragmented basins).
        for feat in gj["features"]:
            assert feat["geometry"]["type"] in ("Polygon", "MultiPolygon")


pytest.importorskip("leafmap", reason="floodpath[interactive] extras not installed")
pytest.importorskip("ipyleaflet", reason="floodpath[interactive] extras not installed")


class TestPickerShow:
    """Map-construction smoke tests; skipped if optional extras absent."""

    def test_show_builds_map_with_dem_and_stream_layers(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        picker = OutletPicker(
            dem=robit_bata_dem,
            flow_grid=robit_bata_flow_grid,
            streams=robit_bata_streams,
        )
        m = picker.show()
        kinds = [type(layer).__name__ for layer in m.layers]
        # Tile basemap + DEM hillshade + stream LineStrings.
        assert "TileLayer" in kinds
        assert "ImageOverlay" in kinds
        assert "GeoJSON" in kinds
        # show() is idempotent — second call returns the same widget.
        assert picker.show() is m

    def test_clicks_replace_basin_overlay_in_place(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        from rasterio.transform import xy as rio_xy

        picker = OutletPicker(
            dem=robit_bata_dem,
            flow_grid=robit_bata_flow_grid,
            streams=robit_bata_streams,
        )
        m = picker.show()
        baseline = len(m.layers)

        click_lon, click_lat = rio_xy(robit_bata_flow_grid.transform, 50, 50)
        picker.select(lat=click_lat, lon=click_lon)
        picker._refresh_basin_layer()
        assert len(m.layers) == baseline + 2  # basin polygon + outlet marker

        # A second click must REPLACE the basin/marker, not append.
        click2_lon, click2_lat = rio_xy(robit_bata_flow_grid.transform, 100, 100)
        picker.select(lat=click2_lat, lon=click2_lon)
        picker._refresh_basin_layer()
        assert len(m.layers) == baseline + 2
