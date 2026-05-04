"""Unit tests for routing.flood (rainfall-driven inundation)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import DEM, BoundingBox
from floodpath.hydrology.models import FlowGrid, Hand, StreamNetwork
from floodpath.landuse.models import LanduseGrid
from floodpath.routing import (
    RainfallInundationDepth,
    WaterLevelGrid,
    compute_rainfall_inundation,
)


class TestRainfallInundationDepthBasics:
    def test_stats_skip_dry_cells(self) -> None:
        d = RainfallInundationDepth(
            values=np.array([[0.0, 1.0, 2.0]], dtype=np.float32),
            transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
            crs="EPSG:4326",
            bbox=BoundingBox(0, 0, 0.003, 0.001),
            duration_s=21600.0,
            discharge_source="uniform",
        )
        s = d.stats()
        assert s["wet_cells"] == 2
        assert s["min"] == pytest.approx(1.0)
        assert s["max"] == pytest.approx(2.0)
        assert s["mean"] == pytest.approx(1.5)

    def test_stats_all_dry(self) -> None:
        d = RainfallInundationDepth(
            values=np.zeros((3, 3), dtype=np.float32),
            transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
            crs="EPSG:4326",
            bbox=BoundingBox(0, 0, 0.003, 0.003),
            duration_s=21600.0,
            discharge_source="uniform",
        )
        s = d.stats()
        assert s["wet_cells"] == 0

    def test_flooded_fraction(self) -> None:
        d = RainfallInundationDepth(
            values=np.array([[0.0, 0.0, 1.0, 2.0]], dtype=np.float32),
            transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
            crs="EPSG:4326",
            bbox=BoundingBox(0, 0, 0.004, 0.001),
            duration_s=21600.0,
            discharge_source="uniform",
        )
        assert d.flooded_fraction() == pytest.approx(0.5)


class TestRainfallInundationEndToEnd:
    """Run the full rainfall-driven inundation chain on Robit Bata."""

    @pytest.fixture
    def robit_bata_flood(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
        robit_bata_hand: Hand,
        robit_bata_worldcover: LanduseGrid,
        robit_bata_soil,
    ) -> RainfallInundationDepth:
        from floodpath.landuse import landuse_to_roughness
        from floodpath.precip import uniform_precip_like
        from floodpath.routing import (
            accumulate_runoff, compute_water_level, peak_discharge,
        )
        from floodpath.runoff import apply_scs_cn, compute_curve_number
        from floodpath.soil import texture_to_hsg

        hsg = texture_to_hsg(robit_bata_soil)
        cn = compute_curve_number(robit_bata_worldcover, hsg)
        roughness = landuse_to_roughness(robit_bata_worldcover)
        precip = uniform_precip_like(cn, depth_mm=100.0)
        runoff = apply_scs_cn(cn, precip)
        acc = accumulate_runoff(runoff, robit_bata_flow_grid)
        discharge = peak_discharge(acc, duration_s=6 * 3600.0)
        water_level = compute_water_level(
            discharge, roughness, robit_bata_flow_grid,
            robit_bata_streams, robit_bata_dem,
        )
        return compute_rainfall_inundation(
            water_level, robit_bata_hand,
            robit_bata_flow_grid, robit_bata_streams,
        )

    def test_flooded_fraction_pinned(self, robit_bata_flood) -> None:
        # Pinned: 100 mm uniform + 6 hr -> ~9.5% of patch is wet under
        # rainfall-driven HAND inundation. This catches regressions in
        # any of the upstream chain steps (CN, SCS-CN, accumulation,
        # Manning, broadcast, HAND).
        assert robit_bata_flood.flooded_fraction() == pytest.approx(0.095, abs=0.005)

    def test_max_depth_pinned(self, robit_bata_flood) -> None:
        # Pinned: max flood depth ~10.07 m at the outlet (= max water
        # level since HAND=0 at the stream cell itself).
        s = robit_bata_flood.stats()
        assert s["max"] == pytest.approx(10.07, abs=0.10)

    def test_min_depth_among_wet_is_positive(self, robit_bata_flood) -> None:
        # Every "wet" cell must have depth > 0 by construction.
        s = robit_bata_flood.stats()
        assert s["min"] > 0
        assert s["wet_cells"] > 0

    def test_stream_cells_have_max_depth(
        self,
        robit_bata_flood,
        robit_bata_streams: StreamNetwork,
        robit_bata_hand: Hand,
    ) -> None:
        # At a stream cell, HAND=0, so depth = water_level (the maximum
        # possible at that cell). All stream cells should be wet.
        stream_depths = robit_bata_flood.values[robit_bata_streams.mask]
        # Stream cells with valid HAND should be wet.
        valid_stream_hand = robit_bata_hand.values[robit_bata_streams.mask] >= 0
        assert (stream_depths[valid_stream_hand] > 0).all()


class TestShapeMismatchErrors:
    @pytest.fixture
    def stub_inputs(self):
        # Minimal stubs for shape-mismatch testing — bypass the real
        # FlowGrid/Hand assembly since we never reach the pyflwdir call.
        from types import SimpleNamespace
        transform = Affine.translation(0, 0) * Affine.scale(0.001, -0.001)
        bbox = BoundingBox(0, 0, 0.003, 0.003)
        hand = Hand(
            values=np.zeros((3, 3), dtype=np.float32),
            transform=transform, crs="EPSG:4326", bbox=bbox,
            stream_threshold=200,
        )
        flow = SimpleNamespace(
            shape=(3, 3),
            transform=transform,
            crs="EPSG:4326",
            bbox=bbox,
            flwdir_raster=None,
            accumulation=np.zeros((3, 3)),
        )
        streams = StreamNetwork(
            mask=np.zeros((3, 3), dtype=bool),
            order=np.zeros((3, 3), dtype=np.int16),
            threshold=200,
            transform=transform, crs="EPSG:4326",
        )
        return hand, flow, streams

    def test_water_level_shape_mismatch_raises(self, stub_inputs) -> None:
        hand, flow, streams = stub_inputs
        bad_wl = WaterLevelGrid(
            values=np.full((4, 4), np.nan, dtype=np.float32),  # wrong shape
            transform=flow.transform, crs=flow.crs, bbox=flow.bbox,
            duration_s=21600.0, discharge_source="uniform",
        )
        with pytest.raises(ValueError, match="water_level shape"):
            compute_rainfall_inundation(bad_wl, hand, flow, streams)

    def test_hand_shape_mismatch_raises(self, stub_inputs) -> None:
        hand, flow, streams = stub_inputs
        bad_hand = Hand(
            values=np.zeros((4, 4), dtype=np.float32),  # wrong shape
            transform=flow.transform, crs=flow.crs, bbox=flow.bbox,
            stream_threshold=200,
        )
        good_wl = WaterLevelGrid(
            values=np.full(flow.shape, np.nan, dtype=np.float32),
            transform=flow.transform, crs=flow.crs, bbox=flow.bbox,
            duration_s=21600.0, discharge_source="uniform",
        )
        with pytest.raises(ValueError, match="hand shape"):
            compute_rainfall_inundation(good_wl, bad_hand, flow, streams)
