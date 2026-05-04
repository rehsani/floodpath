"""Unit tests for routing.manning."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import DEM, BoundingBox
from floodpath.hydrology.models import FlowGrid, StreamNetwork
from floodpath.landuse.models import LanduseGrid
from floodpath.landuse.roughness import RoughnessGrid
from floodpath.routing import (
    DischargeGrid,
    LEOPOLD_MADDOCK_A,
    LEOPOLD_MADDOCK_B,
    MANNING_MIN_DEPTH,
    WaterLevelGrid,
    compute_water_level,
    leopold_maddock_width,
    manning_normal_depth,
)


class TestLeopoldMaddockWidth:
    def test_zero_q_yields_zero_width(self) -> None:
        w = leopold_maddock_width(np.array([0.0]))
        assert w[0] == pytest.approx(0.0)

    def test_one_cubic_metre_per_second(self) -> None:
        # Q=1 -> w = 2.5 * 1^0.5 = 2.5 m
        w = leopold_maddock_width(np.array([1.0]))
        assert w[0] == pytest.approx(LEOPOLD_MADDOCK_A, rel=1e-6)

    def test_hundred_q_with_default_b(self) -> None:
        # Q=100, b=0.5 -> w = 2.5 * sqrt(100) = 25 m
        w = leopold_maddock_width(np.array([100.0]))
        assert w[0] == pytest.approx(25.0, rel=1e-6)

    def test_custom_coefficients(self) -> None:
        # Override a, b to known values.
        w = leopold_maddock_width(np.array([16.0]), a=3.0, b=0.25)
        # 3 * 16^0.25 = 3 * 2 = 6
        assert w[0] == pytest.approx(6.0, rel=1e-6)

    def test_negative_q_clipped_to_zero(self) -> None:
        # Negative discharge shouldn't happen, but should not produce NaN.
        w = leopold_maddock_width(np.array([-5.0]))
        assert w[0] == pytest.approx(0.0)


class TestManningNormalDepth:
    """Hand-computed reference values for Q=10 m^3/s, w=10 m, S=0.001, n=0.04:

        h = ((Q*n) / (w*sqrt(S)))^(3/5)
          = ((10*0.04) / (10*sqrt(0.001)))^(3/5)
          = (0.4 / 0.3162)^(3/5)
          = 1.2649^(3/5)
          = 1.150 m

    All explicit pinned values in this test class share that setup
    unless noted.
    """

    def test_canonical_value(self) -> None:
        h = manning_normal_depth(
            discharge_q=np.array([10.0]),
            width_w=np.array([10.0]),
            slope_s=np.array([0.001]),
            manning_n=np.array([0.04]),
            min_depth=0.0,
        )
        assert h[0] == pytest.approx(1.150, abs=0.01)

    def test_higher_n_gives_deeper_water(self) -> None:
        # Doubling n at constant Q/w/S must increase h (rougher channel
        # needs more head to push the same discharge).
        h_low = manning_normal_depth(
            discharge_q=np.array([10.0]), width_w=np.array([10.0]),
            slope_s=np.array([0.001]), manning_n=np.array([0.02]),
            min_depth=0.0,
        )
        h_high = manning_normal_depth(
            discharge_q=np.array([10.0]), width_w=np.array([10.0]),
            slope_s=np.array([0.001]), manning_n=np.array([0.04]),
            min_depth=0.0,
        )
        assert h_high[0] > h_low[0]

    def test_steeper_slope_gives_shallower(self) -> None:
        # 100x slope -> sqrt(slope) 10x -> denominator 10x -> h reduced.
        h_flat = manning_normal_depth(
            discharge_q=np.array([10.0]), width_w=np.array([10.0]),
            slope_s=np.array([0.0001]), manning_n=np.array([0.04]),
            min_depth=0.0,
        )
        h_steep = manning_normal_depth(
            discharge_q=np.array([10.0]), width_w=np.array([10.0]),
            slope_s=np.array([0.01]), manning_n=np.array([0.04]),
            min_depth=0.0,
        )
        assert h_flat[0] > h_steep[0]

    def test_zero_q_yields_min_depth_floor(self) -> None:
        # Q=0 should give h=0 mathematically; floor pushes to min_depth.
        h = manning_normal_depth(
            discharge_q=np.array([0.0]), width_w=np.array([10.0]),
            slope_s=np.array([0.01]), manning_n=np.array([0.04]),
            min_depth=0.05,
        )
        assert h[0] == pytest.approx(0.05)

    def test_min_slope_clamp(self) -> None:
        # Slope 0 must be clamped to min_slope, not produce inf/NaN.
        h = manning_normal_depth(
            discharge_q=np.array([10.0]), width_w=np.array([10.0]),
            slope_s=np.array([0.0]), manning_n=np.array([0.04]),
            min_depth=0.0,
            min_slope=1e-5,
        )
        assert np.isfinite(h[0])
        # With slope=1e-5, h = ((10*0.04)/(10*sqrt(1e-5)))^(3/5)
        # = (0.4/0.0316)^(3/5) = (12.65)^(3/5) = 4.62 m approx
        assert h[0] == pytest.approx(4.62, abs=0.05)

    def test_zero_width_yields_zero_then_floor(self) -> None:
        # Width=0 means no channel; depth should fall back to min_depth.
        h = manning_normal_depth(
            discharge_q=np.array([10.0]), width_w=np.array([0.0]),
            slope_s=np.array([0.01]), manning_n=np.array([0.04]),
            min_depth=0.05,
        )
        assert h[0] == pytest.approx(0.05)


class TestWaterLevelGridStats:
    def test_stats_skip_nan(self) -> None:
        # Build a tiny grid with mixed NaN (non-stream) and finite values.
        values = np.array([[0.5, np.nan, 1.0]], dtype=np.float32)
        grid = WaterLevelGrid(
            values=values,
            transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
            crs="EPSG:4326",
            bbox=BoundingBox(0, 0, 0.003, 0.001),
            duration_s=21600.0,
            discharge_source="uniform",
        )
        s = grid.stats_at_streams()
        assert s["min"] == pytest.approx(0.5)
        assert s["max"] == pytest.approx(1.0)
        assert s["mean"] == pytest.approx(0.75)


class TestComputeWaterLevelEndToEnd:
    """Ties Manning to the existing Robit Bata fixtures + pipeline."""

    def test_outlet_depth_pinned(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
        robit_bata_worldcover: LanduseGrid,
        robit_bata_soil,
    ) -> None:
        # Pinned: 100 mm uniform precip + 6-hr duration -> outlet
        # peak Q=66.2 m^3/s. Manning normal-depth at that outlet given
        # mild slope and ~20 m channel width gives h around 10 m.
        from floodpath.landuse import landuse_to_roughness
        from floodpath.precip import uniform_precip_like
        from floodpath.runoff import compute_curve_number, apply_scs_cn
        from floodpath.routing import (
            accumulate_runoff, peak_discharge, compute_water_level,
        )
        from floodpath.soil import texture_to_hsg

        hsg = texture_to_hsg(robit_bata_soil)
        cn = compute_curve_number(robit_bata_worldcover, hsg)
        roughness = landuse_to_roughness(robit_bata_worldcover)
        precip = uniform_precip_like(cn, depth_mm=100.0)
        runoff = apply_scs_cn(cn, precip)
        acc = accumulate_runoff(runoff, robit_bata_flow_grid)
        discharge = peak_discharge(acc, duration_s=6 * 3600.0)
        water_level = compute_water_level(
            discharge=discharge,
            roughness=roughness,
            flow_grid=robit_bata_flow_grid,
            streams=robit_bata_streams,
            dem=robit_bata_dem,
        )
        s = water_level.stats_at_streams()
        assert s["max"] == pytest.approx(10.07, abs=0.10)
        assert s["mean"] == pytest.approx(0.96, abs=0.05)
        # Min should be at or above the floor.
        assert s["min"] >= MANNING_MIN_DEPTH - 1e-6

    def test_metadata_propagates(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
        robit_bata_worldcover: LanduseGrid,
        robit_bata_soil,
    ) -> None:
        from floodpath.landuse import landuse_to_roughness
        from floodpath.precip import uniform_precip_like
        from floodpath.runoff import compute_curve_number, apply_scs_cn
        from floodpath.routing import (
            accumulate_runoff, peak_discharge, compute_water_level,
        )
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
        assert water_level.duration_s == 6 * 3600.0
        assert water_level.discharge_source == "uniform"
        assert water_level.method == "manning-normal-depth"
        # Stream cell shape preserved
        assert water_level.shape == robit_bata_flow_grid.shape

    def test_non_stream_cells_are_nan(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
        robit_bata_worldcover: LanduseGrid,
        robit_bata_soil,
    ) -> None:
        from floodpath.landuse import landuse_to_roughness
        from floodpath.precip import uniform_precip_like
        from floodpath.runoff import compute_curve_number, apply_scs_cn
        from floodpath.routing import (
            accumulate_runoff, peak_discharge, compute_water_level,
        )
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
        # NaN where streams.mask is False; finite where True.
        assert np.isnan(water_level.values[~robit_bata_streams.mask]).all()
        assert np.isfinite(water_level.values[robit_bata_streams.mask]).all()
