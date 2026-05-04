"""Tests for compute_damage on the rainfall-driven inundation path.

The static-water-level damage tests live in test_compute.py and continue
to pass — this module only exercises the new RainfallInundationDepth
branch and the scenario metadata.
"""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.exposure.models import ExposureGrid
from floodpath.damage import (
    JRC_AFRICA_RESIDENTIAL,
    compute_damage,
)
from floodpath.routing.flood import RainfallInundationDepth


def _toy_rainfall_inundation(
    values: np.ndarray,
    duration_s: float = 21600.0,
    discharge_source: str = "uniform",
) -> RainfallInundationDepth:
    return RainfallInundationDepth(
        values=values.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        duration_s=duration_s,
        discharge_source=discharge_source,
    )


def _toy_exposure(values: np.ndarray) -> ExposureGrid:
    return ExposureGrid(
        values=values.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        epoch=2020,
        units="m^2 of built-up surface per cell",
    )


class TestRainfallDamageScenarioMetadata:
    def test_scenario_string_includes_source_and_duration(self) -> None:
        # Hand-pick depths so JRC_AFRICA_RESIDENTIAL evaluates at known
        # points without ambiguity.
        depth = _toy_rainfall_inundation(
            np.array([[0.0, 1.0, 2.0]]),
            duration_s=3600.0,
            discharge_source="ERA5",
        )
        exposure = _toy_exposure(np.full((1, 3), 100.0))
        damage = compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
        assert "rainfall-driven" in damage.scenario
        assert "ERA5" in damage.scenario
        assert "T=1.0 hr" in damage.scenario
        assert "manning" in damage.scenario.lower()

    def test_water_level_set_to_max_depth(self) -> None:
        # For rainfall scenarios, water_level should be the per-cell max
        # depth (a one-number summary), not zero or the input duration.
        depth = _toy_rainfall_inundation(np.array([[0.5, 3.7, 1.0]]))
        exposure = _toy_exposure(np.full((1, 3), 100.0))
        damage = compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
        assert damage.water_level == pytest.approx(3.7, abs=1e-5)

    def test_curve_name_propagated(self) -> None:
        depth = _toy_rainfall_inundation(np.array([[1.0]]))
        exposure = _toy_exposure(np.full((1, 1), 100.0))
        damage = compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
        assert damage.curve_name == JRC_AFRICA_RESIDENTIAL.name


class TestRainfallDamageNumerics:
    def test_zero_depth_yields_zero_damage(self) -> None:
        depth = _toy_rainfall_inundation(np.zeros((3, 3)))
        exposure = _toy_exposure(np.full((3, 3), 200.0))
        damage = compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
        assert damage.values.sum() == pytest.approx(0.0)

    def test_aligned_grids_no_upsample(self) -> None:
        # depth and exposure share the same grid -> no upsampling needed.
        # JRC_AFRICA_RESIDENTIAL at 1.0 m depth on a 100 m^2 cell: damage =
        # fraction(1m) * 100. This must equal what the static path returns
        # for the same depth.
        depth = _toy_rainfall_inundation(np.array([[1.0]]))
        exposure = _toy_exposure(np.full((1, 1), 100.0))
        damage = compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
        expected_fraction = float(JRC_AFRICA_RESIDENTIAL(np.array([1.0]))[0])
        assert damage.values[0, 0] == pytest.approx(expected_fraction * 100.0)

    def test_upsampled_grids_preserve_total_exposure(self) -> None:
        # depth grid 3x finer than exposure (factor=3 upsampling), but
        # both must cover the same geographic bbox. Exposure: 1x1 cell
        # of 900 m^2; depth: 3x3 cells, each at the 1.0 m depth.
        # After upsampling, each fine cell holds 900/9 = 100 m^2.
        # Total damage = fraction(1m) * 900 m^2.
        bbox = BoundingBox(0.0, 0.0, 0.003, 0.003)
        # Depth: 3x3 with pixel 0.001
        depth = RainfallInundationDepth(
            values=np.full((3, 3), 1.0, dtype=np.float32),
            transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
            crs="EPSG:4326",
            bbox=bbox,
            duration_s=21600.0,
            discharge_source="uniform",
        )
        # Exposure: 1x1 spanning the same bbox (pixel = 0.003).
        exposure = ExposureGrid(
            values=np.array([[900.0]], dtype=np.float32),
            transform=Affine.translation(0, 0) * Affine.scale(0.003, -0.003),
            crs="EPSG:4326",
            bbox=bbox,
            epoch=2020,
            units="m^2 of built-up surface per cell",
        )
        damage = compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
        # Each of 9 fine cells: fraction * (900/9). Total damage = fraction * 900.
        f = float(JRC_AFRICA_RESIDENTIAL(np.array([1.0]))[0])
        assert damage.values.sum() == pytest.approx(f * 900.0, rel=1e-5)


class TestRobitBataRainfallDamage:
    """End-to-end pinned values on the Robit Bata fixtures."""

    @pytest.fixture
    def rainfall_damage(
        self,
        robit_bata_dem,
        robit_bata_flow_grid,
        robit_bata_streams,
        robit_bata_hand,
        robit_bata_worldcover,
        robit_bata_soil,
        robit_bata_ghsl,
    ):
        from floodpath.landuse import landuse_to_roughness
        from floodpath.precip import uniform_precip_like
        from floodpath.routing import (
            accumulate_runoff, peak_discharge,
            compute_water_level, compute_rainfall_inundation,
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
        flood = compute_rainfall_inundation(
            water_level, robit_bata_hand,
            robit_bata_flow_grid, robit_bata_streams,
        )
        return compute_damage(flood, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)

    def test_total_damage_pinned(self, rainfall_damage) -> None:
        # Pinned: 100 mm × 6 hr storm yields ~7,355 m^2 of damaged
        # built-up surface across the Robit Bata patch. Significantly
        # smaller than the 69,199 m^2 from the hypothetical static
        # 5 m water level (the rainfall flood is a narrow ribbon).
        assert rainfall_damage.values.sum() == pytest.approx(7355.0, abs=50.0)

    def test_smaller_than_static_5m_scenario(
        self,
        rainfall_damage,
        robit_bata_hand,
        robit_bata_ghsl,
    ) -> None:
        # Sanity: 100 mm rainfall-driven damage should be much less
        # than the hypothetical 5 m static water level scenario, since
        # 5 m everywhere floods broad valleys while 100 mm rain only
        # gives ~10 m at the outlet decaying upstream.
        from floodpath.damage import compute_inundation_depth
        static_depth = compute_inundation_depth(robit_bata_hand, water_level=5.0)
        static_damage = compute_damage(static_depth, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)
        assert rainfall_damage.values.sum() < static_damage.values.sum()
        # Roughly an order of magnitude smaller — flood extent is ~10x narrower.
        assert rainfall_damage.values.sum() < 0.2 * static_damage.values.sum()

    def test_scenario_metadata_pinned(self, rainfall_damage) -> None:
        assert "rainfall-driven" in rainfall_damage.scenario
        assert "uniform" in rainfall_damage.scenario
        assert "T=6.0 hr" in rainfall_damage.scenario
        # water_level set to per-cell max depth from rainfall flood.
        assert rainfall_damage.water_level == pytest.approx(10.07, abs=0.10)
