"""Unit tests for slope_along_flow + pixel_sizes_m."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import DEM, BoundingBox
from floodpath.hydrology.models import FlowGrid
from floodpath.hydrology import build_flow_grid
from floodpath.routing import pixel_sizes_m, slope_along_flow
from floodpath.routing.constants import MANNING_MIN_SLOPE


class TestPixelSizesM:
    def test_projected_metres(self) -> None:
        # 30m projected pixel: row size scalar = 30, x-per-row = 30 everywhere.
        transform = Affine.translation(0, 0) * Affine.scale(30.0, -30.0)
        x_per_row, y = pixel_sizes_m(transform, shape=(4, 4), crs="EPSG:32636")
        np.testing.assert_array_equal(x_per_row, np.full(4, 30.0))
        assert y == pytest.approx(30.0)

    def test_geographic_equator_vs_60n(self) -> None:
        # Geographic CRS: x-size shrinks by cos(60) ~ 0.5 at 60 deg N.
        transform_eq = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 0.005)
        transform_hi = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 60.005)
        eq_x, eq_y = pixel_sizes_m(transform_eq, shape=(1, 1), crs="EPSG:4326")
        hi_x, hi_y = pixel_sizes_m(transform_hi, shape=(1, 1), crs="EPSG:4326")
        # y is constant
        assert hi_y == pytest.approx(eq_y, rel=1e-9)
        # x at 60 deg N is half (cos(60) = 0.5)
        assert hi_x[0] == pytest.approx(eq_x[0] * 0.5, rel=1e-3)


class TestSlopeAlongFlow:
    def test_slope_clamped_to_min(self) -> None:
        # Flat DEM: every cell's downstream is itself or has zero drop.
        # Slope must be clamped to min_slope, NOT zero (otherwise sqrt
        # blows up downstream in Manning).
        flat = np.full((10, 10), 100.0, dtype=np.float32)
        # build_flow_grid uses pyflwdir.from_dem which fills depressions
        transform = Affine.translation(0, 0) * Affine.scale(0.0001, -0.0001)
        dem = DEM(
            elevation=flat,
            transform=transform,
            crs="EPSG:4326",
            bbox=BoundingBox(0, 0, 0.001, 0.001),
        )
        flow = build_flow_grid(dem)
        slope = slope_along_flow(flow, dem)
        assert (slope >= MANNING_MIN_SLOPE).all()
        # On a flat DEM, basically every cell is at the floor.
        assert slope.max() == pytest.approx(MANNING_MIN_SLOPE, abs=1e-9)

    def test_inclined_dem_yields_finite_slopes(self) -> None:
        # 10x10 DEM that drops 1 m per cell from north to south.
        nrows, ncols = 10, 10
        elev = np.array(
            [[100 - r for c in range(ncols)] for r in range(nrows)],
            dtype=np.float32,
        )
        transform = Affine.translation(0, 0) * Affine.scale(0.0001, -0.0001)
        dem = DEM(
            elevation=elev,
            transform=transform,
            crs="EPSG:4326",
            bbox=BoundingBox(0, 0, 0.001, 0.001),
        )
        flow = build_flow_grid(dem)
        slope = slope_along_flow(flow, dem)
        # Slopes must be positive and at least min_slope; some cells will
        # have substantial slopes (~1m drop / ~10m pixel = 0.1 m/m).
        assert (slope >= MANNING_MIN_SLOPE).all()
        # Most cells should have actual slopes well above the floor.
        substantial = (slope > 0.001).sum()
        assert substantial > 0

    def test_robit_bata_slope_distribution(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        # Robit Bata is a real mountain catchment — expect slopes ranging
        # from the floor (valley flats) up to several percent (steep
        # hillsides). Median should be in mountain-catchment range.
        slope = slope_along_flow(robit_bata_flow_grid, robit_bata_dem)
        assert slope.shape == robit_bata_dem.shape
        assert (slope >= MANNING_MIN_SLOPE).all()
        # Median slope > 1% — verifies we're picking up real terrain
        # gradients, not just flat-fill artefacts.
        assert float(np.median(slope)) > 0.01
        # Max slope should be substantial but not absurd (no cliffs in
        # this part of Ethiopia).
        assert float(slope.max()) < 1.0  # less than 100% (45 deg)
