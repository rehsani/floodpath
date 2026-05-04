"""Unit tests for routing.utils.cell_areas_m2."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.routing import cell_areas_m2
from floodpath.routing.constants import DEG_LAT_M


class TestProjectedCrs:
    def test_uniform_metres(self) -> None:
        # A 30 m × 30 m projected pixel: every cell area must be 900 m^2.
        transform = Affine.translation(0, 0) * Affine.scale(30.0, -30.0)
        areas = cell_areas_m2(transform, shape=(4, 4), crs="EPSG:32636")
        assert areas.shape == (4, 4)
        np.testing.assert_array_equal(areas, np.full((4, 4), 900.0))

    def test_non_square_pixel(self) -> None:
        # 25 × 50 m pixels -> 1250 m^2 each.
        transform = Affine.translation(0, 0) * Affine.scale(25.0, -50.0)
        areas = cell_areas_m2(transform, shape=(2, 2), crs="EPSG:32636")
        np.testing.assert_array_equal(areas, np.full((2, 2), 1250.0))


class TestGeographicCrs:
    def test_equator_pixel_area(self) -> None:
        # 1 deg × 1 deg pixel at the equator: cos(0) = 1, area = (DEG_LAT_M)^2.
        # transform top-edge latitude = 1 deg, e = -1 deg -> centre row at 0.5 deg.
        transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 1.0)  # row 0 centre at lat 0.5
        areas = cell_areas_m2(transform, shape=(1, 1), crs="EPSG:4326")
        # cos(0.5 deg) ~ 0.99996; effectively (DEG_LAT_M)^2.
        assert areas.shape == (1, 1)
        expected = DEG_LAT_M * DEG_LAT_M * np.cos(np.radians(0.5))
        assert areas[0, 0] == pytest.approx(expected, rel=1e-6)

    def test_high_latitude_pixel_smaller(self) -> None:
        # At 60 deg N, cos(60) = 0.5 -> pixel area is HALF the equator's.
        # Build two grids: one at equator, one at 60 deg N.
        eq = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 0.005)  # row 0 centre at lat 0
        hi = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 60.005)  # row 0 centre at lat 60
        a_eq = cell_areas_m2(eq, shape=(1, 1), crs="EPSG:4326")
        a_hi = cell_areas_m2(hi, shape=(1, 1), crs="EPSG:4326")
        assert a_hi[0, 0] == pytest.approx(a_eq[0, 0] * 0.5, rel=1e-3)

    def test_southern_hemisphere(self) -> None:
        # cos(-30) == cos(30); area at -30 deg should equal area at +30 deg.
        north = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 30.005)
        south = Affine(0.01, 0.0, 0.0, 0.0, -0.01, -29.995)  # row centre = -30
        a_n = cell_areas_m2(north, shape=(1, 1), crs="EPSG:4326")
        a_s = cell_areas_m2(south, shape=(1, 1), crs="EPSG:4326")
        assert a_n[0, 0] == pytest.approx(a_s[0, 0], rel=1e-6)

    def test_robit_bata_dem_cell_area(self) -> None:
        # Sanity: Robit Bata DEM at lat ~11.8, 1 arc-sec pixels.
        # Expected area ≈ 30 m × 30 m × cos(11.8°) ≈ 940 m^2.
        # transform.a = e = 1/3600 deg.
        pixel = 1.0 / 3600.0
        transform = Affine(pixel, 0.0, 37.5625, 0.0, -pixel, 11.8425)
        areas = cell_areas_m2(transform, shape=(270, 270), crs="EPSG:4326")
        # Centre row of the patch is at lat ~ 11.805.
        centre_area = float(areas[135, 0])
        # Expected: pixel * 111319.5 * cos(11.8) = 30.21 m  (x)
        #           pixel * 111319.5            = 30.92 m  (y)
        # Area ≈ 934 m^2.
        assert centre_area == pytest.approx(934.0, abs=2.0)


class TestRowVariation:
    def test_areas_decrease_northward(self) -> None:
        # In the northern hemisphere, area decreases as latitude increases —
        # so within a single grid, the *northern* (smaller-row-index) rows
        # have *smaller* areas than the southern rows.
        # transform.f = top-edge lat = 60, transform.e = -1 -> rows go 60, 59, 58, ...
        transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 60.0)
        areas = cell_areas_m2(transform, shape=(3, 3), crs="EPSG:4326")
        # Row 0 centre = 59.5 deg, row 2 centre = 57.5 deg.
        # cos(59.5) < cos(57.5), so row 0 area should be smaller.
        assert areas[0, 0] < areas[2, 0]
