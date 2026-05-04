"""Unit tests for dem.utils."""

import pytest

from floodpath.dem.constants import COPERNICUS_DEM_BASE_URL
from floodpath.dem.models import BoundingBox
from floodpath.dem.utils import bbox_from_point, copernicus_tile_id, copernicus_tile_url, tiles_for_bbox


class TestBboxFromPoint:
    def test_positive_hemisphere(self) -> None:
        bbox = bbox_from_point(47.05, 7.05, 0.1)
        assert bbox.min_lat == pytest.approx(46.95)
        assert bbox.max_lat == pytest.approx(47.15)
        assert bbox.min_lon == pytest.approx(6.95)
        assert bbox.max_lon == pytest.approx(7.15)

    def test_negative_hemisphere(self) -> None:
        bbox = bbox_from_point(-5.0, -39.0, 0.1)
        assert bbox.min_lat == pytest.approx(-5.1)
        assert bbox.max_lat == pytest.approx(-4.9)
        assert bbox.min_lon == pytest.approx(-39.1)
        assert bbox.max_lon == pytest.approx(-38.9)

    def test_zero_buffer_collapses_to_point(self) -> None:
        bbox = bbox_from_point(10.0, 20.0, 0.0)
        assert bbox.min_lat == 10.0
        assert bbox.max_lat == 10.0
        assert bbox.min_lon == 20.0
        assert bbox.max_lon == 20.0


class TestTilesForBbox:
    def test_single_tile_in_one_degree_cell(self) -> None:
        bbox = BoundingBox(min_lon=7.4, min_lat=47.4, max_lon=7.6, max_lat=47.6)
        assert tiles_for_bbox(bbox) == [(47, 7)]

    def test_two_tiles_across_meridian_seam(self) -> None:
        bbox = BoundingBox(min_lon=6.95, min_lat=47.4, max_lon=7.05, max_lat=47.6)
        assert tiles_for_bbox(bbox) == [(47, 6), (47, 7)]

    def test_two_tiles_across_parallel_seam(self) -> None:
        bbox = BoundingBox(min_lon=7.4, min_lat=46.95, max_lon=7.6, max_lat=47.05)
        assert tiles_for_bbox(bbox) == [(46, 7), (47, 7)]

    def test_four_tiles_at_corner(self) -> None:
        bbox = BoundingBox(min_lon=6.95, min_lat=46.95, max_lon=7.05, max_lat=47.05)
        assert sorted(tiles_for_bbox(bbox)) == [(46, 6), (46, 7), (47, 6), (47, 7)]

    def test_negative_hemisphere(self) -> None:
        bbox = BoundingBox(min_lon=-39.1, min_lat=-5.1, max_lon=-38.9, max_lat=-4.9)
        assert tiles_for_bbox(bbox) == [(-6, -40), (-6, -39), (-5, -40), (-5, -39)]

    def test_bbox_edge_exactly_on_integer_excludes_extra_tile(self) -> None:
        # max_lat == 48 sits on the boundary; without the guard we'd add tile 48.
        bbox = BoundingBox(min_lon=7.0, min_lat=47.0, max_lon=8.0, max_lat=48.0)
        assert tiles_for_bbox(bbox) == [(47, 7)]

    def test_bbox_spanning_equator(self) -> None:
        bbox = BoundingBox(min_lon=10.0, min_lat=-0.05, max_lon=10.5, max_lat=0.05)
        assert tiles_for_bbox(bbox) == [(-1, 10), (0, 10)]

    def test_bbox_spanning_prime_meridian(self) -> None:
        bbox = BoundingBox(min_lon=-0.05, min_lat=51.4, max_lon=0.05, max_lat=51.6)
        assert tiles_for_bbox(bbox) == [(51, -1), (51, 0)]


class TestCopernicusTileId:
    def test_north_east(self) -> None:
        assert copernicus_tile_id(47, 7) == "Copernicus_DSM_COG_10_N47_00_E007_00_DEM"

    def test_south_west(self) -> None:
        assert copernicus_tile_id(-5, -39) == "Copernicus_DSM_COG_10_S05_00_W039_00_DEM"

    def test_zero_lat_zero_lon_treated_as_north_east(self) -> None:
        assert copernicus_tile_id(0, 0) == "Copernicus_DSM_COG_10_N00_00_E000_00_DEM"

    def test_lat_padded_to_two_digits(self) -> None:
        assert copernicus_tile_id(3, 50) == "Copernicus_DSM_COG_10_N03_00_E050_00_DEM"

    def test_lon_padded_to_three_digits(self) -> None:
        assert copernicus_tile_id(50, 7) == "Copernicus_DSM_COG_10_N50_00_E007_00_DEM"

    def test_lon_three_digits_no_extra_padding(self) -> None:
        assert copernicus_tile_id(0, -179) == "Copernicus_DSM_COG_10_N00_00_W179_00_DEM"

    def test_mixed_hemisphere(self) -> None:
        assert copernicus_tile_id(45, -120) == "Copernicus_DSM_COG_10_N45_00_W120_00_DEM"


class TestCopernicusTileUrl:
    def test_url_has_tile_id_in_path_twice(self) -> None:
        url = copernicus_tile_url(47, 7)
        tile_id = copernicus_tile_id(47, 7)
        assert url == f"{COPERNICUS_DEM_BASE_URL}/{tile_id}/{tile_id}.tif"

    def test_url_for_southern_western_tile(self) -> None:
        url = copernicus_tile_url(-5, -39)
        tile_id = copernicus_tile_id(-5, -39)
        assert url == f"{COPERNICUS_DEM_BASE_URL}/{tile_id}/{tile_id}.tif"
