"""Unit tests for landuse.utils."""

import pytest

from floodpath.dem.models import BoundingBox
from floodpath.landuse.constants import WORLDCOVER_BASE_URL
from floodpath.landuse.utils import (
    tiles_for_bbox,
    worldcover_tile_id,
    worldcover_tile_name,
    worldcover_tile_url,
)


class TestWorldcoverTileId:
    def test_robit_bata(self) -> None:
        # Robit Bata at (11.805, 37.5625) snaps to the (9, 36) 3x3 tile.
        assert worldcover_tile_id(11.805, 37.5625) == (9, 36)

    def test_negative_lat(self) -> None:
        # (-5.5, 12.0) -> floor(-5.5/3)*3 = -6 lat, floor(12/3)*3 = 12 lon.
        assert worldcover_tile_id(-5.5, 12.0) == (-6, 12)

    def test_negative_lon(self) -> None:
        # (10.0, -39.0) -> 9 lat, -39 lon (already a 3-deg multiple).
        assert worldcover_tile_id(10.0, -39.0) == (9, -39)

    def test_negative_lon_off_boundary(self) -> None:
        # (10.0, -38.5) -> floor(-38.5/3)*3 = -39.
        assert worldcover_tile_id(10.0, -38.5) == (9, -39)

    def test_exact_corner(self) -> None:
        # The SW-corner (9, 36) belongs to its own tile, not the southern one.
        assert worldcover_tile_id(9.0, 36.0) == (9, 36)


class TestWorldcoverTileName:
    def test_northern_eastern(self) -> None:
        assert worldcover_tile_name(9, 36) == "N09E036"

    def test_southern_western(self) -> None:
        assert worldcover_tile_name(-12, -45) == "S12W045"

    def test_zero_pads_lat_two_lon_three(self) -> None:
        assert worldcover_tile_name(3, 6) == "N03E006"


class TestTilesForBbox:
    def test_single_tile(self) -> None:
        bbox = BoundingBox(min_lon=37.4, min_lat=11.4, max_lon=37.6, max_lat=11.6)
        assert tiles_for_bbox(bbox) == [(9, 36)]

    def test_corner_spanning_four_tiles(self) -> None:
        # A 1-deg bbox crossing both a 3-deg lat boundary (12) and a
        # 3-deg lon boundary (39) hits four neighbouring tiles.
        bbox = BoundingBox(min_lon=38.5, min_lat=11.5, max_lon=39.5, max_lat=12.5)
        assert sorted(tiles_for_bbox(bbox)) == [
            (9, 36), (9, 39), (12, 36), (12, 39),
        ]

    def test_bbox_spanning_three_tile_rows_includes_interior_row(self) -> None:
        # 7-deg lat span (covering 9, 12, 15) with 7-deg lon span
        # (covering 36, 39, 42) -> 3x3 = 9 tiles, including interior (12, 39).
        bbox = BoundingBox(min_lon=36.5, min_lat=9.5, max_lon=42.5, max_lat=15.5)
        assert sorted(tiles_for_bbox(bbox)) == [
            (9, 36), (9, 39), (9, 42),
            (12, 36), (12, 39), (12, 42),
            (15, 36), (15, 39), (15, 42),
        ]

    def test_bbox_aligned_exactly_to_tile_boundary(self) -> None:
        # max edge sits exactly on a tile boundary -> exclude the tile beyond it.
        bbox = BoundingBox(min_lon=36.0, min_lat=9.0, max_lon=39.0, max_lat=12.0)
        assert tiles_for_bbox(bbox) == [(9, 36)]


class TestWorldcoverTileUrl:
    def test_2021_url_uses_v200(self) -> None:
        url = worldcover_tile_url(9, 36, year=2021)
        assert url == (
            f"{WORLDCOVER_BASE_URL}/v200/2021/map/"
            "ESA_WorldCover_10m_2021_v200_N09E036_Map.tif"
        )

    def test_2020_url_uses_v100(self) -> None:
        url = worldcover_tile_url(9, 36, year=2020)
        assert url == (
            f"{WORLDCOVER_BASE_URL}/v100/2020/map/"
            "ESA_WorldCover_10m_2020_v100_N09E036_Map.tif"
        )

    def test_unknown_year_raises(self) -> None:
        with pytest.raises(ValueError, match="year must be"):
            worldcover_tile_url(9, 36, year=2019)
