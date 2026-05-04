"""Unit tests for exposure.utils."""

from floodpath.dem.models import BoundingBox
from floodpath.exposure.constants import GHSL_BASE_URL
from floodpath.exposure.utils import (
    ghsl_tile_filename,
    ghsl_tile_id,
    ghsl_tile_url,
    tiles_for_bbox,
)


class TestGhslTileId:
    def test_robit_bata(self) -> None:
        # Robit Bata at (11.805, 37.5625): row 8 (10-20N from top), col 22 (30-40E from west).
        assert ghsl_tile_id(11.805, 37.5625) == (8, 22)

    def test_just_north_of_equator(self) -> None:
        # (0.5, 0.5) is unambiguously in R9 (0-10N), C19 (0-10E).
        # We avoid the exact (0, 0) boundary because floor(...) places that
        # corner cell in R10 / C19 by convention.
        assert ghsl_tile_id(0.5, 0.5) == (9, 19)

    def test_southern_western_hemisphere(self) -> None:
        # (-5, -39): row 10 (-10 to 0N), col 15 (-40 to -30E).
        assert ghsl_tile_id(-5.0, -39.0) == (10, 15)

    def test_far_north_west(self) -> None:
        assert ghsl_tile_id(85.0, -179.0) == (1, 1)

    def test_far_south_east(self) -> None:
        # row 18 (-90 to -80N), col 36 (170-180E)
        assert ghsl_tile_id(-85.0, 179.0) == (18, 36)


class TestTilesForBbox:
    def test_single_tile(self) -> None:
        bbox = BoundingBox(min_lon=37.4, min_lat=11.4, max_lon=37.6, max_lat=11.6)
        assert tiles_for_bbox(bbox) == [(8, 22)]

    def test_corner_spanning_four_tiles(self) -> None:
        bbox = BoundingBox(min_lon=29.5, min_lat=9.5, max_lon=30.5, max_lat=10.5)
        assert sorted(tiles_for_bbox(bbox)) == [(8, 21), (8, 22), (9, 21), (9, 22)]

    def test_bbox_spanning_three_rows_includes_interior_row(self) -> None:
        # A bbox covering 0-25N and 0-30E spans rows 7,8,9 and cols 19,20,21
        # (9 tiles total). A 4-corner-only enumeration would miss the
        # interior (row 8, col 20) tiles.
        bbox = BoundingBox(min_lon=0.5, min_lat=0.5, max_lon=29.5, max_lat=24.5)
        assert sorted(tiles_for_bbox(bbox)) == [
            (7, 19), (7, 20), (7, 21),
            (8, 19), (8, 20), (8, 21),
            (9, 19), (9, 20), (9, 21),
        ]


class TestGhslTileFilename:
    def test_basic(self) -> None:
        assert (
            ghsl_tile_filename(2020, 8, 22)
            == "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss_V1_0_R8_C22.tif"
        )

    def test_alternate_epoch(self) -> None:
        assert (
            ghsl_tile_filename(1975, 1, 1)
            == "GHS_BUILT_S_E1975_GLOBE_R2023A_4326_3ss_V1_0_R1_C1.tif"
        )


class TestGhslTileUrl:
    def test_directory_lacks_version_suffix(self) -> None:
        # JRC nests the per-tile zip under a directory whose name omits the
        # _V1_0 suffix; the file basename includes it.
        url = ghsl_tile_url(2020, 8, 22)
        assert url == (
            f"{GHSL_BASE_URL}/"
            "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss/V1-0/tiles/"
            "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss_V1_0_R8_C22.zip"
        )

    def test_alternate_epoch(self) -> None:
        url = ghsl_tile_url(1975, 1, 1)
        assert url.endswith(
            "GHS_BUILT_S_E1975_GLOBE_R2023A_4326_3ss_V1_0_R1_C1.zip"
        )
        assert "/GHS_BUILT_S_E1975_GLOBE_R2023A_4326_3ss/V1-0/tiles/" in url
