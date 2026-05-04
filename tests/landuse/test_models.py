"""Unit tests for landuse.models."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.landuse import WORLDCOVER_CLASSES
from floodpath.landuse.models import LanduseGrid


def _toy_grid() -> LanduseGrid:
    """A 4x4 grid with three classes for arithmetic checks."""
    values = np.array(
        [
            [10, 10, 40, 40],
            [10, 40, 40, 50],
            [10, 40, 40, 50],
            [10, 40, 40, 50],
        ],
        dtype=np.uint8,
    )
    return LanduseGrid(
        values=values,
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.004, 0.004),
        epoch=2021,
        classes=dict(WORLDCOVER_CLASSES),
        units="ESA WorldCover class code",
    )


class TestLanduseGrid:
    def test_shape(self) -> None:
        assert _toy_grid().shape == (4, 4)

    def test_class_counts(self) -> None:
        assert _toy_grid().class_counts() == {10: 5, 40: 8, 50: 3}

    def test_class_name_known(self) -> None:
        assert _toy_grid().class_name(40) == "cropland"

    def test_class_name_unknown(self) -> None:
        assert _toy_grid().class_name(99) == "unknown"

    def test_fraction_present_class(self) -> None:
        assert _toy_grid().fraction(40) == pytest.approx(8 / 16)

    def test_fraction_absent_class(self) -> None:
        assert _toy_grid().fraction(20) == 0.0


class TestRobitBataWorldCoverFixture:
    """Pinned values from the committed Robit Bata WorldCover fixture (2021 v200)."""

    def test_shape_and_metadata(self, robit_bata_worldcover: LanduseGrid) -> None:
        # 0.075 deg bbox at 1/12000 deg/pixel -> 900 cells per side.
        assert robit_bata_worldcover.shape == (900, 900)
        assert robit_bata_worldcover.epoch == 2021
        assert robit_bata_worldcover.crs == "EPSG:4326"
        assert "WorldCover" in robit_bata_worldcover.units

    def test_class_counts_pinned(self, robit_bata_worldcover: LanduseGrid) -> None:
        # Pinned: ESA WorldCover 2021 v200 class breakdown for the Robit
        # Bata 0.075 deg patch (810,000 cells total).
        assert robit_bata_worldcover.class_counts() == {
            10: 34877,    # tree_cover
            20: 15902,    # shrubland
            30: 46291,    # grassland
            40: 698366,   # cropland (dominant)
            50: 11774,    # built_up
            60: 2774,     # bare_or_sparse_vegetation
            80: 1,        # permanent_water_bodies
            90: 15,       # herbaceous_wetland
        }

    def test_dominant_class_is_cropland(
        self,
        robit_bata_worldcover: LanduseGrid,
    ) -> None:
        # The Robit Bata watershed is overwhelmingly agricultural — cropland
        # should dominate by a large margin.
        assert robit_bata_worldcover.fraction(40) == pytest.approx(
            698366 / 810000, abs=1e-6
        )
