"""Tests for damage.compute.compute_damage (offline, fixtures only)."""

import numpy as np
import pytest
from rasterio.transform import from_bounds

from floodpath.damage import (
    JRC_AFRICA_RESIDENTIAL,
    compute_damage,
    compute_inundation_depth,
)
from floodpath.damage.compute import _upsample_preserving_total
from floodpath.damage.models import InundationDepth
from floodpath.dem.models import BoundingBox
from floodpath.exposure.models import ExposureGrid
from floodpath.hydrology.models import Hand


class TestUpsamplePreservingTotal:
    def test_total_is_preserved_with_factor_3(self) -> None:
        rng = np.random.default_rng(seed=0)
        values = rng.uniform(0, 10000, size=(90, 90))
        upsampled = _upsample_preserving_total(values, factor=3)
        assert upsampled.shape == (270, 270)
        assert upsampled.sum() == pytest.approx(values.sum())

    def test_each_block_has_one_ninth_of_parent(self) -> None:
        values = np.array([[9.0, 18.0], [27.0, 36.0]])
        upsampled = _upsample_preserving_total(values, factor=3)
        # Top-left 3x3 block all equal 9/9 = 1.0; top-right 3x3 = 18/9 = 2.0; etc.
        assert (upsampled[0:3, 0:3] == 1.0).all()
        assert (upsampled[0:3, 3:6] == 2.0).all()
        assert (upsampled[3:6, 0:3] == 3.0).all()
        assert (upsampled[3:6, 3:6] == 4.0).all()


class TestComputeDamage:
    def test_zero_water_level_produces_zero_damage(
        self,
        robit_bata_hand: Hand,
        robit_bata_ghsl: ExposureGrid,
    ) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=0.0)
        dmg = compute_damage(depth, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)
        assert dmg.values.sum() == 0.0

    def test_damage_at_one_metre_pinned(
        self,
        robit_bata_hand: Hand,
        robit_bata_ghsl: ExposureGrid,
    ) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=1.0)
        dmg = compute_damage(depth, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)
        # Pinned for the Robit Bata fixture: 7,651.30 m^2 of built-up
        # surface damaged at a 1 m water level (Africa residential curve).
        assert dmg.values.sum() == pytest.approx(7651.298016, abs=1e-3)

    def test_damage_at_five_metres_pinned(
        self,
        robit_bata_hand: Hand,
        robit_bata_ghsl: ExposureGrid,
    ) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=5.0)
        dmg = compute_damage(depth, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)
        # Pinned: at 5 m water level, ~10.8% of total built-up area damaged.
        assert dmg.values.sum() == pytest.approx(69199.277157, abs=1e-3)

    def test_damage_grid_matches_depth_grid(
        self,
        robit_bata_hand: Hand,
        robit_bata_ghsl: ExposureGrid,
    ) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=2.0)
        dmg = compute_damage(depth, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)
        # Damage map lives on the (finer) depth grid, not the exposure grid.
        assert dmg.shape == depth.shape
        assert dmg.crs == depth.crs

    def test_damage_metadata_propagates(
        self,
        robit_bata_hand: Hand,
        robit_bata_ghsl: ExposureGrid,
    ) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=3.0)
        dmg = compute_damage(depth, robit_bata_ghsl, JRC_AFRICA_RESIDENTIAL)
        assert dmg.water_level == 3.0
        assert "Africa" in dmg.curve_name
        assert "damaged" in dmg.units

    def test_mismatched_bboxes_raise(self) -> None:
        # Depth and exposure that cover different regions but happen to have an
        # integer shape ratio must be rejected — otherwise we'd silently combine
        # the wrong rasters and produce nonsense damage.
        depth = InundationDepth(
            values=np.full((90, 90), 2.0, dtype=np.float64),
            transform=from_bounds(0.0, 0.0, 1.0, 1.0, 90, 90),
            crs="EPSG:4326",
            bbox=BoundingBox(0.0, 0.0, 1.0, 1.0),
            water_level=2.0,
        )
        exposure = ExposureGrid(
            values=np.full((30, 30), 100.0, dtype=np.uint16),
            transform=from_bounds(50.0, 50.0, 51.0, 51.0, 30, 30),
            crs="EPSG:4326",
            bbox=BoundingBox(50.0, 50.0, 51.0, 51.0),
            epoch=2020,
            units="m^2 of built-up surface per cell",
        )
        with pytest.raises(ValueError, match="different geographic regions"):
            compute_damage(depth, exposure, JRC_AFRICA_RESIDENTIAL)
