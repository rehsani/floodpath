"""Tests for damage.inundation.compute_inundation_depth (DEM fixture, no network)."""

import pytest

from floodpath.damage import compute_inundation_depth
from floodpath.hydrology.models import Hand


class TestComputeInundationDepth:
    def test_zero_water_level_yields_no_flooding(
        self,
        robit_bata_hand: Hand,
    ) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=0.0)
        assert (depth.values == 0).all()
        assert depth.water_level == 0.0

    def test_negative_water_level_raises(self, robit_bata_hand: Hand) -> None:
        with pytest.raises(ValueError, match="water_level must be >= 0"):
            compute_inundation_depth(robit_bata_hand, water_level=-1.0)

    def test_max_depth_equals_water_level(self, robit_bata_hand: Hand) -> None:
        # Stream cells have HAND=0 -> their depth equals the water level.
        depth = compute_inundation_depth(robit_bata_hand, water_level=5.0)
        assert depth.values.max() == 5.0

    def test_high_hand_cells_are_dry(self, robit_bata_hand: Hand) -> None:
        # Robit's max HAND is ~111 m; a 10 m water level should leave most
        # cells dry (depth = 0).
        depth = compute_inundation_depth(robit_bata_hand, water_level=10.0)
        # Pinned to robit_bata fixture: a 10 m level floods 27,717 of 72,900
        # cells (~38%) — the rest sit on uplands above 10 m HAND.
        assert (depth.values > 0).sum() == 27717

    def test_depth_inherits_grid_metadata(self, robit_bata_hand: Hand) -> None:
        depth = compute_inundation_depth(robit_bata_hand, water_level=2.0)
        assert depth.shape == robit_bata_hand.shape
        assert depth.crs == robit_bata_hand.crs
