"""Tests for hydrology.hand.compute_hand (DEM fixture, no network)."""

import numpy as np
import pytest

from floodpath.hydrology.models import Hand, StreamNetwork


class TestComputeHand:
    def test_shape_matches_grid(
        self,
        robit_bata_streams: StreamNetwork,
        robit_bata_hand: Hand,
    ) -> None:
        # The HAND raster should mirror the StreamNetwork mask shape exactly.
        assert robit_bata_hand.shape == robit_bata_streams.mask.shape

    def test_stream_cells_have_zero_hand(
        self,
        robit_bata_streams: StreamNetwork,
        robit_bata_hand: Hand,
    ) -> None:
        # Stream cells are by definition at the drainage; HAND must be 0 there.
        assert (robit_bata_hand.values[robit_bata_streams.mask] == 0).all()

    def test_no_negative_hand_after_dem_adjust(
        self,
        robit_bata_hand: Hand,
    ) -> None:
        # dem_adjust enforces monotonic-down elevation along flow paths so
        # raw-DEM negative-HAND artefacts disappear. The minimum should be
        # exactly zero (stream cells), never negative.
        assert robit_bata_hand.values.min() == 0.0

    def test_hand_max_pinned_for_robit_bata_fixture(
        self,
        robit_bata_hand: Hand,
    ) -> None:
        # Pinned for the Robit Bata fixture at threshold=200: the highest
        # ridge in the patch is ~111 m above its nearest drainage.
        assert robit_bata_hand.values.max() == pytest.approx(111.1919, abs=0.001)

    def test_hand_mean_pinned_for_robit_bata_fixture(
        self,
        robit_bata_hand: Hand,
    ) -> None:
        # Pinned for the Robit Bata fixture at threshold=200.
        assert robit_bata_hand.values.mean() == pytest.approx(17.9822, abs=0.001)

    def test_threshold_is_propagated_from_streams(
        self,
        robit_bata_streams: StreamNetwork,
        robit_bata_hand: Hand,
    ) -> None:
        assert robit_bata_hand.stream_threshold == robit_bata_streams.threshold

    def test_hand_is_finite_everywhere(
        self,
        robit_bata_hand: Hand,
    ) -> None:
        # No NaN/inf — we feed a fully-finite DEM, so HAND must be finite too.
        assert np.isfinite(robit_bata_hand.values).all()
