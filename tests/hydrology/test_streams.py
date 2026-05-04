"""Tests for hydrology.streams.extract_streams (DEM fixture, no network)."""

import numpy as np

from floodpath.hydrology import extract_streams
from floodpath.hydrology.models import FlowGrid


class TestExtractStreams:
    def test_mask_equals_cells_above_threshold(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        net = extract_streams(robit_bata_flow_grid, threshold=200)
        expected_mask = robit_bata_flow_grid.accumulation >= 200
        # The mask is two-sided: every >=threshold cell is in, and every cell
        # in the mask has accumulation >= threshold.
        np.testing.assert_array_equal(net.mask, expected_mask)
        # Pinned to the Robit Bata fixture: 2,701 cells at threshold=200.
        assert net.mask.sum() == 2701
        assert net.shape == robit_bata_flow_grid.shape

    def test_lower_threshold_produces_denser_network(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        sparse = extract_streams(robit_bata_flow_grid, threshold=1000)
        dense = extract_streams(robit_bata_flow_grid, threshold=100)
        # Pinned counts at the chosen thresholds for the Robit Bata fixture.
        assert sparse.mask.sum() == 1058
        assert dense.mask.sum() == 3808

    def test_strahler_order_range_in_streams(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        net = extract_streams(robit_bata_flow_grid, threshold=200)
        in_stream = net.order[net.mask]
        # Pinned: streams at threshold=200 in the Robit Bata fixture span
        # Strahler 1 through 3.
        assert in_stream.min() == 1
        assert in_stream.max() == 3
