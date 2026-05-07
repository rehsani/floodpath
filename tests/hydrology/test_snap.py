"""Tests for hydrology.snap.snap_to_stream (DEM fixture, no network)."""

import numpy as np
import pytest
from rasterio.transform import xy as rio_xy

from floodpath.hydrology import snap_to_stream
from floodpath.hydrology.models import FlowGrid, StreamNetwork


class TestSnapToStream:
    def test_click_on_stream_cell_returns_same_cell(
        self,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        # Pick the highest-accumulation stream cell (the dominant outlet).
        # snap should be a no-op for points already on the network.
        flat_idx = int(np.argmax(robit_bata_flow_grid.accumulation))
        row, col = np.unravel_index(
            flat_idx, robit_bata_flow_grid.accumulation.shape
        )
        lon, lat = rio_xy(robit_bata_flow_grid.transform, int(row), int(col))
        (snap_lat, snap_lon), (snap_row, snap_col) = snap_to_stream(
            robit_bata_flow_grid,
            robit_bata_streams,
            point=(lat, lon),
        )
        assert (snap_row, snap_col) == (int(row), int(col))
        assert snap_lat == pytest.approx(lat, abs=1e-9)
        assert snap_lon == pytest.approx(lon, abs=1e-9)

    def test_off_stream_click_snaps_to_downstream_stream_cell(
        self,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        # Pinned: click at a hillside cell known to be off the network in the
        # Robit Bata fixture; snap_to_stream should follow flow downhill to
        # the first stream cell encountered.
        click_row, click_col = 50, 50
        assert not bool(robit_bata_streams.mask[click_row, click_col])
        click_lon, click_lat = rio_xy(
            robit_bata_flow_grid.transform, click_row, click_col
        )
        (_, _), (snap_row, snap_col) = snap_to_stream(
            robit_bata_flow_grid,
            robit_bata_streams,
            point=(click_lat, click_lon),
        )
        assert bool(robit_bata_streams.mask[snap_row, snap_col])

    def test_click_outside_dem_bbox_raises_value_error(
        self,
        robit_bata_flow_grid: FlowGrid,
        robit_bata_streams: StreamNetwork,
    ) -> None:
        # Robit Bata fixture covers ~(11.77-11.84, 37.52-37.60). A click in
        # the Pacific is unambiguously outside; pyflwdir raises IndexError
        # internally, which snap_to_stream must surface as ValueError so
        # GUI callers handle both off-edge-drain and outside-domain in one
        # except branch.
        with pytest.raises(ValueError, match="outside the DEM patch"):
            snap_to_stream(
                robit_bata_flow_grid,
                robit_bata_streams,
                point=(0.0, -150.0),
            )

    def test_click_draining_off_edge_raises(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        # Under a sparse stream network (threshold 20000) the top-left corner
        # of the Robit Bata fixture drains off the patch edge to a non-stream
        # boundary pit. snap_to_stream must surface this as a ValueError so
        # the GUI can prompt the user for a larger buffer / lower threshold.
        from floodpath.hydrology import extract_streams

        sparse_streams = extract_streams(robit_bata_flow_grid, threshold=20000)
        lon, lat = rio_xy(robit_bata_flow_grid.transform, 0, 0)
        with pytest.raises(ValueError, match="drains off the patch edge"):
            snap_to_stream(
                robit_bata_flow_grid,
                sparse_streams,
                point=(lat, lon),
            )
