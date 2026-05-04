"""Tests for hydrology.basins.delineate_basin (DEM fixture, no network)."""

import numpy as np
from rasterio.transform import xy

from floodpath.hydrology import delineate_basin
from floodpath.hydrology.models import FlowGrid


class TestDelineateBasin:
    def test_basin_at_dominant_outlet_has_expected_size(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        # Use the cell with the highest flow accumulation as the pour point —
        # by definition this is the patch's dominant outlet.
        flat_idx = int(np.argmax(robit_bata_flow_grid.accumulation))
        row, col = np.unravel_index(flat_idx, robit_bata_flow_grid.accumulation.shape)
        lon, lat = xy(robit_bata_flow_grid.transform, row, col)
        basin = delineate_basin(robit_bata_flow_grid, pour_point=(lat, lon))
        # Pinned: the Robit Bata fixture's dominant outlet drains 22,705 cells.
        assert basin.cell_count == 22705
        assert basin.shape == robit_bata_flow_grid.shape

    def test_pour_pixel_resolves_correctly_for_known_lonlat(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        # Target the centre of pixel (row=113, col=94) so the rowcol round-trip
        # is unambiguous regardless of how the active rasterio/GDAL handles
        # boundary-cell rounding (round-numbers like (lat=11.80, lon=37.55)
        # land exactly on a pixel edge and drift one pixel between platforms).
        basin = delineate_basin(
            robit_bata_flow_grid,
            pour_point=(11.8109722222, 37.55125),
        )
        assert basin.pour_pixel == (113, 94)
