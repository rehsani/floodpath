"""Tests for hydrology.flow.build_flow_grid (DEM fixture, no network)."""

import numpy as np

from floodpath.dem.models import DEM
from floodpath.hydrology import build_flow_grid
from floodpath.hydrology.models import FlowGrid


class TestBuildFlowGrid:
    def test_returns_grid_matching_dem_shape(
        self,
        robit_bata_dem: DEM,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        assert robit_bata_flow_grid.shape == robit_bata_dem.shape
        assert robit_bata_flow_grid.crs == robit_bata_dem.crs

    def test_accumulation_minimum_is_one(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        # Every valid cell drains at least to itself, so the minimum is exactly 1.
        assert robit_bata_flow_grid.accumulation.min() == 1

    def test_accumulation_max_does_not_exceed_total_cells(
        self,
        robit_bata_flow_grid: FlowGrid,
    ) -> None:
        assert (
            robit_bata_flow_grid.accumulation.max()
            <= robit_bata_flow_grid.accumulation.size
        )

    def test_nan_cells_become_nodata_sentinel_in_accumulation(
        self,
        robit_bata_dem: DEM,
    ) -> None:
        # NaN cells in the input DEM are swapped to a finite sentinel before
        # pyflwdir (it doesn't recognise NaN as nodata). On the output side
        # those cells must surface as a negative accumulation value — never
        # as a valid drainage count.
        elevation = robit_bata_dem.elevation.copy()
        elevation[0:5, 0:5] = np.nan
        dem_with_nans = DEM(
            elevation=elevation,
            transform=robit_bata_dem.transform,
            crs=robit_bata_dem.crs,
            bbox=robit_bata_dem.bbox,
        )
        grid = build_flow_grid(dem_with_nans)
        # NaN cells -> negative (nodata) accumulation.
        assert (grid.accumulation[0:5, 0:5] < 0).all()
        # Non-NaN cells -> still valid drainage counts (>= 1).
        assert (grid.accumulation[5:, 5:] >= 1).all()
