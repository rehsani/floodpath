"""Integration tests for dem.fetcher.get_dem (network required)."""

import numpy as np
import pytest

from floodpath.dem import get_dem
from floodpath.dem.models import DEM


@pytest.mark.integration
class TestGetDemIntegration:
    def test_land_returns_valid_elevation(self, ne_brazil_dem: DEM) -> None:
        assert ne_brazil_dem.shape == (720, 720)
        assert ne_brazil_dem.crs == "EPSG:4326"
        valid = ne_brazil_dem.elevation[np.isfinite(ne_brazil_dem.elevation)]
        # This patch is interior land with no water bodies, so every pixel is valid.
        assert valid.size == ne_brazil_dem.elevation.size
        # Pinned to the actual Copernicus elevations of this patch — drift in
        # these values means the upstream tile changed.
        assert valid.min() == pytest.approx(137.500, abs=0.01)
        assert valid.max() == pytest.approx(633.699, abs=0.01)

    def test_returned_bbox_matches_request(self, ne_brazil_dem: DEM) -> None:
        assert ne_brazil_dem.bbox.min_lat == pytest.approx(-5.1)
        assert ne_brazil_dem.bbox.max_lat == pytest.approx(-4.9)
        assert ne_brazil_dem.bbox.min_lon == pytest.approx(-39.1)
        assert ne_brazil_dem.bbox.max_lon == pytest.approx(-38.9)

    def test_custom_buffer_changes_shape(self) -> None:
        small = get_dem(-5.0, -39.0, buffer_deg=0.01)
        # buffer 0.01 -> 0.02° wide -> 0.02 * 3600 cells/° = 72 cells per side.
        assert small.shape == (72, 72)

    def test_multi_tile_corner_merges_correctly(self) -> None:
        dem = get_dem(47.05, 7.05)
        assert dem.shape == (720, 720)
        valid = dem.elevation[np.isfinite(dem.elevation)]
        # Max Alpine elevation is stable across rasterio/GDAL versions; min
        # is not — water-body cells decode as NaN on some platforms and 0
        # on others. The max alone is enough to confirm the multi-tile
        # merge knit pixels together correctly.
        assert valid.max() == pytest.approx(1610.556, abs=0.01)

    def test_ocean_raises_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            get_dem(0.0, -30.0)
