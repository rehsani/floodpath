"""Integration tests for dem.fetcher.get_dem (network required)."""

import numpy as np
import pytest

from dem import get_dem


@pytest.mark.integration
class TestGetDemIntegration:
    def test_land_returns_valid_elevation(self) -> None:
        dem = get_dem(-5.0, -39.0)
        assert dem.shape == (720, 720)
        assert dem.crs == "EPSG:4326"
        valid = dem.elevation[np.isfinite(dem.elevation)]
        assert valid.size > 0
        # Copernicus DEM Product Handbook v5.0 does not specify min/max bounds;
        # these are Earth-extreme guards (Dead Sea ~ -430 m, Everest ~ 8849 m)
        # to catch byte-level decoding failures.
        assert valid.min() >= -500.0
        assert valid.max() < 9000.0

    def test_multi_tile_corner_merges_correctly(self) -> None:
        dem = get_dem(47.05, 7.05)
        assert dem.shape == (720, 720)
        valid = dem.elevation[np.isfinite(dem.elevation)]
        # Switzerland: should reach into Alpine elevations.
        assert valid.max() > 1000.0

    def test_ocean_raises_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            get_dem(0.0, -30.0)

    def test_custom_buffer_changes_shape(self) -> None:
        small = get_dem(-5.0, -39.0, buffer_deg=0.05)
        large = get_dem(-5.0, -39.0, buffer_deg=0.1)
        # Linear in degrees, so the large bbox has ~2x rows and ~2x cols.
        assert large.shape[0] > small.shape[0]
        assert large.shape[1] > small.shape[1]

    def test_returned_bbox_matches_request(self) -> None:
        dem = get_dem(-5.0, -39.0, buffer_deg=0.1)
        assert dem.bbox.min_lat == pytest.approx(-5.1)
        assert dem.bbox.max_lat == pytest.approx(-4.9)
        assert dem.bbox.min_lon == pytest.approx(-39.1)
        assert dem.bbox.max_lon == pytest.approx(-38.9)
