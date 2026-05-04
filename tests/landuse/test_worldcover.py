"""Unit tests for landuse.worldcover (offline + integration)."""

import pytest

from floodpath.landuse import get_worldcover_landuse


class TestGetWorldcoverOffline:
    def test_invalid_year_raises(self) -> None:
        # 2019 has no WorldCover release.
        with pytest.raises(ValueError, match="year must be"):
            get_worldcover_landuse(11.805, 37.5625, year=2019)


@pytest.mark.integration
class TestGetWorldcoverIntegration:
    """Live test against the ESA WorldCover S3 bucket.

    Uses a tiny bbox over Djibouti (the same region exercised by the
    WorldPop integration test) so the windowed read transfers a small
    payload while still hitting the full /vsicurl/ + merge code path.
    """

    def test_djibouti_2021_returns_landuse(self) -> None:
        grid = get_worldcover_landuse(
            lat=11.59,
            lon=43.15,
            buffer_deg=0.05,
            year=2021,
        )
        assert grid.epoch == 2021
        assert grid.crs == "EPSG:4326"
        # Djibouti city is dense — built-up class (50) should be present.
        counts = grid.class_counts()
        assert 50 in counts
        assert counts[50] > 0

    def test_2020_release_also_works(self) -> None:
        grid = get_worldcover_landuse(
            lat=11.59,
            lon=43.15,
            buffer_deg=0.05,
            year=2020,
        )
        assert grid.epoch == 2020
        # Built-up class still present in 2020 release.
        assert grid.class_counts().get(50, 0) > 0
