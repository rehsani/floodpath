"""Unit tests for exposure.worldpop (offline + integration on a tiny country)."""

from pathlib import Path

import pytest

from floodpath.exposure import get_worldpop_population
from floodpath.exposure.models import ExposureGrid
from floodpath.exposure.worldpop import worldpop_country_filename, worldpop_country_url


class TestWorldPopUrlBuilder:
    def test_url_lowercases_filename_and_uppercases_directory(self) -> None:
        url = worldpop_country_url("eth", year=2020)
        # Country directory in the URL is uppercased.
        assert "/ETH/" in url
        # File basename is lowercased.
        assert url.endswith("eth_ppp_2020_constrained.tif")

    def test_filename_for_alternate_year(self) -> None:
        assert (
            worldpop_country_filename("USA", year=2010)
            == "usa_ppp_2010_constrained.tif"
        )


class TestGetWorldPopOffline:
    def test_invalid_year_raises(self) -> None:
        # 2025 is outside the 2000-2020 range published in this product.
        with pytest.raises(ValueError, match="year must be"):
            get_worldpop_population(11.805, 37.5625, country_iso3="ETH", year=2025)


class TestRobitBataWorldPopFixture:
    """Use the committed fixture to assert downstream behaviour without
    re-downloading the 64 MB Ethiopia file."""

    def test_shape_and_metadata(self, robit_bata_worldpop: ExposureGrid) -> None:
        # Pinned for the committed Robit Bata WorldPop fixture (year 2020).
        assert robit_bata_worldpop.shape == (90, 90)
        assert robit_bata_worldpop.epoch == 2020
        assert robit_bata_worldpop.crs == "EPSG:4326"
        assert "people" in robit_bata_worldpop.units

    def test_population_values_pinned(
        self,
        robit_bata_worldpop: ExposureGrid,
    ) -> None:
        # Pinned: ~28,980 people in the Robit patch at 100 m, with peak
        # cell ~96 people (a denser settlement pixel) and ~2,092 of 8,100
        # cells holding population. These come from the WorldPop R2020
        # constrained product for Ethiopia.
        assert int(robit_bata_worldpop.values.sum()) == 28979
        assert float(robit_bata_worldpop.values.max()) == pytest.approx(96.07, abs=0.01)
        assert int((robit_bata_worldpop.values > 0).sum()) == 2092


@pytest.mark.integration
class TestGetWorldPopIntegration:
    """Live test against the WorldPop server.

    Uses Djibouti (DJI) instead of Ethiopia (ETH) for the integration test
    because DJI's 2020 constrained file is ~725 KB (vs ETH's 64 MB) — keeps
    CI fast while still exercising the full download / cache / window-read
    path.
    """

    def test_djibouti_2020_returns_population(
        self,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        cache_dir: Path = tmp_path_factory.mktemp("worldpop_cache")
        # A point in central Djibouti city (the country's main urban area).
        grid = get_worldpop_population(
            lat=11.59,
            lon=43.15,
            country_iso3="DJI",
            buffer_deg=0.05,
            year=2020,
            cache_dir=cache_dir,
        )
        assert grid.epoch == 2020
        assert grid.crs == "EPSG:4326"
        # Djibouti city has a substantial population — should be >> 0.
        assert grid.values.sum() > 1000
        # Cache should be populated.
        cached_tif = cache_dir / "dji_ppp_2020_constrained.tif"
        assert cached_tif.exists()

        # Cache hit on second call.
        grid2 = get_worldpop_population(
            lat=11.59,
            lon=43.15,
            country_iso3="DJI",
            buffer_deg=0.05,
            year=2020,
            cache_dir=cache_dir,
        )
        assert (grid2.values == grid.values).all()
