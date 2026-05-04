"""Verifies the committed test fixture still matches a live Copernicus fetch.

This is the single network-bound contract guarding the rest of the suite — if
the upstream tile changed and the fixture went stale, this fails first so we
know to regenerate. All other fixture-consuming tests stay offline.
"""

import numpy as np
import pytest

from floodpath.dem import get_dem
from floodpath.dem.models import DEM
from tests.fixtures._generate_robit_bata import (
    FIXTURE_BUFFER_DEG,
    FIXTURE_LAT,
    FIXTURE_LON,
)


@pytest.mark.integration
class TestFixtureRegression:
    def test_live_fetch_matches_committed_fixture(
        self,
        robit_bata_dem: DEM,
    ) -> None:
        live = get_dem(FIXTURE_LAT, FIXTURE_LON, buffer_deg=FIXTURE_BUFFER_DEG)
        assert live.elevation.shape == robit_bata_dem.elevation.shape
        assert live.crs == robit_bata_dem.crs
        np.testing.assert_array_equal(live.elevation, robit_bata_dem.elevation)
