"""Verify the committed WorldCover fixture still matches a live ESA fetch.

Mirrors tests/exposure/test_fixture_regression.py: the single network-bound
contract guarding the offline landuse tests. If ESA reprocesses the
2021 v200 tile and the fixture drifts, this test fails first.
"""

import numpy as np
import pytest

from floodpath.landuse import get_worldcover_landuse
from floodpath.landuse.models import LanduseGrid
from tests.fixtures._generate_robit_bata_worldcover import (
    FIXTURE_BUFFER_DEG,
    FIXTURE_LAT,
    FIXTURE_LON,
    FIXTURE_YEAR,
)


@pytest.mark.integration
class TestFixtureRegression:
    def test_live_fetch_matches_committed_fixture(
        self,
        robit_bata_worldcover: LanduseGrid,
    ) -> None:
        live = get_worldcover_landuse(
            lat=FIXTURE_LAT,
            lon=FIXTURE_LON,
            buffer_deg=FIXTURE_BUFFER_DEG,
            year=FIXTURE_YEAR,
        )
        assert live.shape == robit_bata_worldcover.shape
        assert live.epoch == robit_bata_worldcover.epoch
        np.testing.assert_array_equal(live.values, robit_bata_worldcover.values)
