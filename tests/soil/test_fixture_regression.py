"""Verify the committed SoilGrids fixture still matches a live ISRIC fetch.

Mirrors the other module fixture regression tests: the single network-bound
contract guarding the offline soil tests. If ISRIC reprocesses SoilGrids
2.0 and the fixture drifts, this test fails first.
"""

import numpy as np
import pytest

from floodpath.soil import TextureGrid, get_soilgrids_texture
from tests.fixtures._generate_robit_bata_soil import (
    FIXTURE_BUFFER_DEG,
    FIXTURE_DEPTHS,
    FIXTURE_LAT,
    FIXTURE_LON,
)


@pytest.mark.integration
class TestFixtureRegression:
    def test_live_fetch_matches_committed_fixture(
        self,
        robit_bata_soil: TextureGrid,
    ) -> None:
        live = get_soilgrids_texture(
            lat=FIXTURE_LAT,
            lon=FIXTURE_LON,
            buffer_deg=FIXTURE_BUFFER_DEG,
            depths=FIXTURE_DEPTHS,
        )
        assert live.shape == robit_bata_soil.shape
        assert live.depths == robit_bata_soil.depths
        # SoilGrids predictions are deterministic for a fixed product
        # version, so values should round-trip exactly within float32.
        np.testing.assert_allclose(
            live.sand, robit_bata_soil.sand, rtol=0, atol=1e-3, equal_nan=True
        )
        np.testing.assert_allclose(
            live.silt, robit_bata_soil.silt, rtol=0, atol=1e-3, equal_nan=True
        )
        np.testing.assert_allclose(
            live.clay, robit_bata_soil.clay, rtol=0, atol=1e-3, equal_nan=True
        )
