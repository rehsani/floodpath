"""Verify the committed GHSL fixture still matches a live JRC fetch.

Mirrors tests/dem/test_fixture_regression.py: this is the single
network-bound contract guarding fixture-based exposure tests. If the
upstream JRC tile changes and the fixture goes stale, this fails first.
"""

from pathlib import Path

import numpy as np
import pytest

from floodpath.exposure import get_ghsl_built
from floodpath.exposure.models import ExposureGrid
from tests.fixtures._generate_robit_bata_ghsl import (
    FIXTURE_BUFFER_DEG,
    FIXTURE_EPOCH,
    FIXTURE_LAT,
    FIXTURE_LON,
)


@pytest.mark.integration
class TestFixtureRegression:
    def test_live_fetch_matches_committed_fixture(
        self,
        robit_bata_ghsl: ExposureGrid,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        cache_dir: Path = tmp_path_factory.mktemp("ghsl_regression_cache")
        live = get_ghsl_built(
            lat=FIXTURE_LAT,
            lon=FIXTURE_LON,
            buffer_deg=FIXTURE_BUFFER_DEG,
            epoch=FIXTURE_EPOCH,
            cache_dir=cache_dir,
        )
        assert live.shape == robit_bata_ghsl.shape
        assert live.epoch == robit_bata_ghsl.epoch
        np.testing.assert_array_equal(live.values, robit_bata_ghsl.values)
