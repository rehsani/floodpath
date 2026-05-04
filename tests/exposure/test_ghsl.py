"""Integration tests for exposure.ghsl.get_ghsl_built (network required)."""

from pathlib import Path

import pytest

from floodpath.exposure import get_ghsl_built


class TestGetGhslBuiltOffline:
    def test_invalid_epoch_raises(self) -> None:
        # 2018 is not in the GHSL R2023A 5-year cadence; should reject early
        # (no network access).
        with pytest.raises(ValueError, match="epoch must be one of"):
            get_ghsl_built(11.805, 37.5625, epoch=2018)


@pytest.mark.integration
class TestGetGhslBuiltIntegration:
    def test_first_call_then_cache_hit(
        self,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        cache_dir: Path = tmp_path_factory.mktemp("ghsl_cache")

        first = get_ghsl_built(
            lat=11.805,
            lon=37.5625,
            buffer_deg=0.0375,
            epoch=2020,
            cache_dir=cache_dir,
        )
        # Pinned for the Robit Bata patch at epoch 2020 — should match the
        # committed GHSL fixture exactly.
        assert first.shape == (90, 90)
        assert first.epoch == 2020
        assert first.crs == "EPSG:4326"
        assert int(first.values.sum()) == 637893

        # Cache hit: the local .tif must already exist for the (8, 22) tile.
        cached_tif = (
            cache_dir / "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_3ss_V1_0_R8_C22.tif"
        )
        assert cached_tif.exists()
        assert cached_tif.stat().st_size > 1_000_000  # ~21 MB extracted

        second = get_ghsl_built(
            lat=11.805,
            lon=37.5625,
            buffer_deg=0.0375,
            epoch=2020,
            cache_dir=cache_dir,
        )
        assert (second.values == first.values).all()
