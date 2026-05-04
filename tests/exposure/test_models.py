"""Unit tests for exposure.models."""

from floodpath.exposure.models import ExposureGrid


class TestExposureGrid:
    def test_shape_and_metadata_round_trip(
        self,
        robit_bata_ghsl: ExposureGrid,
    ) -> None:
        # Pinned for the committed Robit Bata GHSL fixture (epoch 2020).
        assert robit_bata_ghsl.shape == (90, 90)
        assert robit_bata_ghsl.epoch == 2020
        assert robit_bata_ghsl.crs == "EPSG:4326"
        assert "built-up" in robit_bata_ghsl.units
        # Total built-up surface in the patch should match the source bytes.
        assert int(robit_bata_ghsl.values.sum()) == 637893
        assert int(robit_bata_ghsl.values.max()) == 3634
