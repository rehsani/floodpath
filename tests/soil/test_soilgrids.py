"""Unit + integration tests for soil.soilgrids."""

import numpy as np
import pytest

from floodpath.soil import (
    SOILGRIDS_DEFAULT_DEPTHS,
    TextureGrid,
    get_soilgrids_texture,
    texture_to_hsg,
)
from floodpath.soil.soilgrids import soilgrids_vrt_url


class TestUrlBuilder:
    def test_default_statistic_is_mean(self) -> None:
        url = soilgrids_vrt_url("sand", "5-15cm")
        assert url.endswith("sand_5-15cm_mean.vrt")

    def test_custom_statistic(self) -> None:
        url = soilgrids_vrt_url("clay", "0-5cm", statistic="Q0.5")
        assert url.endswith("clay_0-5cm_Q0.5.vrt")

    def test_invalid_depth_raises(self) -> None:
        with pytest.raises(ValueError, match="depth must be one of"):
            soilgrids_vrt_url("sand", "999cm")


class TestGetSoilgridsOffline:
    def test_empty_depths_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one slice"):
            get_soilgrids_texture(11.805, 37.5625, depths=())

    def test_invalid_depth_raises(self) -> None:
        with pytest.raises(ValueError, match="not in published SoilGrids"):
            get_soilgrids_texture(11.805, 37.5625, depths=("999cm",))


class TestRobitBataSoilFixture:
    """Pinned values for the committed Robit Bata SoilGrids fixture."""

    def test_shape_and_metadata(self, robit_bata_soil: TextureGrid) -> None:
        # 250 m SoilGrids cells over a 0.075 deg patch -> ~33x33.
        assert robit_bata_soil.shape == (33, 33)
        assert robit_bata_soil.depths == ("0-5cm", "5-15cm", "15-30cm")
        assert robit_bata_soil.crs == "EPSG:4326"

    def test_texture_means_pinned(self, robit_bata_soil: TextureGrid) -> None:
        # Pinned: 0-30 cm topsoil composition for the Robit Bata bbox
        # (Vertisol-rich Ethiopian highlands -> very clay-heavy).
        assert np.nanmean(robit_bata_soil.sand) == pytest.approx(15.40, abs=0.05)
        assert np.nanmean(robit_bata_soil.silt) == pytest.approx(30.85, abs=0.05)
        assert np.nanmean(robit_bata_soil.clay) == pytest.approx(53.75, abs=0.05)

    def test_clay_dominates(self, robit_bata_soil: TextureGrid) -> None:
        # The patch sits in a Vertisol belt — clay must dominate the
        # texture composition.
        assert np.nanmean(robit_bata_soil.clay) > np.nanmean(robit_bata_soil.silt)
        assert np.nanmean(robit_bata_soil.clay) > np.nanmean(robit_bata_soil.sand)

    def test_closure_within_tolerance(self, robit_bata_soil: TextureGrid) -> None:
        # SoilGrids regressions can drift; max closure residual stays small.
        residual = robit_bata_soil.closure_residual()
        assert np.nanmax(residual) < 1.0

    def test_valid_cell_count_pinned(self, robit_bata_soil: TextureGrid) -> None:
        # Pinned: 1088/1089 cells valid (one edge cell is nodata after the
        # Goode -> WGS84 reprojection corner).
        valid = (~np.isnan(robit_bata_soil.sand)).sum()
        assert int(valid) == 1088

    def test_hsg_is_uniformly_d(self, robit_bata_soil: TextureGrid) -> None:
        # With ~54% mean clay, every classified cell falls in HSG D
        # (clayey textures per NEH 630 Ch7 §630.0701).
        hsg = texture_to_hsg(robit_bata_soil)
        counts = hsg.class_counts()
        assert set(counts.keys()) == {"D"}
        assert counts["D"] == 1088


@pytest.mark.integration
class TestGetSoilgridsIntegration:
    """Live ISRIC fetch on a small bbox.

    Uses a tiny patch over Djibouti to keep the integration footprint small
    while exercising the full /vsicurl/ + WarpedVRT + parallel fetch path.
    """

    def test_djibouti_default_depths_returns_texture(self) -> None:
        tex = get_soilgrids_texture(
            lat=11.59,
            lon=43.15,
            buffer_deg=0.05,
            depths=SOILGRIDS_DEFAULT_DEPTHS,
        )
        assert tex.depths == SOILGRIDS_DEFAULT_DEPTHS
        assert tex.crs == "EPSG:4326"
        # Some cells must have valid texture predictions.
        assert (~np.isnan(tex.sand)).any()
        # Closure: where data exists, sand+silt+clay should sum near 100.
        valid = (
            ~np.isnan(tex.sand)
            & ~np.isnan(tex.silt)
            & ~np.isnan(tex.clay)
        )
        residual = np.abs(
            tex.sand[valid] + tex.silt[valid] + tex.clay[valid] - 100.0
        )
        assert residual.max() < 5.0  # SoilGrids regressions drift up to a few %

    def test_single_depth_works(self) -> None:
        tex = get_soilgrids_texture(
            lat=11.59,
            lon=43.15,
            buffer_deg=0.05,
            depths=("5-15cm",),
        )
        assert tex.depths == ("5-15cm",)
        assert tex.shape[0] > 0 and tex.shape[1] > 0
