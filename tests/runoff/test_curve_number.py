"""Unit tests for runoff.curve_number."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.landuse import WORLDCOVER_CLASSES
from floodpath.landuse.models import LanduseGrid
from floodpath.runoff import (
    CN_DEFAULT_FALLBACK,
    WORLDCOVER_NEH_CN,
    compute_curve_number,
)
from floodpath.soil import HSG_TO_INT, texture_to_hsg
from floodpath.soil.models import HSGGrid, TextureGrid


def _aligned_landuse_hsg_pair(
    lu_values: np.ndarray,
    hsg_values: np.ndarray,
) -> tuple[LanduseGrid, HSGGrid]:
    """Build a co-located LanduseGrid + HSGGrid sharing the same bbox/grid.

    Used to test compute_curve_number with deterministic inputs (no SoilGrids
    upsampling happens because the grids are already aligned).
    """
    transform = Affine.translation(0, 0) * Affine.scale(0.001, -0.001)
    bbox = BoundingBox(0.0, 0.0, 0.001 * lu_values.shape[1], 0.001 * lu_values.shape[0])
    landuse = LanduseGrid(
        values=lu_values.astype(np.uint8),
        transform=transform,
        crs="EPSG:4326",
        bbox=bbox,
        epoch=2021,
        classes=dict(WORLDCOVER_CLASSES),
        units="ESA WorldCover class code",
    )
    hsg = HSGGrid(
        values=hsg_values.astype(np.uint8),
        transform=transform,
        crs="EPSG:4326",
        bbox=bbox,
        depths=("0-5cm", "5-15cm", "15-30cm"),
    )
    return landuse, hsg


class TestComputeCurveNumberAligned:
    def test_canonical_quartet(self) -> None:
        # 2x2 grid with one (landuse, HSG) pair per cell. Each cell should
        # pick up exactly the corresponding entry from WORLDCOVER_NEH_CN.
        # WC 40 (cropland) x HSG D -> 89
        # WC 10 (tree)     x HSG A -> 30
        # WC 30 (grass)    x HSG B -> 61
        # WC 50 (built)    x HSG C -> 83
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[40, 10], [30, 50]]),
            hsg_values=np.array([
                [HSG_TO_INT["D"], HSG_TO_INT["A"]],
                [HSG_TO_INT["B"], HSG_TO_INT["C"]],
            ]),
        )
        cn = compute_curve_number(landuse, hsg)
        np.testing.assert_array_equal(
            cn.values,
            np.array([[89, 30], [61, 83]], dtype=np.uint8),
        )

    def test_nodata_hsg_yields_cn_zero(self) -> None:
        # Cells where HSG is nodata (0) must end up CN=0, NOT the fallback.
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[40, 40]]),
            hsg_values=np.array([[HSG_TO_INT["D"], 0]]),
        )
        cn = compute_curve_number(landuse, hsg)
        assert cn.values[0, 0] == 89
        assert cn.values[0, 1] == 0

    def test_unmapped_landuse_uses_fallback(self) -> None:
        # Landuse class 200 is not in WORLDCOVER_NEH_CN -> fallback.
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[200]]),
            hsg_values=np.array([[HSG_TO_INT["B"]]]),
        )
        cn = compute_curve_number(landuse, hsg)
        assert cn.values[0, 0] == CN_DEFAULT_FALLBACK

    def test_custom_fallback_applied(self) -> None:
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[200]]),
            hsg_values=np.array([[HSG_TO_INT["B"]]]),
        )
        cn = compute_curve_number(landuse, hsg, fallback=42)
        assert cn.values[0, 0] == 42

    def test_custom_mapping(self) -> None:
        # Override cropland on HSG B to a non-default value.
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[40]]),
            hsg_values=np.array([[HSG_TO_INT["B"]]]),
        )
        cn = compute_curve_number(
            landuse, hsg,
            mapping={40: {"A": 50, "B": 99, "C": 60, "D": 70}},
        )
        assert cn.values[0, 0] == 99

    def test_invalid_hsg_letter_in_mapping_raises(self) -> None:
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[40]]),
            hsg_values=np.array([[HSG_TO_INT["D"]]]),
        )
        with pytest.raises(ValueError, match="not one of A/B/C/D"):
            compute_curve_number(
                landuse, hsg,
                mapping={40: {"X": 50}},
            )

    def test_georef_inherits_landuse(self) -> None:
        landuse, hsg = _aligned_landuse_hsg_pair(
            lu_values=np.array([[40]]),
            hsg_values=np.array([[HSG_TO_INT["D"]]]),
        )
        cn = compute_curve_number(landuse, hsg)
        assert cn.transform == landuse.transform
        assert cn.crs == landuse.crs


class TestRobitBataCurveNumber:
    """Pinned values from running compute_curve_number on the committed
    Robit Bata WorldCover + soil fixtures."""

    @pytest.fixture
    def robit_bata_cn(
        self,
        robit_bata_worldcover: LanduseGrid,
        robit_bata_soil: TextureGrid,
    ) -> "CurveNumberGrid":
        from floodpath.runoff import CurveNumberGrid as _CN  # noqa: F401
        hsg = texture_to_hsg(robit_bata_soil)
        return compute_curve_number(robit_bata_worldcover, hsg)

    def test_shape_matches_landuse(self, robit_bata_cn) -> None:
        # CN raster inherits the WorldCover (10 m) resolution.
        assert robit_bata_cn.shape == (900, 900)

    def test_cn_histogram_pinned(self, robit_bata_cn) -> None:
        # Pinned: with the Robit Bata fixtures' all-D HSG and dominant
        # cropland cover, the CN values follow WORLDCOVER_NEH_CN[*]['D']
        # plus a few hundred nodata cells from the single HSG nodata
        # pixel projected onto the 27x finer landuse grid.
        unique, counts = np.unique(robit_bata_cn.values, return_counts=True)
        hist = {int(u): int(c) for u, c in zip(unique, counts)}
        # Total cells: 900 x 900 = 810,000
        assert sum(hist.values()) == 810_000
        # CN values must all be the HSG-D column from the default mapping
        # (or 0 nodata, or 100 for water).
        d_column = {WORLDCOVER_NEH_CN[wc]["D"] for wc in WORLDCOVER_NEH_CN}
        observed_cn = set(hist.keys()) - {0}
        assert observed_cn.issubset(d_column)
        # The dominant value must be cropland-on-D = 89.
        dominant = max(hist, key=hist.get)
        assert dominant == 89

    def test_cn_stats_pinned(self, robit_bata_cn) -> None:
        # Pinned mean (over classified cells only): ~87.7 — high CN
        # consistent with clay-rich soils + cropland-dominant cover.
        s = robit_bata_cn.stats()
        assert s["mean"] == pytest.approx(87.72, abs=0.05)
        assert s["min"] == 77   # tree_cover on D
        assert s["max"] == 100  # the single water cell
        assert s["median"] == 89  # cropland on D

    def test_potential_retention_makes_sense(self, robit_bata_cn) -> None:
        # S range follows from CN range. CN=100 -> S=0; CN=77 -> S~76 mm.
        S = robit_bata_cn.potential_retention_mm()
        valid_S = S[~np.isnan(S)]
        assert valid_S.min() == pytest.approx(0.0, abs=0.01)
        assert valid_S.max() == pytest.approx(75.9, abs=0.1)
