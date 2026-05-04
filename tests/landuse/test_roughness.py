"""Unit tests for landuse.roughness."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.landuse import (
    WORLDCOVER_CLASSES,
    WORLDCOVER_MANNING_N,
    LanduseGrid,
    RoughnessGrid,
    landuse_to_roughness,
)


def _toy_grid(values: np.ndarray) -> LanduseGrid:
    """A LanduseGrid wrapper around a small numpy array for unit tests."""
    return LanduseGrid(
        values=values,
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        epoch=2021,
        classes=dict(WORLDCOVER_CLASSES),
        units="ESA WorldCover class code",
    )


class TestDefaultMapping:
    def test_covers_all_worldcover_classes(self) -> None:
        # Every WorldCover class code should have a default n.
        assert set(WORLDCOVER_MANNING_N.keys()) == set(WORLDCOVER_CLASSES.keys())

    def test_n_values_in_floodplain_range(self) -> None:
        # Chow 1959 floodplain values fall in roughly [0.02, 0.20].
        for code, n in WORLDCOVER_MANNING_N.items():
            assert 0.02 <= n <= 0.20, f"class {code} has n={n} outside floodplain range"

    def test_tree_cover_is_roughest(self) -> None:
        # Dense forest with undergrowth should be the highest-friction class.
        max_code = max(WORLDCOVER_MANNING_N, key=WORLDCOVER_MANNING_N.get)
        assert max_code == 10  # tree_cover

    def test_water_and_bare_are_smoothest(self) -> None:
        # Open water and bare soil share the lowest n in the default table.
        min_n = min(WORLDCOVER_MANNING_N.values())
        smoothest = {c for c, n in WORLDCOVER_MANNING_N.items() if n == min_n}
        assert smoothest == {60, 80}  # bare_or_sparse_vegetation, permanent_water


class TestLanduseToRoughness:
    def test_known_codes_get_default_mapping(self) -> None:
        # Tree cover (10) and cropland (40) -> 0.150 and 0.040 respectively.
        toy = _toy_grid(np.array([[10, 40], [40, 10]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        np.testing.assert_array_equal(
            r.values,
            np.array([[0.150, 0.040], [0.040, 0.150]], dtype=np.float32),
        )

    def test_unknown_code_gets_fallback(self) -> None:
        # Code 200 is not in the default mapping -> default fallback 0.035.
        toy = _toy_grid(np.array([[10, 200]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        assert r.values[0, 0] == pytest.approx(0.150)
        assert r.values[0, 1] == pytest.approx(0.035)

    def test_nodata_zero_gets_fallback(self) -> None:
        # WorldCover nodata=0 is not a class -> fallback applied.
        toy = _toy_grid(np.array([[0, 40]], dtype=np.uint8))
        r = landuse_to_roughness(toy, fallback=0.099)
        assert r.values[0, 0] == pytest.approx(0.099)
        assert r.values[0, 1] == pytest.approx(0.040)

    def test_custom_mapping_overrides_defaults(self) -> None:
        # Site-specific calibration: bump cropland up, leave tree cover at default.
        toy = _toy_grid(np.array([[10, 40]], dtype=np.uint8))
        r = landuse_to_roughness(toy, mapping={10: 0.150, 40: 0.060})
        assert r.values[0, 0] == pytest.approx(0.150)
        assert r.values[0, 1] == pytest.approx(0.060)
        # The mapping field records what was used.
        assert r.mapping == {10: 0.150, 40: 0.060}

    def test_georef_is_preserved(self) -> None:
        toy = _toy_grid(np.array([[10, 40]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        assert r.transform == toy.transform
        assert r.crs == toy.crs
        assert r.bbox == toy.bbox

    def test_output_dtype_is_float32(self) -> None:
        toy = _toy_grid(np.array([[10]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        assert r.values.dtype == np.float32

    def test_default_fallback_value(self) -> None:
        toy = _toy_grid(np.array([[200]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        # Cropland-like default for unknown classes.
        assert r.fallback == pytest.approx(0.035)
        assert r.values[0, 0] == pytest.approx(0.035)


class TestRoughnessGrid:
    def test_shape(self) -> None:
        toy = _toy_grid(np.array([[10, 40], [40, 10]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        assert r.shape == (2, 2)

    def test_stats(self) -> None:
        toy = _toy_grid(np.array([[10, 40], [40, 10]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        s = r.stats()
        assert s["min"] == pytest.approx(0.040)
        assert s["max"] == pytest.approx(0.150)
        assert s["mean"] == pytest.approx((0.150 + 0.040) / 2)
        assert s["median"] == pytest.approx((0.150 + 0.040) / 2)

    def test_units(self) -> None:
        toy = _toy_grid(np.array([[10]], dtype=np.uint8))
        r = landuse_to_roughness(toy)
        assert "Manning" in r.units


class TestRobitBataRoughness:
    """Pinned values from applying the default mapping to the committed
    Robit Bata WorldCover fixture (810,000 cells, 2021 v200)."""

    def test_shape(self, robit_bata_worldcover: LanduseGrid) -> None:
        r = landuse_to_roughness(robit_bata_worldcover)
        assert r.shape == (900, 900)

    def test_stats_pinned(self, robit_bata_worldcover: LanduseGrid) -> None:
        # Pinned: applying WORLDCOVER_MANNING_N (Chow/USACE) to the
        # cropland-dominant Robit Bata patch yields:
        #   min  0.025 (water + bare/sparse)
        #   max  0.150 (tree_cover)
        #   mean 0.045476  (cropland-weighted)
        #   median 0.040  (cropland)
        r = landuse_to_roughness(robit_bata_worldcover)
        s = r.stats()
        assert s["min"] == pytest.approx(0.025)
        assert s["max"] == pytest.approx(0.150)
        assert s["mean"] == pytest.approx(0.045476, abs=1e-5)
        assert s["median"] == pytest.approx(0.040)

    def test_area_weighted_mean_matches_class_breakdown(
        self,
        robit_bata_worldcover: LanduseGrid,
    ) -> None:
        # Independent recomputation: sum_c (count_c * n_c) / total_cells.
        # Validates that landuse_to_roughness applies the mapping cell-by-cell
        # consistent with class composition.
        counts = robit_bata_worldcover.class_counts()
        weighted = sum(
            cnt * WORLDCOVER_MANNING_N[code]
            for code, cnt in counts.items()
            if code in WORLDCOVER_MANNING_N
        )
        expected_mean = weighted / sum(counts.values())

        r = landuse_to_roughness(robit_bata_worldcover)
        assert r.values.mean() == pytest.approx(expected_mean, abs=1e-5)
