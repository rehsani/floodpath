"""Unit tests for runoff.models (CurveNumberGrid)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.runoff import CurveNumberGrid


def _toy_cn(values: np.ndarray) -> CurveNumberGrid:
    return CurveNumberGrid(
        values=values.astype(np.uint8),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
    )


class TestCurveNumberGrid:
    def test_shape(self) -> None:
        cn = _toy_cn(np.full((4, 4), 80, dtype=np.uint8))
        assert cn.shape == (4, 4)

    def test_stats_excludes_nodata(self) -> None:
        # Mix of CN=80 (valid) and CN=0 (nodata).
        cn = _toy_cn(np.array([[80, 80, 0], [80, 0, 0]]))
        s = cn.stats()
        # Nodata must not pull mean down — only the three CN=80 cells count.
        assert s["min"] == pytest.approx(80)
        assert s["max"] == pytest.approx(80)
        assert s["mean"] == pytest.approx(80)

    def test_stats_empty_when_all_nodata(self) -> None:
        cn = _toy_cn(np.zeros((3, 3), dtype=np.uint8))
        s = cn.stats()
        assert s == {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}


class TestPotentialRetention:
    def test_cn_100_gives_zero_retention(self) -> None:
        # CN=100 (open water, fully impervious): S = 25400/100 - 254 = 0.
        cn = _toy_cn(np.array([[100]]))
        S = cn.potential_retention_mm()
        assert S[0, 0] == pytest.approx(0.0)

    def test_cn_77_gives_75_87_mm(self) -> None:
        # CN=77 (Woods on D): S = 25400/77 - 254 = 75.87 mm. Pinned to the
        # exact NEH value so a refactor that mis-orders 254/25400 will
        # blow up here.
        cn = _toy_cn(np.array([[77]]))
        S = cn.potential_retention_mm()
        assert S[0, 0] == pytest.approx(75.87, abs=0.01)

    def test_cn_50_gives_254_mm(self) -> None:
        # CN=50 (mid-table): S = 25400/50 - 254 = 254 mm exactly.
        cn = _toy_cn(np.array([[50]]))
        S = cn.potential_retention_mm()
        assert S[0, 0] == pytest.approx(254.0, abs=0.001)

    def test_nodata_is_nan(self) -> None:
        cn = _toy_cn(np.array([[80, 0]]))
        S = cn.potential_retention_mm()
        assert S[0, 0] == pytest.approx(63.5, abs=0.01)
        assert np.isnan(S[0, 1])

    def test_higher_cn_gives_lower_retention(self) -> None:
        # Monotone: as CN increases, S decreases (less retention =
        # more runoff).
        cn = _toy_cn(np.array([[60, 80, 95]]))
        S = cn.potential_retention_mm()
        assert S[0, 0] > S[0, 1] > S[0, 2]
