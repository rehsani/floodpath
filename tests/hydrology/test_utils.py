"""Unit tests for hydrology.utils."""

import numpy as np
from rasterio.transform import from_bounds

from floodpath.hydrology.utils import lonlat_to_rowcol, replace_nan_with_sentinel


class TestReplaceNanWithSentinel:
    def test_replaces_nan_cells(self) -> None:
        arr = np.array([[1.0, np.nan], [np.nan, 4.0]], dtype=np.float32)
        out = replace_nan_with_sentinel(arr, sentinel=-9999.0)
        assert out[0, 1] == -9999.0
        assert out[1, 0] == -9999.0

    def test_preserves_finite_values(self) -> None:
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        out = replace_nan_with_sentinel(arr, sentinel=-9999.0)
        np.testing.assert_array_equal(out, arr)

    def test_returns_float32(self) -> None:
        arr = np.array([[1.0]], dtype=np.float64)
        out = replace_nan_with_sentinel(arr)
        assert out.dtype == np.float32

    def test_does_not_mutate_input(self) -> None:
        arr = np.array([[1.0, np.nan]], dtype=np.float32)
        original = arr.copy()
        replace_nan_with_sentinel(arr)
        np.testing.assert_array_equal(arr, original)


class TestLonLatToRowCol:
    def test_top_left_pixel_is_zero_zero(self) -> None:
        # 10x10 grid spanning [0,10] x [0,10]; lon=0, lat=10 is the top-left.
        transform = from_bounds(0.0, 0.0, 10.0, 10.0, 10, 10)
        assert lonlat_to_rowcol(lon=0.0, lat=10.0, transform=transform) == (0, 0)

    def test_pixel_offset_within_grid(self) -> None:
        transform = from_bounds(0.0, 0.0, 10.0, 10.0, 10, 10)
        # Each pixel is 1x1 degree. (lon=2.5, lat=7.5) -> col=2, row=2.
        assert lonlat_to_rowcol(lon=2.5, lat=7.5, transform=transform) == (2, 2)

    def test_negative_hemispheres(self) -> None:
        transform = from_bounds(-40.0, -10.0, -30.0, 0.0, 10, 10)
        # (lon=-39.5, lat=-0.5) is the top-left-ish pixel (row 0, col 0).
        assert lonlat_to_rowcol(lon=-39.5, lat=-0.5, transform=transform) == (0, 0)
