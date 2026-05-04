"""Unit tests for precip.uniform."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.precip import PrecipGrid, uniform_precip, uniform_precip_like


def _stub_grid(shape: tuple[int, int]) -> "object":
    """Minimal stub satisfying the _Griddable Protocol."""
    class _Grid:
        pass
    g = _Grid()
    g.shape = shape
    g.transform = Affine.translation(0, 0) * Affine.scale(0.001, -0.001)
    g.crs = "EPSG:4326"
    g.bbox = BoundingBox(0.0, 0.0, 0.001 * shape[1], 0.001 * shape[0])
    return g


class TestUniformPrecip:
    def test_uniform_value_everywhere(self) -> None:
        p = uniform_precip(
            bbox=BoundingBox(0, 0, 1, 1),
            transform=Affine.translation(0, 0) * Affine.scale(0.01, -0.01),
            shape=(5, 5),
            depth_mm=42.0,
        )
        assert p.values.shape == (5, 5)
        np.testing.assert_array_equal(p.values, np.full((5, 5), 42.0, dtype=np.float32))
        assert p.source == "uniform"

    def test_zero_precip_is_valid(self) -> None:
        p = uniform_precip(
            bbox=BoundingBox(0, 0, 1, 1),
            transform=Affine.translation(0, 0) * Affine.scale(0.01, -0.01),
            shape=(3, 3),
            depth_mm=0.0,
        )
        assert (p.values == 0).all()

    def test_negative_precip_raises(self) -> None:
        with pytest.raises(ValueError, match="must be >= 0"):
            uniform_precip(
                bbox=BoundingBox(0, 0, 1, 1),
                transform=Affine.translation(0, 0) * Affine.scale(0.01, -0.01),
                shape=(3, 3),
                depth_mm=-5.0,
            )

    def test_dtype_is_float32(self) -> None:
        p = uniform_precip(
            bbox=BoundingBox(0, 0, 1, 1),
            transform=Affine.translation(0, 0) * Affine.scale(0.01, -0.01),
            shape=(2, 2),
            depth_mm=10.0,
        )
        assert p.values.dtype == np.float32


class TestUniformPrecipLike:
    def test_inherits_grid_geom(self) -> None:
        g = _stub_grid((7, 11))
        p = uniform_precip_like(g, depth_mm=25.0)
        assert p.shape == (7, 11)
        assert p.transform == g.transform
        assert p.crs == g.crs
        assert p.bbox == g.bbox
        assert p.values.dtype == np.float32
        assert (p.values == 25.0).all()
