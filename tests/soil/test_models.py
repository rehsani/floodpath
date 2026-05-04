"""Unit tests for soil dataclasses (TextureGrid, HSGGrid)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.soil import HSGGrid, TextureGrid


def _toy_texture(sand: np.ndarray, silt: np.ndarray, clay: np.ndarray) -> TextureGrid:
    return TextureGrid(
        sand=sand.astype(np.float32),
        silt=silt.astype(np.float32),
        clay=clay.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * sand.shape[1], 0.001 * sand.shape[0]),
        depths=("0-5cm", "5-15cm", "15-30cm"),
    )


def _toy_hsg(values: np.ndarray) -> HSGGrid:
    return HSGGrid(
        values=values.astype(np.uint8),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        depths=("0-5cm", "5-15cm", "15-30cm"),
    )


class TestTextureGrid:
    def test_shape_property(self) -> None:
        tex = _toy_texture(
            np.full((4, 4), 60.0),
            np.full((4, 4), 25.0),
            np.full((4, 4), 15.0),
        )
        assert tex.shape == (4, 4)

    def test_closure_residual_zero_when_perfect(self) -> None:
        tex = _toy_texture(
            np.full((2, 2), 50.0),
            np.full((2, 2), 30.0),
            np.full((2, 2), 20.0),
        )
        assert tex.closure_residual().max() == pytest.approx(0.0)

    def test_closure_residual_flags_imbalance(self) -> None:
        # SoilGrids regressions can drift by ~1-2 pp; the residual surfaces it.
        tex = _toy_texture(
            np.full((2, 2), 50.0),
            np.full((2, 2), 30.0),
            np.full((2, 2), 22.0),  # sum = 102
        )
        assert tex.closure_residual().max() == pytest.approx(2.0)


class TestHSGGrid:
    def test_class_counts_skips_nodata(self) -> None:
        # 1=A, 2=B, 3=C, 4=D, 0=nodata
        hsg = _toy_hsg(np.array([[1, 2, 0], [3, 4, 1]]))
        counts = hsg.class_counts()
        assert counts == {"A": 2, "B": 1, "C": 1, "D": 1}

    def test_fraction(self) -> None:
        hsg = _toy_hsg(np.array([[1, 1], [2, 3]]))
        assert hsg.fraction("A") == pytest.approx(0.5)
        assert hsg.fraction("B") == pytest.approx(0.25)
        assert hsg.fraction("D") == 0.0

    def test_dominant_class(self) -> None:
        hsg = _toy_hsg(np.array([[3, 3, 3], [3, 4, 4]]))
        assert hsg.dominant_class() == "C"

    def test_dominant_class_raises_on_empty(self) -> None:
        hsg = _toy_hsg(np.zeros((2, 2)))  # all nodata
        with pytest.raises(ValueError, match="no classified cells"):
            hsg.dominant_class()

    def test_as_letter_grid(self) -> None:
        hsg = _toy_hsg(np.array([[1, 2], [3, 4]]))
        letters = hsg.as_letter_grid()
        np.testing.assert_array_equal(letters, np.array([["A", "B"], ["C", "D"]]))

    def test_as_letter_grid_nodata_is_empty(self) -> None:
        hsg = _toy_hsg(np.array([[1, 0]]))
        letters = hsg.as_letter_grid()
        assert letters[0, 0] == "A"
        assert letters[0, 1] == ""
