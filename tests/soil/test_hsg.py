"""Unit tests for soil.hsg (texture_to_hsg)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.soil import HSG_TO_INT, TextureGrid, texture_to_hsg


def _toy_texture(sand: list[list[float]],
                  silt: list[list[float]],
                  clay: list[list[float]]) -> TextureGrid:
    sand_a = np.array(sand, dtype=np.float32)
    silt_a = np.array(silt, dtype=np.float32)
    clay_a = np.array(clay, dtype=np.float32)
    return TextureGrid(
        sand=sand_a,
        silt=silt_a,
        clay=clay_a,
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * sand_a.shape[1], 0.001 * sand_a.shape[0]),
        depths=("0-5cm", "5-15cm", "15-30cm"),
    )


class TestTextureToHsg:
    def test_canonical_quartet(self) -> None:
        # Each cell = a textbook centroid for one HSG class.
        # (sand, silt, clay) -> texture class -> HSG
        # (92, 5, 3)   -> sand              -> A (1)
        # (40, 40, 20) -> loam              -> B (2)
        # (30, 35, 35) -> clay_loam         -> C (3)
        # (10, 45, 45) -> silty_clay        -> D (4)
        tex = _toy_texture(
            sand=[[92, 40], [30, 10]],
            silt=[[ 5, 40], [35, 45]],
            clay=[[ 3, 20], [35, 45]],
        )
        hsg = texture_to_hsg(tex)
        np.testing.assert_array_equal(
            hsg.values,
            np.array([[1, 2], [3, 4]], dtype=np.uint8),
        )

    def test_metadata_propagated(self) -> None:
        tex = _toy_texture(
            sand=[[40]], silt=[[40]], clay=[[20]],
        )
        hsg = texture_to_hsg(tex)
        assert hsg.transform == tex.transform
        assert hsg.crs == tex.crs
        assert hsg.bbox == tex.bbox
        assert hsg.depths == tex.depths

    def test_dtype_is_uint8(self) -> None:
        tex = _toy_texture(sand=[[40]], silt=[[40]], clay=[[20]])
        hsg = texture_to_hsg(tex)
        assert hsg.values.dtype == np.uint8

    def test_custom_mapping_overrides_defaults(self) -> None:
        # Force every loam cell to D (used to model "compacted loam" sites).
        tex = _toy_texture(sand=[[40]], silt=[[40]], clay=[[20]])
        hsg = texture_to_hsg(tex, mapping={"loam": "D"})
        # All other texture classes will fall to nodata since they're not in
        # the override mapping; that's the expected behaviour for a strict
        # custom table.
        assert hsg.values[0, 0] == HSG_TO_INT["D"]

    def test_invalid_hsg_letter_raises(self) -> None:
        tex = _toy_texture(sand=[[40]], silt=[[40]], clay=[[20]])
        with pytest.raises(ValueError, match="not a valid HSG letter"):
            texture_to_hsg(tex, mapping={"loam": "X"})


class TestPropertyClayDominanceImpliesD:
    """Any cell with >=45% clay AND silt-dominant texture lands in D."""

    def test_silty_clay_is_d(self) -> None:
        tex = _toy_texture(sand=[[10]], silt=[[45]], clay=[[45]])
        hsg = texture_to_hsg(tex)
        assert hsg.values[0, 0] == HSG_TO_INT["D"]

    def test_clay_is_d(self) -> None:
        tex = _toy_texture(sand=[[10]], silt=[[20]], clay=[[70]])
        hsg = texture_to_hsg(tex)
        assert hsg.values[0, 0] == HSG_TO_INT["D"]


class TestPropertySandDominanceImpliesA:
    """Any cell that classifies to `sand` or `loamy_sand` lands in A."""

    def test_pure_sand_is_a(self) -> None:
        tex = _toy_texture(sand=[[100]], silt=[[0]], clay=[[0]])
        hsg = texture_to_hsg(tex)
        assert hsg.values[0, 0] == HSG_TO_INT["A"]

    def test_loamy_sand_is_a(self) -> None:
        tex = _toy_texture(sand=[[82]], silt=[[12]], clay=[[6]])
        hsg = texture_to_hsg(tex)
        assert hsg.values[0, 0] == HSG_TO_INT["A"]
