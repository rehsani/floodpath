"""Sanity tests for the soil constants tables."""

import pytest

from floodpath.soil import (
    HSG_CLASSES,
    HSG_TO_INT,
    INT_TO_HSG,
    USDA_TEXTURE_CLASSES,
    USDA_TEXTURE_TO_HSG,
)


class TestUsdaTextureClasses:
    def test_twelve_canonical_classes(self) -> None:
        assert len(USDA_TEXTURE_CLASSES) == 12
        # Names in the official USDA Soil Survey Manual order.
        assert set(USDA_TEXTURE_CLASSES) == {
            "sand", "loamy_sand", "sandy_loam",
            "loam", "silt_loam", "silt",
            "sandy_clay_loam", "clay_loam", "silty_clay_loam",
            "sandy_clay", "silty_clay", "clay",
        }

    def test_every_texture_class_has_an_hsg(self) -> None:
        # NEH 630 Ch7 §630.0701 prose -> a textbook HSG for each class.
        assert set(USDA_TEXTURE_TO_HSG.keys()) == set(USDA_TEXTURE_CLASSES)

    def test_each_hsg_appears_at_least_once(self) -> None:
        # All four NEH groups must be reachable from at least one texture.
        assert set(USDA_TEXTURE_TO_HSG.values()) == set(HSG_CLASSES)

    def test_clay_textures_are_d(self) -> None:
        # The three clayey classes always map to D per §630.0701.
        for cls in ("sandy_clay", "silty_clay", "clay"):
            assert USDA_TEXTURE_TO_HSG[cls] == "D"

    def test_sand_and_loamy_sand_are_a(self) -> None:
        # The most permeable classes always map to A.
        assert USDA_TEXTURE_TO_HSG["sand"] == "A"
        assert USDA_TEXTURE_TO_HSG["loamy_sand"] == "A"


class TestHsgEncoding:
    def test_letter_to_int_round_trip(self) -> None:
        for letter in HSG_CLASSES:
            assert INT_TO_HSG[HSG_TO_INT[letter]] == letter

    def test_zero_is_reserved_for_nodata(self) -> None:
        # 0 must not be assigned to any letter so categorical rasters can
        # use it as a nodata sentinel.
        assert 0 not in HSG_TO_INT.values()

    def test_int_codes_are_one_through_four(self) -> None:
        assert sorted(HSG_TO_INT.values()) == [1, 2, 3, 4]
