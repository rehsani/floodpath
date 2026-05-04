"""Sanity tests for the runoff constants."""

from floodpath.landuse import WORLDCOVER_CLASSES
from floodpath.runoff import (
    CN_DEFAULT_FALLBACK,
    CN_MAX,
    CN_MIN,
    WORLDCOVER_NEH_CN,
)


class TestWorldcoverNehCn:
    def test_covers_every_worldcover_class(self) -> None:
        # Every published WorldCover class needs a CN entry; otherwise
        # those cells would silently fall through to the fallback.
        assert set(WORLDCOVER_NEH_CN.keys()) == set(WORLDCOVER_CLASSES.keys())

    def test_each_entry_has_all_four_hsg_letters(self) -> None:
        for wc_code, hsg_table in WORLDCOVER_NEH_CN.items():
            assert set(hsg_table.keys()) == {"A", "B", "C", "D"}, (
                f"WC {wc_code} missing one of A/B/C/D"
            )

    def test_cn_values_in_valid_range(self) -> None:
        for wc_code, hsg_table in WORLDCOVER_NEH_CN.items():
            for letter, cn in hsg_table.items():
                assert CN_MIN <= cn <= CN_MAX, (
                    f"WC {wc_code}/{letter} = {cn} outside [{CN_MIN},{CN_MAX}]"
                )

    def test_cn_increases_with_hsg_letter_for_each_class(self) -> None:
        # NEH 630 Ch9: for any cover type, CN(A) <= CN(B) <= CN(C) <= CN(D),
        # because more clay -> less infiltration -> more runoff -> higher CN.
        for wc_code, hsg_table in WORLDCOVER_NEH_CN.items():
            cns = [hsg_table[letter] for letter in ("A", "B", "C", "D")]
            assert cns == sorted(cns), (
                f"WC {wc_code} CN not monotone in HSG: {cns}"
            )

    def test_water_is_cn_100(self) -> None:
        # Open water (no infiltration capacity) -> CN=100 by NEH convention.
        assert WORLDCOVER_NEH_CN[80] == {"A": 100, "B": 100, "C": 100, "D": 100}

    def test_snow_ice_is_practical_impervious(self) -> None:
        # Frozen surfaces don't infiltrate; CN=98 is the typical NEH value.
        assert WORLDCOVER_NEH_CN[70] == {"A": 98, "B": 98, "C": 98, "D": 98}

    def test_cropland_on_d_is_high(self) -> None:
        # Cropland (row crops, straight row, good condition) on HSG D is
        # NEH 630 Ch9 Table 9-1's canonical 89 — the floodpath default
        # for cropland on the most-runoff-prone soils.
        assert WORLDCOVER_NEH_CN[40]["D"] == 89

    def test_tree_cover_on_a_is_low(self) -> None:
        # Woods, good condition, HSG A is NEH 630 Ch9's canonical 30
        # (the table's lowest non-pavement value).
        assert WORLDCOVER_NEH_CN[10]["A"] == 30


class TestFallback:
    def test_fallback_is_in_valid_range(self) -> None:
        assert CN_MIN <= CN_DEFAULT_FALLBACK <= CN_MAX

    def test_fallback_is_neutral_middle(self) -> None:
        # 70 corresponds to NEH-typical pasture/grassland B — a sensible
        # middle-of-table neutral when nothing else is known.
        assert CN_DEFAULT_FALLBACK == 70
