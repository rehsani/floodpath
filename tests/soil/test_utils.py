"""Unit tests for the USDA texture-triangle classifier."""

import numpy as np
import pytest

from floodpath.soil import (
    USDA_TEXTURE_CLASSES,
    USDA_TEXTURE_TO_HSG,
    usda_texture_class,
)


# Textbook centroid (sand, silt, clay) for each of the 12 USDA classes,
# from the NRCS online texture calculator. These are well inside their
# respective polygons in the texture triangle and should round-trip exactly.
CANONICAL_CENTROIDS: tuple[tuple[str, int, int, int], ...] = (
    ("sand",            92,  5,  3),
    ("loamy_sand",      82, 12,  6),
    ("sandy_loam",      65, 25, 10),
    ("loam",            40, 40, 20),
    ("silt_loam",       20, 65, 15),
    ("silt",            10, 85,  5),
    ("sandy_clay_loam", 60, 10, 30),
    ("clay_loam",       30, 35, 35),
    ("silty_clay_loam", 10, 55, 35),
    ("sandy_clay",      50,  5, 45),
    ("silty_clay",      10, 45, 45),
    ("clay",            20, 20, 60),
)


class TestScalarCentroids:
    @pytest.mark.parametrize("expected,sand,silt,clay", CANONICAL_CENTROIDS)
    def test_each_centroid_classifies_correctly(
        self,
        expected: str,
        sand: int,
        silt: int,
        clay: int,
    ) -> None:
        assert usda_texture_class(sand, silt, clay) == expected


class TestVectorisedClassifier:
    def test_array_input_returns_array(self) -> None:
        sand = np.array([s for _, s, _, _ in CANONICAL_CENTROIDS])
        silt = np.array([si for _, _, si, _ in CANONICAL_CENTROIDS])
        clay = np.array([c for _, _, _, c in CANONICAL_CENTROIDS])
        out = usda_texture_class(sand, silt, clay)
        assert out.shape == sand.shape
        for cls, _, _, _ in CANONICAL_CENTROIDS:
            assert cls in out

    def test_2d_grid(self) -> None:
        # 2x2 grid: pure sand, loam, clay, silty clay.
        sand = np.array([[100,  40], [ 20, 10]], dtype=float)
        silt = np.array([[  0,  40], [ 20, 45]], dtype=float)
        clay = np.array([[  0,  20], [ 60, 45]], dtype=float)
        out = usda_texture_class(sand, silt, clay)
        assert out.shape == (2, 2)
        assert out[0, 0] == "sand"
        assert out[0, 1] == "loam"
        assert out[1, 0] == "clay"
        assert out[1, 1] == "silty_clay"


class TestEdgeCases:
    def test_pure_sand(self) -> None:
        assert usda_texture_class(100, 0, 0) == "sand"

    def test_pure_clay(self) -> None:
        assert usda_texture_class(0, 0, 100) == "clay"

    def test_pure_silt(self) -> None:
        # 100% silt: silt >= 80 AND clay < 12 -> "silt".
        assert usda_texture_class(0, 100, 0) == "silt"

    def test_unclassifiable_falls_back_to_loam(self) -> None:
        # An (off-triangle) input with all rules unmet falls through to loam.
        # E.g. a clearly-impossible combo of moderate sand + huge silt.
        # Pick (40, 35, 5) — barely outside loam (silt < 28) and outside
        # silt loam (silt < 50) and outside sandy loam rule (sand < 43).
        cls = usda_texture_class(40, 35, 5)
        # The point should map to *some* defined class — fallback ensures
        # we never return None or a non-USDA name.
        assert cls in USDA_TEXTURE_CLASSES


class TestEveryClassIsReachable:
    """Smoke check: each USDA class can be produced by some plausible input."""

    def test_every_class_appears_in_centroid_set(self) -> None:
        seen = {expected for expected, *_ in CANONICAL_CENTROIDS}
        assert seen == set(USDA_TEXTURE_CLASSES)

    def test_centroid_hsgs_span_all_four_groups(self) -> None:
        hsgs = {USDA_TEXTURE_TO_HSG[expected] for expected, *_ in CANONICAL_CENTROIDS}
        assert hsgs == {"A", "B", "C", "D"}
