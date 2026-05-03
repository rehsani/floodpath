"""Unit tests for damage.curves."""

import numpy as np
import pytest

from damage.curves import (
    JRC_AFRICA_RESIDENTIAL,
    JRC_ASIA_RESIDENTIAL,
    JRC_OCEANIA_RESIDENTIAL,
    DepthDamageCurve,
)


class TestJrcAfricaResidential:
    def test_documented_points(self) -> None:
        # Pinned to JRC Huizinga 2017 Table 3-1.
        depths = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
        expected = np.array([0.00, 0.22, 0.38, 0.53, 0.64, 0.82, 0.90, 0.96, 1.00])
        np.testing.assert_array_equal(JRC_AFRICA_RESIDENTIAL(depths), expected)

    def test_linear_interpolation_between_documented_points(self) -> None:
        # Halfway between 0.5 (0.22) and 1.0 (0.38) should be (0.22 + 0.38) / 2 = 0.30.
        result = JRC_AFRICA_RESIDENTIAL(np.array([0.75]))
        assert result[0] == pytest.approx(0.30)

    def test_clamps_below_zero(self) -> None:
        # Negative depths (no flood) clamp to the first damage point (0).
        result = JRC_AFRICA_RESIDENTIAL(np.array([-1.0, -0.1]))
        np.testing.assert_array_equal(result, [0.0, 0.0])

    def test_clamps_above_six(self) -> None:
        # Depths beyond the deepest documented value cap at the maximum.
        result = JRC_AFRICA_RESIDENTIAL(np.array([10.0, 100.0]))
        np.testing.assert_array_equal(result, [1.0, 1.0])


class TestJrcAsiaResidential:
    def test_documented_points(self) -> None:
        # Pinned to JRC Huizinga 2017 Table 3-2.
        depths = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
        expected = np.array([0.00, 0.33, 0.49, 0.62, 0.72, 0.87, 0.93, 0.98, 1.00])
        np.testing.assert_array_equal(JRC_ASIA_RESIDENTIAL(depths), expected)


class TestJrcOceaniaResidential:
    def test_documented_points(self) -> None:
        # Pinned to JRC Huizinga 2017 Table 3-3 — note the 0.04 at depth=0
        # (Australian basement / sub-floor exposure baseline).
        depths = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
        expected = np.array([0.04, 0.48, 0.64, 0.71, 0.79, 0.93, 0.97, 0.98, 1.00])
        np.testing.assert_array_equal(JRC_OCEANIA_RESIDENTIAL(depths), expected)

    def test_below_zero_clamps_to_baseline_not_zero(self) -> None:
        # Oceania has a non-zero baseline, so clamping to depths_m[0] gives 0.04.
        assert JRC_OCEANIA_RESIDENTIAL(np.array([-2.0]))[0] == 0.04


class TestDepthDamageCurveValidation:
    def test_mismatched_lengths_raise(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            DepthDamageCurve(
                name="bad", asset_class="residential",
                depths_m=(0.0, 1.0), damage_fractions=(0.0,),
            )

    def test_non_increasing_depths_raise(self) -> None:
        with pytest.raises(ValueError, match="strictly increasing"):
            DepthDamageCurve(
                name="bad", asset_class="residential",
                depths_m=(0.0, 1.0, 0.5), damage_fractions=(0.0, 0.5, 0.7),
            )

    def test_decreasing_damage_raises(self) -> None:
        with pytest.raises(ValueError, match="non-decreasing"):
            DepthDamageCurve(
                name="bad", asset_class="residential",
                depths_m=(0.0, 1.0, 2.0), damage_fractions=(0.0, 0.8, 0.5),
            )
