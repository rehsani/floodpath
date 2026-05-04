"""Unit tests for damage.curves."""

import numpy as np
import pytest

from floodpath.damage.curves import (
    JRC_AFRICA_RESIDENTIAL,
    JRC_ASIA_RESIDENTIAL,
    JRC_ASSET_CLASSES,
    JRC_CONTINENTS,
    JRC_CURVES,
    JRC_DEPTHS_M,
    JRC_EUROPE_RESIDENTIAL,
    JRC_NORTH_AMERICA_RESIDENTIAL,
    JRC_OCEANIA_RESIDENTIAL,
    JRC_SOUTH_AMERICA_RESIDENTIAL,
    DepthDamageCurve,
    jrc_curve,
)


class TestJrcResidentialCurves:
    def test_africa_pinned_to_database(self) -> None:
        # Source: JRC R2017 database, "Damage functions" sheet, residential / Africa.
        depths = np.array(JRC_DEPTHS_M)
        expected = np.array([0.00, 0.22, 0.38, 0.53, 0.64, 0.82, 0.90, 0.96, 1.00])
        np.testing.assert_array_equal(JRC_AFRICA_RESIDENTIAL(depths), expected)

    def test_asia_pinned_to_database(self) -> None:
        depths = np.array(JRC_DEPTHS_M)
        expected = np.array([0.00, 0.33, 0.49, 0.62, 0.72, 0.87, 0.93, 0.98, 1.00])
        np.testing.assert_array_equal(JRC_ASIA_RESIDENTIAL(depths), expected)

    def test_oceania_pinned_to_database(self) -> None:
        # Database value at depth=0 is 0 (the rendered PDF table 3-3 shows
        # 0.04, but the underlying XLSX has 0.0 — we trust the database).
        depths = np.array(JRC_DEPTHS_M)
        expected = np.array([0.00, 0.48, 0.64, 0.71, 0.79, 0.93, 0.97, 0.98, 1.00])
        np.testing.assert_array_equal(JRC_OCEANIA_RESIDENTIAL(depths), expected)

    def test_europe_pinned_to_database(self) -> None:
        depths = np.array(JRC_DEPTHS_M)
        expected = np.array([0.00, 0.25, 0.40, 0.50, 0.60, 0.75, 0.85, 0.95, 1.00])
        np.testing.assert_array_equal(JRC_EUROPE_RESIDENTIAL(depths), expected)

    def test_north_america_pinned_to_database(self) -> None:
        # North America has a positive damage at depth=0 (HAZUS basement
        # contribution) — preserved as-is from the source database.
        depths = np.array(JRC_DEPTHS_M)
        expected = np.array([0.20, 0.44, 0.58, 0.68, 0.78, 0.85, 0.92, 0.96, 1.00])
        np.testing.assert_array_equal(JRC_NORTH_AMERICA_RESIDENTIAL(depths), expected)

    def test_south_america_pinned_to_database(self) -> None:
        depths = np.array(JRC_DEPTHS_M)
        expected = np.array([0.00, 0.49, 0.71, 0.84, 0.95, 0.98, 1.00, 1.00, 1.00])
        np.testing.assert_array_equal(JRC_SOUTH_AMERICA_RESIDENTIAL(depths), expected)


class TestCurveBehaviour:
    def test_linear_interpolation_between_documented_points(self) -> None:
        # Halfway between 0.5 (0.22) and 1.0 (0.38) for Africa should be 0.30.
        result = JRC_AFRICA_RESIDENTIAL(np.array([0.75]))
        assert result[0] == pytest.approx(0.30)

    def test_clamps_below_zero_to_first_point(self) -> None:
        # Africa starts at 0; negatives clamp to 0.
        result = JRC_AFRICA_RESIDENTIAL(np.array([-1.0, -0.1]))
        np.testing.assert_array_equal(result, [0.0, 0.0])

    def test_clamps_above_six_to_last_point(self) -> None:
        result = JRC_AFRICA_RESIDENTIAL(np.array([10.0, 100.0]))
        np.testing.assert_array_equal(result, [1.0, 1.0])

    def test_north_america_clamps_negatives_to_baseline(self) -> None:
        # North America has 0.20 at depth=0; clamping returns the baseline
        # rather than 0.
        assert JRC_NORTH_AMERICA_RESIDENTIAL(np.array([-2.0]))[0] == 0.20


class TestJrcCurveLookup:
    def test_returns_known_curve(self) -> None:
        curve = jrc_curve(asset_class="residential", continent="africa")
        assert curve is JRC_AFRICA_RESIDENTIAL

    def test_case_insensitive(self) -> None:
        assert (
            jrc_curve(asset_class="ResIdEnTiAl", continent="AFRICA")
            is JRC_AFRICA_RESIDENTIAL
        )

    def test_missing_combination_raises_with_listing(self) -> None:
        # Africa has no published Commerce curve; the error should mention
        # the missing combo and list continents that *do* have data.
        with pytest.raises(KeyError) as exc_info:
            jrc_curve(asset_class="commerce", continent="africa")
        msg = str(exc_info.value)
        assert "commerce" in msg and "africa" in msg
        assert "asia" in msg  # at least one continent that has the curve

    def test_unknown_asset_class_raises(self) -> None:
        with pytest.raises(KeyError):
            jrc_curve(asset_class="nuclear_power_plants", continent="europe")


class TestRegistry:
    def test_total_curve_count(self) -> None:
        # 26 published curves: 6 + 5 + 5 + 3 + 2 + 4 + 1 (residential, commerce,
        # industry, transport, infrastructure, agriculture) — see _JRC_FRACTIONS.
        # 6 res + 5 comm + 5 ind + 3 trans + 2 infra + 4 agri = 25.
        # Wait: 6 + 5 + 5 + 3 + 2 + 4 = 25. Let's pin the actual count.
        expected_count = 6 + 5 + 5 + 3 + 2 + 4
        assert len(JRC_CURVES) == expected_count

    def test_every_continent_in_registry_is_known(self) -> None:
        for _, continent in JRC_CURVES:
            assert continent in JRC_CONTINENTS

    def test_every_asset_class_in_registry_is_known(self) -> None:
        for asset_class, _ in JRC_CURVES:
            assert asset_class in JRC_ASSET_CLASSES

    def test_oceania_industry_not_published(self) -> None:
        # Sanity: Table 3-11 says Oceania has no industry data.
        assert ("industry", "oceania") not in JRC_CURVES

    def test_africa_commerce_not_published(self) -> None:
        # Sanity: Table 3 paragraph for Commerce/Africa says no data found.
        assert ("commerce", "africa") not in JRC_CURVES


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
