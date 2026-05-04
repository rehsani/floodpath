"""Unit tests for routing.models (AccumulatedRunoffGrid, DischargeGrid)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.routing import AccumulatedRunoffGrid, DischargeGrid


def _toy_acc(values: np.ndarray) -> AccumulatedRunoffGrid:
    return AccumulatedRunoffGrid(
        values=values.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        precip_source="uniform",
        method="steady-state-flow-accumulation",
    )


def _toy_disch(values: np.ndarray) -> DischargeGrid:
    return DischargeGrid(
        values=values.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        duration_s=21600.0,
        precip_source="uniform",
        method="steady-state-flow-accumulation",
    )


class TestAccumulatedRunoffGrid:
    def test_shape(self) -> None:
        a = _toy_acc(np.array([[1.0, 2.0, 3.0]]))
        assert a.shape == (1, 3)

    def test_total_volume_is_max_value(self) -> None:
        # `total_volume_m3()` returns the largest accumulated value (the
        # outlet) — NOT the sum, which would double-count cells.
        a = _toy_acc(np.array([[1.0, 5.0, 2.0]]))
        assert a.total_volume_m3() == pytest.approx(5.0)

    def test_stats(self) -> None:
        a = _toy_acc(np.array([[1.0, 2.0, 3.0]]))
        s = a.stats()
        assert s["min"] == 1.0
        assert s["max"] == 3.0
        assert s["mean"] == pytest.approx(2.0)


class TestDischargeGrid:
    def test_shape(self) -> None:
        d = _toy_disch(np.array([[0.5, 1.0, 1.5]]))
        assert d.shape == (1, 3)

    def test_outlet_peak(self) -> None:
        d = _toy_disch(np.array([[0.5, 10.0, 1.5]]))
        assert d.outlet_peak() == pytest.approx(10.0)

    def test_outlet_peak_skips_nan(self) -> None:
        d = _toy_disch(np.array([[np.nan, 1.0, 2.0]]))
        assert d.outlet_peak() == pytest.approx(2.0)

    def test_units_are_m3_per_s(self) -> None:
        d = _toy_disch(np.array([[1.0]]))
        assert "m^3/s" in d.units

    def test_duration_s_preserved(self) -> None:
        d = _toy_disch(np.array([[1.0]]))
        assert d.duration_s == 21600.0
