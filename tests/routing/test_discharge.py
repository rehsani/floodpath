"""Unit tests for routing.discharge.peak_discharge."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.routing import (
    AccumulatedRunoffGrid,
    DEFAULT_EVENT_DURATION_S,
    peak_discharge,
)


def _toy_acc(values: np.ndarray) -> AccumulatedRunoffGrid:
    return AccumulatedRunoffGrid(
        values=values.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        precip_source="uniform",
        method="steady-state-flow-accumulation",
    )


class TestPeakDischarge:
    def test_basic_division(self) -> None:
        # 21,600 m^3 over 6 hours = 1.0 m^3/s.
        acc = _toy_acc(np.array([[21600.0]]))
        q = peak_discharge(acc, duration_s=21600.0)
        assert q.values[0, 0] == pytest.approx(1.0, rel=1e-5)

    def test_default_duration_helper(self) -> None:
        # Pass DEFAULT_EVENT_DURATION_S explicitly.
        acc = _toy_acc(np.array([[DEFAULT_EVENT_DURATION_S]]))
        q = peak_discharge(acc, duration_s=DEFAULT_EVENT_DURATION_S)
        assert q.values[0, 0] == pytest.approx(1.0, rel=1e-5)

    def test_negative_duration_raises(self) -> None:
        acc = _toy_acc(np.array([[100.0]]))
        with pytest.raises(ValueError, match="must be > 0"):
            peak_discharge(acc, duration_s=-1.0)

    def test_zero_duration_raises(self) -> None:
        acc = _toy_acc(np.array([[100.0]]))
        with pytest.raises(ValueError, match="must be > 0"):
            peak_discharge(acc, duration_s=0.0)

    def test_metadata_propagated(self) -> None:
        acc = _toy_acc(np.array([[100.0]]))
        q = peak_discharge(acc, duration_s=3600.0)
        assert q.duration_s == 3600.0
        assert q.precip_source == acc.precip_source
        assert q.method == acc.method
        assert q.transform == acc.transform
        assert q.crs == acc.crs
        assert q.bbox == acc.bbox

    def test_shape_inherited(self) -> None:
        acc = _toy_acc(np.full((4, 5), 100.0))
        q = peak_discharge(acc, duration_s=3600.0)
        assert q.shape == (4, 5)

    def test_outlet_peak_matches_v_over_t(self) -> None:
        # Outlet (max accumulation) divided by T must equal the outlet
        # discharge from the DischargeGrid helper.
        values = np.array([[10.0, 50.0, 30.0]])
        acc = _toy_acc(values)
        T = 3600.0
        q = peak_discharge(acc, duration_s=T)
        assert q.outlet_peak() == pytest.approx(50.0 / T)

    def test_short_duration_gives_higher_peak(self) -> None:
        # Halving the event duration doubles the peak discharge.
        acc = _toy_acc(np.array([[7200.0]]))  # 7200 m^3 accumulated
        q1 = peak_discharge(acc, duration_s=7200.0)  # 1 m^3/s
        q2 = peak_discharge(acc, duration_s=3600.0)  # 2 m^3/s
        assert q2.values[0, 0] == pytest.approx(2.0 * q1.values[0, 0])
