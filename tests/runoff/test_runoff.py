"""Unit tests for the SCS-CN runoff equation (runoff.runoff)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.precip import uniform_precip_like
from floodpath.runoff import (
    CurveNumberGrid,
    apply_scs_cn,
)


def _toy_cn(values: np.ndarray) -> CurveNumberGrid:
    return CurveNumberGrid(
        values=values.astype(np.uint8),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
    )


class TestScsCnEquation:
    """The SCS-CN equation (NEH 630 Ch10):
        S  = 25400/CN - 254
        Ia = 0.2 * S
        Q  = (P - Ia)^2 / (P - Ia + S),  if P > Ia, else 0.
    """

    def test_zero_precip_yields_zero_runoff(self) -> None:
        cn = _toy_cn(np.array([[80]]))
        p = uniform_precip_like(cn, depth_mm=0.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] == pytest.approx(0.0)

    def test_p_below_ia_yields_zero_runoff(self) -> None:
        # CN=80 -> S=63.5, Ia=12.7 mm. P=10 mm < Ia -> Q=0.
        cn = _toy_cn(np.array([[80]]))
        p = uniform_precip_like(cn, depth_mm=10.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] == pytest.approx(0.0)

    def test_canonical_cn_89_p_100(self) -> None:
        # Cropland on D, 100 mm rain.
        # S=25400/89-254=31.39, Ia=6.28, Q=(93.72)^2/(93.72+31.39)=70.21
        cn = _toy_cn(np.array([[89]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] == pytest.approx(70.21, abs=0.05)

    def test_canonical_cn_77_p_100(self) -> None:
        # Woods on D, 100 mm rain.
        # S=75.87, Ia=15.17, Q=(84.83)^2/(84.83+75.87)=44.78
        cn = _toy_cn(np.array([[77]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] == pytest.approx(44.78, abs=0.05)

    def test_cn_100_runs_off_everything(self) -> None:
        # CN=100 -> S=0, Ia=0, Q=P. Open water surface returns rainfall as runoff.
        cn = _toy_cn(np.array([[100]]))
        p = uniform_precip_like(cn, depth_mm=50.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] == pytest.approx(50.0, abs=0.01)

    def test_high_p_asymptotes_to_p_minus_1_2s(self) -> None:
        # As P -> infinity, Q -> P - 1.2*S (the lambda=0.2 SCS-CN limit
        # from a Taylor expansion of (P-0.2S)^2/(P+0.8S) at P >> S).
        cn = _toy_cn(np.array([[80]]))
        S = 25400.0 / 80.0 - 254.0  # = 63.5
        p = uniform_precip_like(cn, depth_mm=10000.0)
        q = apply_scs_cn(cn, p)
        # Expected: 10000 - 1.2 * 63.5 = 9923.8
        assert q.values[0, 0] == pytest.approx(10000.0 - 1.2 * S, rel=1e-3)

    def test_q_never_exceeds_p(self) -> None:
        # Sanity: runoff cannot be more than rainfall.
        cn = _toy_cn(np.array([[60, 80, 95, 100]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        assert (q.values <= p.values).all()

    def test_higher_cn_gives_higher_runoff(self) -> None:
        # Monotone: more impervious surface -> more runoff for the same rainfall.
        cn = _toy_cn(np.array([[60, 80, 95]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] < q.values[0, 1] < q.values[0, 2]

    def test_cn_nodata_propagates_to_nan(self) -> None:
        # CN=0 (nodata) cells must produce NaN in the runoff raster, NOT 0
        # (so consumers can distinguish unmodelled from no-runoff cells).
        cn = _toy_cn(np.array([[80, 0]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        assert q.values[0, 0] > 0
        assert np.isnan(q.values[0, 1])

    def test_custom_initial_abstraction_ratio(self) -> None:
        # NEH default: lambda=0.2. Recent literature: 0.05.
        # CN=80 -> S=63.5, Ia=0.05*63.5=3.175 mm < 100 mm -> Q rises.
        cn = _toy_cn(np.array([[80]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q_default = apply_scs_cn(cn, p, initial_abstraction_ratio=0.2)
        q_lower_ia = apply_scs_cn(cn, p, initial_abstraction_ratio=0.05)
        # Smaller Ia -> more runoff for the same P.
        assert q_lower_ia.values[0, 0] > q_default.values[0, 0]

    def test_shape_mismatch_raises(self) -> None:
        cn = _toy_cn(np.array([[80, 80]]))  # 1x2
        from floodpath.precip import uniform_precip
        p = uniform_precip(
            bbox=cn.bbox,
            transform=cn.transform,
            shape=(3, 3),  # mismatched
            depth_mm=100.0,
        )
        with pytest.raises(ValueError, match="does not match CN shape"):
            apply_scs_cn(cn, p)


class TestRunoffGridMetadata:
    def test_inherits_cn_georef(self) -> None:
        cn = _toy_cn(np.array([[80]]))
        p = uniform_precip_like(cn, depth_mm=50.0)
        q = apply_scs_cn(cn, p)
        assert q.transform == cn.transform
        assert q.crs == cn.crs
        assert q.bbox == cn.bbox

    def test_propagates_precip_source(self) -> None:
        cn = _toy_cn(np.array([[80]]))
        p = uniform_precip_like(cn, depth_mm=50.0)
        q = apply_scs_cn(cn, p)
        assert q.precip_source == "uniform"

    def test_units_are_mm(self) -> None:
        cn = _toy_cn(np.array([[80]]))
        p = uniform_precip_like(cn, depth_mm=50.0)
        q = apply_scs_cn(cn, p)
        assert "mm" in q.units


class TestRunoffGridStats:
    def test_stats_excludes_nan(self) -> None:
        cn = _toy_cn(np.array([[80, 0], [80, 80]]))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        s = q.stats()
        # Three valid CN=80 cells with identical Q; one NaN excluded.
        assert s["min"] == pytest.approx(s["max"])
        assert s["min"] > 0

    def test_stats_empty_when_all_nan(self) -> None:
        cn = _toy_cn(np.zeros((3, 3), dtype=np.uint8))
        p = uniform_precip_like(cn, depth_mm=100.0)
        q = apply_scs_cn(cn, p)
        s = q.stats()
        assert s == {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0}
