"""Unit tests for precip.models (PrecipGrid)."""

import numpy as np
import pytest
from rasterio.transform import Affine

from floodpath.dem.models import BoundingBox
from floodpath.precip import PrecipGrid


def _toy(values: np.ndarray) -> PrecipGrid:
    return PrecipGrid(
        values=values.astype(np.float32),
        transform=Affine.translation(0, 0) * Affine.scale(0.001, -0.001),
        crs="EPSG:4326",
        bbox=BoundingBox(0.0, 0.0, 0.001 * values.shape[1], 0.001 * values.shape[0]),
        source="test",
    )


class TestPrecipGrid:
    def test_shape(self) -> None:
        p = _toy(np.full((4, 4), 10.0))
        assert p.shape == (4, 4)

    def test_total_volume_m3_uniform(self) -> None:
        # 100 mm over 1 m^2 -> 0.1 m^3 = 100 L per cell.
        # 4 cells = 0.4 m^3 total.
        p = _toy(np.full((2, 2), 100.0))
        assert p.total_volume_m3(cell_area_m2=1.0) == pytest.approx(0.4)

    def test_total_volume_m3_nan_excluded(self) -> None:
        # nansum should ignore NaN cells.
        values = np.array([[100.0, np.nan], [50.0, 100.0]])
        p = _toy(values)
        # 250 mm-cells * 1 m^2 / 1000 = 0.25 m^3
        assert p.total_volume_m3(cell_area_m2=1.0) == pytest.approx(0.25)
