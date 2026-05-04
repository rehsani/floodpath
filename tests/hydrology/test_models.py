"""Unit tests for hydrology.models."""

import numpy as np
from rasterio.transform import from_bounds

from floodpath.hydrology.models import Basin


class TestBasin:
    def test_cell_count_counts_true_cells(self) -> None:
        mask = np.zeros((10, 10), dtype=bool)
        # Carve out a 3x3 = 9-cell region so the count is unambiguous and
        # not equal to either mask.size or mask.shape[0].
        mask[2:5, 3:6] = True
        basin = Basin(
            mask=mask,
            pour_point=(0.1, 0.1),
            pour_pixel=(5, 5),
            transform=from_bounds(0.0, 0.0, 0.2, 0.2, 10, 10),
            crs="EPSG:4326",
        )
        assert basin.cell_count == 9
