"""Dataclasses for the exposure module."""

from dataclasses import dataclass

import numpy as np
from rasterio.transform import Affine

from dem.models import BoundingBox


@dataclass
class ExposureGrid:
    """A raster of exposure values clipped to a bbox.

    `values` carries the per-cell exposure quantity in the unit reported by
    `units` (e.g. m^2 of built-up surface). For temporal sources the
    `epoch` field records which year the data represents; non-temporal
    sources may pass `None`.
    """

    values: np.ndarray
    transform: Affine
    crs: str
    bbox: BoundingBox
    epoch: int | None
    units: str

    @property
    def shape(self) -> tuple[int, int]:
        """Return the (rows, cols) shape of the underlying raster."""
        return self.values.shape  # type: ignore[return-value]
