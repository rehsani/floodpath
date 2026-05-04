"""Unit tests for dem.models."""

import dataclasses

import numpy as np
import pytest
from rasterio.transform import from_bounds

from floodpath.dem.models import DEM, BoundingBox


class TestBoundingBox:
    def test_bounds_property_returns_left_bottom_right_top(self) -> None:
        bbox = BoundingBox(min_lon=1.0, min_lat=2.0, max_lon=3.0, max_lat=4.0)
        assert bbox.bounds == (1.0, 2.0, 3.0, 4.0)

    def test_bbox_is_frozen(self) -> None:
        bbox = BoundingBox(min_lon=0.0, min_lat=0.0, max_lon=1.0, max_lat=1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            bbox.min_lon = 99.0  # type: ignore[misc]


class TestDEM:
    def test_shape_property_matches_array_shape(self) -> None:
        elevation = np.zeros((720, 720), dtype=np.float32)
        bbox = BoundingBox(min_lon=0.0, min_lat=0.0, max_lon=0.2, max_lat=0.2)
        dem = DEM(
            elevation=elevation,
            transform=from_bounds(*bbox.bounds, 720, 720),
            crs="EPSG:4326",
            bbox=bbox,
        )
        assert dem.shape == (720, 720)

    def test_shape_for_non_square_array(self) -> None:
        elevation = np.zeros((360, 720), dtype=np.float32)
        bbox = BoundingBox(min_lon=0.0, min_lat=0.0, max_lon=0.2, max_lat=0.1)
        dem = DEM(
            elevation=elevation,
            transform=from_bounds(*bbox.bounds, 720, 360),
            crs="EPSG:4326",
            bbox=bbox,
        )
        assert dem.shape == (360, 720)
