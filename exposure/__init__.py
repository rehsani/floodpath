"""Exposure module: data sources answering 'what assets are at risk where'."""

from .ghsl import get_ghsl_built
from .models import ExposureGrid

__all__ = ["ExposureGrid", "get_ghsl_built"]
