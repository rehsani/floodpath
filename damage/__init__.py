"""Damage module: combine inundation depth + exposure + depth-damage curves."""

from .compute import compute_damage
from .curves import (
    JRC_AFRICA_RESIDENTIAL,
    JRC_ASIA_RESIDENTIAL,
    JRC_OCEANIA_RESIDENTIAL,
    DepthDamageCurve,
)
from .inundation import compute_inundation_depth
from .models import DamageMap, InundationDepth

__all__ = [
    "DamageMap",
    "DepthDamageCurve",
    "InundationDepth",
    "JRC_AFRICA_RESIDENTIAL",
    "JRC_ASIA_RESIDENTIAL",
    "JRC_OCEANIA_RESIDENTIAL",
    "compute_damage",
    "compute_inundation_depth",
]
