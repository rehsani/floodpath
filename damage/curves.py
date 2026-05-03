"""JRC Huizinga 2017 depth-damage curves for residential buildings.

Source: Huizinga, J., de Moel, H. and Szewczyk, W. (2017).
'Global flood depth-damage functions: Methodology and the database with
guidelines.' EUR 28552 EN, Luxembourg: Publications Office of the
European Union. doi: 10.2760/16510. Tables 3-1, 3-2 and 3-3 (continental
average residential damage factors).

Each curve is a normalised (0 to 1) damage fraction as a function of
water depth in metres, evaluated at nine reference depths from 0 to 6 m.
We treat the lookup as piecewise-linear between the documented points
(see DepthDamageCurve.__call__) and clamp depths above 6 m to the final
value.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthDamageCurve:
    """A monotone non-decreasing depth-damage lookup.

    The curve is sampled at `depths_m`; in between, `__call__` returns a
    linearly interpolated damage fraction. Depths below the first sample
    are clamped to its damage value (typically 0); depths above the last
    sample are clamped to its damage value (typically 1).
    """

    name: str
    asset_class: str
    depths_m: tuple[float, ...]
    damage_fractions: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.depths_m) != len(self.damage_fractions):
            raise ValueError(
                "depths_m and damage_fractions must have the same length"
            )
        if any(
            self.depths_m[i] >= self.depths_m[i + 1]
            for i in range(len(self.depths_m) - 1)
        ):
            raise ValueError("depths_m must be strictly increasing")
        if any(
            self.damage_fractions[i] > self.damage_fractions[i + 1]
            for i in range(len(self.damage_fractions) - 1)
        ):
            raise ValueError("damage_fractions must be non-decreasing")

    def __call__(
        self,
        depth: np.ndarray,
    ) -> np.ndarray:
        """Linearly interpolate the damage fraction for each depth."""
        return np.interp(
            depth,
            self.depths_m,
            self.damage_fractions,
            left=self.damage_fractions[0],
            right=self.damage_fractions[-1],
        )


JRC_AFRICA_RESIDENTIAL = DepthDamageCurve(
    name="JRC Huizinga 2017 - Africa residential",
    asset_class="residential",
    depths_m=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0),
    damage_fractions=(0.00, 0.22, 0.38, 0.53, 0.64, 0.82, 0.90, 0.96, 1.00),
)

JRC_ASIA_RESIDENTIAL = DepthDamageCurve(
    name="JRC Huizinga 2017 - Asia residential",
    asset_class="residential",
    depths_m=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0),
    damage_fractions=(0.00, 0.33, 0.49, 0.62, 0.72, 0.87, 0.93, 0.98, 1.00),
)

JRC_OCEANIA_RESIDENTIAL = DepthDamageCurve(
    name="JRC Huizinga 2017 - Oceania residential",
    asset_class="residential",
    # Oceania's source curves include a small positive damage at zero depth
    # (Australian houses with basements / sub-floor exposure), preserved as-is.
    depths_m=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0),
    damage_fractions=(0.04, 0.48, 0.64, 0.71, 0.79, 0.93, 0.97, 0.98, 1.00),
)
