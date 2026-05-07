"""Interactive module: ArcSWAT-style outlet selection on a leafmap widget.

Optional dependency. Install with `pip install floodpath[interactive]` to
pull in `leafmap`, `ipyleaflet`, and `matplotlib`.
"""

from .models import OutletSelection
from .picker import OutletPicker, pick_outlet

__all__ = [
    "OutletPicker",
    "OutletSelection",
    "pick_outlet",
]
