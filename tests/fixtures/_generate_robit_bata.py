"""Regenerate the Robit Bata DEM test fixture.

Run this whenever the DEM source or extent changes:

    python tests/fixtures/_generate_robit_bata.py

The fixture is a small (270 x 270) Copernicus GLO-30 patch covering a
contained Lake Tana sub-basin near the QSWAT Robit watershed in northern
Ethiopia. It is loaded once per pytest session by `tests/conftest.py`.
"""

import sys
from pathlib import Path

# Allow running this script directly without setting PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rasterio
from rasterio.profiles import default_gtiff_profile

from floodpath.dem import get_dem

FIXTURE_PATH: Path = Path(__file__).resolve().parent / "robit_bata.tif"
FIXTURE_LAT: float = 11.805
FIXTURE_LON: float = 37.5625
FIXTURE_BUFFER_DEG: float = 0.0375


def regenerate() -> None:
    """Fetch the live DEM and overwrite the on-disk fixture."""
    dem = get_dem(FIXTURE_LAT, FIXTURE_LON, buffer_deg=FIXTURE_BUFFER_DEG)
    profile = default_gtiff_profile.copy()
    profile.update(
        height=dem.elevation.shape[0],
        width=dem.elevation.shape[1],
        count=1,
        dtype=dem.elevation.dtype,
        crs=dem.crs,
        transform=dem.transform,
        compress="lzw",
        nodata=None,
    )
    with rasterio.open(FIXTURE_PATH, "w", **profile) as dst:
        dst.write(dem.elevation, 1)
    print(f"Wrote {FIXTURE_PATH}  shape={dem.elevation.shape}  size={FIXTURE_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    regenerate()
