"""Regenerate the Robit Bata WorldPop test fixture.

Run this when WorldPop's source file changes or we move test bboxes:

    python tests/fixtures/_generate_robit_bata_worldpop.py

The fixture is the same 0.075° patch used by the DEM fixture, sampled at
WorldPop's 100 m constrained product (year 2020, Ethiopia).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rasterio
from rasterio.profiles import default_gtiff_profile

from floodpath.exposure import get_worldpop_population

FIXTURE_PATH: Path = Path(__file__).resolve().parent / "robit_bata_worldpop.tif"
FIXTURE_LAT: float = 11.805
FIXTURE_LON: float = 37.5625
FIXTURE_BUFFER_DEG: float = 0.0375
FIXTURE_YEAR: int = 2020
FIXTURE_ISO3: str = "ETH"


def regenerate() -> None:
    """Fetch the live WorldPop patch and overwrite the on-disk fixture."""
    grid = get_worldpop_population(
        lat=FIXTURE_LAT,
        lon=FIXTURE_LON,
        country_iso3=FIXTURE_ISO3,
        buffer_deg=FIXTURE_BUFFER_DEG,
        year=FIXTURE_YEAR,
    )
    profile = default_gtiff_profile.copy()
    profile.update(
        height=grid.values.shape[0],
        width=grid.values.shape[1],
        count=1,
        dtype=grid.values.dtype,
        crs=grid.crs,
        transform=grid.transform,
        compress="lzw",
        nodata=None,
    )
    with rasterio.open(FIXTURE_PATH, "w", **profile) as dst:
        dst.write(grid.values, 1)
    size_kb = FIXTURE_PATH.stat().st_size / 1024
    print(
        f"Wrote {FIXTURE_PATH}  shape={grid.values.shape}  "
        f"year={grid.epoch}  iso3={FIXTURE_ISO3}  size={size_kb:.1f} KB"
    )


if __name__ == "__main__":
    regenerate()
