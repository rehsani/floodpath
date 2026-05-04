"""Regenerate the Robit Bata ESA WorldCover test fixture.

Run this when ESA's tile changes or we move test bboxes:

    python tests/fixtures/_generate_robit_bata_worldcover.py

The fixture is the same 0.075 deg patch used by the DEM/GHSL fixtures,
sampled at WorldCover 10 m (year 2021, v200).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rasterio
from rasterio.profiles import default_gtiff_profile

from floodpath.landuse import get_worldcover_landuse

FIXTURE_PATH: Path = Path(__file__).resolve().parent / "robit_bata_worldcover.tif"
FIXTURE_LAT: float = 11.805
FIXTURE_LON: float = 37.5625
FIXTURE_BUFFER_DEG: float = 0.0375
FIXTURE_YEAR: int = 2021


def regenerate() -> None:
    """Fetch the live WorldCover patch and overwrite the on-disk fixture."""
    grid = get_worldcover_landuse(
        lat=FIXTURE_LAT,
        lon=FIXTURE_LON,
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
        nodata=0,
    )
    with rasterio.open(FIXTURE_PATH, "w", **profile) as dst:
        dst.write(grid.values, 1)
    size_kb = FIXTURE_PATH.stat().st_size / 1024
    print(
        f"Wrote {FIXTURE_PATH}  shape={grid.values.shape}  "
        f"year={grid.epoch}  size={size_kb:.1f} KB"
    )
    print("Class counts:")
    for code, count in sorted(grid.class_counts().items()):
        print(f"  {code:>3} {grid.class_name(code):<28} {count}")


if __name__ == "__main__":
    regenerate()
