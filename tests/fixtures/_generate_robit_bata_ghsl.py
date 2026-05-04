"""Regenerate the Robit Bata GHSL test fixture.

Run this when the JRC GHS-BUILT-S R2023A product changes for the tile or
when we need a different epoch / bbox:

    python tests/fixtures/_generate_robit_bata_ghsl.py

The fixture is the same 0.075° patch over the QSWAT Robit watershed used
by the DEM fixture, sampled at GHSL's native 3-arc-second resolution
(epoch 2020). It is loaded once per pytest session by tests/conftest.py.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rasterio
from rasterio.profiles import default_gtiff_profile

from floodpath.exposure import get_ghsl_built

FIXTURE_PATH: Path = Path(__file__).resolve().parent / "robit_bata_ghsl.tif"
FIXTURE_LAT: float = 11.805
FIXTURE_LON: float = 37.5625
FIXTURE_BUFFER_DEG: float = 0.0375
FIXTURE_EPOCH: int = 2020


def regenerate() -> None:
    """Fetch the live GHSL patch and overwrite the on-disk fixture."""
    grid = get_ghsl_built(
        lat=FIXTURE_LAT,
        lon=FIXTURE_LON,
        buffer_deg=FIXTURE_BUFFER_DEG,
        epoch=FIXTURE_EPOCH,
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
        f"epoch={grid.epoch}  size={size_kb:.1f} KB"
    )


if __name__ == "__main__":
    regenerate()
