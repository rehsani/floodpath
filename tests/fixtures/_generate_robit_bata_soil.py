"""Regenerate the Robit Bata SoilGrids 2.0 test fixture.

Run when ISRIC reprocesses or we move test bboxes:

    python tests/fixtures/_generate_robit_bata_soil.py

Stores sand / silt / clay (% by mass) as a 3-band float32 GeoTIFF at the
0-30 cm depth-weighted topsoil composition (default `depths`).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import rasterio

from floodpath.soil import get_soilgrids_texture
from floodpath.soil.constants import SOILGRIDS_DEFAULT_DEPTHS

FIXTURE_PATH: Path = Path(__file__).resolve().parent / "robit_bata_soil.tif"
FIXTURE_LAT: float = 11.805
FIXTURE_LON: float = 37.5625
FIXTURE_BUFFER_DEG: float = 0.0375
FIXTURE_DEPTHS: tuple[str, ...] = SOILGRIDS_DEFAULT_DEPTHS


def regenerate() -> None:
    """Fetch the live SoilGrids patch and overwrite the on-disk fixture."""
    tex = get_soilgrids_texture(
        lat=FIXTURE_LAT,
        lon=FIXTURE_LON,
        buffer_deg=FIXTURE_BUFFER_DEG,
        depths=FIXTURE_DEPTHS,
    )
    profile = {
        "driver": "GTiff",
        "height": tex.shape[0],
        "width": tex.shape[1],
        "count": 3,
        "dtype": "float32",
        "crs": tex.crs,
        "transform": tex.transform,
        "compress": "lzw",
        "nodata": float("nan"),
    }
    with rasterio.open(FIXTURE_PATH, "w", **profile) as dst:
        dst.write(tex.sand.astype(np.float32), 1)
        dst.write(tex.silt.astype(np.float32), 2)
        dst.write(tex.clay.astype(np.float32), 3)
        dst.set_band_description(1, "sand")
        dst.set_band_description(2, "silt")
        dst.set_band_description(3, "clay")
    size_kb = FIXTURE_PATH.stat().st_size / 1024
    valid = ~np.isnan(tex.sand)
    print(
        f"Wrote {FIXTURE_PATH}  shape={tex.shape}  "
        f"depths={tex.depths}  size={size_kb:.1f} KB"
    )
    print(
        f"Sand: {np.nanmean(tex.sand):.2f}% mean  "
        f"({np.nanmin(tex.sand):.2f}-{np.nanmax(tex.sand):.2f})"
    )
    print(
        f"Silt: {np.nanmean(tex.silt):.2f}% mean  "
        f"({np.nanmin(tex.silt):.2f}-{np.nanmax(tex.silt):.2f})"
    )
    print(
        f"Clay: {np.nanmean(tex.clay):.2f}% mean  "
        f"({np.nanmin(tex.clay):.2f}-{np.nanmax(tex.clay):.2f})"
    )
    print(f"Valid cells: {int(valid.sum())}/{tex.sand.size}")


if __name__ == "__main__":
    regenerate()
