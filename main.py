"""CLI entry point for sanity-checking pipeline modules."""

import argparse

import numpy as np

from floodpath.dem import get_dem


def _summarize_dem(lat: float, lon: float) -> None:
    dem = get_dem(lat, lon)
    valid = dem.elevation[np.isfinite(dem.elevation)]
    print(f"bbox:      {dem.bbox.bounds}")
    print(f"shape:     {dem.shape}")
    print(f"crs:       {dem.crs}")
    print(f"transform: {dem.transform}")
    if valid.size:
        print(
            f"elevation: min={valid.min():.1f} m, "
            f"max={valid.max():.1f} m, "
            f"mean={valid.mean():.1f} m"
        )
    else:
        print("elevation: no valid pixels")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Flood inundation pipeline CLI.")
    parser.add_argument("lat", type=float, help="Latitude in decimal degrees.")
    parser.add_argument("lon", type=float, help="Longitude in decimal degrees.")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    _summarize_dem(args.lat, args.lon)
