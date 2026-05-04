"""Pytest fixtures shared across the test suite."""

from pathlib import Path

import numpy as np
import pytest
import rasterio

import json

from floodpath.dem import get_dem
from floodpath.dem.models import DEM, BoundingBox
from floodpath.exposure import parse_overpass_response
from floodpath.exposure.models import BuildingCollection, ExposureGrid
from floodpath.hydrology import build_flow_grid, compute_hand, extract_streams
from floodpath.hydrology.models import FlowGrid, Hand, StreamNetwork
from floodpath.landuse import WORLDCOVER_CLASSES
from floodpath.landuse.models import LanduseGrid
from floodpath.soil.models import TextureGrid

ROBIT_BATA_STREAM_THRESHOLD: int = 200
ROBIT_BATA_GHSL_FIXTURE: Path = (
    Path(__file__).resolve().parent / "fixtures" / "robit_bata_ghsl.tif"
)
ROBIT_BATA_WORLDPOP_FIXTURE: Path = (
    Path(__file__).resolve().parent / "fixtures" / "robit_bata_worldpop.tif"
)
ROBIT_BATA_OSM_FIXTURE: Path = (
    Path(__file__).resolve().parent / "fixtures" / "robit_bata_osm.json"
)
ROBIT_BATA_WORLDCOVER_FIXTURE: Path = (
    Path(__file__).resolve().parent / "fixtures" / "robit_bata_worldcover.tif"
)
ROBIT_BATA_SOIL_FIXTURE: Path = (
    Path(__file__).resolve().parent / "fixtures" / "robit_bata_soil.tif"
)

ROBIT_BATA_FIXTURE: Path = Path(__file__).resolve().parent / "fixtures" / "robit_bata.tif"


@pytest.fixture(scope="session")
def robit_bata_dem() -> DEM:
    """Load the committed Robit Bata test DEM (270x270 patch in the Lake Tana basin).

    Loaded once per pytest session so downstream tests pay the disk-read cost
    a single time. To regenerate the underlying GeoTIFF when the source data
    changes, run `python tests/fixtures/_generate_robit_bata.py`.
    """
    with rasterio.open(ROBIT_BATA_FIXTURE) as src:
        elevation = src.read(1).astype(np.float32)
        transform = src.transform
        crs = str(src.crs)
        bounds = src.bounds
    return DEM(
        elevation=elevation,
        transform=transform,
        crs=crs,
        bbox=BoundingBox(
            min_lon=bounds.left,
            min_lat=bounds.bottom,
            max_lon=bounds.right,
            max_lat=bounds.top,
        ),
    )


@pytest.fixture(scope="session")
def robit_bata_flow_grid(robit_bata_dem: DEM) -> FlowGrid:
    """FlowGrid built once from the committed DEM fixture.

    Lets every hydrology test that needs flow direction + accumulation share a
    single build_flow_grid call instead of recomputing per test.
    """
    return build_flow_grid(robit_bata_dem)


@pytest.fixture(scope="session")
def robit_bata_streams(robit_bata_flow_grid: FlowGrid) -> StreamNetwork:
    """StreamNetwork at the project default threshold for downstream tests."""
    return extract_streams(
        robit_bata_flow_grid,
        threshold=ROBIT_BATA_STREAM_THRESHOLD,
    )


@pytest.fixture(scope="session")
def robit_bata_hand(
    robit_bata_dem: DEM,
    robit_bata_flow_grid: FlowGrid,
    robit_bata_streams: StreamNetwork,
) -> Hand:
    """HAND raster computed once per session for the Robit Bata fixture."""
    return compute_hand(
        grid=robit_bata_flow_grid,
        streams=robit_bata_streams,
        dem=robit_bata_dem,
    )


@pytest.fixture(scope="session")
def robit_bata_ghsl() -> ExposureGrid:
    """Load the committed Robit Bata GHSL fixture (90x90 patch, epoch 2020).

    Mirrors the DEM fixture pattern: regenerate via
    `python tests/fixtures/_generate_robit_bata_ghsl.py` if the upstream
    tile changes.
    """
    with rasterio.open(ROBIT_BATA_GHSL_FIXTURE) as src:
        values = src.read(1)
        transform = src.transform
        crs = str(src.crs)
        bounds = src.bounds
    return ExposureGrid(
        values=values,
        transform=transform,
        crs=crs,
        bbox=BoundingBox(
            min_lon=bounds.left,
            min_lat=bounds.bottom,
            max_lon=bounds.right,
            max_lat=bounds.top,
        ),
        epoch=2020,
        units="m^2 of built-up surface per cell",
    )


@pytest.fixture(scope="session")
def robit_bata_worldpop() -> ExposureGrid:
    """Load the committed Robit Bata WorldPop fixture (90x90 patch, year 2020).

    Same bbox as the GHSL fixture, sampled at WorldPop's 100 m constrained
    population product for Ethiopia. Regenerate via
    `python tests/fixtures/_generate_robit_bata_worldpop.py`.
    """
    with rasterio.open(ROBIT_BATA_WORLDPOP_FIXTURE) as src:
        values = src.read(1).astype(np.float32)
        transform = src.transform
        crs = str(src.crs)
        bounds = src.bounds
    return ExposureGrid(
        values=values,
        transform=transform,
        crs=crs,
        bbox=BoundingBox(
            min_lon=bounds.left,
            min_lat=bounds.bottom,
            max_lon=bounds.right,
            max_lat=bounds.top,
        ),
        epoch=2020,
        units="people per cell",
    )


@pytest.fixture(scope="session")
def robit_bata_osm() -> BuildingCollection:
    """Parse the committed Robit Bata OSM Overpass response into buildings.

    Saved as raw JSON so the fixture exercises `parse_overpass_response`
    end to end. Regenerate via
    `python tests/fixtures/_generate_robit_bata_osm.py`.
    """
    with open(ROBIT_BATA_OSM_FIXTURE) as f:
        payload = json.load(f)
    return parse_overpass_response(payload)


@pytest.fixture(scope="session")
def robit_bata_worldcover() -> LanduseGrid:
    """Load the committed Robit Bata WorldCover fixture (900x900 patch, year 2021).

    Same bbox as the DEM/GHSL/WorldPop fixtures, sampled at ESA WorldCover
    10 m (v200, year 2021). Regenerate via
    `python tests/fixtures/_generate_robit_bata_worldcover.py`.
    """
    with rasterio.open(ROBIT_BATA_WORLDCOVER_FIXTURE) as src:
        values = src.read(1)
        transform = src.transform
        crs = str(src.crs)
        bounds = src.bounds
    return LanduseGrid(
        values=values,
        transform=transform,
        crs=crs,
        bbox=BoundingBox(
            min_lon=bounds.left,
            min_lat=bounds.bottom,
            max_lon=bounds.right,
            max_lat=bounds.top,
        ),
        epoch=2021,
        classes=dict(WORLDCOVER_CLASSES),
        units="ESA WorldCover class code",
    )


@pytest.fixture(scope="session")
def robit_bata_soil() -> TextureGrid:
    """Load the committed Robit Bata SoilGrids fixture (33x33 cells, ~250 m).

    Multiband float32 GeoTIFF with sand/silt/clay (% by mass) at the 0-30 cm
    depth-weighted topsoil composition (default `depths`). Regenerate via
    `python tests/fixtures/_generate_robit_bata_soil.py`.
    """
    with rasterio.open(ROBIT_BATA_SOIL_FIXTURE) as src:
        sand = src.read(1)
        silt = src.read(2)
        clay = src.read(3)
        transform = src.transform
        crs = str(src.crs)
        bounds = src.bounds
    return TextureGrid(
        sand=sand,
        silt=silt,
        clay=clay,
        transform=transform,
        crs=crs,
        bbox=BoundingBox(
            min_lon=bounds.left,
            min_lat=bounds.bottom,
            max_lon=bounds.right,
            max_lat=bounds.top,
        ),
        depths=("0-5cm", "5-15cm", "15-30cm"),
    )


@pytest.fixture(scope="session")
def ne_brazil_dem() -> DEM:
    """Live DEM at (-5.0, -39.0) with the default buffer.

    Session-scoped so the multiple network-bound fetcher tests sharing this
    point only hit the Copernicus bucket once. Lazy — only instantiated if a
    consuming test is selected (e.g. when running with the integration mark).
    """
    return get_dem(-5.0, -39.0)
