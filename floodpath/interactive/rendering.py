"""Helpers for converting raster/vector data into leafmap-renderable layers."""

import base64
import io
from typing import Any

import numpy as np
from rasterio.features import shapes as rio_shapes

from floodpath.dem.models import DEM
from floodpath.hydrology.models import Basin, FlowGrid, StreamNetwork

from .constants import (
    HILLSHADE_ALTITUDE_DEG,
    HILLSHADE_AZIMUTH_DEG,
)


def dem_to_image_overlay_args(dem: DEM) -> tuple[str, tuple[tuple[float, float], tuple[float, float]]]:
    """Render a DEM as a grayscale-hillshade base64 PNG for ipyleaflet.ImageOverlay.

    Pure shaded relief — no colormap on top. Keeps the basemap visually
    quiet so coloured overlays (stream network, basin polygon, outlet
    marker) read clearly without competing for attention.

    NaN cells are rendered fully transparent so ocean / nodata regions
    don't paint a gray block over the basemap.

    Args:
        dem: DEM patch produced by `floodpath.dem.get_dem`.

    Returns:
        Tuple `(data_url, bounds)` where `data_url` is a base64 PNG
        `data:` URI and `bounds` is `((min_lat, min_lon), (max_lat, max_lon))`
        in the form ipyleaflet.ImageOverlay expects.
    """
    import matplotlib.colors as mcolors
    from matplotlib import image as mpimg

    elevation = dem.elevation
    valid = ~np.isnan(elevation)
    if not valid.any():
        raise ValueError("DEM contains no valid cells; cannot render hillshade.")

    fill_value = float(elevation[valid].min())
    light = mcolors.LightSource(azdeg=HILLSHADE_AZIMUTH_DEG, altdeg=HILLSHADE_ALTITUDE_DEG)
    intensity = light.hillshade(
        np.where(valid, elevation, fill_value),
        vert_exag=1.0,
    )
    rgba = np.empty(elevation.shape + (4,), dtype=np.float32)
    rgba[..., 0] = intensity
    rgba[..., 1] = intensity
    rgba[..., 2] = intensity
    rgba[..., 3] = valid.astype(np.float32)

    buf = io.BytesIO()
    mpimg.imsave(buf, rgba, format="png")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    bounds = (
        (dem.bbox.min_lat, dem.bbox.min_lon),
        (dem.bbox.max_lat, dem.bbox.max_lon),
    )
    return data_url, bounds


def streams_to_geojson(
    grid: FlowGrid,
    streams: StreamNetwork,
) -> dict[str, Any]:
    """Convert a stream network into GeoJSON LineString features.

    Uses `pyflwdir.FlwdirRaster.streams` to trace centerlines along flow
    direction (one feature per confluence-bounded segment), so the
    geometry is an actual hydrologic centerline rather than a raster
    polygon outline.

    Args:
        grid: FlowGrid backing the stream network.
        streams: StreamNetwork providing the cell-level mask.

    Returns:
        GeoJSON FeatureCollection. Each feature carries the segment's
        Strahler order under `properties.strord`.
    """
    raw = grid.flwdir_raster.streams(mask=streams.mask, strord=streams.order)
    features = [
        {
            "type": "Feature",
            "geometry": feat["geometry"],
            "properties": {"strord": int(feat.get("strord", 1))},
        }
        for feat in raw
    ]
    return {"type": "FeatureCollection", "features": features}


def basin_to_geojson(basin: Basin) -> dict[str, Any]:
    """Convert a basin mask into a single GeoJSON polygon feature collection."""
    features = []
    for geom, _value in rio_shapes(
        basin.mask.astype(np.uint8),
        mask=basin.mask,
        transform=basin.transform,
    ):
        features.append({"type": "Feature", "geometry": geom, "properties": {}})
    return {"type": "FeatureCollection", "features": features}
