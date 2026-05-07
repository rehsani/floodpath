"""Snap an arbitrary point to the nearest downstream stream cell."""

import numpy as np
from rasterio.transform import xy as rio_xy

from .models import FlowGrid, StreamNetwork


def snap_to_stream(
    grid: FlowGrid,
    streams: StreamNetwork,
    point: tuple[float, float],
) -> tuple[tuple[float, float], tuple[int, int]]:
    """Trace flow downstream from a point until it hits the stream network.

    User clicks on a hillshaded DEM almost never land exactly on a stream
    cell. To turn a free-form click into a hydrologically meaningful
    outlet, follow the D8 flow direction from the click cell until the
    first stream cell is reached. Implemented via `pyflwdir`'s `snap`,
    which supports stopping on a boolean mask along the flow path.

    Args:
        grid: FlowGrid produced by `build_flow_grid`.
        streams: StreamNetwork derived from `grid` via `extract_streams`.
        point: `(lat, lon)` of the user-supplied click, decimal degrees.

    Returns:
        Tuple `((lat, lon), (row, col))` for the snapped stream cell.

    Raises:
        ValueError: The click is outside the DEM bbox, OR drains off the
            patch edge without crossing a stream cell. Both surface as
            ValueError so callers can handle them with one branch.
    """
    lat, lon = point
    try:
        idxs, _ = grid.flwdir_raster.snap(
            xy=(np.array([lon]), np.array([lat])),
            mask=streams.mask,
            direction="down",
        )
    except IndexError as e:
        raise ValueError(
            f"Click at (lat={lat}, lon={lon}) is outside the DEM patch. "
            f"Pick a point inside the patch, or rebuild the picker with a "
            f"larger buffer."
        ) from e
    _, n_cols = streams.shape
    flat_idx = int(idxs[0])
    row, col = divmod(flat_idx, n_cols)

    if not bool(streams.mask[row, col]):
        raise ValueError(
            f"Click at (lat={lat}, lon={lon}) drains off the patch edge "
            f"without reaching a stream cell. Try a larger DEM buffer, "
            f"or lower the stream threshold (current: {streams.threshold})."
        )

    lon_snapped, lat_snapped = rio_xy(grid.transform, row, col)
    return (lat_snapped, lon_snapped), (row, col)
