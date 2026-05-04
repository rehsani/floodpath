"""Regenerate the Robit Bata OSM buildings test fixture.

Run this when OSM data for the area is updated and we want the fixture
to follow:

    python tests/fixtures/_generate_robit_bata_osm.py

The fixture is the raw Overpass JSON response (no post-processing) so
tests can exercise both `parse_overpass_response` and `get_osm_buildings`
deterministically.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import urllib.request

from floodpath.dem.utils import bbox_from_point
from floodpath.exposure.constants import OSM_USER_AGENT, OVERPASS_URL
from floodpath.exposure.osm import _build_overpass_query

FIXTURE_PATH: Path = Path(__file__).resolve().parent / "robit_bata_osm.json"
FIXTURE_LAT: float = 11.805
FIXTURE_LON: float = 37.5625
FIXTURE_BUFFER_DEG: float = 0.0375


def regenerate() -> None:
    """Hit Overpass for the Robit Bata bbox and save the raw JSON to disk."""
    bbox = bbox_from_point(FIXTURE_LAT, FIXTURE_LON, FIXTURE_BUFFER_DEG)
    query = _build_overpass_query(bbox=bbox, timeout_seconds=60)
    request = urllib.request.Request(
        OVERPASS_URL,
        data=query.encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "text/plain; charset=utf-8",
            "User-Agent": OSM_USER_AGENT,
        },
    )
    with urllib.request.urlopen(request, timeout=70) as response:
        payload = json.loads(response.read())

    FIXTURE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))
    n = len(payload.get("elements", []))
    size_kb = FIXTURE_PATH.stat().st_size / 1024
    print(f"Wrote {FIXTURE_PATH}  elements={n}  size={size_kb:.1f} KB")


if __name__ == "__main__":
    regenerate()
