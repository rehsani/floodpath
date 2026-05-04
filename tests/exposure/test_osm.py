"""Tests for exposure.osm (offline using committed Overpass JSON fixture)."""

import math

import pytest

from floodpath.exposure import get_osm_buildings, parse_overpass_response
from floodpath.exposure.models import BuildingCollection, BuildingFootprint
from floodpath.exposure.osm import _polygon_area_m2


class TestPolygonAreaApproximation:
    def test_unit_square_at_equator(self) -> None:
        # 0.001 deg square at the equator -> ~111.32 m on a side, ~12_392 m^2.
        polygon = [(0.0, 0.0), (0.0, 0.001), (0.001, 0.001), (0.001, 0.0)]
        area = _polygon_area_m2(polygon)
        # Allow 0.5% tolerance for the cos(lat) approximation at the centroid.
        assert area == pytest.approx(12392.5, rel=0.005)

    def test_polygon_at_robit_latitude(self) -> None:
        # 0.001 deg square at lat=11.8: lon shrinks by cos(11.8 deg) ~ 0.9788.
        # Side lengths ~ 111.32 x 108.96; area ~ 12,131 m^2.
        polygon = [
            (11.8, 37.5),
            (11.8, 37.501),
            (11.801, 37.501),
            (11.801, 37.5),
        ]
        area = _polygon_area_m2(polygon)
        expected = 111.32 * (111.32 * math.cos(math.radians(11.8005)))
        assert area == pytest.approx(expected, rel=0.005)

    def test_degenerate_polygon_returns_zero(self) -> None:
        assert _polygon_area_m2([(0.0, 0.0), (0.0, 1.0)]) == 0.0


class TestParseOverpassResponse:
    def test_empty_response(self) -> None:
        collection = parse_overpass_response({"elements": []})
        assert len(collection) == 0

    def test_skips_non_way_elements(self) -> None:
        payload = {
            "elements": [
                {"type": "node", "id": 1, "lat": 0, "lon": 0},
                {"type": "relation", "id": 2, "tags": {"building": "yes"}},
            ]
        }
        collection = parse_overpass_response(payload)
        assert len(collection) == 0

    def test_skips_ways_with_too_few_vertices(self) -> None:
        payload = {
            "elements": [
                {
                    "type": "way",
                    "id": 99,
                    "tags": {"building": "house"},
                    "geometry": [{"lat": 0, "lon": 0}, {"lat": 0, "lon": 1}],
                }
            ]
        }
        collection = parse_overpass_response(payload)
        assert len(collection) == 0


class TestRobitBataOsmFixture:
    """Use the committed Overpass JSON fixture to assert the parser."""

    def test_total_building_count(
        self,
        robit_bata_osm: BuildingCollection,
    ) -> None:
        # Pinned: 35 buildings in the Robit Bata bbox at fixture-generation time.
        assert len(robit_bata_osm) == 35

    def test_total_area_m2(
        self,
        robit_bata_osm: BuildingCollection,
    ) -> None:
        # Pinned to the fixture: ~4,129 m^2 of OSM-mapped building footprints.
        assert robit_bata_osm.total_area_m2() == pytest.approx(4129.2, abs=1.0)

    def test_largest_building_is_place_of_worship(
        self,
        robit_bata_osm: BuildingCollection,
    ) -> None:
        # Pinned: the largest mapped building in the patch is a place of
        # worship at ~599 m^2 (church).
        largest = max(robit_bata_osm.buildings, key=lambda b: b.area_m2)
        assert largest.area_m2 == pytest.approx(598.9, abs=1.0)
        assert largest.tags.get("amenity") == "place_of_worship"

    def test_each_building_has_polygon_and_tags(
        self,
        robit_bata_osm: BuildingCollection,
    ) -> None:
        for b in robit_bata_osm.buildings:
            assert isinstance(b, BuildingFootprint)
            assert len(b.polygon) >= 3
            assert b.area_m2 > 0
            assert "building" in b.tags


@pytest.mark.integration
class TestGetOsmBuildingsIntegration:
    def test_live_query_returns_buildings(self) -> None:
        # Live Overpass query for a tiny well-mapped urban area: central
        # Liechtenstein (Vaduz). Uses a small bbox to keep response size low.
        collection = get_osm_buildings(
            lat=47.141,
            lon=9.521,
            buffer_deg=0.005,
            timeout_seconds=30,
        )
        # Vaduz core has at least a few dozen mapped buildings.
        assert len(collection) > 10
        for b in collection.buildings:
            assert b.area_m2 > 0
            assert "building" in b.tags
