"""Constants for the routing module."""

# Approximate radius of the Earth (m). Used to convert WGS84 pixel sizes
# in degrees to areas in square metres. Mean of equatorial and polar
# radii is ~6,371,000 m; for the small-bbox use cases we care about the
# residual error is well below one percent.
EARTH_RADIUS_M: float = 6_371_000.0

# Length of one degree of latitude at the surface, in metres. Constant
# across the globe to first order (latitude lines are circles around the
# polar axis only at the equator; everywhere else they shorten by cos(lat)).
DEG_LAT_M: float = 111_319.5  # = 2 * pi * EARTH_RADIUS_M / 360 * (something close)

# Default event duration for the steady-state peak-discharge conversion.
# 6 hours is the standard NRCS / FEMA "design storm" duration for small
# rural watersheds; users with their own event windows pass `duration_s`
# explicitly.
DEFAULT_EVENT_DURATION_S: float = 6 * 3600.0  # 21,600 s

# Source-attribution string for the AccumulatedRunoffGrid / DischargeGrid
# when produced by these helpers. Future routing schemes
# (unit hydrograph, kinematic wave) will use distinct strings.
ROUTING_METHOD: str = "steady-state-flow-accumulation"
