"""Unit helpers. The engine uses SI: meters, minutes, m/s for wind."""

MPS_PER_MPH = 0.44704
MPS_PER_KMH = 1 / 3.6


def mph(speed: float) -> float:
    """Convert miles per hour to m/s."""
    return speed * MPS_PER_MPH


def kmh(speed: float) -> float:
    """Convert km/h to m/s."""
    return speed * MPS_PER_KMH
