"""Terrain-aware wind: downscale a uniform 20-ft wind over a landscape's terrain.

:class:`simfire._core.TerrainWind` is a Rust port of WindNinja's mass-conserving solver
(USFS Missoula Fire Sciences Laboratory, public domain; see ``crates/simfire-core/src/
wind.rs``). Given a domain-average wind, it returns the 20-ft wind speed and direction at
every cell: faster over ridges and exposed slopes, slower in the lee and in valleys, turned
along the terrain. Its output plugs into the engine's ``wind_grid``.

:class:`DownscaledWind` wraps the solver for many winds, such as hourly weather. The
solver's system is linear in the initial wind's (u, v) components apart from the
boundary-layer height, which depends on speed only. So per speed bin it solves twice, for a
west and a south wind at the bin's center speed, and makes any direction and any speed in
the bin from those two fields: about two solves per distinct speed bin instead of one per
hour. The combination is exact for the equations; it differs from a direct solve only
through the solver's stopping rule (each solve stops at WindNinja's 10% residual, which
leaves a field within about 1-2% of the converged one).

Directions are relative to grid north. Turn a true-north direction into the grid frame with
:meth:`simfire.scenario.Scenario.grid_wind_from`; replays do this for every hour
(:func:`simfire.data.weather.apply` rotates before it calls the downscaler).
"""

from __future__ import annotations

import math

import numpy as np

from simfire._core import TerrainWind

#: Default horizontal mesh spacing (m) for downscaling real landscapes. WindNinja's own
#: "fine" preset aims for 20,000 horizontal cells (about 150 m on a 15 x 30 km frame);
#: 120 m keeps ridges and canyons a few cells wide at a cost of a second or so per solve.
DEFAULT_MESH_RESOLUTION = 120.0

#: Width of the speed bins (m/s) that share a pair of basis solves.
DEFAULT_SPEED_BIN = 0.5

__all__ = ["DEFAULT_MESH_RESOLUTION", "DEFAULT_SPEED_BIN", "DownscaledWind", "TerrainWind"]


def _uv(speed: np.ndarray, wind_from: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(wind_from.astype(np.float64))
    s = speed.astype(np.float64)
    return -s * np.sin(rad), -s * np.cos(rad)


class DownscaledWind:
    """Terrain wind grids for any uniform wind over one landscape, from cached basis solves.

    ``latitude`` sets the Coriolis parameter (boundary-layer height); ``mesh_resolution`` is
    the solver's horizontal spacing in meters (``None``: the landscape's cells). Call the
    object with a 20-ft speed (m/s) and a from-direction (degrees) to get
    ``(speed, direction)`` float32 grids for ``wind_grid``.
    """

    def __init__(
        self,
        landscape,
        *,
        latitude: float,
        mesh_resolution: float | None = DEFAULT_MESH_RESOLUTION,
        speed_bin: float = DEFAULT_SPEED_BIN,
    ) -> None:
        if not (math.isfinite(speed_bin) and speed_bin > 0):
            raise ValueError(f"speed_bin must be positive, got {speed_bin}")
        if mesh_resolution is not None:
            mesh_resolution = max(float(mesh_resolution), landscape.cell_size)
        self.solver = TerrainWind(landscape, latitude=latitude, mesh_resolution=mesh_resolution)
        self.speed_bin = speed_bin
        self.shape = landscape.shape
        #: Basis per speed bin: (u, v) per unit eastward input, (u, v) per unit northward.
        self._basis: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self.solves = 0

    def _bin(self, speed: float) -> tuple[int, float]:
        k = max(int(round(speed / self.speed_bin)), 1)
        return k, k * self.speed_bin

    def basis(self, speed: float):
        """(uE, vE, uN, vN): the 20-ft (u, v) per m/s of eastward and of northward input wind,
        solved at the center of ``speed``'s bin."""
        k, center = self._bin(speed)
        if k not in self._basis:
            ue, ve = _uv(*self.solver.solve(center, 270.0))  # blowing toward the east
            un, vn = _uv(*self.solver.solve(center, 180.0))  # blowing toward the north
            self.solves += 2
            self._basis[k] = (ue / center, ve / center, un / center, vn / center)
        return self._basis[k]

    def __call__(self, speed: float, wind_from: float) -> tuple[np.ndarray, np.ndarray]:
        if not (math.isfinite(speed) and speed >= 0 and math.isfinite(wind_from)):
            raise ValueError(f"need a finite speed >= 0 and direction, got {speed}, {wind_from}")
        if speed == 0:
            return (
                np.zeros(self.shape, np.float32),
                np.full(self.shape, wind_from % 360.0, np.float32),
            )
        ue, ve, un, vn = self.basis(speed)
        rad = math.radians(wind_from)
        uin, vin = -speed * math.sin(rad), -speed * math.cos(rad)
        u = uin * ue + vin * un
        v = uin * ve + vin * vn
        spd = np.hypot(u, v).astype(np.float32)
        frm = (np.degrees(np.arctan2(-u, -v)) % 360.0).astype(np.float32)
        return spd, frm
