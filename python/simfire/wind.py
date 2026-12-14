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
hour. Bins are ``speed_bin`` wide from ``speed_bin / LOW_SPEED_STEP`` up and a fixed fraction
of the speed below that, where the boundary layer is shallow and the field changes fastest
with speed. Within a bin the combination differs from a direct solve through the bin's
boundary-layer height and the solver's stopping rule (each solve stops at WindNinja's 10%
residual): ``tests/test_wind.py`` holds it to 1-2% of the speed.

WindNinja's sides are flow-through boundaries held at the initial wind, which slows the wind
within a few mesh cells of the edge. :class:`DownscaledWind` pads the DEM by ``pad_cells``
mesh cells of edge-replicated terrain on every side and crops the result, so that slowdown
falls outside the landscape.

Directions are relative to grid north. Turn a true-north direction into the grid frame with
:meth:`simfire.scenario.Scenario.grid_wind_from`; replays do this for every hour
(:func:`simfire.data.weather.apply` rotates before it calls the downscaler).
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from simfire._core import Landscape, TerrainWind

#: Default horizontal mesh spacing (m) for downscaling real landscapes. WindNinja's own
#: "fine" preset aims for 20,000 horizontal cells (about 150 m on a 15 x 30 km frame);
#: 120 m keeps ridges and canyons a few cells wide at a cost of a second or so per solve.
DEFAULT_MESH_RESOLUTION = 120.0

#: Width of the speed bins (m/s) that share a pair of basis solves.
DEFAULT_SPEED_BIN = 0.5

#: Below ``speed_bin / LOW_SPEED_STEP`` (5 m/s by default), bins are this fraction of the
#: speed wide (geometric), so a bin's center is never more than about 5% from its speeds.
LOW_SPEED_STEP = 0.1

#: Mesh cells of edge-replicated terrain added on each side before solving. The fixed side
#: boundaries slow the wind about 4-6 mesh cells deep; the padding takes that outside.
DEFAULT_PAD_CELLS = 8

#: Speed bins whose basis fields are kept (least recently used dropped first). Each bin holds
#: four float32 grids the size of the landscape: 16 MB per bin at 1024 x 1024.
DEFAULT_MAX_BINS = 16

__all__ = [
    "DEFAULT_MAX_BINS",
    "DEFAULT_MESH_RESOLUTION",
    "DEFAULT_PAD_CELLS",
    "DEFAULT_SPEED_BIN",
    "LOW_SPEED_STEP",
    "DownscaledWind",
    "TerrainWind",
]


def _wrap(degrees: np.ndarray) -> np.ndarray:
    """Directions in [0, 360): float32 rounding can carry 359.99999... up to 360.0."""
    degrees[degrees >= 360.0] = 0.0
    return degrees


def _uv(speed: np.ndarray, wind_from: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = np.radians(wind_from.astype(np.float64))
    s = speed.astype(np.float64)
    return -s * np.sin(rad), -s * np.cos(rad)


class DownscaledWind:
    """Terrain wind grids for any uniform wind over one landscape, from cached basis solves.

    ``latitude`` sets the Coriolis parameter (boundary-layer height); ``mesh_resolution`` is
    the solver's horizontal spacing in meters (``None``: the landscape's cells). Call the
    object with a 20-ft speed (m/s) and a from-direction (degrees) to get
    ``(speed, direction)`` float32 grids for ``wind_grid``. ``pad_cells`` mesh cells of
    edge-replicated terrain surround the landscape while solving (0 for none);
    ``max_bins`` bounds the basis cache; ``tolerance`` is the solver's stopping rule.
    """

    def __init__(
        self,
        landscape,
        *,
        latitude: float,
        mesh_resolution: float | None = DEFAULT_MESH_RESOLUTION,
        speed_bin: float = DEFAULT_SPEED_BIN,
        pad_cells: int = DEFAULT_PAD_CELLS,
        max_bins: int = DEFAULT_MAX_BINS,
        tolerance: float = 0.1,
    ) -> None:
        if not (math.isfinite(speed_bin) and speed_bin > 0):
            raise ValueError(f"speed_bin must be positive, got {speed_bin}")
        if int(pad_cells) != pad_cells or pad_cells < 0:
            raise ValueError(f"pad_cells must be a whole number >= 0, got {pad_cells}")
        if int(max_bins) != max_bins or max_bins < 1:
            raise ValueError(f"max_bins must be a whole number >= 1, got {max_bins}")
        cell = landscape.cell_size
        if mesh_resolution is not None:
            mesh_resolution = float(mesh_resolution)
            if not (math.isfinite(mesh_resolution) and mesh_resolution > 0):
                raise ValueError(f"mesh_resolution must be positive, got {mesh_resolution}")
            mesh_resolution = max(mesh_resolution, cell)
        mesh = cell if mesh_resolution is None else mesh_resolution
        # Whole cells covering pad_cells mesh cells; when the mesh is a whole number of cells,
        # the landscape's cells keep the same mesh blocks as without padding.
        self.pad = math.ceil(int(pad_cells) * mesh / cell - 1e-9)
        solve_on = landscape
        if self.pad:
            elev = np.pad(np.asarray(landscape.elevation, np.float32), self.pad, mode="edge")
            solve_on = Landscape(np.zeros(elev.shape, np.uint8), elev, cell)
        self.solver = TerrainWind(
            solve_on, latitude=latitude, mesh_resolution=mesh_resolution, tolerance=tolerance
        )
        self.speed_bin = speed_bin
        self.max_bins = int(max_bins)
        self.shape = landscape.shape
        #: Basis per speed bin, most recently used last: (u, v) per unit eastward input,
        #: (u, v) per unit northward, float32 on the landscape's cells.
        self._basis: OrderedDict[tuple[str, int], tuple[np.ndarray, ...]] = OrderedDict()
        self.solves = 0

    def _crop(self, grid: np.ndarray) -> np.ndarray:
        p = self.pad
        return grid[p:-p, p:-p] if p else grid

    def _bin(self, speed: float) -> tuple[tuple[str, int], float]:
        if speed >= self.speed_bin / LOW_SPEED_STEP:
            k = int(round(speed / self.speed_bin))
            return ("linear", k), k * self.speed_bin
        k = int(round(math.log(speed) / math.log1p(LOW_SPEED_STEP)))
        return ("geometric", k), (1.0 + LOW_SPEED_STEP) ** k

    def direct(self, speed: float, wind_from: float) -> tuple[np.ndarray, np.ndarray]:
        """One solve for exactly this wind, on the same padded mesh, without the basis."""
        s, d = self.solver.solve(speed, wind_from)
        self.solves += 1
        return self._crop(s), self._crop(d)

    def basis(self, speed: float):
        """(uE, vE, uN, vN): the 20-ft (u, v) per m/s of eastward and of northward input wind,
        solved at the center of ``speed``'s bin."""
        if not (math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be finite and positive, got {speed}")
        key, center = self._bin(speed)
        if key in self._basis:
            self._basis.move_to_end(key)
            return self._basis[key]
        ue, ve = _uv(*self.direct(center, 270.0))  # blowing toward the east
        un, vn = _uv(*self.direct(center, 180.0))  # blowing toward the north
        self._basis[key] = tuple((g / center).astype(np.float32) for g in (ue, ve, un, vn))
        if len(self._basis) > self.max_bins:
            self._basis.popitem(last=False)
        return self._basis[key]

    def __call__(self, speed: float, wind_from: float) -> tuple[np.ndarray, np.ndarray]:
        if not (math.isfinite(speed) and speed >= 0 and math.isfinite(wind_from)):
            raise ValueError(f"need a finite speed >= 0 and direction, got {speed}, {wind_from}")
        if speed == 0:
            return (
                np.zeros(self.shape, np.float32),
                _wrap(np.full(self.shape, wind_from % 360.0, np.float32)),
            )
        ue, ve, un, vn = self.basis(speed)
        rad = math.radians(wind_from)
        uin, vin = -speed * math.sin(rad), -speed * math.cos(rad)
        u = uin * ue + vin * un
        v = uin * ve + vin * vn
        spd = np.hypot(u, v).astype(np.float32)
        frm = _wrap((np.degrees(np.arctan2(-u, -v)) % 360.0).astype(np.float32))
        return spd, frm
