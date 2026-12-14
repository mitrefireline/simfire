# Ports the public interface of MITRE SimFire v2 (Apache-2.0), Copyright 2023 The MITRE
# Corporation, Approved for Public Release; Distribution Unlimited; Public Release Case
# Number 22-3261. Source: https://github.com/mitrefireline/simfire (this repository's `main`
# branch, commit 04905b1). Copied from v2: the `BurnStatus` and `GameStatus` enum names and
# values (simfire/enums.py), the attribute bounds (`FuelConstants`, `ElevationConstants`,
# `WindConstants`), the `FireSimulation` and `Config` method names, signatures and return
# shapes (simfire/sim/simulation.py, simfire/utils/config.py), `str_to_minutes`
# (simfire/utils/units.py), the Gaussian elevation formula
# (simfire/world/elevation_functions.py), the random fire start draw (Config._load_fire), the
# CONUS extent `_CONUS` (Config._check_lat_long), the non-burnable fuel placeholders
# (simfire/world/presets.py), the `Fuel` fields (simfire/world/parameters.py) and the
# `LandFireLatLongBox.points` layout (simfire/utils/layers.py). Docstrings are adapted from
# v2's. Modified by the SimFire v3 contributors, 2026: everything runs on the v3 engine
# instead of v2's Python/pygame implementation.
"""Run SimFire v2 scripts on the v3 engine: ``FireSimulation`` and ``Config`` with v2's API.

>>> from simfire.compat.v2 import Config, FireSimulation, BurnStatus
>>> config = Config("configs/functional_config.yml")            # doctest: +SKIP
>>> sim = FireSimulation(config)                                 # doctest: +SKIP
>>> sim.update_mitigation([(20, 20, BurnStatus.FIRELINE)])       # doctest: +SKIP
>>> fire_map, active = sim.run("1h")                             # doctest: +SKIP

This is a thin translation layer. It reads v2 YAML configs (or dicts), translates the keys v3
can honor, and refuses the rest with an error that names the key and the v3 alternative. The
methods keep v2's names, arguments and return shapes; v2 scripts and harnesses that only use
that interface should run unchanged. Behaviour ported from v2: the ``BurnStatus`` codes in
``fire_map``, ``run(time)`` counting updates or parsing time strings, the attribute names and
their units, the seed and layer-type dictionaries, and the action dictionary.

**It does not reproduce v2's numbers, and is not meant to.** v3's engine replaces v2's physics
simplifications (``docs/design.md`` §1.3): east-west distances on real data, diagonal spread
about 41% too fast, last-write-wins spread accumulation, burnout counted in frames, and lines
as binary barriers. v3 uses every fuel size class, applies a wind adjustment factor and
matches BehavePlus case by case (v2 was not scored on the historical fire set). The same
config therefore gives a different fire. Unit
reinterpretations to know about:

* ``wind.simple.speed`` (mph) is read as the 20-ft wind, as fire weather reports it. v2 used
  the number directly as midflame wind, so the same number spreads fire more slowly in v3.
* ``wind.simple.direction`` is v2's: degrees clockwise from north that the wind blows
  *toward*. v3's ``wind_from`` is the meteorological direction it blows *from*; the layer
  converts (``wind_from = direction + 180``).
* ``area.pixel_scale`` is feet per cell (v2's unit); v3 cells are meters (× 0.3048).
* ``environment.moisture`` is the 1-h dead fuel moisture fraction; the 10-h and 100-h classes
  get +1 and +2 percentage points and live fuels v3's defaults.
* Elevations from ``functional`` terrain are in feet, as in v2.

Mitigations: ``FIRELINE``, ``SCRATCHLINE`` and ``WETLINE`` map to v3's dozer line, hand line
and wet line (:data:`DEFAULT_TREATMENTS`; pass ``treatments=`` to change it). v2 ranked them
by how much they cut spread (980, 490 and 245 ft/min); v3's lines have widths and hold
unless flames are long enough to breach them, so the widest line stands in for v2's
strongest. With ``mitigation.ros_attenuation: false`` (v2: lines stop all spread) lines never
breach and wet lines stop spread; with ``true`` v3's line physics applies.

The v3 simulation behind a :class:`FireSimulation` is ``sim.native`` (a
:class:`simfire.Simulation`) for anything the v2 interface can't express.
"""

from __future__ import annotations

import copy
import math
import re
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, IntEnum, auto
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from simfire._core import Landscape, Moisture, Simulation, fuel_models
from simfire.units import MPS_PER_MPH, mph

__all__ = [
    "DEFAULT_TREATMENTS",
    "BurnStatus",
    "Config",
    "ConfigError",
    "ElevationConstants",
    "FireSimulation",
    "FuelConstants",
    "GameStatus",
    "UnsupportedV2Feature",
    "V2CompatWarning",
    "WindConstants",
    "str_to_minutes",
]

FT_PER_M = 1 / 0.3048
FTPM_PER_MPH = 88.0  # v2's mph_to_ftpm
M_PER_DEG_LAT = 111_320.0
#: v2's CONUS extent for operational data (Config._check_lat_long): west, east, north, south.
_CONUS = (-127.9878, -65.2544, 51.6497, 22.7654)
#: SAV ratios of the 10-h and 100-h classes (ft^2/ft^3), fixed by the fuel model standard.
_SAV_10H, _SAV_100H = 109.0, 30.0


# ---- v2 enums and constants (copied from simfire/enums.py) ---------------------------------


class BurnStatus(IntEnum):
    """The status of each pixel in a ``fire_map`` (values as in v2).

    Current statuses are:
        - UNBURNED
        - BURNING
        - BURNED
        - FIRELINE
        - SCRATCHLINE
        - WETLINE
    """

    UNBURNED = 0
    BURNING = auto()
    BURNED = auto()
    FIRELINE = auto()
    SCRATCHLINE = auto()
    WETLINE = auto()


class GameStatus(Enum):
    """The statuses the simulation can be in: QUIT or RUNNING (as in v2)."""

    QUIT = auto()
    RUNNING = auto()


@dataclass(frozen=True)
class FuelConstants:
    """v2's bounds for the fuel attributes: ``w_0`` (lb/ft^2), ``delta`` (ft), ``M_x``
    (fraction) and ``sigma`` (ft^2/ft^3)."""

    W_0_MIN: float = 0.0
    W_0_MAX: float = 1.0
    DELTA_MIN: float = 0.2
    DELTA_MAX: float = 6.0
    M_X_MIN: float = 0.12
    M_X_MAX: float = 1.0
    SIGMA_MIN: int = 1
    SIGMA_MAX: int = 3500


@dataclass(frozen=True)
class ElevationConstants:
    """v2's elevation bounds (ft): Death Valley to the California treeline."""

    MIN_ELEVATION: int = -282
    MAX_ELEVATION: int = 11_000
    MEAN_ELEVATION: int = 2_500


@dataclass(frozen=True)
class WindConstants:
    """v2's wind speed bounds (mph)."""

    MIN_SPEED: int = 0
    MAX_SPEED: int = 250


#: v2 mitigation code -> v3 treatment (``Simulation.apply_treatment`` kind).
DEFAULT_TREATMENTS: dict[BurnStatus, str] = {
    BurnStatus.FIRELINE: "dozer",
    BurnStatus.SCRATCHLINE: "handline",
    BurnStatus.WETLINE: "wetline",
}


# ---- errors ---------------------------------------------------------------------------------


class ConfigError(Exception):
    """A v2 config that can't be read (v2's exception class of the same name)."""


class UnsupportedV2Feature(ConfigError, NotImplementedError):
    """A v2 config key or method v3 does not implement. The message names the v3 alternative.

    Catch it as :class:`ConfigError` (config keys) or :class:`NotImplementedError` (methods).
    """

    def __init__(self, what: str, alternative: str):
        self.what = what
        self.alternative = alternative
        super().__init__(f"{what} is not supported on SimFire v3. Instead: {alternative}")


class V2CompatWarning(UserWarning):
    """A v2 setting the layer honors only approximately, or a v2 call it can't fully honor."""


# ---- time strings (copied from simfire/utils/units.py) -------------------------------------

_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


def str_to_minutes(string: str) -> int:
    """Convert any string representation of time (``'1d 2h 3m'``) into a number of minutes.

    Accepts e.g. ``2d``, ``2days``, ``24h``, ``1d 23h 60m``; a bare number is minutes.
    """
    return int(
        round(
            timedelta(
                **{
                    _UNITS.get(m.group("unit").lower(), "minutes"): float(m.group("val"))
                    for m in re.finditer(
                        r"(?P<val>\d+(\.\d+)?)(?P<unit>[smhdw]?)", string, flags=re.I
                    )
                }
            ).total_seconds()
            / 60
        )
    )


# ---- config ---------------------------------------------------------------------------------


@dataclass
class AreaConfig:
    screen_size: tuple[int, int]  # (rows, columns), as in v2
    #: Feet per cell, as in v2. For operational data v2 set int(resolution / 0.3048), and so
    #: does this layer; the engine uses ``cell_size``.
    pixel_scale: float
    cell_size: float  # meters per cell, v3's unit


@dataclass
class DisplayConfig:
    """v2's display settings (pygame sprite sizes). No effect in v3: there is no window."""

    fire_size: int | None = None
    control_line_size: int | None = None
    agent_size: int | None = None
    rescale_factor: int | None = None
    rescale_size: int | None = None


@dataclass
class SimulationConfig:
    update_rate: float  # minutes per update
    runtime: float  # minutes
    headless: bool
    record: bool
    sf_home: Path


@dataclass
class MitigationConfig:
    ros_attenuation: bool


@dataclass
class OperationalConfig:
    seed: int | None
    latitude: float  # top-left corner
    longitude: float
    height: float  # m
    width: float  # m
    resolution: float  # m
    year: int


@dataclass
class FunctionalConfig:
    """A functional layer's name and keyword arguments (as in v2)."""

    name: str
    kwargs: dict[str, Any]


@dataclass
class TerrainConfig:
    topography_type: str
    fuel_type: str
    topography_function: FunctionalConfig | None = None
    fuel_function: FunctionalConfig | None = None


@dataclass
class FireConfig:
    fire_initial_position: tuple[int, int]  # (x=column, y=row)
    diagonal_spread: bool
    max_fire_duration: int | None
    seed: int | None = None


@dataclass
class EnvironmentConfig:
    moisture: float


@dataclass
class WindConfig:
    speed: np.ndarray  # ft/min per cell, as v2 stored it
    direction: np.ndarray  # degrees clockwise from north the wind blows toward
    speed_function: FunctionalConfig | None = None
    direction_function: FunctionalConfig | None = None


@dataclass
class LandFireLatLongBox:
    """The parts of v2's ``LandFireLatLongBox`` that callers read, for operational configs.

    ``points`` is ((top-left lat, lon), (bottom-right lat, lon)) as in v2, ``height`` and
    ``width`` in meters, ``fuel`` the loaded fuel model numbers (v3 fetches Scott & Burgan
    FBFM40; v2 fetched FBFM13) and ``topography`` the elevation in meters, as v2 held them.
    v3 additions: ``center`` (lat, lon) and ``bbox`` (west, south, east, north).
    """

    points: tuple[tuple[float, float], tuple[float, float]]
    year: int
    height: float
    width: float
    fuel: np.ndarray
    topography: np.ndarray

    @property
    def center(self) -> tuple[float, float]:
        (n, w), (s, e) = self.points
        return ((n + s) / 2, (w + e) / 2)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        (n, w), (s, e) = self.points
        return (w, s, e, n)


@dataclass(frozen=True)
class Fuel:
    """v2's per-cell fuel: ``w_0`` (lb/ft^2), ``delta`` (ft), ``M_x``, ``sigma`` (ft^2/ft^3),
    derived from the cell's fuel model (see ``FireSimulation.get_attribute_data``)."""

    w_0: float
    delta: float
    M_x: float
    sigma: int  # rounded, as get_attribute_data reports it


class Terrain:
    """The parts of v2's ``Terrain`` that callers read: ``fuels`` (an object array of
    :class:`Fuel`, as in v2), ``elevations`` (feet) and ``screen_size``. v3 addition:
    ``fuel_models`` (the fuel model number per cell, which is what the engine uses)."""

    def __init__(self, landscape: Landscape, tables: dict[str, np.ndarray]) -> None:
        self.screen_size = landscape.shape
        self.fuel_models = landscape.fuel.copy()
        self.elevations = landscape.elevation.astype(np.float64) * FT_PER_M
        self._tables = tables

    @cached_property
    def fuels(self) -> np.ndarray:
        t = self._tables
        lut = np.empty(256, dtype=object)
        lut[:] = [
            Fuel(
                float(t["w_0"][n]),
                float(t["delta"][n]),
                float(t["M_x"][n]),
                int(np.rint(t["sigma"][n])),
            )
            for n in range(256)
        ]
        return lut[self.fuel_models]


@dataclass
class LandfireRequest:
    """The LANDFIRE request an ``operational`` config translates to."""

    bbox: tuple[float, float, float, float]  # west, south, east, north (WGS84)
    layers: tuple[str, ...]
    cache_path: Path  # where the cached GeoTIFF is (or would be)

    @property
    def cached(self) -> bool:
        return self.cache_path.exists()


_SECTIONS = {
    "area",
    "display",
    "simulation",
    "mitigation",
    "operational",
    "historical",
    "terrain",
    "fire",
    "environment",
    "wind",
}
_REQUIRED = ("area", "simulation", "terrain", "fire", "environment", "wind")
_DISPLAY_KEYS = {"fire_size", "control_line_size", "agent_size", "rescale_factor", "rescale_size"}
_SIMULATION_KEYS = {
    "update_rate",
    "runtime",
    "headless",
    "draw_spread_graph",
    "record",
    "save_data",
    "data_type",
    "sf_home",
}
_OPERATIONAL_KEYS = {"seed", "latitude", "longitude", "height", "width", "resolution", "year"}
_PERLIN_KEYS = {"octaves", "persistence", "lacunarity", "seed", "range_min", "range_max"}
_GAUSSIAN_KEYS = {"amplitude", "mu_x", "mu_y", "sigma_x", "sigma_y"}

_LINE_CODES = (BurnStatus.FIRELINE, BurnStatus.SCRATCHLINE, BurnStatus.WETLINE)
_WIND_OPTIONS = ("wind_speed", "wind_from", "wind_grid")

_HISTORICAL_ALT = (
    "replay a historical fire with `simfire replay --fire NAME` (WFIGS perimeters, LANDFIRE "
    "fuels and hourly weather), or BurnMD with `simfire replay --burnmd STATE/YEAR/NAME "
    "--perimeters burnmd` (docs/guide/replay.md)"
)
_WIND_ALT = (
    "use wind.function: simple for a uniform wind; for terrain-aware wind, call the "
    "DownscaledWind from Scenario.terrain_wind() (a WindNinja port) with a speed and direction "
    "to get a (speed_mps, from_deg) grid, and pass it as "
    "Config(..., engine_options={'wind_grid': grid}); any per-cell field works the same way"
)


def _keys(section: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(
            f"unknown v2 config key(s) {', '.join(f'{where}.{k}' for k in unknown)}; "
            f"known keys here: {', '.join(sorted(allowed))}"
        )


def _section(data: Mapping[str, Any], name: str, where: str) -> dict[str, Any]:
    try:
        value = data[name]
    except (KeyError, TypeError):
        raise ConfigError(f"v2 config is missing {where}{name}") from None
    if not isinstance(value, Mapping):
        raise ConfigError(f"v2 config {where}{name} must be a mapping, got {value!r}")
    return dict(value)


def _parse_position(value: Any, where: str) -> tuple[int, int]:
    if isinstance(value, str):
        value = value.strip().strip("()[]").split(",")
    try:
        x, y = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ConfigError(f"{where} must be an (x, y) pair, got {value!r}") from None
    return x, y


class Config:
    """A SimFire v2 config, read from a YAML file or a dict, translated for the v3 engine.

    Arguments (v2's): ``path`` to a YAML file, or ``config_dict``; exactly one.
    ``cfd_precompute`` must stay False (v2's CFD wind is not ported).

    v3 additions, keyword-only:

    * ``allow_network``: let ``operational`` terrain download from LANDFIRE when it isn't
      cached (off by default; needs ``SIMFIRE_LANDFIRE_EMAIL``). Cached data never needs it.
    * ``cache_dir``: LANDFIRE cache directory (default: v3's, ``~/.cache/simfire/landfire``).
    * ``engine_options``: extra keyword arguments for :class:`simfire.Simulation` (e.g.
      ``spotting=False``, ``crown_fire=False``, ``wind_grid=...``); they override the
      translated values. ``seed`` here sets the spotting seed (``get_seeds()["spotting"]``).

    Raises :class:`ConfigError` for malformed configs and :class:`UnsupportedV2Feature` for
    keys v3 can't honor. Settings it honors only approximately are listed in ``notes`` and
    reported once as a :class:`V2CompatWarning`.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        config_dict: Mapping[str, Any] | None = None,
        cfd_precompute: bool = False,
        *,
        allow_network: bool = False,
        cache_dir: str | Path | None = None,
        engine_options: Mapping[str, Any] | None = None,
    ) -> None:
        if (path is None) == (config_dict is None):
            raise ValueError("Either a path or a config dictionary must be specified.")
        if cfd_precompute:
            raise UnsupportedV2Feature("Config(cfd_precompute=True) (v2's CFD wind)", _WIND_ALT)
        self.path = Path(path) if path is not None else None
        self.yaml_data: dict[str, Any] = (
            self._load_yaml(self.path)
            if self.path is not None
            else copy.deepcopy(dict(config_dict))  # type: ignore[arg-type]
        )
        self.allow_network = allow_network
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        options = dict(engine_options or {})
        self.spotting_seed = int(options.pop("seed", 0))
        self.engine_options = options
        self.notes: list[str] = []
        self._parse()
        if self.notes:
            warnings.warn(
                "v2 config translated approximately: " + "; ".join(self.notes),
                V2CompatWarning,
                stacklevel=2,
            )

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ImportError("reading v2 YAML configs needs: pip install 'simfire[compat]'") from e
        try:
            with open(path) as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise ConfigError(f"Error opening YAML file at {path}. Does it exist?") from None
        except yaml.YAMLError as e:
            raise ConfigError(f"Error parsing YAML file at {path}: {e}") from None
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: a v2 config is a mapping of sections")
        return data

    # ---- parsing ------------------------------------------------------------------------

    def _parse(self) -> None:
        data = self.yaml_data
        if not isinstance(data, Mapping):
            raise ConfigError("a v2 config is a mapping of sections")
        _keys(data, _SECTIONS, "config")
        for name in _REQUIRED:
            _section(data, name, "")
        notes: list[str] = []

        area = _section(data, "area", "")
        _keys(area, {"screen_size", "pixel_scale"}, "area")
        try:
            rows, cols = (int(v) for v in area["screen_size"])
            pixel_scale = float(area["pixel_scale"])
        except (KeyError, TypeError, ValueError):
            raise ConfigError("area needs screen_size: [rows, columns] and pixel_scale") from None
        if rows < 1 or cols < 1 or not pixel_scale > 0:
            raise ConfigError(f"area: bad screen_size {area['screen_size']} or pixel_scale")
        self.area = AreaConfig((rows, cols), pixel_scale, pixel_scale / FT_PER_M)

        # Display settings only size pygame sprites; there is no window in v3.
        _keys(data.get("display") or {}, _DISPLAY_KEYS, "display")
        self.display = DisplayConfig(**(data.get("display") or {}))

        sim = _section(data, "simulation", "")
        _keys(sim, _SIMULATION_KEYS, "simulation")
        if sim.get("draw_spread_graph"):
            raise UnsupportedV2Feature(
                "simulation.draw_spread_graph: true (v2's spread graph)",
                "map arrival times instead: FireSimulation.native.arrival (minutes per cell) "
                "or `simfire run --out-dir` (arrival-time GeoTIFF and GeoJSON perimeters)",
            )
        if sim.get("save_data"):
            raise UnsupportedV2Feature(
                "simulation.save_data: true (v2's per-step npy/h5/jsonl writer)",
                "save what you need from run()'s fire_map yourself, or write GIS outputs with "
                "simfire.outputs.write_outputs(...) / `simfire run --out-dir DIR`",
            )
        if str(sim.get("data_type", "npy")).lower() not in ("npy", "h5", "json", "jsonl"):
            raise ConfigError(f"simulation.data_type {sim.get('data_type')!r} is not valid")
        try:
            update_rate = float(sim["update_rate"])
            runtime_raw = sim["runtime"]
        except (KeyError, TypeError, ValueError):
            raise ConfigError("simulation needs update_rate (minutes) and runtime") from None
        runtime = (
            str_to_minutes(runtime_raw) if isinstance(runtime_raw, str) else float(runtime_raw)
        )
        if not update_rate > 0 or not runtime > 0:
            raise ConfigError("simulation.update_rate and simulation.runtime must be positive")
        self.simulation = SimulationConfig(
            update_rate=update_rate,
            runtime=runtime,
            headless=bool(sim.get("headless", True)),
            record=bool(sim.get("record", False)),
            sf_home=Path(sim.get("sf_home", "~/.simfire")),
        )

        mit = dict(data.get("mitigation") or {"ros_attenuation": True})
        _keys(mit, {"ros_attenuation"}, "mitigation")
        self.mitigation = MitigationConfig(bool(mit.get("ros_attenuation", True)))

        terrain = _section(data, "terrain", "")
        _keys(terrain, {"topography", "fuel", "burn_probability"}, "terrain")
        topo = _section(terrain, "topography", "terrain.")
        fuel = _section(terrain, "fuel", "terrain.")
        _keys(topo, {"type", "functional"}, "terrain.topography")
        # v2 parses burn_probability blocks but never builds the layer, so they had no effect.
        _keys(fuel, {"type", "functional", "burn_probability"}, "terrain.fuel")
        topo_type, fuel_type = topo.get("type"), fuel.get("type")
        for where, kind in (
            ("terrain.topography.type", topo_type),
            ("terrain.fuel.type", fuel_type),
        ):
            if kind == "historical":
                raise UnsupportedV2Feature(f"{where}: historical (BurnMD layers)", _HISTORICAL_ALT)
            if kind not in ("functional", "operational"):
                raise ConfigError(f"{where} {kind!r} is not supported (functional, operational)")
        topo_fn = self._topography_function(topo) if topo_type == "functional" else None
        fuel_fn = self._fuel_function(fuel) if fuel_type == "functional" else None
        if topo_fn and topo_fn.name == "perlin":
            notes.append(
                "terrain.topography.functional.perlin uses v3's procedural terrain "
                f"(seed {topo_fn.kwargs['seed']}) rescaled to range_min..range_max ft; v2's "
                "octaves/persistence/lacunarity noise is not reproduced"
            )
        if fuel_fn:
            notes.append(
                "terrain.fuel.functional.chaparral is Anderson fuel model 4 (chaparral) in every "
                "cell; v2 drew random fuel parameters from its seed, so the seed has no effect"
            )
        self.terrain = TerrainConfig(topo_type, fuel_type, topo_fn, fuel_fn)

        # Refusals that don't depend on the data come before any (possibly slow) data load.
        fire = _section(data, "fire", "")
        _keys(fire, {"fire_initial_position", "max_fire_duration", "diagonal_spread"}, "fire")
        if "diagonal_spread" in fire and not fire["diagonal_spread"]:
            raise UnsupportedV2Feature(
                "fire.diagonal_spread: false (4-neighbour spread)",
                "nothing equivalent: v3 spreads in every direction on a multi-ring stencil "
                "without v2's diagonal speed error; leave diagonal_spread true",
            )
        start = fire.get("fire_initial_position")
        if isinstance(start, Mapping) and start.get("type") == "historical":
            raise UnsupportedV2Feature(
                "fire.fire_initial_position.type: historical", _HISTORICAL_ALT
            )
        if "max_fire_duration" in fire:
            notes.append(
                "fire.max_fire_duration is ignored: v3 burns each cell for its fuel's residence "
                "time, not a number of frames"
            )
        wind = _section(data, "wind", "")
        _keys(wind, {"function", "simple", "cfd", "perlin"}, "wind")
        if wind.get("function") in ("perlin", "cfd"):
            name = wind["function"]
            raise UnsupportedV2Feature(f"wind.function: {name} (v2's {name} wind)", _WIND_ALT)
        env = _section(data, "environment", "")
        _keys(env, {"moisture"}, "environment")
        try:
            moisture = float(env["moisture"])
        except (KeyError, TypeError, ValueError):
            raise ConfigError("environment needs moisture (dead fuel moisture fraction)") from None
        if not 0 < moisture < 1:
            raise ConfigError(f"environment.moisture {moisture} must be a fraction in (0, 1)")
        self.environment = EnvironmentConfig(moisture)

        uses_operational = "operational" in (topo_type, fuel_type)
        self.operational = (
            self._operational(_section(data, "operational", "")) if uses_operational else None
        )

        # The landscape fixes the grid (operational data overrides screen_size, as in v2).
        self.landscape = self._build_landscape()
        rows, cols = self.landscape.shape
        self.landfire_lat_long_box: LandFireLatLongBox | None = None
        if uses_operational:
            op = self.operational
            if op is None or self._op_land is None:
                raise RuntimeError("operational config without its landscape")
            self.area = AreaConfig(
                (rows, cols), int(op.resolution / 0.3048), self.landscape.cell_size
            )
            w, s, e, n = self.landfire_request().bbox
            self.landfire_lat_long_box = LandFireLatLongBox(
                ((n, w), (s, e)),
                op.year,
                op.height,
                op.width,
                self._op_land.fuel,
                self._op_land.elevation,
            )
        # v2 kept a placeholder LatLongBox here; callers (SimHarness) read its center for
        # operational configs, so it is the same box, or None without operational data.
        self.lat_long_box = self.landfire_lat_long_box
        self.fire = self._fire(fire)
        self.wind = self._wind(wind)

        if "historical" in data and not isinstance(data["historical"], Mapping | None):
            raise ConfigError("historical must be a mapping")
        self.notes = notes

    def _topography_function(self, topo: dict[str, Any]) -> FunctionalConfig:
        functional = _section(topo, "functional", "terrain.topography.")
        name = functional.get("function")
        kwargs = dict(functional.get(name) or {})
        where = f"terrain.topography.functional.{name}"
        if name == "perlin":
            _keys(kwargs, _PERLIN_KEYS, where)
            if not {"seed", "range_min", "range_max"} <= set(kwargs):
                raise ConfigError(f"{where} needs seed, range_min and range_max")
            if float(kwargs["range_min"]) >= float(kwargs["range_max"]):
                raise ConfigError(
                    f"range_min={kwargs['range_min']} must be less than "
                    f"range_max={kwargs['range_max']}"
                )
        elif name == "gaussian":
            _keys(kwargs, _GAUSSIAN_KEYS, where)
            if set(kwargs) != _GAUSSIAN_KEYS:
                raise ConfigError(f"{where} needs {', '.join(sorted(_GAUSSIAN_KEYS))}")
        elif name == "flat":
            kwargs = {}
        else:
            raise ConfigError(f"The specified topography function ({name}) is not valid.")
        return FunctionalConfig(name, kwargs)

    def _fuel_function(self, fuel: dict[str, Any]) -> FunctionalConfig:
        functional = _section(fuel, "functional", "terrain.fuel.")
        name = functional.get("function")
        if name != "chaparral":
            raise ConfigError(f"The specified fuel function ({name}) is not valid.")
        kwargs = dict(functional.get(name) or {})
        _keys(kwargs, {"seed"}, "terrain.fuel.functional.chaparral")
        return FunctionalConfig(name, kwargs)

    def _operational(self, op: dict[str, Any]) -> OperationalConfig:
        _keys(op, _OPERATIONAL_KEYS, "operational")
        if op.get("seed") is not None:
            raise UnsupportedV2Feature(
                "operational.seed (a random CONUS location)",
                "set operational.latitude/longitude, or pick a bounding box and fetch it with "
                "`simfire fetch --bbox W S E N` / Scenario.from_landfire(...)",
            )
        try:
            cfg = OperationalConfig(
                seed=None,
                latitude=float(op["latitude"]),
                longitude=float(op["longitude"]),
                height=float(op["height"]),
                width=float(op["width"]),
                resolution=float(op["resolution"]),
                year=int(op["year"]),
            )
        except (KeyError, TypeError, ValueError):
            raise ConfigError(
                f"operational needs {', '.join(sorted(_OPERATIONAL_KEYS - {'seed'}))}"
            ) from None
        if cfg.resolution != 30:
            raise UnsupportedV2Feature(
                f"operational.resolution: {op['resolution']} (LANDFIRE serves 30 m)",
                "use resolution: 30",
            )
        return cfg

    def landfire_request(self) -> LandfireRequest:
        """The LANDFIRE bounding box and layers an ``operational`` config asks for.

        v2 read ``latitude``/``longitude`` as the top-left corner and ``height``/``width`` in
        meters. Unlike v2 (which assumed 30 m per 1/3600 degree in both directions) the east
        edge accounts for the latitude. ``year`` picks the newest LANDFIRE fuel version up to
        that year (v2 offered 2019, 2020 and 2022, which LFPS no longer serves).
        """
        from simfire.data import landfire

        op = self.operational
        if op is None:
            raise ConfigError("no terrain layer is operational")
        north, west = op.latitude, op.longitude
        south = north - op.height / M_PER_DEG_LAT
        east = west + op.width / (M_PER_DEG_LAT * math.cos(math.radians(north)))
        conus_w, conus_e, conus_n, conus_s = _CONUS
        if not (conus_w < west and east < conus_e and south > conus_s and north < conus_n):
            raise ConfigError(
                f"Lat/Long box is not valid. Data does not exist within the bounding box "
                f"(west {west}, south {south:.4f}, east {east:.4f}, north {north}): LANDFIRE "
                "covers CONUS only, and longitudes west of Greenwich are negative"
            )
        try:
            layers = landfire.prefire_layers(op.year + 1)
        except ValueError:
            raise ConfigError(
                f"operational.year {op.year}: the oldest LANDFIRE version LFPS serves is "
                f"{min(landfire.FUEL_VERSIONS)}"
            ) from None
        bbox = (west, south, east, north)
        cache = self.cache_dir or landfire.default_cache_dir()
        return LandfireRequest(
            bbox, layers, cache / landfire.cache_key(bbox, layers) / "landfire.tif"
        )

    def _operational_scenario(self):
        from simfire.scenario import Scenario

        req = self.landfire_request()
        if req.cached:
            return Scenario.from_geotiff(req.cache_path, name="v2-operational")
        if not self.allow_network:
            w, s, e, n = req.bbox
            raise ConfigError(
                "operational terrain needs LANDFIRE data that is not cached: bbox "
                f"(west, south, east, north) = ({w:.6f}, {s:.6f}, {e:.6f}, {n:.6f}), layers "
                f"{', '.join(req.layers)}. Pass Config(..., allow_network=True) to download it "
                "once (needs SIMFIRE_LANDFIRE_EMAIL), or use functional terrain"
            )
        return Scenario.from_landfire(
            req.bbox, name="v2-operational", layers=req.layers, cache_dir=self.cache_dir
        )

    def _functional_elevation_ft(self, rows: int, cols: int, cell_size: float) -> np.ndarray:
        fn = self.terrain.topography_function
        if fn is None:
            raise RuntimeError("functional terrain without a topography_function")
        if fn.name == "flat":
            return np.zeros((rows, cols))
        if fn.name == "gaussian":
            k = {key: float(v) for key, v in fn.kwargs.items()}
            y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
            exp_term = (x - k["mu_x"]) ** 2 / (4 * k["sigma_x"] ** 2) + (y - k["mu_y"]) ** 2 / (
                4 * k["sigma_y"] ** 2
            )
            return k["amplitude"] * np.exp(-exp_term)
        # perlin: v3's procedural terrain for the shape, scaled to v2's range.
        lo, hi = float(fn.kwargs["range_min"]), float(fn.kwargs["range_max"])
        proc = Landscape.procedural(
            cols, rows, cell_size=cell_size, seed=int(fn.kwargs["seed"]), road=False
        )
        z = proc.elevation.astype(np.float64)
        span = z.max() - z.min()
        unit = (z - z.min()) / span if span > 0 else np.zeros_like(z)
        return lo + unit * (hi - lo)

    def _build_landscape(self) -> Landscape:
        scn = None
        if self.terrain.topography_type == "operational" or self.terrain.fuel_type == "operational":
            scn = self._operational_scenario()
        self._op_land = scn.landscape if scn is not None else None
        if scn is not None:
            land = scn.landscape
            rows, cols = land.shape
            cell_size = land.cell_size
        else:
            rows, cols = self.area.screen_size
            cell_size = self.area.cell_size
        if self.terrain.topography_type == "operational":
            elevation = land.elevation
        else:
            elevation = (self._functional_elevation_ft(rows, cols, cell_size) / FT_PER_M).astype(
                np.float32
            )
        if self.terrain.fuel_type == "operational":
            fuel = land.fuel
            canopy = [
                land.canopy_cover,
                land.canopy_height,
                land.canopy_base_height,
                land.canopy_bulk_density,
            ]
        else:
            fuel = np.full((rows, cols), 4, np.uint8)  # Anderson 4, chaparral
            canopy = []
        return Landscape(fuel, np.ascontiguousarray(elevation, np.float32), cell_size, *canopy)

    def _fire(self, fire: dict[str, Any]) -> FireConfig:
        pos = fire.get("fire_initial_position")
        rows, cols = self.area.screen_size
        duration = fire.get("max_fire_duration")
        duration = int(duration) if duration is not None else None
        diagonal = bool(fire.get("diagonal_spread", True))
        if isinstance(pos, Mapping):
            kind = pos.get("type")
            _keys(pos, {"type", "static", "random"}, "fire.fire_initial_position")
            if kind == "static":
                xy = _parse_position(
                    (pos.get("static") or {}).get("position"),
                    "fire.fire_initial_position.static.position",
                )
                seed = None
            elif kind == "random":
                seed = (pos.get("random") or {}).get("seed")
                rng = np.random.default_rng(seed)  # v2's draw, column first
                xy = (int(rng.integers(cols)), int(rng.integers(rows)))
            elif kind == "historical":
                raise UnsupportedV2Feature(
                    "fire.fire_initial_position.type: historical", _HISTORICAL_ALT
                )
            else:
                raise ConfigError(
                    f"The specified fire initial position type ({kind}) is not supported"
                )
        else:  # a bare "(x, y)", as in v2's mix_config.yml
            xy, seed = _parse_position(pos, "fire.fire_initial_position"), None
        x, y = xy
        if not (0 <= x < cols and 0 <= y < rows):
            raise ConfigError(
                f"fire_initial_position {xy} is outside the {cols}x{rows} (x, y) grid"
            )
        return FireConfig(xy, diagonal, duration, seed)

    def _wind(self, wind: dict[str, Any]) -> WindConfig:
        _keys(wind, {"function", "simple", "cfd", "perlin"}, "wind")
        name = wind.get("function")
        if name in ("perlin", "cfd"):
            raise UnsupportedV2Feature(f"wind.function: {name} (v2's {name} wind)", _WIND_ALT)
        if name != "simple":
            raise ConfigError(f"Wind type {name} is not supported")
        simple = _section(wind, "simple", "wind.")
        _keys(simple, {"speed", "direction"}, "wind.simple")
        try:
            speed_mph = float(simple["speed"])
            direction = float(simple["direction"])
        except (KeyError, TypeError, ValueError):
            raise ConfigError("wind.simple needs numeric speed (mph) and direction (deg)") from None
        if speed_mph < 0:
            raise ConfigError("wind.simple.speed must be >= 0")
        self._simple_wind = (speed_mph, direction)
        shape = self.area.screen_size
        speed = np.full(shape, speed_mph * FTPM_PER_MPH)
        toward = np.full(shape, direction)  # as v2 reported it, not normalized
        # engine_options can replace the wind; report what the engine gets, in v2's units.
        opts = self.engine_options
        if opts.get("wind_grid") is not None:
            grid_speed, grid_from = (np.asarray(a, np.float64) for a in opts["wind_grid"])
            speed = grid_speed.reshape(shape) / MPS_PER_MPH * FTPM_PER_MPH
            toward = (grid_from.reshape(shape) + 180.0) % 360.0
        else:
            if "wind_speed" in opts:
                speed = np.full(shape, float(opts["wind_speed"]) / MPS_PER_MPH * FTPM_PER_MPH)
            if "wind_from" in opts:
                toward = np.full(shape, (float(opts["wind_from"]) + 180.0) % 360.0)
        return WindConfig(speed, toward)

    # ---- v2's reset helpers -------------------------------------------------------------

    def reset_terrain(
        self,
        topography_seed: int | None = None,
        topography_type: str | None = None,
        fuel_seed: int | None = None,
        fuel_type: str | None = None,
        location: tuple[float, float] | None = None,
    ) -> None:
        """Change functional terrain seeds, layer types or the operational location (v2's
        ``Config.reset_terrain``). A ``FireSimulation`` picks it up at its next ``reset()``.
        If the new terrain can't be built (e.g. operational data that isn't cached), the
        error is raised and the config is left as it was."""
        backup = copy.deepcopy(self.yaml_data)
        try:
            self._reset_terrain(topography_seed, topography_type, fuel_seed, fuel_type, location)
        except BaseException:
            self.yaml_data = backup
            self._parse()
            raise

    def _reset_terrain(self, topography_seed, topography_type, fuel_seed, fuel_type, location):
        terrain = self.yaml_data["terrain"]
        if location is not None:
            lat, lon = location
            self.yaml_data["operational"]["latitude"] = lat
            self.yaml_data["operational"]["longitude"] = lon
        if topography_seed is not None and self.terrain.topography_function is not None:
            fn = self.terrain.topography_function.name
            if "seed" in self.terrain.topography_function.kwargs:
                terrain["topography"]["functional"][fn]["seed"] = topography_seed
        if fuel_seed is not None and self.terrain.fuel_function is not None:
            functional = terrain["fuel"]["functional"]
            functional.setdefault("chaparral", {})
            functional["chaparral"] = dict(functional["chaparral"] or {}, seed=fuel_seed)
        if topography_type is not None:
            terrain["topography"]["type"] = topography_type
        if fuel_type is not None:
            terrain["fuel"]["type"] = fuel_type
        self._parse()

    def reset_wind(self, speed_seed: int | None = None, direction_seed: int | None = None) -> None:
        """v2's ``Config.reset_wind``. Only Perlin wind had seeds, and it isn't ported, so
        this only warns when given a seed."""
        if speed_seed is not None or direction_seed is not None:
            warnings.warn(
                "wind seeds have no effect: only v2's Perlin wind used them",
                V2CompatWarning,
                stacklevel=2,
            )

    def reset_fire(self, seed: int | None = None, pos: tuple[int, int] | None = None) -> None:
        """Change the random fire start seed or the static start position (v2's
        ``Config.reset_fire``; exactly one of them)."""
        if seed is None and pos is None:
            raise ValueError("Both `seed` and `pos` cannot be None")
        if seed is not None and pos is not None:
            raise ValueError("Both `seed` and `pos` cannot be specified together")
        fire = self.yaml_data["fire"]
        start = fire.get("fire_initial_position")
        if not isinstance(start, dict):
            start = {"type": "static", "static": {"position": start}}
            fire["fire_initial_position"] = start
        kind = start.get("type")
        if seed is not None:
            if kind != "random":
                warnings.warn(
                    f"fire initial position type {kind!r} does not use a seed; ignored",
                    V2CompatWarning,
                    stacklevel=2,
                )
                return
            start.setdefault("random", {})["seed"] = seed
        else:
            if kind != "static":
                warnings.warn(
                    f"fire initial position type {kind!r} does not use a position; ignored",
                    V2CompatWarning,
                    stacklevel=2,
                )
                return
            start.setdefault("static", {})["position"] = list(pos)  # type: ignore[arg-type]
        self.fire = self._fire(fire)

    def save(self, path: str | Path) -> None:
        """Save the (possibly modified) v2 config as YAML."""
        import yaml

        with open(path, "w") as f:
            yaml.safe_dump(self.yaml_data, f)

    # ---- the v3 simulation --------------------------------------------------------------

    def simulation_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :class:`simfire.Simulation` that this config translates to."""
        m = self.environment.moisture
        kwargs: dict[str, Any] = {
            "wind_speed": mph(self._simple_wind[0]),
            "wind_from": (self._simple_wind[1] + 180.0) % 360.0,
            "moisture": Moisture(dead_1h=m, dead_10h=m + 0.01, dead_100h=m + 0.02),
            "seed": self.spotting_seed,
        }
        if not self.mitigation.ros_attenuation:
            # v2 zeroed the spread rate on line cells: lines and wet lines stop the fire.
            kwargs.update(breach_factor=0.0, wetline_factor=0.0)
        kwargs.update(self.engine_options)
        return kwargs


# ---- the simulation -------------------------------------------------------------------------


def _fuel_attribute_tables() -> dict[str, np.ndarray]:
    """Per fuel model number (0-255): v2's ``w_0``, ``sigma``, ``delta`` and ``M_x``, derived
    from v3's fuel table. Non-burnable and unknown numbers get v2's non-burnable values."""
    w_0 = np.zeros(256)
    sigma = np.ones(256)
    delta = np.ones(256)
    m_x = np.ones(256)
    for model in fuel_models():
        if not model["burnable"]:
            continue
        n = model["number"]
        loads = np.array(
            [
                model["load_1h"],
                model["load_10h"],
                model["load_100h"],
                model["load_herb"],
                model["load_woody"],
            ]
        )
        savs = np.array(
            [model["sav_1h"], _SAV_10H, _SAV_100H, model["sav_herb"], model["sav_woody"]]
        )
        area = loads * savs  # surface area per unit bed area, up to the particle density
        w_0[n] = model["load_1h"]
        sigma[n] = (area * savs).sum() / area.sum()  # Rothermel's characteristic SAV
        delta[n] = model["depth_ft"]
        m_x[n] = model["mx_dead"]
    return {"w_0": w_0, "sigma": sigma, "delta": delta, "M_x": m_x}


class FireSimulation:
    """SimFire v2's ``FireSimulation`` on the v3 engine.

    Arguments: ``config`` (a :class:`Config`). v3 addition: ``treatments`` overrides the
    mitigation mapping (:data:`DEFAULT_TREATMENTS`) for the three line codes, e.g.
    ``{BurnStatus.FIRELINE: "handline"}``; other keys are refused.

    Attributes kept from v2: ``config``, ``fire_map`` (``BurnStatus`` codes, rows x
    columns), ``terrain`` (:class:`Terrain`: ``fuels``, ``elevations`` in feet),
    ``agent_positions``, ``agents``, ``elapsed_time`` (minutes), ``elapsed_steps``,
    ``fire_status``, ``active``. The config also has v2's ``lat_long_box`` and
    ``landfire_lat_long_box`` (:class:`LandFireLatLongBox`, or None without operational
    data). Other v2 internals (managers, sprites, ``fire_manager``) don't exist.
    v3 additions: ``native`` (the :class:`simfire.Simulation`), ``record`` (keep a frame
    per ``run()`` for ``save_gif``).
    """

    def __init__(self, config: Config, *, treatments: Mapping[int, str] | None = None) -> None:
        self.config = config
        self.start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.treatments = dict(DEFAULT_TREATMENTS)
        for code, kind in (treatments or {}).items():
            if code not in _LINE_CODES:
                raise ValueError(
                    f"treatments= maps v2 line codes (FIRELINE, SCRATCHLINE, WETLINE), got {code!r}"
                )
            self.treatments[BurnStatus(code)] = kind
        self.record = config.simulation.record
        self.agents: dict[int, tuple[int, int]] = {}
        self._fuel_tables = _fuel_attribute_tables()
        self.reset()

    # ---- lifecycle ----------------------------------------------------------------------

    def reset(self) -> None:
        """Rebuild the simulation from the config: no fire spread, no mitigations, no
        agents, the fire lit at its initial position. Picks up ``set_seeds``,
        ``set_fire_initial_position`` and ``set_layer_types`` changes."""
        cfg = self.config
        self.native = Simulation(cfg.landscape, **cfg.simulation_kwargs())
        for kind in self.treatments.values():
            self.native.apply_treatment([], kind)  # the engine rejects unknown kinds
        self.terrain = Terrain(cfg.landscape, self._fuel_tables)
        x, y = cfg.fire.fire_initial_position
        if not self.native.ignite(x, y):
            warnings.warn(
                f"fire_initial_position {(x, y)} is on a non-burnable cell "
                f"(fuel model {int(cfg.landscape.fuel[y, x])}); no fire starts",
                V2CompatWarning,
                stacklevel=2,
            )
        rows, cols = cfg.landscape.shape
        self._lines = np.zeros((rows, cols), np.int64)
        self.agent_positions = np.zeros((rows, cols), np.int64)
        self.agents.clear()
        self.elapsed_steps = 0
        self.elapsed_time = 0.0
        self.fire_status = GameStatus.RUNNING
        self.active = True
        self._frames: list[np.ndarray] = []
        self.fire_map = self._compose()
        if self.record:
            self._capture()

    def _compose(self) -> np.ndarray:
        state = self.native.burn_state
        fire_map = self._lines.copy()
        fire_map[state == 1] = BurnStatus.BURNING
        fire_map[state == 2] = BurnStatus.BURNED
        return fire_map

    def run(self, time: str | int) -> tuple[np.ndarray, bool]:
        """Run the simulation (v2's ``run``).

        Arguments:
            time: Either how many updates to run, each ``config.simulation.update_rate``
                  minutes, or a length of time as a string (``"120m"``, ``"2h"``,
                  ``"1h 60m"``...).

        Returns:
            ``(fire_map, active)``: the ``BurnStatus`` map and whether the simulation is
            still running (False once it reaches ``simulation.runtime`` or the fire is out).
        """
        rate = self.config.simulation.update_rate
        if isinstance(time, str):
            updates = round(str_to_minutes(time) / rate)
        elif isinstance(time, int | np.integer) and not isinstance(time, bool):
            updates = int(time)
        else:
            raise TypeError(f"time must be a number of updates (int) or a string, got {time!r}")
        if updates < 0:
            raise ValueError("time must not be negative")
        runtime = self.config.simulation.runtime
        if self.active and updates:
            start = self.native.time
            target = min(start + updates * rate, runtime)
            if target > start:
                self.native.advance(target - start)
                self.elapsed_steps += math.ceil((target - start) / rate - 1e-9)
        self.elapsed_time = self.native.time
        self.active = self.native.time < runtime - 1e-9 and not self.native.is_extinguished
        self.fire_status = GameStatus.RUNNING if self.active else GameStatus.QUIT
        self.fire_map = self._compose()
        if self.record:
            self._capture()
        return self.fire_map, self.active

    # ---- actions ------------------------------------------------------------------------

    def get_actions(self) -> dict[str, int]:
        """The mitigation actions: ``{"fireline": 3, "scratchline": 4, "wetline": 5}``."""
        return {
            "fireline": BurnStatus.FIRELINE,
            "scratchline": BurnStatus.SCRATCHLINE,
            "wetline": BurnStatus.WETLINE,
        }

    def _check_cell(self, column: int, row: int) -> tuple[int, int]:
        rows, cols = self._lines.shape
        c, r = int(column), int(row)
        if not (0 <= c < cols and 0 <= r < rows):
            raise IndexError(f"cell (column={c}, row={r}) is outside the {cols}x{rows} grid")
        return c, r

    def update_mitigation(self, points: Iterable[tuple[int, int, int]]) -> None:
        """Add mitigation lines (v2's ``update_mitigation``).

        Arguments:
            points: ``(column, row, mitigation)`` tuples, ``mitigation`` one of
                    ``BurnStatus.FIRELINE``, ``SCRATCHLINE`` or ``WETLINE``. Other values
                    are skipped with a warning, as in v2. Cells already burning or burned
                    can't be treated and keep their fire status.
        """
        groups: dict[BurnStatus, list[tuple[int, int]]] = {k: [] for k in self.treatments}
        for i, (column, row, mitigation) in enumerate(points):
            try:
                code = BurnStatus(int(mitigation))
            except ValueError:
                code = None
            if code not in groups:
                warnings.warn(
                    f"The mitigation, {mitigation}, provided at location[{i}] is not an "
                    "available mitigation strategy... Skipping",
                    V2CompatWarning,
                    stacklevel=2,
                )
                continue
            groups[code].append(self._check_cell(column, row))
        for code in (BurnStatus.FIRELINE, BurnStatus.SCRATCHLINE, BurnStatus.WETLINE):
            cells = groups.get(code)
            if not cells:
                continue
            self.native.apply_treatment(cells, self.treatments[code])
            cols, rows = np.array(cells).T
            treated = self.native.treatment[rows, cols] != 0
            self._lines[rows[treated], cols[treated]] = code
        self.fire_map = self._compose()

    def load_mitigation(self, mitigation_map: np.ndarray) -> None:
        """Apply a whole ``BurnStatus`` map (v2's ``load_mitigation``).

        Line codes are added as mitigations. v3 can't erase lines or mark ground as already
        burned, so cells the map clears are kept (with a warning) and cells it marks
        ``BURNING`` or ``BURNED`` are ignited now. A map with values outside ``BurnStatus``
        is skipped with a warning, as in v2.
        """
        mitigation_map = np.asarray(mitigation_map)
        if mitigation_map.shape != self._lines.shape:
            raise ValueError(
                f"mitigation_map shape {mitigation_map.shape} != fire_map {self._lines.shape}"
            )
        category_values = [status.value for status in BurnStatus]
        if not np.isin(mitigation_map, category_values).all():
            warnings.warn(
                f"Invalid values in mitigation_map - values need to be within "
                f"{category_values}... Skipping",
                V2CompatWarning,
                stacklevel=2,
            )
            return
        lines = np.isin(mitigation_map, list(self.treatments))
        new = lines & (mitigation_map != self._lines)
        rows, cols = np.nonzero(new)
        self.update_mitigation(
            zip(cols.tolist(), rows.tolist(), mitigation_map[rows, cols].tolist(), strict=True)
        )
        if ((self._lines != 0) & (mitigation_map == BurnStatus.UNBURNED)).any():
            warnings.warn(
                "load_mitigation: v3 can't remove lines; cells the map clears keep them",
                V2CompatWarning,
                stacklevel=2,
            )
        fire = np.isin(mitigation_map, [BurnStatus.BURNING, BurnStatus.BURNED])
        rows, cols = np.nonzero(fire & (self.native.burn_state == 0))
        if rows.size:
            warnings.warn(
                f"load_mitigation: {rows.size} cells marked BURNING/BURNED are ignited now; "
                "v3 can't mark ground as already burned",
                V2CompatWarning,
                stacklevel=2,
            )
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
                self.native.ignite(c, r)
        self.fire_map = self._compose()

    def update_agent_positions(self, points: Iterable[tuple[int, int, int]]) -> None:
        """Move agents (v2's ``update_agent_positions``): ``(column, row, agent_id)`` tuples.

        Agents are bookkeeping only (``agent_positions``, ``agents``), as in v2: the fire
        does not interact with them. v3's ``simfire.rl`` resources do (burnovers).
        """
        for column, row, agent_id in points:
            c, r = self._check_cell(column, row)
            self.agent_positions[self.agent_positions == agent_id] = 0
            self.agent_positions[r, c] = agent_id
            self.agents[agent_id] = (c, r)

    # ---- categories and attributes -----------------------------------------------------

    @property
    def disaster_categories(self) -> type[BurnStatus]:
        return BurnStatus

    def get_disaster_categories(self) -> dict[str, int]:
        """All categories a cell of ``fire_map`` can be in: enum name -> value."""
        return {i.name: i.value for i in self.disaster_categories}

    @staticmethod
    def supported_attributes() -> list[str]:
        """The attributes ``get_attribute_data`` returns."""
        return ["w_0", "sigma", "delta", "M_x", "elevation", "wind_speed", "wind_direction"]

    def get_attribute_bounds(self) -> dict[str, object]:
        """v2's bounds for each attribute (min and max). As in v2, the wind speed bounds are
        in mph while ``get_attribute_data`` returns ft/min."""
        fc, ec, wc = FuelConstants(), ElevationConstants(), WindConstants()
        return {
            "w_0": {"min": fc.W_0_MIN, "max": fc.W_0_MAX},
            "sigma": {"min": fc.SIGMA_MIN, "max": fc.SIGMA_MAX},
            "delta": {"min": fc.DELTA_MIN, "max": fc.DELTA_MAX},
            "M_x": {"min": fc.M_X_MIN, "max": fc.M_X_MAX},
            "elevation": {"min": ec.MIN_ELEVATION, "max": ec.MAX_ELEVATION},
            "wind_speed": {"min": wc.MIN_SPEED, "max": wc.MAX_SPEED},
            "wind_direction": {"min": 0.0, "max": 360.0},
        }

    def get_attribute_data(self) -> dict[str, np.ndarray]:
        """Per-cell attributes in v2's units and dtypes, each rows x columns.

        ``w_0`` (1-h dead fuel load, lb/ft^2, float32), ``sigma`` (characteristic
        surface-area-to-volume ratio, ft^2/ft^3, uint32), ``delta`` (fuel bed depth, ft,
        float32) and ``M_x`` (dead fuel moisture of extinction, float32) are **derived** from
        v3's fuel table for each cell's fuel model, not inputs: the engine uses every size
        class of the model, these summarize it as v2's single class did. ``sigma`` is
        Rothermel's surface-area-weighted mean over all classes (dynamic models uncured), so
        Anderson model 4 gives v2's 1739. Non-burnable cells get v2's placeholders (0, 1,
        1, 1). ``elevation`` is in feet (float64); ``wind_speed`` in ft/min and
        ``wind_direction`` in degrees clockwise from north the wind blows toward (float64),
        as v2 stored them. Winds set through ``engine_options`` (``wind_speed``,
        ``wind_from``, ``wind_grid``) are reported in place of ``wind.simple``.
        """
        fuel = self.config.landscape.fuel
        t = self._fuel_tables
        return {
            "w_0": t["w_0"][fuel].astype(np.float32),
            "sigma": np.rint(t["sigma"][fuel]).astype(np.uint32),
            "delta": t["delta"][fuel].astype(np.float32),
            "M_x": t["M_x"][fuel].astype(np.float32),
            "elevation": self.config.landscape.elevation.astype(np.float64) * FT_PER_M,
            "wind_speed": self.config.wind.speed.astype(np.float64),
            "wind_direction": self.config.wind.direction.astype(np.float64),
        }

    # ---- seeds and layers ---------------------------------------------------------------

    def get_seeds(self) -> dict[str, int]:
        """The seeds that can be changed: ``elevation`` (Perlin terrain), ``fuel``
        (chaparral; no effect in v3, kept for v2 callers), ``fire_initial_position`` (random
        starts), and ``spotting`` (v3's ember seed). Missing seeds are left out, as in v2."""
        terrain = self.config.terrain
        seeds: dict[str, int | None] = {}
        if terrain.topography_function and terrain.topography_function.name == "perlin":
            seeds["elevation"] = terrain.topography_function.kwargs["seed"]
        if terrain.fuel_function is not None:
            seeds["fuel"] = terrain.fuel_function.kwargs.get("seed")
        seeds["fire_initial_position"] = self.config.fire.seed
        seeds["spotting"] = self.config.spotting_seed
        return {k: int(v) for k, v in seeds.items() if v is not None}

    def set_seeds(self, seeds: dict[str, int]) -> bool:
        """Set seeds (v2's ``set_seeds``). As in v2 the config changes now and the
        simulation picks it up at its next ``reset()``. Returns False, with a warning, when
        any key isn't one of ``get_seeds()``."""
        valid_keys = list(self.get_seeds())
        success = False
        if "elevation" in seeds and "elevation" in valid_keys:
            self.config.reset_terrain(topography_seed=seeds["elevation"])
            success = True
        if "fuel" in seeds and "fuel" in valid_keys:
            self.config.reset_terrain(fuel_seed=seeds["fuel"])
            success = True
        if "fire_initial_position" in seeds and "fire_initial_position" in valid_keys:
            self.config.reset_fire(seed=seeds["fire_initial_position"])
            success = True
        if "spotting" in seeds:
            self.config.spotting_seed = int(seeds["spotting"])
            success = True
        bad = [k for k in seeds if k not in valid_keys]
        if bad:
            warnings.warn(
                f"No valid keys in the seeds dictionary for {bad}. Valid keys are: {valid_keys}",
                V2CompatWarning,
                stacklevel=2,
            )
            success = False
        return success

    def set_fire_initial_position(self, pos: tuple[int, int]) -> None:
        """Set a static fire's start (x, y); used from the next ``reset()``, as in v2."""
        self.config.reset_fire(pos=pos)

    def get_layer_types(self) -> dict[str, str]:
        """``{"elevation": ..., "fuel": ...}``, each ``functional`` or ``operational``."""
        return {
            "elevation": self.config.terrain.topography_type,
            "fuel": self.config.terrain.fuel_type,
        }

    def set_layer_types(self, types: dict[str, str]) -> bool:
        """Switch layers between ``functional`` and ``operational`` (v2's
        ``set_layer_types``; either key alone works, unlike v2). Used from the next
        ``reset()``. Returns False, with a warning, on unknown keys."""
        bad = [k for k in types if k not in ("elevation", "fuel")]
        if bad:
            warnings.warn(
                f"No valid keys in the types dictionary for {bad}. Valid keys are: "
                "['elevation', 'fuel']",
                V2CompatWarning,
                stacklevel=2,
            )
            return False
        if not types:
            return False
        self.config.reset_terrain(
            topography_type=types.get("elevation"), fuel_type=types.get("fuel")
        )
        return True

    # ---- output -------------------------------------------------------------------------

    def _capture(self) -> None:
        from simfire import viz

        self._frames.append(viz.render(self.native))

    def save_gif(self, path: str | Path | None = None, duration: int = 100) -> Path:
        """Save the frames recorded since the last ``reset()`` as a GIF (v2's ``save_gif``).

        A frame is recorded after each ``run()`` while ``record`` is True (from the config's
        ``simulation.record``, or set ``sim.record = True``). v2 recorded while
        ``rendering`` was on; there is no window here. ``path`` defaults to
        ``<sf_home>/gifs/simulation_<time>.gif``, as in v2. Uses v3's renderer.
        """
        if not self._frames:
            raise ValueError(
                "no frames recorded: set simulation.record: true in the config (or "
                "sim.record = True) before calling run()"
            )
        from PIL import Image

        out = Path(path).expanduser() if path is not None else self._home() / "gifs"
        if out.suffix == "":
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            out = out / f"simulation_{now}.gif"
        out = out.with_suffix(".gif")
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = [Image.fromarray(f) for f in self._frames]
        frames[0].save(
            out, save_all=True, append_images=frames[1:], duration=duration, loop=0, optimize=True
        )
        return out

    def _home(self) -> Path:
        return self.config.simulation.sf_home.expanduser()

    def save_spread_graph(self, path: str | Path | None = None) -> None:
        """Not supported: v2's spread graph."""
        raise UnsupportedV2Feature(
            "FireSimulation.save_spread_graph (v2's spread graph)",
            "map arrival times: sim.native.arrival (minutes per cell), or write an arrival-time "
            "GeoTIFF and perimeters with simfire.outputs.write_outputs / `simfire run --out-dir`",
        )

    @property
    def rendering(self) -> bool:
        """Always False: v3 has no pygame window."""
        return False

    @rendering.setter
    def rendering(self, value: bool) -> None:
        if value:
            raise UnsupportedV2Feature(
                "FireSimulation.rendering = True (v2's pygame window)",
                "set sim.record = True and call save_gif() for an animation, render a frame "
                "with simfire.viz.render(sim.native), or explore interactively in the browser "
                "viewer (docs/guide/viewer.md)",
            )
