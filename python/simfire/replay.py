"""Replay a historical fire and score the simulation against its observed perimeters.

A replay:

1. frames the fire (all perimeters and the origin, padded) and loads LANDFIRE fuels from the
   newest version that predates the fire (:func:`simfire.data.landfire.prefire_layers`);
2. puts hourly historical weather (wind, temperature, humidity, cloud and rain) on the
   simulation's schedule (:mod:`simfire.data.weather`), with the dead fuel moisture model
   on. The simulation starts ``spinup_hours`` before ignition so dead fuels are conditioned
   by the days before the fire rather than by a preset;
3. ignites at the reported point of origin at discovery time, or (``start="perimeter"``)
   burns the earliest perimeter at its mapped time;
4. at each later perimeter time, compares the simulated burned area (cells reached by fire)
   with the rasterized perimeter.

The simulation has no suppression, so it is expected to overshoot once crews contain the
real fire. Nothing here is fitted to the observations, with one exception: with
``start="origin"``, an ignition point that falls outside the first perimeter (mapped within 24 h)
is moved inside it (by default to its burnable cell nearest the origin; the opt-in
``ReplayConfig.ignition="region"`` picks the burnable region holding most of it), and that
perimeter is also the first one scored.

Skill scores, per observation time, over cells: Sørensen-Dice ``2|S∩O| / (|S|+|O|)`` and
Jaccard ``|S∩O| / |S∪O|`` (1 = perfect, 0 = no overlap). With ``start="perimeter"`` the seed
perimeter counts toward both S and O, so scores have a floor from the shared seed: when the
fire grows little, Dice is near 1 whatever the model does. Compare growth, not just Dice.

Scores are also split by phase (N24; :meth:`ReplayResult.phases`): a scored perimeter is
*held* when the observed fire had stopped growing (:func:`held_flags`), and the *free phase*
is every perimeter before the first held one (:func:`free_phase`). The free-phase Dice
measures the free-burning prediction; the held overshoot (:func:`held_excess`) measures the
missing suppression. ``ReplayConfig.score_until="held"`` scores the free phase only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from simfire._core import Moisture, Simulation

MOISTURE = {
    "very-dry": Moisture.very_dry,
    "dry": Moisture.dry,
    "moderate": Moisture.moderate,
    "wet": Moisture.wet,
}


def skill(sim_burned: np.ndarray, observed: np.ndarray, cell_ha: float) -> dict[str, float]:
    """Overlap of two burned masks: Dice, Jaccard and the areas (ha) behind them."""
    s, o = sim_burned.astype(bool), observed.astype(bool)
    hit = int((s & o).sum())
    ns, no = int(s.sum()), int(o.sum())
    union = ns + no - hit
    return {
        "dice": 2 * hit / (ns + no) if ns + no else 1.0,
        "jaccard": hit / union if union else 1.0,
        "sim_ha": ns * cell_ha,
        "obs_ha": no * cell_ha,
        "hit_ha": hit * cell_ha,
        "miss_ha": (no - hit) * cell_ha,
        "false_ha": (ns - hit) * cell_ha,
    }


def _touches_edge(mask: np.ndarray) -> bool:
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


# ---- free and held perimeters (N22, N24) ---------------------------------------------------
#
# The simulation has no suppression, so once crews hold a real fire it keeps burning and every
# later perimeter scores worse. These helpers split a replay's scored perimeters into the ones
# where the observed fire was still growing ("free") and the ones where it had (nearly)
# stopped ("held"), using only the observed areas, so the split is the same in every run
# and never looks at the simulation. simfire.diagnose uses the same rule.

#: A scored perimeter is "held" when its observed area is less than this fraction above the
#: largest earlier one (perimeters are sometimes redrawn a little smaller): the real fire had
#: (nearly) stopped, by suppression, weather or fuel. The first scored perimeter is never held.
HELD_GROWTH = 0.05


def held_flags(areas: Sequence[float], start: float = 0.0) -> list[bool]:
    """Per scored perimeter (observed areas ``areas``, oldest first, in any one unit): whether
    the observed fire was held (:data:`HELD_GROWTH`). ``start`` is the area burning at
    ignition (the seed perimeter for a perimeter start), which counts as an earlier one."""
    out, largest = [], start
    for i, a in enumerate(areas):
        out.append(bool(i and a < (1 + HELD_GROWTH) * largest))
        largest = max(largest, a)
    return out


def free_phase(held: Sequence[bool]) -> int:
    """How many leading perimeters are the *free phase*: every perimeter before the first
    held one (all of them if none is held). A fire that grows again after a held perimeter
    has later free perimeters too; they are not in the free phase."""
    return next((i for i, h in enumerate(held) if h), len(held))


def interval_excess(sim_ha: float, start_ha: float, obs_max_ha: float) -> float:
    """Simulated area added in an interval (from ``start_ha`` to ``sim_ha``) beyond the larger
    of where the run started it and the largest observed area so far: overshoot, not a
    trailing run catching up."""
    return max(0.0, sim_ha - max(start_ha, obs_max_ha))


def held_excess(
    obs_ha: Sequence[float],
    sim_ha: Sequence[float],
    held: Sequence[bool],
    start_ha: Sequence[float],
) -> float:
    """The held overshoot (ha) of one run: :func:`interval_excess` summed over the held
    intervals. Per scored perimeter, oldest first: observed and simulated area, the
    :func:`held_flags` flag and the simulated area at the start of its interval."""
    total, obs_max = 0.0, 0.0
    for o, s, h, s0 in zip(obs_ha, sim_ha, held, start_ha, strict=True):
        if h:
            total += interval_excess(s, s0, obs_max)
        obs_max = max(obs_max, o)
    return total


#: ``ReplayConfig.score_until`` values: score every perimeter, or stop after the free phase.
SCORE_UNTIL = ("end", "held")

#: Fuel model numbers per fuel group, for ``ReplayConfig.ros_factor`` (N27). Scott &
#: Burgan (2005) groups by number: grass (GR, 101-109), grass-shrub (GS, 121-124), shrub
#: (SH, 141-149), timber-understory (TU, 161-165), timber litter (TL, 181-189) and slash-
#: blowdown (SB, 201-204). Anderson's 13 join the group of their own family: grass 1-3 (GR),
#: shrub 4-7 (SH), timber litter 8-10 (TL), slash 11-13 (SB). Non-burnable models have none.
FUEL_GROUPS: dict[str, tuple[int, ...]] = {
    "GR": (1, 2, 3, *range(101, 110)),
    "GS": tuple(range(121, 125)),
    "SH": (4, 5, 6, 7, *range(141, 150)),
    "TU": tuple(range(161, 166)),
    "TL": (8, 9, 10, *range(181, 190)),
    "SB": (11, 12, 13, *range(201, 205)),
}


def ros_adjustment(ros_factor: dict[str, float] | None) -> dict[int, float] | None:
    """The engine's ``Simulation(ros_adjustment=...)`` (multiplier by fuel model number) for
    ``ReplayConfig.ros_factor`` (multiplier by :data:`FUEL_GROUPS` name). Groups left out,
    and a factor of exactly 1, add nothing; None or all ones gives None (the plain model)."""
    if not ros_factor:
        return None
    if unknown := sorted(set(ros_factor) - set(FUEL_GROUPS)):
        raise ValueError(f"ros_factor: unknown fuel groups {unknown}; expected {list(FUEL_GROUPS)}")
    out: dict[int, float] = {}
    for group, f in ros_factor.items():
        f = float(f)
        if not (np.isfinite(f) and f > 0):
            raise ValueError(f"ros_factor[{group!r}] must be finite and > 0, got {f}")
        if f != 1.0:
            out.update(dict.fromkeys(FUEL_GROUPS[group], f))
    return out or None


@dataclass(frozen=True)
class WindMember:
    """One member of a wind-uncertainty ensemble (N25): how its hourly wind differs from
    the weather source's. Each hour's direction gets ``dir_sd * x`` degrees added and its
    speed is multiplied by ``exp(speed_sigma * y)``, where ``x`` and ``y`` are standard normal
    series of the member's own (:meth:`series`).

    ``corr_hours`` None (the default): ``x`` and ``y`` are constant over the run, one draw
    each. Otherwise each is a stationary AR(1) series over the weather hours with lag-1
    correlation ``exp(-1 / corr_hours)``, so the error drifts on that time scale.

    Draws come from ``numpy.random.SeedSequence(seed, spawn_key=(index, 0))`` for direction
    and ``(index, 1)`` for speed, so turning one term off leaves the other's draws alone, and
    a larger ensemble with the same seed extends a smaller one."""

    #: Standard deviation of the direction offset, degrees.
    dir_sd: float = 0.0
    #: Standard deviation of the log of the speed factor (lognormal, median 1).
    speed_sigma: float = 0.0
    #: Correlation time of the perturbation, hours; None: constant over the run.
    corr_hours: float | None = None
    #: The ensemble's seed and this member's index in it.
    seed: int = 0
    index: int = 0

    def __post_init__(self) -> None:
        for name in ("dir_sd", "speed_sigma"):
            v = getattr(self, name)
            if not (np.isfinite(v) and v >= 0):
                raise ValueError(f"WindMember.{name} must be finite and >= 0, got {v}")
        c = self.corr_hours
        if c is not None and not (np.isfinite(c) and c > 0):
            raise ValueError(f"WindMember.corr_hours must be > 0 or None, got {c}")
        if self.index < 0:
            raise ValueError(f"WindMember.index must be >= 0, got {self.index}")

    def _normal(self, stream: int, n: int) -> np.ndarray:
        seq = np.random.SeedSequence(self.seed, spawn_key=(self.index, stream))
        z = np.random.default_rng(seq).standard_normal(n)
        if self.corr_hours is None:
            return np.full(n, z[0])
        rho = float(np.exp(-1.0 / self.corr_hours))
        scale = float(np.sqrt(1.0 - rho * rho))
        x = np.empty(n)
        x[0] = z[0]
        for i in range(1, n):
            x[i] = rho * x[i - 1] + scale * z[i]
        return x

    def series(self, hours: int) -> tuple[np.ndarray, np.ndarray]:
        """(direction offset in degrees, speed factor), one value per weather hour."""
        if hours < 1:
            raise ValueError("a wind series needs at least one hour")
        offset = self.dir_sd * self._normal(0, hours)
        factor = np.exp(self.speed_sigma * self._normal(1, hours))
        return offset, factor


@dataclass
class ReplayConfig:
    #: Preset for live fuel moisture and the starting 10/100-h moisture before spin-up.
    moisture: str = "dry"
    #: Hours of weather before ignition used to condition dead fuel moisture.
    spinup_hours: float = 240.0
    #: "origin": ignite the point of origin at discovery. "perimeter": burn the earliest
    #: perimeter at its mapped time and score the later ones.
    start: str = "origin"
    #: Where ``start="origin"`` lights the fire when its earliest perimeter was mapped within
    #: a day (:func:`ignition_cell`): "region" (the burnable cell nearest the origin, unless
    #: another connected burnable region holds more of that perimeter; then that region's
    #: cell nearest the origin; opt-in, N29) or "nearest" (the nearest cell; default).
    ignition: str = "nearest"
    #: Stop after this many hours from ignition (default: the last perimeter).
    max_hours: float | None = None
    seed: int = 0
    spotting: bool = True
    crown_fire: bool = True
    # Global knobs fitted by simfire.calibrate (docs/calibration.md). The defaults are the
    # untuned model: the engine's ember rate and the weather as observed.
    #: Embers launched per MW of fireline intensity per m of front (None: engine default).
    ember_rate: float | None = None
    #: Multiplier on the 20-ft wind (so on the midflame wind through each cell's wind
    #: adjustment factor, and on the crown-fire and spotting winds too).
    wind_factor: float = 1.0
    #: Multiplier on the surface spread rate per fuel group (:data:`FUEL_GROUPS` name to
    #: factor, e.g. ``{"GR": 0.7, "SH": 1.4}``; groups left out keep 1). Applied by the engine
    #: to the Rothermel rate, not inside it (:func:`ros_adjustment`). None: the plain model.
    ros_factor: dict[str, float] | None = None
    #: Percentage points added to relative humidity, which moves the dead fuel moisture the
    #: moisture model computes (about 0.12-0.16 points of moisture per point of RH in the
    #: 10-50% range): a stand-in for a dead-moisture offset the engine doesn't have.
    rh_offset: float = 0.0
    #: "uniform": each hour's wind is the same everywhere. "terrain": each hour's wind from
    #: ignition on is downscaled over the terrain (:class:`simfire.wind.DownscaledWind`, the
    #: WindNinja mass-conserving solver), with the hourly wind as the domain average.
    wind_model: str = "uniform"
    #: Horizontal mesh spacing (m) of the terrain wind solver.
    wind_mesh: float = 120.0
    #: Hourly weather source (:data:`simfire.data.weather.MODELS`): "era5", the Open-Meteo
    #: reanalysis archive, or "hrrr", NOAA's 3 km HRRR through Open-Meteo's Historical
    #: Forecast API (2018 on, contiguous US). :func:`fetch_weather` reads it, and
    #: :func:`run` checks the weather it is given came from it.
    weather_model: str = "era5"
    #: "end": score every perimeter (after ``max_hours``). "held": stop after the free phase
    #: (:func:`free_phase`), the perimeters before the observed fire was first held, so the
    #: run ends there too. Opt-in (N24); the free phase comes from the observed areas only.
    score_until: str = "end"
    #: A wind-uncertainty ensemble member (:class:`WindMember`, N25): perturbs every
    #: hour's wind direction and speed. None (the default): the weather as given.
    #: :func:`simfire.ensemble.replay_ensemble` sets it per member.
    wind_member: WindMember | None = None


@dataclass(frozen=True)
class ScheduledTreatment:
    """A treatment to apply during a replay: the cells a WGS84 GeoJSON line (or polygon)
    touches get ``kind`` (a name :meth:`Simulation.apply_treatment` accepts) once the
    simulation clock reaches ``time`` (UTC), never earlier. Cells already burned by then are
    left alone, as the engine does. Widths are the engine's (``SimConfig``)."""

    time: dt.datetime
    kind: str
    geometry: dict[str, Any] = field(repr=False)
    #: Where it came from, e.g. a BurnMD line's global ID.
    label: str = ""


@dataclass
class AppliedTreatment:
    """What happened to one :class:`ScheduledTreatment` in a run."""

    time: dt.datetime
    hours: float  # since ignition
    kind: str
    label: str
    #: Grid cells the line touches.
    cells: int
    #: Of those, cells the simulated fire had already reached (not treated).
    cells_burned: int
    #: False if it fell after the last scored perimeter (never applied).
    applied: bool


@dataclass
class Observation:
    time: dt.datetime
    hours: float  # since ignition
    dice: float
    jaccard: float
    sim_ha: float
    obs_ha: float
    hit_ha: float
    miss_ha: float
    false_ha: float
    #: The simulated fire reached the edge of the grid (its area is then a lower bound).
    sim_at_edge: bool


@dataclass
class ReplayResult:
    fire: str
    irwin_id: str
    ignition_time: dt.datetime
    ignition_cell: tuple[int, int]
    config: ReplayConfig
    observations: list[Observation]
    sim: Simulation
    #: Rasterized observed perimeters, one per observation.
    observed: list[np.ndarray] = field(repr=False, default_factory=list)
    #: Simulation minutes at ignition (after spin-up).
    ignition_minutes: float = 0.0
    #: The moisture model's state at ignition (``Simulation.moisture_state``), if
    #: :func:`run` was asked to keep it.
    spinup: dict[str, Any] | None = field(repr=False, default=None)
    #: The scheduled treatments of the run (``run(treatments=...)``), in time order.
    treatments: list[AppliedTreatment] = field(default_factory=list)
    #: ``start="origin"``: the ignition cell's 4-connected burnable region at ignition
    #: (:func:`burnable_region`), the cells surface fire can reach without a breach.
    ignition_region: np.ndarray | None = field(repr=False, default=None)
    #: Per observation: the observed fire was held (:func:`held_flags`, on cell counts, with
    #: the cells burning at ignition as the start).
    held: list[bool] = field(default_factory=list)
    #: Area burning at ignition (ha): the ignition cell, or the seed perimeter's burnable cells.
    ignition_ha: float = 0.0
    #: ``run(keep_burned=True)``: the simulated burned mask at each observation.
    burned: list[np.ndarray] = field(repr=False, default_factory=list)
    #: ``run(keep_burned=True)``: the cells the run started from, whatever the weather: the
    #: ignition cell, or the whole seed perimeter (burnable or not) of a perimeter start.
    start_cells: np.ndarray | None = field(repr=False, default=None)

    def phases(self) -> dict[str, Any]:
        """Scores split by phase (N24): the all-perimeter median Dice, the median Dice
        over the free phase (:func:`free_phase`), perimeter counts, and the held overshoot
        (:func:`held_excess`; ``held_excess_ratio`` is it over the last observed area)."""
        obs = self.observations
        held = self.held or [False] * len(obs)
        n = free_phase(held)
        sim = [o.sim_ha for o in obs]
        excess = held_excess([o.obs_ha for o in obs], sim, held, [self.ignition_ha, *sim[:-1]])
        final = obs[-1].obs_ha
        return {
            "held_growth": HELD_GROWTH,
            "held": list(held),
            "free_phase_perimeters": n,
            "free_perimeters": len(held) - sum(held),
            "held_perimeters": sum(held),
            "dice_median": float(np.median([o.dice for o in obs])),
            "free_phase_dice_median": float(np.median([o.dice for o in obs[:n]])),
            "free_phase_last_hours": obs[n - 1].hours,
            "held_excess_ha": excess,
            "held_excess_ratio": excess / final if final else None,
        }

    def summary(self) -> dict[str, Any]:
        out = {
            "fire": self.fire,
            "irwin_id": self.irwin_id,
            "ignition_time": self.ignition_time.isoformat(),
            "ignition_cell": list(self.ignition_cell),
            "config": config_dict(self.config),
            "observations": [{**asdict(o), "time": o.time.isoformat()} for o in self.observations],
        }
        if self.treatments:
            out["treatments"] = [{**asdict(t), "time": t.time.isoformat()} for t in self.treatments]
        out["phases"] = self.phases()
        return out

    def table(self) -> str:
        rows = [
            f"{'perimeter (UTC)':17s} {'hours':>6s} {'observed ha':>11s} {'sim ha':>9s} "
            f"{'Dice':>6s} {'Jaccard':>7s}"
        ]
        held = self.held or [False] * len(self.observations)
        for o, h in zip(self.observations, held, strict=True):
            rows.append(
                f"{o.time:%Y-%m-%d %H:%M} {o.hours:6.1f} {o.obs_ha:11,.0f} {o.sim_ha:9,.0f} "
                f"{o.dice:6.3f} {o.jaccard:7.3f}"
                + ("  (sim reached grid edge)" * o.sim_at_edge)
                + ("  (held)" * h)
            )
        rows.append(_phase_line(self.phases()))
        return "\n".join(rows)


def _phase_line(p: dict[str, Any]) -> str:
    """The free/held footer of :meth:`ReplayResult.table` and :func:`ensemble_table`."""
    n, total = p["free_phase_perimeters"], p["free_perimeters"] + p["held_perimeters"]
    ratio = p["held_excess_ratio"]
    return (
        f"free phase: first {n} of {total} perimeters (to {p['free_phase_last_hours']:.1f} h), "
        f"Dice median {p['free_phase_dice_median']:.3f} (all {p['dice_median']:.3f}); "
        f"held: {p['held_perimeters']} perimeters, simulated growth beyond the observed fire "
        f"{p['held_excess_ha']:,.0f} ha"
        + (f" ({ratio:.2f}x the last observed area)" if ratio is not None else "")
    )


#: A perimeter smaller than this fraction of an earlier one is taken to be a partial or
#: placeholder record (WFIGS has some of a few hectares in the middle of large fires) and
#: is not scored. Real mapped perimeters shrink a little as they are refined, not by half.
PARTIAL_FRACTION = 0.5


def complete_perimeters(perimeters: list) -> tuple[list, list]:
    """Split perimeters (oldest first) into (kept, partial); see :data:`PARTIAL_FRACTION`."""
    kept, partial = [], []
    largest = 0.0
    for p in perimeters:
        area = p.acres or 0.0
        if area < PARTIAL_FRACTION * largest:
            partial.append(p)
        else:
            kept.append(p)
            largest = max(largest, area)
    return kept, partial


def ignition_time(fire, config: ReplayConfig) -> dt.datetime:
    return fire.discovery if config.start == "origin" else fire.perimeters[0].time


def weather_request(fire, config: ReplayConfig | None = None):
    """(lat, lon, first day, last day) of the weather a replay needs: at the reported origin
    (or the first perimeter's center), from ``spinup_hours`` before ignition to a day after
    the last perimeter. The point does not depend on the grid, so results don't either."""
    from simfire.data import fires

    cfg = config or ReplayConfig()
    if fire.origin:
        lon, lat = fire.origin
    else:
        pts = list(fires._coords(fire.perimeters[0].geometry))
        lon, lat = float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))
    start = ignition_time(fire, cfg) - dt.timedelta(hours=cfg.spinup_hours)
    end = fire.perimeters[-1].time + dt.timedelta(days=1)
    return lat, lon, start.date(), end.date()


def fetch_weather(fire, config: ReplayConfig | None = None, *, cache_dir=None):
    """Hourly weather for a replay (:func:`weather_request`) from the config's
    ``weather_model``, cached."""
    from simfire.data import weather

    model = (config or ReplayConfig()).weather_model
    return weather.fetch(*weather_request(fire, config), model=model, cache_dir=cache_dir)


def _solar_hour(t: dt.datetime, lon: float) -> tuple[float, float]:
    """(day of year, local mean solar hour) at UTC time ``t`` and longitude ``lon``."""
    local = t + dt.timedelta(hours=lon / 15.0)
    hour = local.hour + local.minute / 60 + local.second / 3600
    return float(local.timetuple().tm_yday), hour


# Fire's reach for the ignition rules: 4-connected burnable cells (rate of spread > 0 under
# the conditions at ignition). Without breaching a barrier, that is exactly what surface fire
# can reach: in `Simulation::travel` (crates/simfire-core/src/engine.rs) a diagonal or longer
# step between burnable cells is open without a breach only when the cells it passes
# through are themselves open, so it adds no cell a 4-connected path doesn't, while
# squeezing past two non-burnable corners needs a breach (flames long enough for the
# barrier's width). Breaches and embers can carry fire further; the rules don't count on them.


def _reaches(burnable: np.ndarray, x: int, y: int, need: int) -> bool:
    """Whether the 4-connected burnable region around (x, y) has at least ``need`` cells."""
    h, w = burnable.shape
    seen = {(x, y)}
    todo = [(x, y)]
    while todo and len(seen) < need:
        cx, cy = todo.pop()
        for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in seen and burnable[ny, nx]:
                seen.add((nx, ny))
                todo.append((nx, ny))
    return len(seen) >= need


def burnable_regions(burnable: np.ndarray, seeds: np.ndarray | None = None) -> np.ndarray:
    """Label the 4-connected regions of ``burnable`` (``int32``, 1, 2, ... in raster order of
    their first seed cell; 0 = not burnable or not labeled). With a mask ``seeds`` only the
    regions holding one of its cells are labeled."""
    h, w = burnable.shape
    b = np.ascontiguousarray(burnable, dtype=bool).ravel()
    labels = np.zeros(h * w, np.int32)
    starts = b if seeds is None else b & np.asarray(seeds, dtype=bool).ravel()
    n = 0
    for start in np.flatnonzero(starts):
        if labels[start]:
            continue
        n += 1
        labels[start] = n
        front = np.array([start])
        while front.size:
            col = front % w
            nb = np.concatenate(
                (
                    front[front >= w] - w,
                    front[front < (h - 1) * w] + w,
                    front[col > 0] - 1,
                    front[col < w - 1] + 1,
                )
            )
            nb = nb[b[nb] & (labels[nb] == 0)]
            nb = np.unique(nb)
            labels[nb] = n
            front = nb
    return labels.reshape(h, w)


def burnable_region(burnable: np.ndarray, x: int, y: int) -> np.ndarray:
    """The 4-connected burnable region holding (x, y), as a mask (empty if (x, y) can't
    burn). Surface fire can't leave it without breaching a barrier; embers can."""
    seeds = np.zeros(burnable.shape, bool)
    seeds[y, x] = True
    return burnable_regions(burnable, seeds) > 0


#: Ignition rules for a reported origin (``ReplayConfig.ignition``, :func:`ignition_cell`).
IGNITION_RULES = ("region", "nearest")


def ignition_cell(
    sim: Simulation,
    x: int,
    y: int,
    *,
    within: np.ndarray | None = None,
    need: int = 500,
    max_tries: int = 2000,
    rule: str = "nearest",
):
    """Where to light a fire reported at (x, y), under the conditions at ``sim``'s clock.

    ``rule="nearest"``: the burnable cell nearest (x, y) that connects to at least ``need``
    burnable cells, preferring cells inside the mask ``within`` (e.g. the earliest observed
    perimeter). Reported origins often sit on a road or in a town (unburnable in LANDFIRE).
    The nearest burnable cell can then be a pocket enclosed by roads that the fire can't
    leave, which is why a connected region is required, or lie across a freeway from where
    the fire actually burned, which is what ``within`` resolves.

    ``rule="region"`` (needs ``within``; otherwise the same as ``"nearest"``): the cell
    ``"nearest"`` picks, unless its connected burnable region holds less of ``within`` than
    another region of at least ``need`` cells does. Then the ignition moves to the region
    holding the most of ``within``, at its cell inside ``within`` nearest (x, y). The nearest
    connected cell can sit in a pocket beside the scar that surface fire can't leave toward
    it (Thompson 2024, N22/N29). Ties keep the nearest rule's region.
    """
    if rule not in IGNITION_RULES:
        raise ValueError(f"ignition rule must be one of {IGNITION_RULES}, got {rule!r}")
    burnable = sim.rate_of_spread > 0
    candidates = burnable if within is None else burnable & within
    if not candidates.any():
        candidates = burnable
    ys, xs = np.nonzero(candidates)
    if not len(xs):
        raise ValueError("no burnable cell to ignite")
    order = np.argsort((xs - x) ** 2 + (ys - y) ** 2, kind="stable")[:max_tries]
    for k in order:
        if _reaches(burnable, int(xs[k]), int(ys[k]), need):
            cell = int(xs[k]), int(ys[k])
            break
    else:
        raise ValueError(f"no burnable region of {need} cells near ({x}, {y})")
    if rule == "nearest" or within is None or not (burnable & within).any():
        return cell
    labels = burnable_regions(burnable, within)
    size = np.bincount(labels.ravel())
    held = np.bincount(labels[within], minlength=len(size))
    held[0] = 0
    held[size < need] = 0
    best = int(np.argmax(held))
    if held[labels[cell[1], cell[0]]] >= held[best]:
        return cell
    ys, xs = np.nonzero(within & (labels == best))
    k = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
    return int(xs[k]), int(ys[k])


_TERRAIN_WIND: list[tuple[Any, float, Any]] = []


def terrain_wind(scenario, mesh_resolution: float):
    """The :class:`simfire.wind.DownscaledWind` for ``scenario``'s landscape, reused across
    runs (e.g. ember seeds) so its mesh and basis solves are computed once. Keeps the last
    two landscapes."""
    from simfire.wind import DownscaledWind

    for land, mesh, dw in _TERRAIN_WIND:
        if land is scenario.landscape and mesh == mesh_resolution:
            return dw
    latitude = 37.0
    if scenario.crs and scenario.transform:
        _, south, _, north = scenario.bounds_lonlat()
        latitude = (south + north) / 2
    dw = DownscaledWind(scenario.landscape, latitude=latitude, mesh_resolution=mesh_resolution)
    _TERRAIN_WIND.append((scenario.landscape, mesh_resolution, dw))
    del _TERRAIN_WIND[:-2]
    return dw


def spinup_fingerprint(fire, scenario, wx, config: ReplayConfig) -> dict[str, Any]:
    """What a fuel spin-up depends on, for :func:`run` to check a resumed one: the fire
    (IRWIN ID, discovery, first perimeter time), the landscape (shape, cell size, bounds and
    a hash of its fuel and elevation), the weather (model, first and last hour, hours) and
    the config fields that reach the moisture model before ignition."""
    import hashlib

    land = scenario.landscape
    h = hashlib.sha256()
    for layer in (land.fuel, land.elevation):
        h.update(np.ascontiguousarray(layer).tobytes())
    return {
        "fire": fire.irwin_id,
        "discovery": fire.discovery.isoformat(),
        "first_perimeter": fire.perimeters[0].time.isoformat() if fire.perimeters else None,
        "landscape": [*land.shape, float(land.cell_size), *scenario.bounds_lonlat(), h.hexdigest()],
        "weather": [wx.model, wx.times[0].isoformat(), wx.times[-1].isoformat(), len(wx.times)],
        "moisture": config.moisture,
        "spinup_hours": float(config.spinup_hours),
        "start": config.start,
        "rh_offset": float(config.rh_offset),
    }


def config_dict(cfg: ReplayConfig) -> dict[str, Any]:
    """``cfg`` as the JSON ``config`` of :meth:`ReplayResult.summary` and the viewer export:
    every field, except ``wind_member`` while it is None (the default), so a plain replay's
    output is what it was before wind ensembles existed (N25)."""
    out = asdict(cfg)
    if out["wind_member"] is None:
        del out["wind_member"]
    return out


def _wind_series(cfg: ReplayConfig, wx) -> dict[str, Any]:
    """The ``wind_from_offset`` and ``wind_speed_scale`` keyword arguments of
    :func:`simfire.data.weather.apply` for ``cfg.wind_member`` (none without one)."""
    if cfg.wind_member is None:
        return {}
    offset, factor = cfg.wind_member.series(len(wx.times))
    return {"wind_from_offset": offset, "wind_speed_scale": factor}


def run(
    fire,
    scenario,
    wx,
    config: ReplayConfig | None = None,
    progress=None,
    *,
    keep_spinup: bool = False,
    spinup: dict[str, Any] | None = None,
    treatments: Sequence[ScheduledTreatment] = (),
    keep_burned: bool = False,
) -> ReplayResult:
    """Replay ``fire`` (:class:`~simfire.data.fires.FireRecord`) on ``scenario`` under hourly
    weather ``wx`` (:class:`~simfire.data.weather.HourlyWeather`). With ``keep_spinup`` the
    result also holds the conditioned moisture state at ignition (``spinup``).

    ``spinup`` skips the fuel conditioning: the simulation jumps to ignition with that
    moisture state (``Simulation.resume_moisture``), which gives exactly the run that
    conditioning would have. It must be the ``spinup`` of a run of the same fire, scenario
    and weather with the same ``moisture``, ``spinup_hours``, ``start`` and ``rh_offset``:
    a kept spin-up carries a ``fingerprint`` of those (:func:`spinup_fingerprint`), and a
    mismatch is refused. The other knobs (wind, spread, embers, seed, ignition rule) don't
    reach the moisture model before ignition, so they may differ.

    ``treatments`` (e.g. documented suppression lines, :func:`simfire.data.burnmd.schedule`)
    are applied as the clock reaches each one's time; one timed before ignition is applied
    at ignition. Those after the last scored perimeter can't change a score and are not
    applied. With none the run is exactly the untreated replay.

    ``keep_burned`` keeps the simulated burned mask at each scored perimeter
    (``ReplayResult.burned``, the masks its Dice came from) and the cells it started from
    (``ReplayResult.start_cells``)."""
    from simfire.data import fires, weather

    cfg = config or ReplayConfig()
    say = progress or (lambda msg: None)
    if cfg.start not in ("origin", "perimeter"):
        raise ValueError(f"start must be 'origin' or 'perimeter', got {cfg.start!r}")
    if cfg.ignition not in IGNITION_RULES:
        raise ValueError(f"ignition must be one of {IGNITION_RULES}, got {cfg.ignition!r}")
    if cfg.score_until not in SCORE_UNTIL:
        raise ValueError(f"score_until must be one of {SCORE_UNTIL}, got {cfg.score_until!r}")
    if wx.model != cfg.weather_model:
        raise ValueError(
            f"weather_model is {cfg.weather_model!r} but the weather given is {wx.model!r}"
        )
    kept, partial = complete_perimeters(fire.perimeters)
    for p in partial:
        say(f"skipping the {p.time:%Y-%m-%d %H:%M} perimeter ({p.hectares:,.0f} ha): partial")
    masks = [fires.rasterize(p.geometry, scenario) for p in kept]
    perims = list(zip(kept, masks, strict=True))
    t_ign = ignition_time(fire, cfg)
    if cfg.start == "origin":
        if fire.origin is None:
            raise ValueError(f"{fire.name} has no point of origin; use start='perimeter'")
        perims = [(p, m) for p, m in perims if p.time > t_ign]
    else:
        first_mask = masks[0]
        perims = perims[1:]
    if cfg.max_hours is not None:
        perims = [
            (p, m) for p, m in perims if (p.time - t_ign).total_seconds() <= cfg.max_hours * 3600
        ]
    if not perims:
        raise ValueError(f"{fire.name}: no perimeter to score after ignition")

    t0 = t_ign - dt.timedelta(hours=cfg.spinup_hours)
    west, south, east, north = scenario.bounds_lonlat()
    doy, hour = _solar_hour(t0, (west + east) / 2)
    preset = MOISTURE[cfg.moisture]()
    sim = scenario.simulation(
        moisture=preset,
        moisture_model=True,
        day_of_year=doy,
        start_hour=hour,
        spotting=cfg.spotting,
        crown_fire=cfg.crown_fire,
        seed=cfg.seed,
        **({} if cfg.ember_rate is None else {"ember_rate": cfg.ember_rate}),
        **({} if (adj := ros_adjustment(cfg.ros_factor)) is None else {"ros_adjustment": adj}),
    )
    downscale = None
    if cfg.wind_model == "terrain":
        terrain = terrain_wind(scenario, cfg.wind_mesh)
        # Only hours the fire can see: spin-up winds don't affect dead fuel moisture.
        first, last = t_ign - dt.timedelta(hours=1), perims[-1][0].time

        def downscale(t, speed, wind_from):
            return terrain(speed, wind_from) if first <= t <= last else None

        nx, ny, nz = terrain.solver.mesh_shape
        say(f"terrain wind on a {nx}x{ny}x{nz} mesh at {terrain.solver.mesh_resolution:g} m")
    elif cfg.wind_model != "uniform":
        raise ValueError(f"wind_model must be 'uniform' or 'terrain', got {cfg.wind_model!r}")
    weather.apply(
        sim,
        wx,
        t0,
        moisture=preset,
        wind_factor=cfg.wind_factor,
        rh_offset=cfg.rh_offset,
        grid_rotation=scenario.grid_rotation(),
        downscale=downscale,
        **_wind_series(cfg, wx),
    )
    ign_min = cfg.spinup_hours * 60.0
    if spinup is None:
        say(f"conditioning fuels for {cfg.spinup_hours:g} h of weather before ignition")
        sim.advance(ign_min)
    else:
        state = dict(spinup)
        stored = state.pop("fingerprint", None)
        mine = spinup_fingerprint(fire, scenario, wx, cfg)
        if stored != mine:
            if stored is None:
                why = "it has no fingerprint (keep_spinup adds one)"
            else:
                why = f"differs in {sorted(k for k in mine if stored.get(k) != mine[k])}"
            raise ValueError(
                f"spinup comes from a different fire, landscape, weather or moisture setup: {why}"
            )
        if state["time"] != ign_min:
            raise ValueError(
                f"spinup is at minute {state['time']:g}, but this run ignites at {ign_min:g}"
            )
        sim.resume_moisture(**state)
    spinup = None
    if keep_spinup:
        spinup = {
            **sim.moisture_state(),
            "fingerprint": spinup_fingerprint(fire, scenario, wx, cfg),
        }

    if cfg.start == "origin":
        x, y = scenario.lonlat_to_cell(*fire.origin)
        h, w = scenario.landscape.shape
        x0, y0 = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        # The reported origin is often approximate (a dispatch location), but the fire
        # started inside its own scar: if the earliest perimeter was mapped within a day,
        # ignite inside it, near the reported origin (cfg.ignition: by default the nearest
        # burnable cell; "region" picks the burnable region holding most of it).
        early = fire.perimeters[0].time - fire.discovery <= dt.timedelta(hours=24)
        first = masks[0] if early else None
        x, y = ignition_cell(sim, x0, y0, within=first, rule=cfg.ignition)
        burnable = sim.rate_of_spread > 0
        ignition_region = burnable_region(burnable, x, y)
        if (x, y) != (x0, y0):
            fuel = scenario.landscape.fuel[y0, x0]
            dist = scenario.landscape.cell_size * float(np.hypot(x - x0, y - y0))
            say(f"reported origin {(x0, y0)} (fuel {fuel}) moved {dist:.0f} m to {(x, y)}")
        if first is not None:
            share = (ignition_region & first).sum() / max(int(first.sum()), 1)
            say(f"the ignition cell's burnable region holds {share:.0%} of the first perimeter")
        if not sim.ignite(x, y):
            raise RuntimeError(f"ignition at {(x, y)} failed")
        cell = (x, y)
        start_cells = np.zeros(masks[0].shape, bool)
        start_cells[y, x] = True
    else:
        ignition_region = None
        ys, xs = np.nonzero(first_mask)
        lit = sum(sim.ignite(int(cx), int(cy)) for cx, cy in zip(xs, ys, strict=True))
        if not lit:
            raise ValueError("the earliest perimeter covers no burnable cell")
        cell = (int(np.mean(xs)), int(np.mean(ys)))
        start_cells = first_mask
    say(f"ignited at {t_ign:%Y-%m-%d %H:%M} UTC, cell {cell}")

    cell_ha = scenario.landscape.cell_size**2 / 1e4
    # Free and held perimeters from the observed areas alone (cell counts, as diagnose).
    seed_cells = int((sim.arrival <= ign_min).sum())
    held = held_flags([int(m.sum()) for _, m in perims], start=seed_cells)
    if cfg.score_until == "held":
        n_free = free_phase(held)
        if n_free < len(perims):
            say(f"scoring the free phase: {n_free} of {len(perims)} perimeters")
        perims, held = perims[:n_free], held[:n_free]
    obs: list[Observation] = []
    observed: list[np.ndarray] = []
    kept_burned: list[np.ndarray] = []
    pending = sorted(treatments, key=lambda t: t.time)
    applied: list[AppliedTreatment] = []

    def hours_after_ignition(t: dt.datetime) -> float:
        return (t - t_ign).total_seconds() / 3600

    for p, mask in perims:
        hours = hours_after_ignition(p.time)
        # Treatments due by this perimeter, in order; at a tie the perimeter is scored first.
        while pending and pending[0].time < p.time:
            tr = pending.pop(0)
            t_hours = max(hours_after_ignition(tr.time), 0.0)
            sim.advance(ign_min + t_hours * 60 - sim.time)
            line = fires.rasterize(tr.geometry, scenario, all_touched=True)
            ys, xs = np.nonzero(line)
            burned = int((sim.arrival[ys, xs] <= sim.time).sum())
            sim.apply_treatment([(int(x), int(y)) for x, y in zip(xs, ys, strict=True)], tr.kind)
            applied.append(
                AppliedTreatment(tr.time, t_hours, tr.kind, tr.label, len(xs), burned, True)
            )
        sim.advance(ign_min + hours * 60 - sim.time)
        burned = sim.arrival <= sim.time
        s = skill(burned, mask, cell_ha)
        obs.append(Observation(p.time, hours, **s, sim_at_edge=_touches_edge(burned)))
        observed.append(mask)
        if keep_burned:
            kept_burned.append(burned)
        say(f"+{hours:.1f} h: observed {s['obs_ha']:,.0f} ha, sim {s['sim_ha']:,.0f} ha")
    for tr in pending:
        applied.append(
            AppliedTreatment(tr.time, hours_after_ignition(tr.time), tr.kind, tr.label, 0, 0, False)
        )
    if treatments:
        n = sum(a.applied for a in applied)
        say(f"applied {n} of {len(applied)} scheduled treatments (the rest fall after scoring)")
    return ReplayResult(
        fire.name,
        fire.irwin_id,
        t_ign,
        cell,
        cfg,
        obs,
        sim,
        observed,
        ign_min,
        spinup,
        applied,
        ignition_region,
        held=held,
        ignition_ha=seed_cells * cell_ha,
        burned=kept_burned,
        start_cells=start_cells if keep_burned else None,
    )


def ensemble_table(results: list[ReplayResult]) -> str:
    """Median and range over runs (e.g. ember seeds) of simulated area and Dice per perimeter."""
    rows = [
        f"{'perimeter (UTC)':17s} {'hours':>6s} {'observed ha':>11s}  "
        f"{'sim ha median [range]':26s} {'Dice median [range]'}"
    ]
    held = results[0].held or [False] * len(results[0].observations)
    for i, o in enumerate(results[0].observations):
        ha = np.array([r.observations[i].sim_ha for r in results])
        dice = np.array([r.observations[i].dice for r in results])
        sim_col = f"{np.median(ha):,.0f} [{ha.min():,.0f}-{ha.max():,.0f}]"
        dice_col = f"{np.median(dice):.3f} [{dice.min():.3f}-{dice.max():.3f}]"
        rows.append(
            f"{o.time:%Y-%m-%d %H:%M} {o.hours:6.1f} {o.obs_ha:11,.0f}  {sim_col:26s} {dice_col}"
            + "  (held)" * held[i]
        )
    rows.append(_phase_line(ensemble_phases(results)))
    return "\n".join(rows)


def ensemble_phases(results: list[ReplayResult]) -> dict[str, Any]:
    """:meth:`ReplayResult.phases` over runs of the same fire: per perimeter the median Dice
    over runs, then the median of those over all perimeters (``dice_median``) and over the
    free phase (``free_phase_dice_median``); the held overshoot is the median over runs of
    each run's (as ``simfire diagnose``)."""
    per = [r.phases() for r in results]
    dice = np.median([[o.dice for o in r.observations] for r in results], axis=0)
    n = per[0]["free_phase_perimeters"]
    excess = float(np.median([p["held_excess_ha"] for p in per]))
    final = results[0].observations[-1].obs_ha
    return {
        **{k: per[0][k] for k in ("held_growth", "held", "free_phase_perimeters")},
        **{k: per[0][k] for k in ("free_perimeters", "held_perimeters", "free_phase_last_hours")},
        "dice_median": float(np.median(dice)),
        "free_phase_dice_median": float(np.median(dice[:n])),
        "held_excess_ha": excess,
        "held_excess_ratio": excess / final if final else None,
    }


def ensemble_summary(results: list[ReplayResult]) -> dict[str, Any]:
    """One line of numbers for runs of the same fire (e.g. ember seeds).

    Per perimeter, take the median over runs; then report the median of those over the
    scored perimeters (``dice_median``), and the last perimeter's observed area, median
    simulated area and Dice. ``edge_runs`` counts runs that reached the grid edge.

    The phase split (N24, :func:`ensemble_phases`) adds ``free_phase_dice_median``,
    ``free_phase_perimeters``, ``free_perimeters``, ``held_perimeters``, ``held_excess_ha``
    and ``held_excess_ratio``.
    """
    p = ensemble_phases(results)
    dice = np.array([[o.dice for o in r.observations] for r in results])
    sim_ha = np.array([[o.sim_ha for o in r.observations] for r in results])
    per_perimeter = np.median(dice, axis=0)
    obs = results[0].observations
    last = obs[-1]
    return {
        "perimeters": len(obs),
        "first_hours": obs[0].hours,
        "last_hours": last.hours,
        "obs_ha": last.obs_ha,
        "sim_ha": float(np.median(sim_ha[:, -1])),
        "sim_ha_range": [float(sim_ha[:, -1].min()), float(sim_ha[:, -1].max())],
        "dice_median": float(np.median(per_perimeter)),
        "dice_last": float(per_perimeter[-1]),
        "edge_runs": sum(any(o.sim_at_edge for o in r.observations) for r in results),
        "runs": len(results),
        **{
            k: p[k]
            for k in (
                "free_phase_dice_median",
                "free_phase_perimeters",
                "free_perimeters",
                "held_perimeters",
                "held_excess_ha",
                "held_excess_ratio",
            )
        },
    }


def overlay(result: ReplayResult, index: int = -1, *, scale: int = 1) -> np.ndarray:
    """RGB image of the simulation at its current time with an observed perimeter outlined.

    Render after the run (the simulation is at the last observation) and outline the
    observation ``index``; unburned islands inside the perimeter are outlined too.
    """
    from simfire import viz

    img = viz.upscale(viz.render(result.sim), scale)
    mask = result.observed[index]
    if scale > 1:
        mask = mask.repeat(scale, axis=0).repeat(scale, axis=1)
    edge = mask & ~(
        np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    )
    img = img.copy()
    img[edge] = (40, 220, 255)
    return img


# ---- browser viewer ---------------------------------------------------------------------

#: Version of the ``replay`` block that :func:`export_web` adds to a viewer scenario.
#: Version 2 added ``spinup``: the dead fuel moisture at ignition, so the viewer needn't
#: condition the fuels itself. The viewer also reads version 1 (and then spins up).
#: Each perimeter's ``held`` flag (N24) was added within version 2; the viewer ignores it.
WEB_FORMAT = "simfire-replay/2"


def load_bundle(directory) -> tuple[Any, Any, Any]:
    """(fire, scenario or None, weather or None) from a directory laid out like
    ``tests/data/replay_post_2024``: ``fire.json`` (a saved
    :class:`~simfire.data.fires.FireRecord`), optionally ``landfire.tif`` (or a saved
    scenario: ``scenario.json`` and ``landscape.tif``) and ``weather.json`` (a raw
    Open-Meteo response)."""
    import json
    from pathlib import Path

    from simfire.data import fires, weather
    from simfire.scenario import Scenario

    d = Path(directory)
    fire = fires.FireRecord.load(d / "fire.json")
    scn = None
    if (d / "scenario.json").exists():
        scn = Scenario.load(d)
    elif (d / "landfire.tif").exists():
        scn = Scenario.from_geotiff(d / "landfire.tif", name=fires.slug(f"{fire.name}-{fire.year}"))
    wx = None
    if (d / "weather.json").exists():
        wx = weather.HourlyWeather.from_open_meteo(json.loads((d / "weather.json").read_text()))
    return fire, scn, wx


def _cell_rings(geometry: dict[str, Any], scenario) -> list[list[list[float]]]:
    """Rings of a WGS84 GeoJSON (Multi)Polygon in fractional cell coordinates: x to the
    right, y down, cell (c, r) spanning [c, c+1) x [r, r+1). Rounded to 0.01 cell."""
    from rasterio.transform import Affine
    from rasterio.warp import transform_geom

    geom = transform_geom("EPSG:4326", scenario.crs, geometry)
    inv = ~Affine(*scenario.transform)
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    rings = []
    for poly in polys:
        for ring in poly:
            pts = [inv @ (float(p[0]), float(p[1])) for p in ring]
            rings.append([[round(x, 2), round(y, 2)] for x, y in pts])
    return rings


def web_block(
    fire, scenario, wx, config: ReplayConfig | None = None, *, progress=None
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """The ``replay`` block of a viewer scenario, and the rasterized perimeters (all of the
    fire's, oldest first).

    Runs :func:`run` once, so the viewer ignites the cell a replay ignites and can show the
    offline skill scores next to its own. The weather rows are the schedule :func:`run`
    puts on the simulation (:func:`simfire.data.weather.apply`): 20-ft wind in m/s, its
    direction from grid north (the source's true-north direction turned by
    ``grid_rotation_deg``, so the viewer passes it to the engine as is) and the rain rate in
    mm/h, the last hour at or before the simulation start at minute 0, then each later hour.
    The ``spinup`` section has the moisture model's clock at ignition; its per-cell values
    are written by :func:`export_web`.
    """
    block, masks, _ = _web_parts(fire, scenario, wx, config, progress=progress)
    return block, masks


def _web_parts(fire, scenario, wx, config, *, progress):
    """:func:`web_block`, plus the per-cell moisture at ignition, shape (cells, 3)."""
    from simfire.data import fires, weather

    cfg = config or ReplayConfig()
    if cfg.ember_rate is not None:
        raise ValueError("the viewer uses the engine's ember rate; leave ember_rate unset")
    if ros_adjustment(cfg.ros_factor) is not None:
        raise ValueError("the viewer has no rate-of-spread adjustment; leave ros_factor unset")
    if cfg.wind_model != "uniform":
        raise ValueError("the viewer has no terrain wind yet; use wind_model='uniform'")
    res = run(fire, scenario, wx, cfg, progress=progress, keep_spinup=True)
    spin = res.spinup
    if spin is None:  # replays always run the moisture model
        raise RuntimeError("replay simulation has no moisture state to export")
    t_ign = res.ignition_time
    t0 = t_ign - dt.timedelta(hours=cfg.spinup_hours)
    west, south, east, north = scenario.bounds_lonlat()
    doy, hour = _solar_hour(t0, (west + east) / 2)
    preset = MOISTURE[cfg.moisture]()

    def minutes(t: dt.datetime) -> float:
        return (t - t0).total_seconds() / 60.0

    rows: list[list[float]] = []
    rotation = scenario.grid_rotation()
    values = weather.hourly_values(
        wx,
        wind_factor=cfg.wind_factor,
        rh_offset=cfg.rh_offset,
        grid_rotation=rotation,
        **_wind_series(cfg, wx),
    )
    for t, v in zip(wx.times, values, strict=True):
        row = [
            minutes(t),
            v["wind_speed"],
            v["wind_from"],
            v["air_temperature"],
            v["relative_humidity"],
            v["cloud_cover"],
            v["precipitation"],
        ]
        if row[0] <= 0:
            rows = []  # only the last hour at or before the start applies
            row[0] = 0.0
        rows.append(row)
    if not rows or rows[0][0] != 0.0:
        raise ValueError(f"weather starts at {wx.times[0]}, after the simulation start {t0}")

    masks = fires.burned_masks(fire, scenario)
    scored = {o.time for o in res.observations}
    # Scored perimeters: whether the observed fire was held (N24); None if not scored.
    held = dict(zip([o.time for o in res.observations], res.held, strict=True))
    cell_ha = scenario.landscape.cell_size**2 / 1e4
    perimeters = [
        {
            "time": p.time.isoformat(),
            "minutes": minutes(p.time),
            "acres": p.acres,
            "map_method": p.map_method,
            "cells": int(m.sum()),
            "hectares_on_grid": float(m.sum() * cell_ha),
            "scored": p.time in scored,
            "held": held.get(p.time),
            "rings": _cell_rings(p.geometry, scenario),
        }
        for p, m in zip(fire.perimeters, masks, strict=True)
    ]
    block = {
        "format": WEB_FORMAT,
        "fire": {
            "name": fire.name,
            "irwin_id": fire.irwin_id,
            "state": fire.state,
            "discovery": fire.discovery.isoformat(),
            "origin_lonlat": list(fire.origin) if fire.origin else None,
            "origin_cell": list(scenario.lonlat_to_cell(*fire.origin)) if fire.origin else None,
        },
        "config": config_dict(cfg),
        "sim_start": t0.isoformat(),
        "ignition_time": t_ign.isoformat(),
        "ignition_minutes": res.ignition_minutes,
        # With start "perimeter" the viewer burns all of perimeter 0 instead.
        "ignition_cell": list(res.ignition_cell),
        "clock": {"latitude": (south + north) / 2, "day_of_year": doy, "start_hour": hour},
        "moisture": [
            preset.dead_1h,
            preset.dead_10h,
            preset.dead_100h,
            preset.live_herb,
            preset.live_woody,
        ],
        "weather": {
            # rain_mm_h was added after simfire-replay/1 first shipped; readers that take
            # the first six columns still work, but ignore rain.
            "columns": [
                "minutes",
                "wind_20ft_ms",
                "wind_from_deg",
                "temp_c",
                "rh_pct",
                "cloud",
                "rain_mm_h",
            ],
            "rows": rows,
            # Added to the source's true-north wind directions to give wind_from_deg, which
            # is relative to grid north (Scenario.grid_rotation).
            "grid_rotation_deg": rotation,
            "source": wx.source,
        },
        "perimeters": perimeters,
        "masks": None,  # filled in by export_web
        # The moisture model at ignition, so the viewer can skip the spin-up (it doesn't
        # depend on spotting, crown fire, acceleration or the seed). Minutes since
        # sim_start; the per-cell values ("file", filled in by export_web) are row-major
        # little-endian float32, the 1-h, 10-h and 100-h fractions of each cell in turn.
        "spinup": {
            "time": spin["time"],
            "updated": spin["updated"],
            "next_update": spin["next_update"],
            "rain_start": spin["rain_start"],
            "file": None,
            "encoding": "float32-le",
            "cells": int(spin["dead"].shape[0]),
        },
        # Skill of this run (replay.run, native engine) for the viewer to show alongside.
        "reference": [{**asdict(o), "time": o.time.isoformat()} for o in res.observations],
    }
    return block, masks, spin["dead"]


#: Encodings of ``<name>.spinup.bin`` (the ``spinup.encoding`` field); both are lossless.
SPINUP_ENCODINGS = ("float32-le", "float32-palette")


def _byte_planes(values: np.ndarray) -> bytes:
    """uint32 values as 4 byte planes: every value's lowest byte, then the next, and so on."""
    v = np.ascontiguousarray(values, dtype="<u4").view(np.uint8).reshape(-1, 4)
    return np.ascontiguousarray(v.T).tobytes()


def _from_byte_planes(data: bytes, n: int) -> np.ndarray:
    return np.frombuffer(data, np.uint8, 4 * n).reshape(4, n).T.copy().view("<u4").ravel()


def encode_spinup(dead: np.ndarray, encoding: str = "float32-le") -> tuple[bytes, dict[str, Any]]:
    """The bytes of ``<name>.spinup.bin`` for the per-cell dead fuel moisture ``dead``
    (shape (cells, 3): 1-h, 10-h, 100-h), and fields to add to the ``spinup`` block.

    ``float32-le``: each cell's three values as little-endian float32, row-major.

    ``float32-palette`` (smaller once compressed; the scenario gallery uses it): cells
    share few distinct triples (about one per five cells), so the file holds the ``palette``
    distinct triples, sorted, then each cell's index into them. The palette is stored one
    moisture class at a time: the float32 bit patterns as uint32, each minus the previous
    one (mod 2**32, the first minus 0), split into 4 byte planes (all the lowest bytes,
    then the next ...). Then the cell indices as uint32, in 4 byte planes the same way
    (no differencing). 12 bytes per palette entry plus 4 per cell; decodes bit for bit.
    """
    dead = np.ascontiguousarray(dead, dtype="<f4").reshape(-1, 3)
    if encoding == "float32-le":
        return dead.tobytes(), {}
    if encoding != "float32-palette":
        raise ValueError(f"unknown spinup encoding {encoding!r}; have {SPINUP_ENCODINGS}")
    bits = dead.view("<u4")
    palette, index = np.unique(bits, axis=0, return_inverse=True)
    parts = [
        _byte_planes(np.diff(col.astype(np.int64), prepend=0) & 0xFFFFFFFF) for col in palette.T
    ]
    parts.append(_byte_planes(index.ravel()))
    return b"".join(parts), {"palette": len(palette)}


def decode_spinup(data: bytes, spinup: dict[str, Any]) -> np.ndarray:
    """Inverse of :func:`encode_spinup`: shape (cells, 3) float32 from a ``spinup`` block."""
    cells, encoding = spinup["cells"], spinup["encoding"]
    if encoding == "float32-le":
        return np.frombuffer(data, "<f4").reshape(cells, 3).copy()
    if encoding != "float32-palette":
        raise ValueError(f"unknown spinup encoding {encoding!r}")
    n = spinup["palette"]
    if len(data) != 12 * n + 4 * cells:
        raise ValueError("spinup data doesn't match its palette and cell count")
    cols = [
        np.cumsum(_from_byte_planes(data[4 * n * k :], n).astype(np.uint64)) & 0xFFFFFFFF
        for k in range(3)
    ]
    palette = np.stack(cols, axis=1).astype("<u4").view("<f4")
    index = _from_byte_planes(data[12 * n :], cells)
    if cells and index.max() >= n:
        raise ValueError("spinup index outside the palette")
    return palette[index]


def export_web(
    fire,
    scenario,
    wx,
    directory,
    config: ReplayConfig | None = None,
    *,
    progress=None,
    spinup_encoding: str = "float32-le",
):
    """Write ``scenario`` for the browser viewer with a ``replay`` block (:func:`web_block`),
    the rasterized perimeters in ``<name>.replay.bin`` (one bit per cell, row-major, least
    significant bit first: ``numpy.packbits(..., bitorder="little")``, each perimeter padded
    to whole bytes) and the dead fuel moisture at ignition in ``<name>.spinup.bin``
    (float32, the engine's own precision, so the viewer resumes exactly; laid out as
    ``spinup_encoding`` says, see :func:`encode_spinup`). Returns the path of ``<name>.json``."""
    from pathlib import Path

    block, masks, dead = _web_parts(fire, scenario, wx, config, progress=progress)
    packed = [np.packbits(m.ravel(), bitorder="little").tobytes() for m in masks]
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    name = f"{scenario.name}.replay.bin"
    (d / name).write_bytes(b"".join(packed))
    spin_name = f"{scenario.name}.spinup.bin"
    spin_bytes, spin_fields = encode_spinup(dead, spinup_encoding)
    (d / spin_name).write_bytes(spin_bytes)
    block["spinup"].update(encoding=spinup_encoding, **spin_fields)
    block["spinup"]["file"] = spin_name
    block["masks"] = {
        "file": name,
        "encoding": "packbits-little",
        "bytes_per_perimeter": len(packed[0]) if packed else 0,
    }
    return scenario.export_web(d, ignition=tuple(block["ignition_cell"]), replay=block)
