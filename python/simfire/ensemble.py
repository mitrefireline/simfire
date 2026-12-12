"""Burn-probability ensembles: one ignition run many times over perturbed inputs (FSPro-style).

Each member draws its own wind speed, wind direction and dead fuel moisture around the values
given, and (by default) its own ember seed. The ensemble then reports, per cell, the share of
members that burned it (burn probability) and arrival-time percentiles.

**The default spreads are unfitted assumptions**, modest values stated here rather than
calibrated against forecast error or observed fires. The result is the spread of outcomes
over that spread of inputs, not a forecast probability. Defaults (:class:`Perturbation`):

- wind speed: multiplied by ``exp(N(0, 0.2))``, a lognormal factor with median 1 (about
  ±20 % at one standard deviation);
- wind direction: ``N(0, 15°)`` added to the direction the wind blows from;
- dead fuel moisture: the 1-, 10- and 100-h moistures multiplied by one common factor
  ``exp(N(0, 0.15))`` (about ±15 %); live moisture is unchanged. With the dead fuel
  moisture model on, this scales its starting values;
- ember seed: member ``k`` uses ``seed + k``.

Draws are reproducible from ``(seed, member index)``: member ``k`` draws from
``numpy.random.SeedSequence(seed, spawn_key=(k,))`` in a fixed order, so a larger ensemble
with the same seed extends a smaller one instead of reshuffling it. Member 0 with
perturbations off is exactly the single run with ``seed``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simfire._core import Moisture
from simfire.scenario import Scenario

#: Arrival-time percentiles the ensemble writes.
PERCENTILES = (10, 50, 90)
#: Percentiles whose arrival perimeters are written as GeoJSON.
PERIMETER_PERCENTILES = (50, 90)


@dataclass(frozen=True)
class Perturbation:
    """Spread of the member inputs (see the module docstring). Zero turns a term off."""

    #: Standard deviation of the log of the wind speed factor.
    wind_speed_sigma: float = 0.2
    #: Standard deviation, in degrees, added to the wind direction.
    wind_from_sd: float = 15.0
    #: Standard deviation of the log of the dead fuel moisture factor.
    moisture_sigma: float = 0.15
    #: Give member ``k`` the ember seed ``seed + k`` (otherwise all use ``seed``).
    ember_seeds: bool = True

    @classmethod
    def none(cls) -> Perturbation:
        """Every member gets exactly the given inputs and seed."""
        return cls(0.0, 0.0, 0.0, False)

    def __post_init__(self) -> None:
        for name in ("wind_speed_sigma", "wind_from_sd", "moisture_sigma"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")


@dataclass(frozen=True)
class Member:
    """The inputs of one ensemble member."""

    index: int
    seed: int
    wind_speed: float  # m/s, 20-ft
    wind_from: float  # degrees
    moisture_factor: float  # multiplies the dead fuel moistures


def draw_members(
    n: int,
    *,
    seed: int,
    wind_speed: float,
    wind_from: float,
    perturbation: Perturbation,
) -> list[Member]:
    """The inputs of members ``0..n-1``. Each draws three standard normals in a fixed order
    (speed, direction, moisture) whether or not a term is on, so turning one term off leaves
    the others' draws unchanged."""
    if n < 1:
        raise ValueError(f"an ensemble needs at least 1 member, got {n}")
    p = perturbation
    members = []
    for k in range(n):
        z_speed, z_dir, z_moist = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=(k,))
        ).standard_normal(3)
        members.append(
            Member(
                index=k,
                seed=seed + k if p.ember_seeds else seed,
                wind_speed=float(wind_speed * np.exp(p.wind_speed_sigma * z_speed)),
                wind_from=float((wind_from + p.wind_from_sd * z_dir) % 360.0),
                moisture_factor=float(np.exp(p.moisture_sigma * z_moist)),
            )
        )
    return members


def _member_moisture(moisture: Moisture | None, factor: float) -> Moisture | None:
    if factor == 1.0:
        return moisture
    m = moisture or Moisture()
    return Moisture(
        dead_1h=m.dead_1h * factor,
        dead_10h=m.dead_10h * factor,
        dead_100h=m.dead_100h * factor,
        live_herb=m.live_herb,
        live_woody=m.live_woody,
    )


@dataclass
class EnsembleResult:
    """Arrival times of every member, and the statistics derived from them."""

    members: list[Member]
    #: (members, rows, cols) float32 arrival time in minutes, ``inf`` where unburned.
    arrival: np.ndarray
    #: Simulation time every member ran to, minutes.
    minutes: float
    perturbation: Perturbation
    seed: int

    @property
    def n(self) -> int:
        return len(self.members)

    @property
    def burn_probability(self) -> np.ndarray:
        """Share of members that burned each cell, float32 in [0, 1]."""
        return (np.isfinite(self.arrival).sum(axis=0) / self.n).astype(np.float32)

    def arrival_percentile(self, q: float) -> np.ndarray:
        """The time by which at least ``q`` percent of members had burned each cell, float32;
        ``inf`` where fewer than ``q`` percent burned it at all. A member that never burned
        a cell counts as arriving at infinity (inverted-CDF quantile, no interpolation)."""
        return self.arrival_percentiles([q])[q]

    def arrival_percentiles(self, qs: Sequence[float]) -> dict[float, np.ndarray]:
        """:meth:`arrival_percentile` for each of ``qs``, from one sort of the arrival times.

        The sort needs one temporary copy of :attr:`arrival` (4 bytes per member per cell);
        each percentile is then a row of it: the ``ceil(n q / 100)``-th smallest arrival,
        which is numpy's ``inverted_cdf`` quantile."""
        for q in qs:
            if not 0 < q <= 100:
                raise ValueError(f"percentile must be in (0, 100], got {q}")
        ordered = np.sort(self.arrival, axis=0)
        n = self.n
        return {q: ordered[min(n - 1, max(0, int(np.ceil(n * (q / 100))) - 1))].copy() for q in qs}


def run_ensemble(
    scenario: Scenario,
    ignition: tuple[int, int],
    *,
    n: int,
    minutes: float,
    seed: int = 0,
    wind_speed: float = 0.0,
    wind_from: float = 0.0,
    moisture: Moisture | None = None,
    perturbation: Perturbation | None = None,
    progress=None,
    **sim_kwargs: Any,
) -> EnsembleResult:
    """Run ``n`` members from the ignition cell ``(x, y)`` for ``minutes`` each.

    ``sim_kwargs`` go to :meth:`Scenario.simulation` unchanged for every member (spotting,
    crown fire, the moisture model and so on); ``seed``, wind and moisture are set per
    member. Members share the scenario's landscape and run one at a time, but every
    member's arrival times are kept: ``4 * n * rows * cols`` bytes (float32), and as much
    again while :meth:`EnsembleResult.arrival_percentiles` sorts them.
    Deterministic from (scenario, ignition, inputs, seed, n, perturbation).
    """
    perturbation = Perturbation() if perturbation is None else perturbation
    for key in ("seed", "wind_speed", "wind_from", "moisture"):
        sim_kwargs.pop(key, None)
    if "latitude" not in sim_kwargs and scenario.crs and scenario.transform:
        _, south, _, north = scenario.bounds_lonlat()  # once, not per member
        sim_kwargs["latitude"] = (south + north) / 2
    members = draw_members(
        n, seed=seed, wind_speed=wind_speed, wind_from=wind_from, perturbation=perturbation
    )
    arrival = np.empty((n, *scenario.landscape.shape), np.float32)
    for m in members:
        sim = scenario.simulation(
            seed=m.seed,
            wind_speed=m.wind_speed,
            wind_from=m.wind_from,
            moisture=_member_moisture(moisture, m.moisture_factor),
            **sim_kwargs,
        )
        if not sim.ignite(*ignition):
            raise ValueError(f"ignition cell {ignition} cannot burn")
        sim.advance(minutes)
        arrival[m.index] = np.where(sim.burn_state > 0, sim.arrival, np.inf)
        if progress:
            progress(m, sim)
    return EnsembleResult(members, arrival, float(minutes), perturbation, seed)


def write_ensemble(
    result: EnsembleResult,
    scenario: Scenario,
    out_dir: str | Path,
    *,
    perimeter_interval: float | None = None,
    png: bool = True,
    scale: int = 1,
) -> dict[str, Any]:
    """Write an ensemble's outputs into ``out_dir`` with :mod:`simfire.outputs`' writers and
    return the manifest (also saved as ``out_dir/ensemble.json``):

    - ``burn_probability.tif``: share of members that burned each cell (float32, 0 to 1,
      no nodata);
    - ``arrival_p10.tif``, ``arrival_p50.tif``, ``arrival_p90.tif``: arrival-time
      percentiles in minutes, nodata where fewer than that share of members burned;
    - ``arrival_p50.geojson``, ``arrival_p90.geojson`` (georeferenced scenarios only): the
      area at least 50 % (90 %) of members had burned by each perimeter time, every
      ``perimeter_interval`` minutes and at the end; the last one is the 0.5 (0.9)
      burn-probability contour;
    - ``burn_probability.png`` (``png=True``): a preview over the landscape.
    """
    from simfire import outputs

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rasters: dict[str, Any] = {}

    def raster(name: str, data: np.ndarray, nodata: float | None, units: str, what: str):
        path = outputs.write_raster(
            out / f"{name}.tif", data, scenario, nodata=nodata, units=units, description=what
        )
        rasters[name] = {"file": path.name, "units": units, "nodata": nodata, "description": what}

    prob = result.burn_probability
    raster(
        "burn_probability",
        prob,
        None,
        "fraction",
        f"share of {result.n} ensemble members that burned the cell",
    )
    percentiles = result.arrival_percentiles(PERCENTILES)
    for q, arr in percentiles.items():
        raster(
            f"arrival_p{q}",
            np.where(np.isfinite(arr), arr, outputs.FLOAT_NODATA).astype(np.float32),
            outputs.FLOAT_NODATA,
            "min",
            f"time by which {q}% of members had burned the cell (nodata: fewer burned it)",
        )
    georeferenced = bool(scenario.crs and scenario.transform)
    perimeters: dict[str, Any] = {}
    notes = []
    if georeferenced:
        times = outputs.perimeter_times(result.minutes, perimeter_interval)
        for q in PERIMETER_PERCENTILES:
            fc = outputs.arrival_perimeters(
                percentiles[q], scenario, times, properties={"percentile": q}
            )
            path = outputs.write_geojson(out / f"arrival_p{q}.geojson", fc)
            perimeters[f"p{q}"] = {"file": path.name, "times_min": times}
    else:
        notes.append(
            "no CRS (procedural scenario): rasters are on a local grid in meters with no "
            "CRS, and GeoJSON perimeters (WGS84) are not written"
        )
    preview = None
    if png:
        from simfire import viz

        preview = viz.save_png(
            viz.render_probability(scenario.landscape, prob),
            out / "burn_probability.png",
            scale=scale,
        ).name
    manifest = {
        "format": "simfire-ensemble/1",
        "scenario": scenario.name,
        "members": result.n,
        "seed": result.seed,
        "minutes": result.minutes,
        "perturbation": asdict(result.perturbation),
        "caveat": "uncalibrated spread of inputs, not a forecast",
        "georeferenced": georeferenced,
        "rasters": rasters,
        "perimeters": perimeters or None,
        "preview": preview,
        "member_inputs": [asdict(m) for m in result.members],
        "notes": notes,
    }
    (out / "ensemble.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def summary(result: EnsembleResult, cell_size: float) -> str:
    """One line: members, burned area spread and the area at each probability level."""
    cell_ha = cell_size**2 / 1e4
    areas = np.isfinite(result.arrival).sum(axis=(1, 2)) * cell_ha
    prob = result.burn_probability
    levels: Sequence[float] = (0.1, 0.5, 0.9)
    at = ", ".join(f"P>={p:g}: {(prob >= p).sum() * cell_ha:,.0f} ha" for p in levels)
    return (
        f"{result.n} members: burned {np.median(areas):,.0f} ha median "
        f"[{areas.min():,.0f}-{areas.max():,.0f}]; {at}"
    )


# ---- wind-uncertainty ensembles of a historical replay (N25) --------------------------------


@dataclass(frozen=True)
class WindSpread:
    """How far a replay ensemble's members spread the hourly wind (N25;
    :class:`simfire.replay.WindMember`): the sd of the direction offset (degrees), the log-sd
    of the speed factor, and the correlation time in hours (None: each member's offset and
    factor are constant over the run). All zero: members differ by ember seed only."""

    dir_sd: float = 0.0
    speed_sigma: float = 0.0
    corr_hours: float | None = None

    def member(self, seed: int, index: int):
        from simfire.replay import WindMember

        return WindMember(self.dir_sd, self.speed_sigma, self.corr_hours, seed, index)

    def label(self) -> str:
        corr = "constant" if self.corr_hours is None else f"AR(1) {self.corr_hours:g} h"
        return f"direction sd {self.dir_sd:g}°, speed log-sd {self.speed_sigma:g}, {corr}"


#: Phases a replay ensemble is scored on: the free phase (N24; the default) or every
#: scored perimeter.
SCORE_PHASES = ("free", "all")


def score_replay_ensemble(
    prob: Sequence[np.ndarray],
    det: Sequence[np.ndarray],
    observed: Sequence[np.ndarray],
    held: Sequence[bool],
    domain: np.ndarray,
    *,
    phase: str = "free",
) -> dict[str, Any]:
    """Scores of a replay ensemble from, per scored perimeter ``i``, the burn probability
    ``prob[i]``, the deterministic run's burned mask ``det[i]`` and the observed mask
    ``observed[i]``.

    ``phase="free"`` scores the free phase (:func:`simfire.replay.free_phase` of ``held``),
    ``"all"`` every perimeter. On the ``domain`` cells
    (:func:`simfire.probscore.replay_domain`), pooled over those perimeters: the Brier score
    of the ensemble and of the deterministic run, the Brier skill score against it, both
    AUCs and the reliability table (:func:`simfire.probscore.score_periods`). Over the whole
    grid, as replay Dice is: the Dice of the ``p >= 0.5`` footprint and of the deterministic
    run per perimeter, and their medians over the phase."""
    from simfire import probscore
    from simfire.replay import free_phase

    if phase not in SCORE_PHASES:
        raise ValueError(f"phase must be one of {SCORE_PHASES}, got {phase!r}")
    n = free_phase(held) if phase == "free" else len(held)
    out = probscore.score_periods(prob[:n], det[:n], observed[:n], domain)
    d50 = [probscore.dice(p >= 0.5, o) for p, o in zip(prob[:n], observed[:n], strict=True)]
    ddet = [probscore.dice(d, o) for d, o in zip(det[:n], observed[:n], strict=True)]
    return {
        "phase": phase,
        "perimeters": n,
        **out,
        "dice_p50": d50,
        "dice_det": ddet,
        "dice_p50_median": float(np.median(d50)),
        "dice_det_median": float(np.median(ddet)),
    }


@dataclass
class ReplayEnsemble:
    """A replay's wind-uncertainty ensemble (:func:`replay_ensemble`)."""

    #: The plain replay (the config as given, no wind perturbation): the reference.
    deterministic: Any
    #: Each member's :class:`simfire.replay.WindMember`.
    members: list
    spread: WindSpread
    seed: int
    #: Per scored perimeter: how many members had burned each cell (uint16).
    counts: list[np.ndarray]
    #: The scoring domain (:func:`simfire.probscore.replay_domain`).
    domain: np.ndarray
    #: (members, perimeters): each member's Dice at each scored perimeter.
    member_dice: np.ndarray
    #: (members, rows, cols) float32 arrival in minutes after ignition, ``inf`` where not
    #: burned by the last scored perimeter (``replay_ensemble(keep_arrival=True)``), or None.
    arrival: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.members)

    @property
    def probability(self) -> list[np.ndarray]:
        """Burn probability (share of members) at each scored perimeter, float64. Not float32:
        there 1/10 rounds above 0.1 and would land in the wrong reliability bin."""
        return [c / self.n for c in self.counts]

    def scores(self, phase: str = "free") -> dict[str, Any]:
        """:func:`score_replay_ensemble` of this ensemble."""
        det = self.deterministic
        return score_replay_ensemble(
            self.probability, det.burned, det.observed, det.held, self.domain, phase=phase
        )

    def summary(self) -> dict[str, Any]:
        """JSON-ready: the spread, member inputs, the deterministic run's summary, each
        member's Dice per perimeter, and the scores on the free phase and every perimeter."""
        return {
            "members": self.n,
            "seed": self.seed,
            "spread": asdict(self.spread),
            "member_inputs": [asdict(m) for m in self.members],
            "deterministic": self.deterministic.summary(),
            "member_dice": self.member_dice.tolist(),
            "scores": {phase: self.scores(phase) for phase in SCORE_PHASES},
        }

    def table(self) -> str:
        """Per perimeter: observed area, the Dice of the deterministic run, of the
        ``p >= 0.5`` footprint and of the members (median and range); then a line of scores
        per phase."""
        from simfire import probscore

        det = self.deterministic
        prob = self.probability
        rows = [
            f"{'perimeter (UTC)':17s} {'hours':>6s} {'observed ha':>11s} {'det Dice':>8s} "
            f"{'p>=0.5 Dice':>11s} {'member Dice median [range]'}"
        ]
        for i, o in enumerate(det.observations):
            md = self.member_dice[:, i]
            d50 = probscore.dice(prob[i] >= 0.5, det.observed[i])
            rows.append(
                f"{o.time:%Y-%m-%d %H:%M} {o.hours:6.1f} {o.obs_ha:11,.0f} {o.dice:8.3f} "
                f"{d50:11.3f} {np.median(md):.3f} [{md.min():.3f}-{md.max():.3f}]"
                + "  (held)"
                * det.held[i]
            )
        rows += [score_line(self.scores(phase)) for phase in SCORE_PHASES]
        return "\n".join(rows)

    def burn_probability_result(self) -> EnsembleResult:
        """The members' arrival times as an :class:`EnsembleResult` (minutes after ignition,
        up to the last scored perimeter), for :func:`write_ensemble`. Needs
        ``replay_ensemble(keep_arrival=True)``."""
        if self.arrival is None:
            raise ValueError("run replay_ensemble(keep_arrival=True) to keep arrival times")
        minutes = self.deterministic.observations[-1].hours * 60.0
        return EnsembleResult(self.members, self.arrival, minutes, self.spread, self.seed)


def _f(v: float | None, fmt: str) -> str:
    return "–" if v is None else format(v, fmt)


def score_line(s: dict[str, Any]) -> str:
    """One line for a :func:`score_replay_ensemble` result."""
    name = "free phase" if s["phase"] == "free" else "all perimeters"
    return (
        f"{name} ({s['perimeters']} perimeters, {s['domain_cells']:,} burnable cells): "
        f"Brier {s['brier']:.4f} vs deterministic {s['brier_det']:.4f}, "
        f"skill {_f(s['brier_skill'], '+.3f')}; AUC {_f(s['auc'], '.3f')} vs "
        f"{_f(s['auc_det'], '.3f')}; Dice median p>=0.5 {s['dice_p50_median']:.3f} vs "
        f"{s['dice_det_median']:.3f}"
    )


def replay_ensemble(
    fire,
    scenario: Scenario,
    wx,
    config,
    *,
    n: int,
    spread: WindSpread,
    progress=None,
    keep_arrival: bool = False,
    treatments: Sequence = (),
) -> ReplayEnsemble:
    """Replay ``fire`` once as configured (the deterministic run), then ``n`` times with
    perturbed wind (N25): member ``k`` gets ``spread.member(config.seed, k)`` as its
    ``wind_member`` and the ember seed ``config.seed + k``. Members resume the deterministic
    run's fuel spin-up, which is exact (wind doesn't reach the moisture model).

    Deterministic from (fire, scenario, weather, config, n, spread). Member ``k`` doesn't
    depend on ``n``, so a larger ensemble extends a smaller one, and with a zero spread
    member 0 is exactly the deterministic run. Keeps one count grid per scored perimeter,
    and with ``keep_arrival`` every member's arrival times (``4 * n * rows * cols`` bytes)."""
    import dataclasses

    from simfire import probscore, replay

    if n < 1:
        raise ValueError(f"an ensemble needs at least 1 member, got {n}")
    if config.wind_member is not None:
        raise ValueError("config.wind_member must be None: the ensemble sets it per member")
    say = progress or (lambda msg: None)
    det = replay.run(
        fire,
        scenario,
        wx,
        config,
        progress=say,
        keep_spinup=True,
        keep_burned=True,
        treatments=treatments,
    )
    hours = [o.hours for o in det.observations]
    counts = [np.zeros(m.shape, np.uint16) for m in det.burned]
    members, dice = [], []
    arrival = np.empty((n, *scenario.landscape.shape), np.float32) if keep_arrival else None
    for k in range(n):
        member = spread.member(config.seed, k)
        cfg = dataclasses.replace(config, seed=config.seed + k, wind_member=member)
        res = replay.run(
            fire,
            scenario,
            wx,
            cfg,
            spinup=det.spinup,
            keep_burned=True,
            treatments=treatments,
        )
        if [o.hours for o in res.observations] != hours:
            raise RuntimeError("an ensemble member scored different perimeters")
        for c, b in zip(counts, res.burned, strict=True):
            c += b
        if arrival is not None:
            a = res.sim.arrival
            arrival[k] = np.where(a <= res.sim.time, a - res.ignition_minutes, np.inf)
        members.append(member)
        dice.append([o.dice for o in res.observations])
        say(f"member {k + 1}/{n}: Dice {', '.join(f'{d:.3f}' for d in dice[-1])}")
    domain = probscore.replay_domain(scenario.landscape.fuel, det.start_cells)
    return ReplayEnsemble(
        det, members, spread, config.seed, counts, domain, np.array(dice), arrival
    )
