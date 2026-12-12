"""Split a historical replay's error into parts: direction, rate, timing, held fire, fuel and
ignition (N22).

For each scored perimeter of a replay (:func:`simfire.replay.run`) it compares the
simulated and observed *growth* over the interval since the previous scored perimeter
(since ignition for the first one):

* **direction**: the bearing from the ignition cell to the centroid of observed growth,
  against the bearing to the centroid of simulated growth, and the mean wind over the
  interval from the replay's weather (the direction it blew *toward*, speed-weighted, and
  the mean 20-ft speed). Bearings are degrees clockwise from true north.
* **rate**: simulated/observed area, cumulative and for the growth alone, and the growth's
  Dice before and after the best rotation of the simulated growth about the ignition cell
  (:data:`ROTATIONS`). A large gain from rotation means "wrong direction, right size"; a
  low Dice either way with a far-off area ratio means "wrong size".
* **timing**: the hour the simulation first covers the observed area, against the
  perimeter's hour (negative: the simulation got there early). Perimeter times are mapping
  times, so the real fire reached its perimeter at or before them.
* **held**: an interval in which the observed area grew less than :data:`HELD_GROWTH`
  (fraction of the largest earlier perimeter's area; perimeters are sometimes redrawn a
  little smaller) is taken as held (suppression, weather or
  fuel). The simulated growth in held intervals is the late overshoot.

Per fire it also reports the observed scar's (last scored perimeter's) share of LANDFIRE
non-burnable cells (FBFM40 91-99, with agriculture, 93, on its own), the distance from the
reported origin to the cell the replay ignited, and the 4-connected burnable region of that
cell (burnable as the replay's ignition rule saw it, at ignition:
:func:`simfire.replay.burnable_region`): its size and how much of the first and last
observed perimeters lie in it. Surface fire can't leave that region without breaching a
barrier; embers can.

The simulated masks come from the run's arrival-time grid (a cell burned by hour *h* has
arrival at or before it), so the replay itself is untouched. After scoring, the simulation
is advanced up to :data:`EXTEND_HOURS` past the last scored perimeter (within the weather
record) only to time when it reaches an observed area it hadn't yet reached.

Run it on a fire set from cached data (``simfire diagnose --set fit``; see
``docs/guide/replay.md``). Nothing here changes the replay or fits anything. The weather
source and wind model (``--weather-model``, ``--wind-model``) are the replay's own options,
so a set can be compared under each.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from simfire import replay

#: Rotations (degrees, clockwise) of the simulated growth tried for the rotation-corrected
#: Dice: the full circle, since some fit fires run 90-180 degrees off.
ROTATIONS = tuple(range(-175, 181, 5))

#: An interval whose observed area ends less than this fraction above the largest earlier
#: perimeter's area is "held": the real fire had (nearly) stopped. The rule lives in
#: :func:`simfire.replay.held_flags`, which the replay's free/held scores use too.
HELD_GROWTH = replay.HELD_GROWTH

#: Hours past the last scored perimeter the simulation may run on to time a late arrival.
EXTEND_HOURS = 48.0

#: LANDFIRE FBFM40 non-burnable codes.
NB_CODES = {91: "urban", 92: "snow", 93: "agriculture", 98: "water", 99: "barren"}

#: Growth smaller than this many cells has no meaningful centroid.
MIN_GROWTH_CELLS = 5


# ---- geometry ----------------------------------------------------------------------------


def bearing(dx: float, dy: float) -> float:
    """Degrees clockwise from grid north of a cell offset (x to the right, y down)."""
    return math.degrees(math.atan2(dx, -dy)) % 360.0


def angle_diff(a: float, b: float) -> float:
    """``a - b`` wrapped into (-180, 180]."""
    d = (a - b) % 360.0
    return d - 360.0 if d > 180.0 else d


def centroid_offset(mask: np.ndarray, cell: tuple[int, int]) -> tuple[float, float] | None:
    """(dx, dy) in cells from ``cell`` (x, y) to the centroid of ``mask``; None if it has fewer
    than :data:`MIN_GROWTH_CELLS` cells."""
    ys, xs = np.nonzero(mask)
    if len(xs) < MIN_GROWTH_CELLS:
        return None
    return float(xs.mean() - cell[0]), float(ys.mean() - cell[1])


def rotate_mask(mask: np.ndarray, center: tuple[int, int], degrees: float) -> np.ndarray:
    """``mask`` turned clockwise by ``degrees`` about the cell ``center`` (x, y), nearest
    neighbour, clipped to the grid."""
    if degrees % 360 == 0 or not mask.any():
        return mask.copy()
    h, w = mask.shape
    cx, cy = center
    ys, xs = np.nonzero(mask)
    r = math.ceil(float(np.hypot(xs - cx, ys - cy).max())) + 1
    x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
    ty, tx = np.mgrid[y0:y1, x0:x1]
    # Target offset with y up (north), rotated back by -degrees to its source.
    u, v = tx - cx, cy - ty
    t = math.radians(degrees)
    su = u * math.cos(t) - v * math.sin(t)
    sv = u * math.sin(t) + v * math.cos(t)
    sx = np.rint(cx + su).astype(np.int64)
    sy = np.rint(cy - sv).astype(np.int64)
    ok = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    out = np.zeros_like(mask, dtype=bool)
    sub = np.zeros(tx.shape, bool)
    sub[ok] = mask[sy[ok], sx[ok]]
    out[y0:y1, x0:x1] = sub
    return out


def dice(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = int(a.sum()), int(b.sum())
    return 2 * int((a & b).sum()) / (na + nb) if na + nb else 1.0


def best_rotation(
    sim: np.ndarray, obs: np.ndarray, center: tuple[int, int], angles: Sequence[float] = ROTATIONS
) -> tuple[float, float]:
    """(best Dice, its rotation in degrees) of ``sim`` turned about ``center`` against ``obs``.
    Ties keep the smallest rotation."""
    best, best_angle = -1.0, 0.0
    for a in sorted(angles, key=lambda a: (abs(a), a)):
        d = dice(rotate_mask(sim, center, a), obs)
        if d > best + 1e-12:
            best, best_angle = d, float(a)
    return best, best_angle


# ---- weather -----------------------------------------------------------------------------


def mean_wind(wx, t0: dt.datetime, t1: dt.datetime) -> dict[str, float] | None:
    """Mean 20-ft wind over the hours that start in [t0, t1) (at least the hour holding t0):
    ``toward`` (degrees from true north, speed-weighted vector mean), ``speed`` (m/s, mean),
    ``steadiness`` (length of the mean wind vector over the mean speed; 1 = one direction)."""
    times = np.array([t.timestamp() for t in wx.times])
    a, b = t0.timestamp(), t1.timestamp()
    idx = np.nonzero((times >= a) & (times < b))[0]
    before = np.nonzero(times <= a)[0]
    if before.size:
        idx = np.union1d(idx, before[-1:])
    if not idx.size:
        return None
    speed = np.asarray(wx.wind_speed_20ft, float)[idx]
    toward = np.radians((np.asarray(wx.wind_from, float)[idx] + 180.0) % 360.0)
    e, n = (speed * np.sin(toward)).mean(), (speed * np.cos(toward)).mean()
    mean_speed = float(speed.mean())
    return {
        "toward": math.degrees(math.atan2(e, n)) % 360.0,
        "speed": mean_speed,
        "steadiness": float(math.hypot(e, n) / mean_speed) if mean_speed > 0 else 0.0,
        "hours": int(idx.size),
    }


# ---- one run -----------------------------------------------------------------------------


def reach_hours(arrival: np.ndarray, ignition_minutes: float, cells: int) -> float | None:
    """Hours after ignition at which ``cells`` cells have burned (None: never, so far)."""
    t = np.sort(arrival[np.isfinite(arrival)].ravel())
    if cells <= 0:
        return 0.0
    if len(t) < cells:
        return None
    return max(float(t[cells - 1]) - ignition_minutes, 0.0) / 60.0


def intervals(
    observed: Sequence[np.ndarray],
    arrival: np.ndarray,
    hours: Sequence[float],
    ignition_minutes: float,
    cell: tuple[int, int],
    *,
    cell_ha: float,
    cell_km: float = 0.03,
    rotation: float = 0.0,
    sim_time: float | None = None,
    angles: Sequence[float] = ROTATIONS,
) -> list[dict[str, Any]]:
    """Per scored perimeter: direction, rate, timing and held components (module docstring).

    ``observed`` are the rasterized perimeters at ``hours`` after ignition, ``arrival`` the
    simulation's arrival grid (minutes; the simulation has run to at least the last hour),
    ``cell`` the ignition cell (x, y) and ``rotation`` the grid's
    :meth:`~simfire.scenario.Scenario.grid_rotation` (grid bearings minus it give true ones).
    ``sim_time`` (minutes) is how far the simulation ran, for the timing horizon.
    """
    seed = arrival <= ignition_minutes  # the ignition cell, or the seed perimeter
    prev_obs, prev_sim = seed, seed
    held = replay.held_flags([int(o.astype(bool).sum()) for o in observed], start=int(seed.sum()))
    horizon = (sim_time - ignition_minutes) / 60.0 if sim_time is not None else None
    out = []
    for i, (obs, h) in enumerate(zip(observed, hours, strict=True)):
        obs = obs.astype(bool)
        sim = arrival <= ignition_minutes + h * 60.0
        g_obs, g_sim = obs & ~prev_obs, sim & ~prev_sim
        n_obs, n_sim = int(obs.sum()), int(sim.sum())
        ng_obs, ng_sim = int(g_obs.sum()), int(g_sim.sum())
        row: dict[str, Any] = {
            "hours": float(h),
            "prev_hours": float(hours[i - 1]) if i else 0.0,
            "obs_ha": n_obs * cell_ha,
            "sim_ha": n_sim * cell_ha,
            "area_ratio": n_sim / n_obs if n_obs else None,
            "obs_growth_ha": ng_obs * cell_ha,
            "sim_growth_ha": ng_sim * cell_ha,
            "growth_ratio": ng_sim / ng_obs if ng_obs else None,
            "dice": dice(sim, obs),
            "growth_dice": dice(g_sim, g_obs),
            "held": held[i],
        }
        co, cs = centroid_offset(g_obs, cell), centroid_offset(g_sim, cell)
        row["obs_bearing"] = (bearing(*co) - rotation) % 360 if co else None
        row["sim_bearing"] = (bearing(*cs) - rotation) % 360 if cs else None
        row["obs_distance_km"] = math.hypot(*co) * cell_km if co else None
        row["sim_distance_km"] = math.hypot(*cs) * cell_km if cs else None
        row["direction_error"] = None
        if co and cs:
            row["direction_error"] = angle_diff(row["sim_bearing"], row["obs_bearing"])
        rot_dice, rot = best_rotation(g_sim, g_obs, cell, angles) if ng_sim and ng_obs else (0, 0)
        row["rotated_growth_dice"] = rot_dice
        row["best_rotation"] = rot
        reach = reach_hours(arrival, ignition_minutes, n_obs)
        if reach is not None and horizon is not None and reach > horizon:
            reach = None
        row["sim_reach_hours"] = reach
        row["timing_error_hours"] = reach - h if reach is not None else None
        row["timing_horizon_hours"] = horizon
        out.append(row)
        prev_obs, prev_sim = obs, sim
    return out


def fuel_fractions(fuel: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Share of ``mask``'s cells on non-burnable FBFM40 codes, overall and per class."""
    f = fuel[mask.astype(bool)]
    n = max(len(f), 1)
    out = {"nb": float(np.isin(f, list(NB_CODES)).sum() / n)}
    for code, name in NB_CODES.items():
        out[name] = float((f == code).sum() / n)
    return out


def diagnose_run(fire, scenario, wx, result, *, extend_hours: float = EXTEND_HOURS) -> dict:
    """The breakdown of one replay ``result`` (:func:`simfire.replay.run` of ``fire`` on
    ``scenario`` under ``wx``). Advances ``result.sim`` past the last scored perimeter (by up
    to ``extend_hours``, within the weather record) to time late arrivals; the scores in
    ``result`` are unchanged."""
    land = scenario.landscape
    cell_ha = land.cell_size**2 / 1e4
    sim = result.sim
    hours = [o.hours for o in result.observations]
    ign = result.ignition_minutes
    wx_end = (wx.times[-1] - result.ignition_time).total_seconds() / 3600.0
    end = min(hours[-1] + extend_hours, max(wx_end, hours[-1]))
    if ign + end * 60.0 > sim.time:
        sim.advance(ign + end * 60.0 - sim.time)
    rotation = scenario.grid_rotation()
    rows = intervals(
        result.observed,
        sim.arrival,
        hours,
        ign,
        result.ignition_cell,
        cell_ha=cell_ha,
        cell_km=land.cell_size / 1000.0,
        rotation=rotation,
        sim_time=sim.time,
    )
    prev = result.ignition_time
    for row, o in zip(rows, result.observations, strict=True):
        w = mean_wind(wx, prev, o.time)
        row["time"] = o.time.isoformat()
        row["wind_toward"] = w["toward"] if w else None
        row["wind_speed"] = w["speed"] if w else None
        row["wind_steadiness"] = w["steadiness"] if w else None
        if w and row["obs_bearing"] is not None:
            row["wind_vs_obs"] = angle_diff(w["toward"], row["obs_bearing"])
        else:
            row["wind_vs_obs"] = None
        row["sim_at_edge"] = o.sim_at_edge
        prev = o.time

    x, y = result.ignition_cell
    final = result.observed[-1]
    ignition: dict[str, Any] = {"cell": [x, y], "fuel": int(land.fuel[y, x])}
    if result.config.start == "origin" and fire.origin is not None:
        # Burnable as the replay's ignition rule saw it, at ignition (replay.ignition_cell).
        reg = result.ignition_region
        first = result.observed[0]
        ignition.update(
            region_ha=float(reg.sum() * cell_ha),
            first_perimeter_in_region=float((first & reg).sum() / max(first.sum(), 1)),
            scar_in_region=float((final & reg).sum() / max(final.sum(), 1)),
        )
        ox, oy = scenario.lonlat_to_cell(*fire.origin)
        h, w = land.shape
        ox, oy = min(max(ox, 0), w - 1), min(max(oy, 0), h - 1)
        ignition.update(
            origin_cell=[ox, oy],
            origin_fuel=int(land.fuel[oy, ox]),
            offset_m=float(land.cell_size * math.hypot(x - ox, y - oy)),
            origin_in_first_perimeter=bool(result.observed[0][oy, ox]),
        )
    return {
        "seed": result.config.seed,
        "start": result.config.start,
        "ignition_time": result.ignition_time.isoformat(),
        "grid_rotation": rotation,
        "intervals": rows,
        "fuel": fuel_fractions(land.fuel, final),
        "sim_fuel": fuel_fractions(land.fuel, sim.arrival <= ign + hours[-1] * 60),
        "ignition": ignition,
    }


# ---- per fire, over seeds ----------------------------------------------------------------


def _median(values) -> float | None:
    v = [x for x in values if x is not None]
    return float(np.median(v)) if v else None


#: Interval values that are angles: their median over seeds is taken around the circle.
ANGLES = ("obs_bearing", "sim_bearing", "wind_toward", "direction_error", "best_rotation")
#: Interval values where None means "not within the horizon", i.e. later than any number.
NEVER_IS_LATE = ("timing_error_hours",)


def circular_median(values, *, signed: bool = False) -> float | None:
    """The sample that minimizes the summed angular distance to the others (degrees), so
    +179 and -179 have a median near 180, not 0. ``signed`` reports it in (-180, 180]."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return None

    def dist(a: float, b: float) -> float:
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)

    best = min(v, key=lambda a: (sum(dist(a, b) for b in v), a))
    best %= 360.0
    return best - 360.0 if signed and best > 180.0 else best


def _late_median(values) -> float | None:
    """Median where None (never reached within the horizon) ranks after every number; None
    if the median itself is "never"."""
    if not values:
        return None
    m = sorted(values, key=lambda x: (x is None, x if x is not None else 0.0))
    mid = m[(len(m) - 1) // 2 : len(m) // 2 + 1]
    if any(x is None for x in mid):
        return None
    return float(np.mean(mid))


def _held_excess_ha(row: dict[str, Any], obs_max: float) -> float:
    """Simulated area added in a held interval beyond the larger of where the run started
    the interval and the largest observed area so far: overshoot, not catching up
    (:func:`simfire.replay.interval_excess`)."""
    return replay.interval_excess(row["sim_ha"], row["sim_ha"] - row["sim_growth_ha"], obs_max)


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """One fire over its seeds: per interval the median of each number over seeds, and the
    per-fire components (free-burning means not held)."""
    first = runs[0]
    per = []
    for i, row in enumerate(first["intervals"]):
        agg: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, bool) or not isinstance(v, int | float) and v is not None:
                agg[k] = v
            else:
                vals = [r["intervals"][i][k] for r in runs]
                if k in ANGLES:
                    agg[k] = circular_median(vals, signed=k in ("direction_error", "best_rotation"))
                elif k in NEVER_IS_LATE:
                    agg[k] = _late_median(vals)
                else:
                    agg[k] = _median(vals)
        agg["sim_at_edge"] = sum(r["intervals"][i]["sim_at_edge"] for r in runs)
        per.append(agg)
    free = [r for r in per if not r["held"]]
    held = [r for r in per if r["held"]]
    final_obs = per[-1]["obs_ha"]

    def held_excess(run: dict[str, Any]) -> float:
        rows = run["intervals"]
        return replay.held_excess(
            [r["obs_ha"] for r in rows],
            [r["sim_ha"] for r in rows],
            [r["held"] for r in rows],
            [r["sim_ha"] - r["sim_growth_ha"] for r in rows],
        )

    excess = _median([held_excess(r) for r in runs]) or 0.0
    # Both held totals are medians over seeds of each seed's total, so excess <= growth.
    held_growth = _median(
        [sum(row["sim_growth_ha"] for row in r["intervals"] if row["held"]) for r in runs]
    )
    g_obs = sum(r["obs_growth_ha"] for r in free)
    g_sim = sum(r["sim_growth_ha"] for r in free)
    from simfire.calibrate import growth_phase

    n_growth = growth_phase([r["obs_ha"] for r in per])
    n_free = replay.free_phase([r["held"] for r in per])
    return {
        "intervals": per,
        "growth_perimeters": n_growth,
        "growth_area_ratio": per[n_growth - 1]["area_ratio"],
        "first": {
            k: per[0][k]
            for k in (
                "hours",
                "obs_ha",
                "sim_ha",
                "area_ratio",
                "direction_error",
                "obs_bearing",
                "sim_bearing",
                "wind_toward",
                "wind_speed",
                "growth_dice",
                "rotated_growth_dice",
                "best_rotation",
                "timing_error_hours",
            )
        },
        "free_intervals": len(free),
        "free_direction_error_abs_median": _median(
            [abs(r["direction_error"]) for r in free if r["direction_error"] is not None]
        ),
        "free_growth_ratio": g_sim / g_obs if g_obs else None,
        "free_growth_dice_median": _median([r["growth_dice"] for r in free]),
        "free_rotated_growth_dice_median": _median([r["rotated_growth_dice"] for r in free]),
        "dice_median": _median([r["dice"] for r in per]),
        # The free phase (replay.free_phase): the perimeters before the first held one.
        "free_phase_perimeters": n_free,
        "free_phase_dice_median": _median([r["dice"] for r in per[:n_free]]),
        "held_intervals": len(held),
        "held_sim_growth_ha": held_growth or 0.0,
        "held_obs_growth_ha": sum(r["obs_growth_ha"] for r in held),
        # Simulated growth in held intervals counts both overshoot and the run catching up
        # with a fire it trailed; the excess counts only area beyond the observed fire.
        "held_overshoot_ratio": (held_growth or 0.0) / final_obs if final_obs else None,
        "held_excess_ha": excess,
        "held_excess_ratio": excess / final_obs if final_obs else None,
        "final_area_ratio": per[-1]["area_ratio"],
        "fuel": first["fuel"],
        "ignition": first["ignition"],  # the same in every seed
        "seeds": [r["seed"] for r in runs],
    }


# ---- fire sets ---------------------------------------------------------------------------


#: The replay options :func:`run_set` passes through, and their defaults.
OPTIONS = {
    "weather_model": "era5",
    "wind_model": "uniform",
    "wind_mesh": 120.0,
    "ignition": "nearest",
}


def _run_one(task: tuple) -> dict[str, Any]:
    """Replay one fire of a set with one ember seed and diagnose it (in a worker process).
    With ``firms`` (the task's optional sixth item) the run is also compared with the
    cached FIRMS detections (:func:`firms_run`)."""
    set_name, key, seed, max_hours, options, *rest = task
    with_firms = bool(rest and rest[0])
    import dataclasses

    from simfire import calibrate

    f, rec, scn, wx = calibrate._load(key, set_name, options["weather_model"])
    cfg = dataclasses.replace(calibrate._config(f, {}, seed), max_hours=max_hours, **options)
    res = replay.run(rec, scn, wx, cfg)
    out = diagnose_run(rec, scn, wx, res)
    out["grid"] = list(scn.landscape.shape)
    if with_firms:
        out["firms"] = firms_run(rec, scn, res, load_firms(rec, f.bbox))
    return out


# ---- satellite detections (N28) ----------------------------------------------------------


def load_firms(fire, bbox):
    """The kept FIRMS detections (:func:`simfire.data.firms.filter_detections`) of ``fire``
    over its window in ``bbox``, from the cache only (``simfire firms`` fetches them)."""
    from simfire.data import firms

    det, _ = firms.fetch_fire(fire, bbox, offline=True)
    return firms.filter_detections(det)


def firms_run(fire, scenario, result, detections) -> dict[str, Any]:
    """Compare one diagnosed replay ``result`` (its simulation already advanced by
    :func:`diagnose_run`) with FIRMS ``detections`` (:func:`simfire.data.firms.compare`),
    with the fire's last perimeter as the eventual scar, plus the detections against that
    scar (:func:`simfire.data.firms.outside_report`)."""
    from simfire.data import fires, firms

    land = scenario.landscape
    amap = firms.arrival_map(detections, scenario, result.ignition_time)
    sim = result.sim
    ign = result.ignition_minutes
    sim_hours = np.where(np.isfinite(sim.arrival), (sim.arrival - ign) / 60.0, np.inf)
    scar = fires.rasterize(fire.perimeters[-1].geometry, scenario)
    out = firms.compare(
        amap,
        sim_hours,
        end_hours=result.observations[-1].hours,
        horizon=(sim.time - ign) / 60.0,
        cell=result.ignition_cell,
        rotation=scenario.grid_rotation(),
        cell_ha=land.cell_size**2 / 1e4,
        scar=scar,
    )
    out["outside"] = firms.outside_report(amap, scar)
    out["detections"] = len(detections)
    # Observed perimeters on the same clock, to set the overpasses against.
    out["perimeters"] = [
        {"hours": o.hours, "obs_ha": o.obs_ha, "held": bool(h)}
        for o, h in zip(
            result.observations, result.held or [False] * len(result.observations), strict=True
        )
    ]
    return out


_TIMING = (
    "median_h",
    "q25_h",
    "q75_h",
    "early_fraction",
    "cells_both",
    "cells_detected_only",
    "cells_sim_only",
)


def summarize_firms(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """One fire's FIRMS comparison over its seeds: observed values from the first run (the
    same in every seed), simulated ones as medians over seeds (angles around the circle)."""
    first = runs[0]
    passes = []
    for i, row in enumerate(first["overpasses"]):
        agg = dict(row)
        for k in ("sim_ha", "dice", "dice_in_scar"):
            if k in row:
                agg[k] = _median([r["overpasses"][i][k] for r in runs])
        passes.append(agg)
    windows = []
    for i, row in enumerate(first["windows"]):
        agg = dict(row)
        for k in ("sim_growth_ha", "growth_dice"):
            agg[k] = _median([r["windows"][i][k] for r in runs])
        agg["sim_bearing"] = circular_median([r["windows"][i]["sim_bearing"] for r in runs])
        agg["direction_error"] = circular_median(
            [r["windows"][i]["direction_error"] for r in runs], signed=True
        )
        windows.append(agg)

    def tim(name: str) -> dict[str, Any]:
        return {k: _median([r[name][k] for r in runs]) for k in _TIMING}

    errs = [abs(w["direction_error"]) for w in windows if w["direction_error"] is not None]
    return {
        "overpasses": passes,
        "windows": windows,
        "timing": tim("timing"),
        "timing_in_scar": tim("timing_in_scar"),
        "dice_median": _median([p["dice"] for p in passes]),
        "dice_in_scar_median": _median([p["dice_in_scar"] for p in passes]),
        "window_direction_error_abs_median": _median(errs),
        "first_pass_hours": first["first_pass_hours"],
        "passes_before_t0": first["passes_before_t0"],
        "detections_before_t0": first["detections_before_t0"],
        "detections": first["detections"],
        "outside": first["outside"],
        "perimeters": first["perimeters"],
    }


def report_firms(fires: dict[str, dict[str, Any]]) -> str:
    """Markdown: one row per fire for the FIRMS comparison, then each fire's windows."""
    rows = [
        "\n### FIRMS (VIIRS 375 m) comparison\n",
        "Overpasses after ignition up to the last scored perimeter. Dice is the simulated "
        "burned area against the cumulative detected footprint (raw / clipped to the fire's "
        "final perimeter), median over overpasses. Timing is simulated arrival minus first "
        "detection per cell, over cells both reached (median [IQR], hours; negative: the "
        "simulation got there first). Detections apart from the final perimeter are listed, "
        "not masked.\n",
        "| Fire | Detections (before ignition) | First pass (h) | Overpasses / windows "
        "| Dice raw / in scar | Timing, all cells (h) | Timing, in scar (h) | Detected cells "
        "not reached | Window dir. error, abs median (°) | Detections apart from scar |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    details = []
    for key, s in fires.items():
        fm = s.get("firms")
        if fm is None:
            continue
        t, ts, out = fm["timing"], fm["timing_in_scar"], fm["outside"]

        def iqr(x):
            if x["median_h"] is None:
                return "–"
            return f"{x['median_h']:+.1f} [{x['q25_h']:+.1f}, {x['q75_h']:+.1f}]"

        det_all = (t["cells_both"] or 0) + (t["cells_detected_only"] or 0)
        rows.append(
            f"| {key} | {fm['detections']} ({fm['detections_before_t0']}) "
            f"| {_fmt(fm['first_pass_hours'], '.1f')} | {len(fm['overpasses'])} / "
            f"{len(fm['windows'])} | {_fmt(fm['dice_median'], '.2f')} / "
            f"{_fmt(fm['dice_in_scar_median'], '.2f')} | {iqr(t)} | {iqr(ts)} "
            f"| {(t['cells_detected_only'] or 0) / det_all if det_all else 0:.0%} "
            f"| {_fmt(fm['window_direction_error_abs_median'], '.0f')} "
            f"| {out['apart_from_scar']} of {out['detections_on_grid']} |"
        )
        details.append(f"\n#### {key}: FIRMS overpass windows\n")
        details.append(
            "| Window (h) | Passes | Detected growth ha | Sim growth ha | Bearing det. / sim (°) "
            "| Dir. err (°) | Growth Dice | Detected in scar ha, cumulative | Sim ha | Dice in "
            "scar |"
        )
        details.append("|---|---|---|---|---|---|---|---|---|---|")
        for w in fm["windows"]:
            p = next(
                (q for q in reversed(fm["overpasses"]) if q["hours"] <= w["hours"] + 1e-9), None
            )
            details.append(
                f"| {w['prev_hours']:.1f}–{w['hours']:.1f} | {w['passes']} "
                f"| {w['det_growth_ha']:,.0f} | {_fmt(w['sim_growth_ha'], ',.0f')} "
                f"| {_fmt(w['det_bearing'], '.0f')} / {_fmt(w['sim_bearing'], '.0f')} "
                f"| {_fmt(w['direction_error'], '+.0f')} | {_fmt(w['growth_dice'], '.2f')} "
                f"| {_fmt(p and p.get('det_in_scar_ha'), ',.0f')} "
                f"| {_fmt(p and p['sim_ha'], ',.0f')} "
                f"| {_fmt(p and p.get('dice_in_scar'), '.2f')} |"
            )
        perims = ", ".join(
            f"{q['hours']:.1f} h {q['obs_ha']:,.0f} ha{' (held)' if q['held'] else ''}"
            for q in fm["perimeters"]
        )
        details.append(f"\nObserved perimeters: {perims}.")
    return "\n".join(rows + details)


def _fmt(v: Any, fmt: str, none: str = "–") -> str:
    return none if v is None else format(v, fmt)


def report_table(fires: dict[str, dict[str, Any]]) -> str:
    """Markdown: one row per fire (the N22 table)."""
    rows = [
        "| Fire | Dir. error, first / free median (°) | Wind toward vs obs. growth, first (°) "
        "| Growth area ratio (growth phase) | Free growth ratio | Growth Dice raw → rotated "
        "(free median) | Held: sim growth / beyond obs. area (ha; × final obs.) "
        "| NB in scar (agri.) | Ignition offset (m) | First perimeter in ignition region "
        "| Timing, first perimeter (h) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, s in fires.items():
        if "error" in s:
            rows.append(f"| {key} | {s['error']} |" + " |" * 9)
            continue
        fi = s["first"]
        w = None
        if fi["wind_toward"] is not None and fi["obs_bearing"] is not None:
            w = angle_diff(fi["wind_toward"], fi["obs_bearing"])
        ign = s["ignition"]
        t = fi["timing_error_hours"]
        late = f"> {s['intervals'][0]['timing_horizon_hours'] - fi['hours']:+.0f}"
        rows.append(
            f"| {key} | {_fmt(fi['direction_error'], '+.0f')} / "
            f"{_fmt(s['free_direction_error_abs_median'], '.0f')} | {_fmt(w, '+.0f')} "
            f"| {_fmt(s['growth_area_ratio'], '.2f')} | {_fmt(s['free_growth_ratio'], '.2f')} "
            f"| {_fmt(s['free_growth_dice_median'], '.2f')} → "
            f"{_fmt(s['free_rotated_growth_dice_median'], '.2f')} "
            f"| {s['held_intervals']} int., {s['held_sim_growth_ha']:,.0f} / "
            f"{s['held_excess_ha']:,.0f} ha ({_fmt(s['held_excess_ratio'], '.2f')}×) "
            f"| {s['fuel']['nb']:.0%} ({s['fuel']['agriculture']:.0%}) "
            f"| {_fmt(ign.get('offset_m'), ',.0f', 'n/a (perimeter start)')} "
            f"| {_fmt(ign.get('first_perimeter_in_region'), '.0%', 'n/a')} "
            f"| {_fmt(t, '+.1f', late)} |"
        )
    return "\n".join(rows)


def report_intervals(key: str, s: dict[str, Any]) -> str:
    """Markdown: per-interval detail of one fire."""
    rows = [
        f"\n#### {key}\n",
        "| h | Obs ha | Sim ha | Obs growth ha | Sim growth ha | Held | Bearing obs / sim (°) "
        "| Dir. err (°) | Wind toward (°), m/s | Growth Dice → rot. (rot °) | Dice "
        "| Sim reaches obs. area at (h) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in s["intervals"]:
        rows.append(
            f"| {r['prev_hours']:.1f}–{r['hours']:.1f} | {r['obs_ha']:,.0f} | {r['sim_ha']:,.0f} "
            f"| {r['obs_growth_ha']:,.0f} | {r['sim_growth_ha']:,.0f} "
            f"| {'yes' if r['held'] else ''} "
            f"| {_fmt(r['obs_bearing'], '.0f')} / {_fmt(r['sim_bearing'], '.0f')} "
            f"| {_fmt(r['direction_error'], '+.0f')} "
            f"| {_fmt(r['wind_toward'], '.0f')}, {_fmt(r['wind_speed'], '.1f')} "
            f"| {r['growth_dice']:.2f} → {r['rotated_growth_dice']:.2f} "
            f"({r['best_rotation']:+.0f}) | {r['dice']:.2f} "
            f"| {_fmt(r['sim_reach_hours'], '.1f', '> horizon')} |"
        )
    ign = s["ignition"]
    text = f"\nIgnition cell fuel {ign['fuel']}"
    if "offset_m" in ign:
        text += (
            f"; reported origin fuel {ign['origin_fuel']}, "
            f"{'inside' if ign['origin_in_first_perimeter'] else 'outside'} the first scored "
            f"perimeter, moved {ign['offset_m']:,.0f} m. The ignition cell's connected burnable "
            f"region is {ign['region_ha']:,.0f} ha and holds "
            f"{ign['first_perimeter_in_region']:.0%} of the first scored perimeter and "
            f"{ign['scar_in_region']:.0%} of the last"
        )
    text += f". Scar fuel: {', '.join(f'{k} {v:.1%}' for k, v in s['fuel'].items() if v)}."
    rows.append(text)
    return "\n".join(rows)


def run_set(
    set_name: str,
    keys: Sequence[str] | None = None,
    *,
    seeds: int = 3,
    max_hours: float | None = None,
    workers: int = 1,
    progress=None,
    weather_model: str = "era5",
    wind_model: str = "uniform",
    wind_mesh: float = 120.0,
    ignition: str = "nearest",
    firms: bool = False,
    knobs: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Diagnose every scored fire of a set (or ``keys``) over ember seeds ``0 .. seeds-1``,
    with the replay's ``weather_model``, ``wind_model``, ``wind_mesh`` and ``ignition``
    (:class:`simfire.replay.ReplayConfig`). With ``firms`` each run is also compared with
    the fire's cached FIRMS detections (``firms`` per fire, :func:`summarize_firms`).
    ``knobs`` are further :class:`~simfire.replay.ReplayConfig` fields for every run (the
    calibration knobs, e.g. ``wind_factor`` or ``ros_factor``; :mod:`simfire.refit`).

    Reads fires, LANDFIRE and weather through the cache like :mod:`simfire.calibrate`. A fire
    whose data can't be loaded is reported with an ``error`` and skipped."""
    from simfire import calibrate
    from simfire.data import fire_set

    say = progress or (lambda msg: None)
    hours = max_hours or fire_set.SET_MAX_HOURS
    options = {
        "weather_model": weather_model,
        "wind_model": wind_model,
        "wind_mesh": wind_mesh,
        "ignition": ignition,
    }
    if clash := sorted(set(knobs or {}) & {*options, "max_hours", "seed", "start"}):
        raise ValueError(f"knobs can't set {clash}")
    options.update(knobs or {})
    entries = [f for f in fire_set.get(set_name) if f.scored]
    if keys:
        unknown = sorted(set(keys) - {f.key for f in entries})
        if unknown:
            raise ValueError(f"no scored fire {', '.join(unknown)} in set {set_name!r}")
        entries = [f for f in entries if f.key in keys]
    out: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for f in entries:
            try:
                # Fail early, in this process, if not cached.
                _, rec, _, _ = calibrate._load(f.key, set_name, weather_model)
                if firms:
                    load_firms(rec, f.bbox)
            except Exception as e:  # noqa: BLE001 (report and skip a fire without data)
                out[f.key] = {"error": f"no cached data ({type(e).__name__}: {e})"[:300]}
                say(f"{f.key}: skipped, {out[f.key]['error']}")
                continue
            task = (set_name, f.key, hours, options, firms)
            futures[f.key] = [
                pool.submit(_run_one, (*task[:2], s, *task[2:])) for s in range(seeds)
            ]
        for key, fs in futures.items():
            t0 = time.perf_counter()
            runs = [fu.result() for fu in fs]
            out[key] = summarize(runs)
            if firms:
                out[key]["firms"] = summarize_firms([r.pop("firms") for r in runs])
            out[key]["grid"] = runs[0]["grid"]
            out[key]["runs"] = runs
            say(f"{key}: done ({time.perf_counter() - t0:.0f} s waiting)")
    return {k: out[k] for k in [f.key for f in entries] if k in out}


def markdown(
    set_name: str, fires: dict[str, dict[str, Any]], seeds: int, options: dict | None = None
) -> str:
    opts = {**OPTIONS, **(options or {})}
    cond = f"{opts['weather_model']} weather, {opts['wind_model']} wind"
    if opts["wind_model"] == "terrain":
        cond += f" ({opts['wind_mesh']:g} m mesh)"
    cond += f", {opts['ignition']} ignition"
    parts = [
        f"## {set_name} set: error breakdown, {seeds} seeds, {cond}, untuned\n",
        "Directions are degrees clockwise from true north; errors are simulated minus observed. "
        "Timing is the hour the simulation first covers the observed area minus the perimeter "
        "hour (negative: early). Medians over seeds.\n",
        report_table(fires),
    ]
    for key, s in fires.items():
        if "error" not in s:
            parts.append(report_intervals(key, s))
    if any("firms" in s for s in fires.values()):
        parts.append(report_firms(fires))
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="simfire diagnose", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    return run(ap.parse_args(argv))


def add_arguments(ap) -> None:
    ap.add_argument("--set", default="fit", help="fire set (simfire.data.fire_set), e.g. fit")
    ap.add_argument("--only", help="comma-separated fire keys (default: every scored fire)")
    ap.add_argument("--seeds", type=int, default=3, help="ember seeds per fire")
    ap.add_argument("--max-hours", type=float, help="score perimeters up to this hour (120)")
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument(
        "--ignition",
        choices=["region", "nearest"],
        default=OPTIONS["ignition"],
        help="ignition rule for origin starts (as simfire replay --ignition)",
    )
    from simfire.data.weather import MODELS

    ap.add_argument(
        "--weather-model",
        choices=sorted(MODELS),
        default=OPTIONS["weather_model"],
        help="hourly weather source (as simfire replay --weather-model)",
    )
    ap.add_argument(
        "--wind-model",
        choices=["uniform", "terrain"],
        default=OPTIONS["wind_model"],
        help="as simfire replay --wind-model",
    )
    ap.add_argument(
        "--wind-mesh",
        type=float,
        default=OPTIONS["wind_mesh"],
        help="terrain wind mesh spacing, m (with --wind-model terrain)",
    )
    ap.add_argument(
        "--firms",
        action="store_true",
        help="also compare each run with cached NASA FIRMS VIIRS detections (simfire firms "
        "fetches them; opt-in, N28)",
    )
    ap.add_argument("--json", help="write every number here")
    ap.add_argument("--md", help="write the markdown report here")


def run(args) -> int:
    def say(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    if args.seeds < 1 or args.workers < 1:
        raise SystemExit("--seeds and --workers must be >= 1")
    if args.wind_model != "terrain" and args.wind_mesh != OPTIONS["wind_mesh"]:
        raise SystemExit("--wind-mesh sets the terrain wind mesh (--wind-model terrain)")
    keys = args.only.split(",") if args.only else None
    options = {k: getattr(args, k) for k in OPTIONS}
    t0 = time.perf_counter()
    fires = run_set(
        args.set,
        keys,
        seeds=args.seeds,
        max_hours=args.max_hours,
        workers=args.workers,
        progress=say,
        firms=getattr(args, "firms", False),
        **options,
    )
    md = markdown(args.set, fires, args.seeds, options)
    print(md)
    say(f"done in {time.perf_counter() - t0:.0f} s")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md + "\n")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        report = {"set": args.set, "seeds": args.seeds, **options, "fires": fires}
        if getattr(args, "firms", False):
            report["firms"] = True
        Path(args.json).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
