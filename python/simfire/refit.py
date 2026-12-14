"""Refit global replay knobs on the fit set's free phase (N27, calibration round two).

Run it with ``simfire refit`` or ``uv run python -m simfire.refit`` (``--help`` for options).
It reads the fit and held-out fires, LANDFIRE clips, ERA5 and HRRR weather and (for the
diagnostics) NASA FIRMS detections from the cache; :mod:`simfire.calibrate` loads them.

What changed from N2 (:mod:`simfire.calibrate`):

* **Objective:** the mean over fit fires of the *free-phase* Dice (N24,
  :meth:`simfire.replay.ReplayResult.phases`): per perimeter the median Dice over ember
  seeds, then the median over the perimeters before the observed fire was first held. Runs
  stop after the free phase (``ReplayConfig.score_until="held"``), so held overshoot, which
  the model can't get right without suppression, is never scored.
* **Reported alongside, not fitted:** rate, as the free-phase area ratio (simulated /
  observed at the last free perimeter, median over seeds; geometric mean over fires, 1 =
  right size), and direction, as the absolute error of the simulated growth's centroid
  bearing from the ignition cell against the observed growth's, over free intervals
  (:func:`simfire.diagnose.intervals`; median per fire, mean over fires). NASA FIRMS
  detections are a diagnostic only (``--stage diagnose``): their footprint covers 43-95% of
  the fit scars, so they can't measure area.
* **Knobs** (:data:`START`, :data:`GRID`; one value per knob for every fire):
  ``wind_factor`` (multiplier on the 20-ft wind), ``ros_all`` (multiplier on the surface
  spread rate in every fuel), ``ros_GR``, ``ros_GS``, ``ros_SH`` and ``ros_T`` (a further
  multiplier per fuel group: grass, grass-shrub, shrub, and timber understory and litter
  together; :data:`GROUP_KNOBS`, :data:`simfire.replay.FUEL_GROUPS`) and ``ember_rate``.
  The rate multipliers reach the engine as ``ReplayConfig.ros_factor``, applied to the
  Rothermel rate, not inside it. Slash (SB) gets ``ros_all`` only: no fit scar has any.
* **Conditions:** the weather source, ``era5`` or ``hrrr`` (:data:`CONDITIONS`), is a
  condition searched separately, not a knob fitted per fire.
* **Models** (:data:`MODELS`): ``global`` searches wind, ``ros_all`` and ember rate;
  ``group`` adds the four group multipliers.

Each (condition, model) is a coordinate search (:func:`simfire.calibrate.coordinate_search`
rules: each knob in turn takes its best grid value with the others held, ties keep the
current value, up to ``--passes`` passes). One knob's candidates are run together, which
gives the same result as one at a time. The *selected* setting is the (condition, model)
with the best fit-set objective; ties go to the earlier condition and model in
:data:`CONDITIONS` and :data:`MODELS`.

With six fit fires a search can fit noise, so the procedure is also cross-validated, leave
one fire out: for each fit fire, every (condition, model) search and the selection are rerun
on the other five, and the left-out fire is scored with what they chose. The LOFO mean is
the honest estimate of what the procedure gains on a new fire; the in-sample mean is not.

Stages (``--stage``): ``fit`` (the searches and LOFO, fit set only), ``diagnose`` (full
replays to 120 h with ``simfire diagnose --firms`` numbers, for the untuned ERA5 and HRRR
models and the selected setting) and ``holdout`` (the held-out set, once, untuned ERA5
against the selected setting, for the record; nothing from it feeds back). ``all`` runs the
three in order.

Every run is seeded, so the procedure is reproducible. Finished runs are kept in
``--cache-dir`` (one JSON file per fire, seed and replay setting), so an interrupted
procedure resumes where it stopped. Clear that directory after any engine change.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from simfire.calibrate import ENGINE_EMBER_RATE

#: Weather sources searched, in tie-break order (``ReplayConfig.weather_model``).
CONDITIONS = ("era5", "hrrr")

#: Fuel groups (:data:`simfire.replay.FUEL_GROUPS`) each group multiplier sets.
GROUP_KNOBS: dict[str, tuple[str, ...]] = {
    "ros_GR": ("GR",),
    "ros_GS": ("GS",),
    "ros_SH": ("SH",),
    "ros_T": ("TU", "TL"),
}

#: Starting point and the untuned model: plain weather, plain spread, the engine's ember rate.
START: dict[str, float] = {
    "wind_factor": 1.0,
    "ros_all": 1.0,
    **dict.fromkeys(GROUP_KNOBS, 1.0),
    "ember_rate": ENGINE_EMBER_RATE,
}

#: Candidate values per knob, searched in this order. Coarse, to fit about 3,000 replays (a
#: few hours on 12 cores); the factors step by about 1.4x.
GRID: dict[str, tuple[float, ...]] = {
    "wind_factor": (0.5, 0.7, 0.85, 1.0, 1.2),
    "ros_all": (0.35, 0.5, 0.7, 1.0, 1.4, 2.0),
    **dict.fromkeys(GROUP_KNOBS, (0.5, 0.7, 1.0, 1.4, 2.0)),
    "ember_rate": (0.0, ENGINE_EMBER_RATE, 0.01),
}

#: Knobs each model searches, in tie-break order; the rest stay at :data:`START`.
MODELS: dict[str, tuple[str, ...]] = {
    "global": ("wind_factor", "ros_all", "ember_rate"),
    "group": ("wind_factor", "ros_all", *GROUP_KNOBS, "ember_rate"),
}

#: The score the searches maximize (a key of :func:`set_score`).
OBJECTIVE = "free_dice_mean"


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _fmt(knobs: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v:g}" for k, v in knobs.items() if v != START.get(k))


def replay_options(knobs: dict[str, float]) -> dict[str, Any]:
    """The :class:`~simfire.replay.ReplayConfig` fields for a knob setting: ``wind_factor``,
    ``ember_rate`` and ``ros_factor`` (per fuel group, ``ros_all`` times the group's own
    multiplier; groups at exactly 1 left out, so the untuned model has ``ros_factor=None``).
    Two settings with the same fields run the same replay."""
    from simfire.replay import FUEL_GROUPS

    k = {**START, **knobs}
    if unknown := sorted(set(knobs) - set(START)):
        raise ValueError(f"unknown knobs {unknown}")
    per_group = dict.fromkeys(FUEL_GROUPS, 1.0)
    for name, groups in GROUP_KNOBS.items():
        for g in groups:
            per_group[g] = k[name]
    ros = {g: round(k["ros_all"] * f, 9) for g, f in per_group.items()}
    ros = {g: f for g, f in ros.items() if f != 1.0}
    return {
        "wind_factor": float(k["wind_factor"]),
        "ember_rate": float(k["ember_rate"]),
        "ros_factor": ros or None,
    }


# ---- runs ---------------------------------------------------------------------------------


#: Fuel spin-ups per (set, fire, weather model) in this worker process. None of the knobs
#: searched here reaches the moisture model before ignition, so every run of a fire under
#: one weather source resumes the same state (``replay.run(spinup=...)``, exact).
_SPINUP: dict[tuple[str, str, str], dict[str, Any]] = {}


def _free_run(task: tuple[str, str, str, int, str]) -> dict[str, Any]:
    """One free-phase replay in a worker process: (set, fire key, weather model, seed, replay
    options as JSON). Per scored perimeter: hours, Dice, simulated and observed area, and the
    direction error of the interval's growth (simulated minus observed centroid bearing from
    the ignition cell, degrees; None when either growth is too small to have one)."""
    from simfire import calibrate, diagnose, replay

    set_name, key, weather_model, seed, options = task
    f, rec, scn, wx = calibrate._load(key, set_name, weather_model)
    cfg = dataclasses.replace(
        calibrate._config(f, {}, seed),
        weather_model=weather_model,
        score_until="held",
        **json.loads(options),
    )
    state = _SPINUP.get((set_name, key, weather_model))
    res = replay.run(rec, scn, wx, cfg, keep_spinup=state is None, spinup=state)
    if state is None:
        _SPINUP[set_name, key, weather_model] = res.spinup
    land = scn.landscape
    rows = diagnose.intervals(
        res.observed,
        res.sim.arrival,
        [o.hours for o in res.observations],
        res.ignition_minutes,
        res.ignition_cell,
        cell_ha=land.cell_size**2 / 1e4,
        rotation=scn.grid_rotation(),
        angles=(0,),
    )
    return {
        "hours": [o.hours for o in res.observations],
        "dice": [o.dice for o in res.observations],
        "sim_ha": [o.sim_ha for o in res.observations],
        "obs_ha": [o.obs_ha for o in res.observations],
        "sim_at_edge": [o.sim_at_edge for o in res.observations],
        "direction_error": [r["direction_error"] for r in rows],
    }


_CODE_VERSION: str | None = None


def code_version() -> str:
    """The package version plus a hash of the code a replay runs: every ``simfire`` Python
    source and the compiled engine (``simfire._core``). Part of the run cache key, so a run
    stored by other code is never reused (a docs-only commit keeps the cache)."""
    global _CODE_VERSION
    if _CODE_VERSION is None:
        import simfire
        from simfire import _core

        root = Path(simfire.__file__).parent
        h = hashlib.sha256()
        for f in [*sorted(root.rglob("*.py")), Path(_core.__file__)]:
            h.update(str(f.relative_to(root)).encode() + b"\0" + f.read_bytes())
        _CODE_VERSION = f"{simfire.__version__}+{h.hexdigest()[:16]}"
    return _CODE_VERSION


def git_state() -> dict[str, Any] | None:
    """The git commit the running ``simfire`` sources come from and whether tracked files
    differ from it (``{"sha": ..., "dirty": bool}``), for a report to record next to
    :func:`code_version`. The code version can't be rebuilt from a commit alone (the compiled
    engine isn't byte-reproducible), so this is the link back to git. None outside a git
    checkout (e.g. an installed wheel) or without git."""
    import subprocess

    import simfire

    root = Path(simfire.__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(
            # git from PATH, like a shell would find it; the arguments are fixed.
            ["git", "-C", str(root), *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        sha = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"sha": sha, "dirty": dirty}


def run_settings(set_name: str, fire: str, weather: str, knobs: dict[str, float], seed: int):
    """Everything a free-phase run depends on, as stored with it and hashed into its cache
    key: the code version, the fire-set entry, and the whole :class:`ReplayConfig`."""
    from simfire import calibrate
    from simfire.data import fire_set

    f = next(e for e in fire_set.get(set_name) if e.key == fire)
    cfg = dataclasses.replace(
        calibrate._config(f, {}, seed),
        weather_model=weather,
        score_until="held",
        **replay_options(knobs),
    )
    return {
        "code": code_version(),
        "set": set_name,
        "fire": dataclasses.asdict(f),
        "config": dataclasses.asdict(cfg),
    }


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to a temporary name beside ``path``, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class Runner:
    """Free-phase runs per (fire, weather, setting, seed), kept on disk in ``cache_dir`` (if
    given) and in memory. :meth:`ensure` runs whatever is missing in parallel. A stored run
    holds its :func:`run_settings`; its file name is their hash."""

    def __init__(self, set_name: str, seeds: int, pool: ProcessPoolExecutor, cache_dir=None):
        self.set_name, self.seeds, self.pool = set_name, seeds, pool
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.memory: dict[str, dict[str, Any]] = {}
        self.ran = 0

    def _key(self, fire: str, weather: str, knobs: dict[str, float], seed: int) -> str:
        settings = run_settings(self.set_name, fire, weather, knobs, seed)
        text = json.dumps(settings, sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    def _path(self, key: str) -> Path | None:
        return self.cache_dir / f"{key}.json" if self.cache_dir else None

    def _get(self, key: str) -> dict[str, Any] | None:
        if key not in self.memory and (p := self._path(key)) and p.exists():
            self.memory[key] = json.loads(p.read_text())["run"]
        return self.memory.get(key)

    def ensure(self, items: Sequence[tuple[str, str, dict[str, float]]]) -> None:
        """Run every seed of each (fire, weather, knobs) not yet stored."""
        todo: dict[str, tuple] = {}
        settings: dict[str, dict] = {}
        for fire, weather, knobs in items:
            for s in range(self.seeds):
                key = self._key(fire, weather, knobs, s)
                if key not in todo and self._get(key) is None:
                    options = json.dumps(replay_options(knobs), sort_keys=True)
                    todo[key] = (self.set_name, fire, weather, s, options)
                    settings[key] = run_settings(self.set_name, fire, weather, knobs, s)
        if not todo:
            return
        t0 = time.perf_counter()
        for key, out in zip(todo, self.pool.map(_free_run, todo.values()), strict=True):
            self.memory[key] = out
            if p := self._path(key):
                _write_atomic(p, json.dumps({"settings": settings[key], "run": out}, default=str))
        self.ran += len(todo)
        _say(f"  ran {len(todo)} replays in {time.perf_counter() - t0:.0f} s")

    def runs(self, fire: str, weather: str, knobs: dict[str, float]) -> list[dict[str, Any]]:
        self.ensure([(fire, weather, knobs)])
        return [self._get(self._key(fire, weather, knobs, s)) for s in range(self.seeds)]


# ---- scoring ------------------------------------------------------------------------------


def fire_score(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """One fire's free phase over its seeds (each run already cut at the free phase): per
    perimeter the median over seeds of Dice and simulated area; the free-phase Dice
    (``free_dice``, median over perimeters, as ``ReplayResult.phases``), the area ratio at
    the last free perimeter (``area_ratio``), the median absolute direction error over the
    intervals that have one (``direction_abs``; per interval the circular median over
    seeds), and the free-phase Dice of each seed alone (``seed_dice``)."""
    from simfire.diagnose import circular_median

    dice = np.median([r["dice"] for r in runs], axis=0)
    sim_ha = np.median([r["sim_ha"] for r in runs], axis=0)
    obs_ha = np.asarray(runs[0]["obs_ha"], float)
    errs = [
        circular_median([r["direction_error"][i] for r in runs], signed=True)
        for i in range(len(obs_ha))
    ]
    abs_errs = [abs(e) for e in errs if e is not None]
    return {
        "hours": [round(h, 2) for h in runs[0]["hours"]],
        "obs_ha": obs_ha.tolist(),
        "sim_ha": sim_ha.tolist(),
        "dice": dice.tolist(),
        "direction_error": errs,
        "free_perimeters": len(obs_ha),
        "free_dice": float(np.median(dice)),
        "area_ratio": float(sim_ha[-1] / max(obs_ha[-1], 1e-9)),
        "direction_abs": float(np.median(abs_errs)) if abs_errs else None,
        "seed_dice": [float(np.median(r["dice"])) for r in runs],
        "edge_runs": sum(any(r["sim_at_edge"]) for r in runs),
    }


def geomean(xs) -> float:
    return float(math.exp(np.mean(np.log(np.maximum(np.asarray(xs, float), 1e-6)))))


def set_score(fires: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Over fires: the objective (``free_dice_mean``), the geometric mean area ratio, the
    mean of the per-fire direction errors, and the objective computed from each seed alone
    (``seed_means``; their spread is the seed noise of the objective)."""
    f = list(fires.values())
    dirs = [s["direction_abs"] for s in f if s["direction_abs"] is not None]
    seeds = len(f[0]["seed_dice"])
    return {
        "free_dice_mean": float(np.mean([s["free_dice"] for s in f])),
        "area_ratio_geomean": geomean([s["area_ratio"] for s in f]),
        "direction_abs_mean": float(np.mean(dirs)) if dirs else None,
        "seed_means": [float(np.mean([s["seed_dice"][i] for s in f])) for i in range(seeds)],
    }


class Evaluator:
    """Scores (weather, knobs) on a subset of fires through a :class:`Runner`."""

    def __init__(self, runner: Runner, fires: Sequence[str], weather: str):
        self.runner, self.fires, self.weather = runner, list(fires), weather

    def many(self, settings: Sequence[dict[str, float]]) -> list[dict[str, Any]]:
        self.runner.ensure([(f, self.weather, k) for k in settings for f in self.fires])
        out = []
        for k in settings:
            fires = {f: fire_score(self.runner.runs(f, self.weather, k)) for f in self.fires}
            score = {"weather": self.weather, "knobs": dict(k), "fires": fires}
            out.append({**score, **set_score(fires)})
        return out

    def __call__(self, knobs: dict[str, float]) -> dict[str, Any]:
        return self.many([knobs])[0]


def coordinate_search(
    evaluate_many: Callable[[Sequence[dict[str, float]]], list[dict[str, Any]]],
    start: dict[str, float],
    grid: dict[str, tuple[float, ...]],
    knobs: Sequence[str],
    passes: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """:func:`simfire.calibrate.coordinate_search` over ``knobs`` only, with one knob's
    candidates scored in one call to ``evaluate_many`` (a list of settings in, their scores
    in the same order out). Candidates are then compared in grid order against the running
    best, strictly, as the one-at-a-time search does, so the result is the same."""
    best = dict(start)
    best_score = evaluate_many([best])[0][OBJECTIVE]
    trace = [{"pass": 0, "knobs": dict(best), OBJECTIVE: best_score}]
    for p in range(1, passes + 1):
        changed = False
        for name in knobs:
            cands = [{**best, name: v} for v in grid[name]]
            scores = [r[OBJECTIVE] for r in evaluate_many(cands)]
            for cand, score in zip(cands, scores, strict=True):
                trace.append({"pass": p, "knobs": cand, OBJECTIVE: score})
                if score > best_score:
                    best, best_score, changed = cand, score, True
        if not changed:
            break
    return best, trace


def search_all(
    runner: Runner, fires: Sequence[str], passes: int, label: str
) -> dict[tuple[str, str], dict[str, Any]]:
    """Every (condition, model) search on ``fires``: its best knobs, score and trace."""
    out = {}
    for weather in CONDITIONS:
        ev = Evaluator(runner, fires, weather)
        for model, knobs in MODELS.items():
            best, trace = coordinate_search(ev.many, START, GRID, knobs, passes)
            r = ev(best)
            out[weather, model] = {"knobs": best, "score": r, "trace": trace}
            _say(
                f"{label} {weather}/{model}: {_fmt(best) or 'untuned'}: free Dice "
                f"{r[OBJECTIVE]:.4f}, area ratio {r['area_ratio_geomean']:.2f}"
            )
    return out


def select(results: dict[tuple[str, str], dict[str, Any]]) -> tuple[str, str]:
    """The (condition, model) with the best objective; ties keep the earlier one."""
    best = None
    for weather in CONDITIONS:
        for model in MODELS:
            s = results[weather, model]["score"][OBJECTIVE]
            if best is None or s > best[0]:
                best = (s, (weather, model))
    return best[1]


def fit_stage(runner: Runner, fires: Sequence[str], passes: int) -> dict[str, Any]:
    """The searches on every fit fire, then leave-one-fire-out."""
    full = search_all(runner, fires, passes, "fit")
    chosen = select(full)
    untuned = {w: Evaluator(runner, fires, w)(START) for w in CONDITIONS}
    lofo: dict[str, Any] = {}
    for out in fires:
        rest = [f for f in fires if f != out]
        res = search_all(runner, rest, passes, f"without {out}")
        pick = select(res)
        per = {}
        for (weather, model), r in res.items():
            per[f"{weather}/{model}"] = {
                "knobs": r["knobs"],
                "fit_score": r["score"][OBJECTIVE],
                "left_out": fire_score(runner.runs(out, weather, r["knobs"])),
            }
        lofo[out] = {"selected": "/".join(pick), "conditions": per}
    return {
        "fires": list(fires),
        "untuned": untuned,
        "searches": {"/".join(k): v for k, v in full.items()},
        "selected": "/".join(chosen),
        "lofo": lofo,
    }


def lofo_table(fit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per (condition, model) and for the full selection (``selected``): the left-out fires'
    free-phase Dice, area ratio and direction error, each fire scored with the knobs fitted
    without it; means as in :func:`set_score`."""
    names = [f"{w}/{m}" for w in CONDITIONS for m in MODELS]
    out = {}
    for name in [*names, "selected"]:
        per = {}
        for fire, r in fit["lofo"].items():
            pick = r["selected"] if name == "selected" else name
            per[fire] = {**r["conditions"][pick]["left_out"], "setting": pick}
        out[name] = {"fires": per, **set_score(per)}
    return out


# ---- full replays, diagnostics and the held-out set ----------------------------------------


def full_stage(
    set_name: str,
    settings: dict[str, tuple[str, dict[str, float]]],
    *,
    seeds,
    workers,
    firms,
    keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """``simfire diagnose`` (optionally ``--firms``) on ``set_name`` for each named
    (weather, knobs) setting, to 120 h: all-perimeter and free-phase Dice, held overshoot,
    direction and FIRMS numbers per fire."""
    from simfire import diagnose

    out = {}
    for name, (weather, knobs) in settings.items():
        t0 = time.perf_counter()
        opts = replay_options(knobs)
        fires = diagnose.run_set(
            set_name,
            keys,
            seeds=seeds,
            workers=workers,
            progress=_say,
            weather_model=weather,
            firms=firms,
            knobs=opts,
        )
        for s in fires.values():
            s.pop("runs", None)
        out[name] = {"weather": weather, "knobs": knobs, "options": opts, "fires": fires}
        _say(f"{set_name} {name}: done in {time.perf_counter() - t0:.0f} s")
    return out


def full_fire_row(s: dict[str, Any]) -> dict[str, Any]:
    """The numbers the report uses from one fire's diagnose summary."""
    if "error" in s:
        return {"error": s["error"]}
    n = s["free_phase_perimeters"]
    row = {
        "dice_median": s["dice_median"],
        "free_phase_dice": s["free_phase_dice_median"],
        "free_area_ratio": s["intervals"][n - 1]["area_ratio"],
        "free_direction_abs": s["free_direction_error_abs_median"],
        "held_excess_ratio": s["held_excess_ratio"],
    }
    if fm := s.get("firms"):
        t = fm["timing_in_scar"]
        both, sim_only = t.get("cells_both") or 0, t.get("cells_sim_only") or 0
        row.update(
            firms_direction_abs=fm["window_direction_error_abs_median"],
            firms_timing_h=t["median_h"],
            firms_sim_only=sim_only / (both + sim_only) if both + sim_only else None,
            firms_dice_in_scar=fm["dice_in_scar_median"],
        )
    return row


def full_summary(fires: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = {k: full_fire_row(s) for k, s in fires.items()}
    ok = [r for r in rows.values() if "error" not in r]

    def mean(key):
        v = [r[key] for r in ok if r.get(key) is not None]
        return float(np.mean(v)) if v else None

    return {
        "fires": rows,
        "dice_mean": mean("dice_median"),
        "free_phase_dice_mean": mean("free_phase_dice"),
        "free_area_ratio_geomean": geomean([r["free_area_ratio"] for r in ok]),
        "free_direction_abs_mean": mean("free_direction_abs"),
        "firms_direction_abs_mean": mean("firms_direction_abs"),
        "firms_timing_h_mean": mean("firms_timing_h"),
        "firms_sim_only_mean": mean("firms_sim_only"),
    }


# ---- report -------------------------------------------------------------------------------


def _f(v, fmt: str) -> str:
    return "–" if v is None else format(v, fmt)


def _spread(seed_means: Sequence[float]) -> str:
    return f"{min(seed_means):.3f}–{max(seed_means):.3f}"


def full_table(title: str, full: dict[str, Any]) -> str:
    """Markdown: one row per fire, each cell the named settings' values in order."""
    names = list(full)
    sums = {n: full_summary(full[n]["fires"]) for n in names}

    def cell(key: str, fmt: str, fire: str | None = None) -> str:
        return " / ".join(
            _f((sums[n]["fires"][fire] if fire else sums[n]).get(key), fmt) for n in names
        )

    parts = [
        f"## {title}: " + " / ".join(names),
        "",
        "Dice all = median over every scored perimeter; free = median over the free phase; "
        "area = free-phase ratio at its last perimeter; dir = median abs. direction error "
        "over every interval not held, also after the free phase (as `simfire diagnose`), "
        "so it can differ from the fit tables' free-phase direction; FIRMS dir = median abs. "
        "overpass-window error; FIRMS late = simulated minus first detection inside the scar "
        "(h, median); sim-only = share of the scar cells the run reached that VIIRS never saw.",
        "",
        "| Fire | Dice all | Free Dice | Free area ratio | Dir (°) | Held excess (×) | "
        "FIRMS dir (°) | FIRMS late (h) | Sim-only |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fire, row in sums[names[0]]["fires"].items():
        if "error" in row:
            parts.append(f"| {fire} | {row['error']} |||||||")
            continue
        parts.append(
            f"| {fire} | {cell('dice_median', '.3f', fire)} "
            f"| {cell('free_phase_dice', '.3f', fire)} "
            f"| {cell('free_area_ratio', '.2f', fire)} "
            f"| {cell('free_direction_abs', '.0f', fire)} "
            f"| {cell('held_excess_ratio', '.2f', fire)} "
            f"| {cell('firms_direction_abs', '.0f', fire)} "
            f"| {cell('firms_timing_h', '+.1f', fire)} "
            f"| {cell('firms_sim_only', '.0%', fire)} |"
        )
    parts.append(
        f"| **mean** (area: geometric) | {cell('dice_mean', '.3f')} "
        f"| {cell('free_phase_dice_mean', '.3f')} "
        f"| {cell('free_area_ratio_geomean', '.2f')} "
        f"| {cell('free_direction_abs_mean', '.0f')} | "
        f"| {cell('firms_direction_abs_mean', '.0f')} "
        f"| {cell('firms_timing_h_mean', '+.1f')} | {cell('firms_sim_only_mean', '.0%')} |"
    )
    for n in names:
        parts.append(f"\n{n}: {full[n]['weather']}, {_fmt(full[n]['knobs']) or 'untuned'}")
    return "\n".join(parts)


def report(rep: dict[str, Any]) -> str:
    """Markdown tables of a :func:`main` report (any stages present)."""
    parts = []
    if fit := rep.get("fit"):
        parts += [
            f"## Fit set, free phase ({rep['seeds']} seeds; fires: {', '.join(fit['fires'])})",
            "",
            "Free-phase Dice is the objective; area ratio is a geometric mean over fires; "
            "direction is the mean over fires of the median absolute free-interval error (°). "
            "Seed range: the objective from each seed alone.",
            "",
            "| Setting | Knobs | Free-phase Dice (seed range) | Area ratio | Direction |",
            "|---|---|---|---|---|",
        ]
        for w, r in fit["untuned"].items():
            parts.append(
                f"| {w}, untuned | – | {r[OBJECTIVE]:.3f} ({_spread(r['seed_means'])}) "
                f"| {r['area_ratio_geomean']:.2f} | {_f(r['direction_abs_mean'], '.0f')} |"
            )
        for name, s in fit["searches"].items():
            r = s["score"]
            mark = " **(selected)**" if name == fit["selected"] else ""
            parts.append(
                f"| {name}{mark} | {_fmt(s['knobs']) or 'untuned'} "
                f"| {r[OBJECTIVE]:.3f} ({_spread(r['seed_means'])}) "
                f"| {r['area_ratio_geomean']:.2f} | {_f(r['direction_abs_mean'], '.0f')} |"
            )
        lt = lofo_table(fit)
        base = fit["untuned"]["era5"]
        parts += [
            "",
            "### Leave one fire out",
            "",
            "Each fire scored with the knobs (and, for `selected`, the condition and model) "
            "fitted on the other five.",
            "",
            "| Setting | LOFO free-phase Dice | Area ratio | Direction | In-sample | "
            "Untuned ERA5 |",
            "|---|---|---|---|---|---|",
        ]
        for name, r in lt.items():
            ins = (
                fit["searches"][fit["selected"]]["score"][OBJECTIVE]
                if name == "selected"
                else fit["searches"][name]["score"][OBJECTIVE]
            )
            parts.append(
                f"| {name} | {r[OBJECTIVE]:.3f} ({_spread(r['seed_means'])}) "
                f"| {r['area_ratio_geomean']:.2f} | {_f(r['direction_abs_mean'], '.0f')} "
                f"| {ins:.3f} | {base[OBJECTIVE]:.3f} |"
            )
        parts += [
            "",
            "Per fire (selected procedure): left-out fire, setting chosen without it, knobs, "
            "free-phase Dice untuned ERA5 → LOFO, area ratio, direction.",
            "",
            "| Fire | Chosen without it | Knobs | Free-phase Dice | Area ratio | Direction |",
            "|---|---|---|---|---|---|",
        ]
        for fire, r in lt["selected"]["fires"].items():
            b = base["fires"][fire]
            knobs = fit["lofo"][fire]["conditions"][r["setting"]]["knobs"]
            parts.append(
                f"| {fire} | {r['setting']} | {_fmt(knobs) or 'untuned'} "
                f"| {b['free_dice']:.3f} → {r['free_dice']:.3f} "
                f"| {b['area_ratio']:.2f} → {r['area_ratio']:.2f} "
                f"| {_f(b['direction_abs'], '.0f')} → {_f(r['direction_abs'], '.0f')} |"
            )
        sel = fit["searches"][fit["selected"]]["score"]
        parts += [
            "",
            f"### Per fire, in-sample: untuned ERA5 → selected ({fit['selected']})",
            "",
            "| Fire | Free perimeters | Free-phase Dice | Area ratio | Direction | Seed Dice "
            "(selected) |",
            "|---|---|---|---|---|---|",
        ]
        for fire, b in base["fires"].items():
            a = sel["fires"][fire]
            parts.append(
                f"| {fire} | {b['free_perimeters']} | {b['free_dice']:.3f} → {a['free_dice']:.3f} "
                f"| {b['area_ratio']:.2f} → {a['area_ratio']:.2f} "
                f"| {_f(b['direction_abs'], '.0f')} → {_f(a['direction_abs'], '.0f')} "
                f"| {', '.join(f'{d:.3f}' for d in a['seed_dice'])} |"
            )
    for stage, title in (
        ("diagnose", "Fit set, full replays to 120 h"),
        ("holdout", "Held-out set, once"),
    ):
        if full := rep.get(stage):
            parts += ["", full_table(f"{title} ({rep['seeds']} seeds)", full)]
    return "\n".join(parts)


# ---- command line --------------------------------------------------------------------------

STAGES = ("fit", "diagnose", "holdout")


def add_arguments(ap) -> None:
    ap.add_argument(
        "--stage", choices=[*STAGES, "all"], default="all", help="what to run (default: all)"
    )
    ap.add_argument("--fit", default="fit", help="fire set to fit on")
    ap.add_argument("--holdout", default="holdout", help="fire set scored once at the end")
    ap.add_argument("--only", help="comma-separated fit-set keys to use (default: all)")
    ap.add_argument("--seeds", type=int, default=3, help="ember seeds per replay")
    ap.add_argument("--passes", type=int, default=2, help="coordinate-search passes")
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument(
        "--out",
        default=str(Path.home() / ".cache" / "simfire" / "n27"),
        help="folder for report.json, report.md and the run cache (runs/)",
    )
    ap.add_argument(
        "--no-firms", action="store_true", help="skip the FIRMS comparison in the full replays"
    )


def run(args) -> int:
    from simfire.data import fire_set

    if min(args.seeds, args.passes, args.workers) < 1:
        raise SystemExit("--seeds, --passes and --workers must be >= 1")
    fit_keys = [f.key for f in fire_set.get(args.fit) if f.scored]
    if args.only:
        only = args.only.split(",")
        if unknown := set(only) - set(fit_keys):
            raise SystemExit(f"not in set {args.fit}: {sorted(unknown)}")
        fit_keys = [k for k in fit_keys if k in only]
    if len(fit_keys) < 2:
        raise SystemExit("leave-one-out needs at least two fit fires")
    hold_ids = {f.irwin_id for f in fire_set.get(args.holdout)}
    if shared := {f.irwin_id for f in fire_set.get(args.fit) if f.key in fit_keys} & hold_ids:
        raise SystemExit(f"fit and held-out sets share fires {sorted(shared)}")
    out = Path(args.out)
    path = out / "report.json"
    procedure = {
        "seeds": args.seeds,
        "fit_set": args.fit,
        "fit_fires": fit_keys,
        "holdout_set": args.holdout,
        "passes": args.passes,
        "start": START,
        "grid": {k: list(v) for k, v in GRID.items()},
        "models": {k: list(v) for k, v in MODELS.items()},
        "conditions": list(CONDITIONS),
        "group_knobs": {k: list(v) for k, v in GROUP_KNOBS.items()},
        "objective": OBJECTIVE,
        "code": code_version(),
    }
    stages = STAGES if args.stage == "all" else (args.stage,)
    rep: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    if "fit" in stages:
        rep = {}  # a new fit makes any earlier diagnose or held-out stage stale
    elif rep.get("procedure") is not None:
        old = {k: v for k, v in rep["procedure"].items() if k != "code"}
        if old != {k: v for k, v in procedure.items() if k != "code"}:
            diff = sorted(k for k in procedure if k != "code" and old.get(k) != procedure[k])
            raise SystemExit(
                f"{path} was made with other settings ({', '.join(diff)}); rerun --stage fit "
                "with these options, or use another --out"
            )
        if rep["procedure"].get("code") != procedure["code"]:
            _say(f"note: {path} was fitted with other code ({rep['procedure'].get('code')})")
    rep.setdefault("procedure", procedure)
    rep["seeds"] = args.seeds
    rep.setdefault("stages", {})
    # One engine thread per worker process (the engine's rayon pool would otherwise start a
    # thread per core in every worker). Results don't depend on it.
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if "fit" in stages:
            runner = Runner(args.fit, args.seeds, pool, out / "runs")
            rep["fit"] = fit_stage(runner, fit_keys, args.passes)
            rep["stages"]["fit"] = {
                "code": code_version(),
                "git": git_state(),
                "new_replays": runner.ran,
            }
            _say(f"fit stage: {runner.ran} new replays")
            _write_atomic(path, json.dumps(rep, indent=1))
    if "fit" not in rep and any(s in stages for s in ("diagnose", "holdout")):
        raise SystemExit("run --stage fit first: the later stages use its selected setting")
    sel = rep.get("fit", {}).get("selected")
    if sel:
        weather, _ = sel.split("/")
        knobs = rep["fit"]["searches"][sel]["knobs"]
    if "diagnose" in stages:
        settings = {
            "era5 untuned": ("era5", START),
            "hrrr untuned": ("hrrr", START),
            f"{sel} fitted": (weather, knobs),
        }
        rep["diagnose"] = full_stage(
            args.fit,
            settings,
            seeds=args.seeds,
            workers=args.workers,
            firms=not args.no_firms,
            keys=fit_keys,
        )
        rep["stages"]["diagnose"] = {"code": code_version(), "git": git_state()}
        _write_atomic(path, json.dumps(rep, indent=1))
    if "holdout" in stages:
        settings = {"era5 untuned": ("era5", START), f"{sel} fitted": (weather, knobs)}
        rep["holdout"] = full_stage(
            args.holdout,
            settings,
            seeds=args.seeds,
            workers=args.workers,
            firms=not args.no_firms,
        )
        rep["stages"]["holdout"] = {"code": code_version(), "git": git_state()}
        _write_atomic(path, json.dumps(rep, indent=1))
    md = report(rep)
    _write_atomic(out / "report.md", md + "\n")
    print(md)
    _say(f"done in {time.perf_counter() - t0:.0f} s; {out / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simfire refit", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
