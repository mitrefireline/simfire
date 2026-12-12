"""Calibrate a few global knobs of the replay on the fit fires, then score the held-out set.

Run it with ``uv run python -m simfire.calibrate`` (``--help`` for options). It needs the
fit and held-out fires' records, LANDFIRE clips and weather in the cache; anything missing
is downloaded once (LANDFIRE needs the email set up as for ``simfire fetch``).

The knobs (:class:`simfire.replay.ReplayConfig`) are global: one value for every fire, no
per-fire tuning.

* ``ember_rate``: embers per MW of fireline intensity per m of front.
* ``wind_factor``: multiplier on the 20-ft wind, a stand-in for a global wind adjustment
  factor (it also scales the crown-fire and spotting winds).
* ``rh_offset``: percentage points added to relative humidity, a stand-in for a dead fuel
  moisture offset (the engine has no such knob; with the moisture model on, dead moisture
  follows the humidity).

The search is a coordinate search over fixed grids (:data:`GRID`): starting from the
untuned model (:data:`START`), each knob in turn is set to its best grid value with the
others held, for up to ``--passes`` passes or until a pass changes nothing. A candidate
replaces the current value only if it scores strictly higher, so ties keep the current
value and the result does not depend on timing. The score (:data:`OBJECTIVE`) is the mean
over fit fires of each fire's median Dice over its *growth phase*: its scored perimeters up
to the first that reaches 90% of its largest scored area (:func:`growth_phase`). Later
perimeters mostly measure containment, which the simulation does not model, and scoring
them would reward knobs that slow every fire down. Per perimeter, Dice is the median over
ember seeds ``0 .. seeds-1``. Every run is seeded, so the whole procedure is reproducible.

Reports give the growth-phase scores and the all-perimeter ones that ``simfire replay
--set`` prints (median Dice over perimeters to 120 h), before and after, per fire.

Only after the search ends are the held-out fires replayed, once with the untuned model and
once with the fitted knobs. Nothing from the held-out runs feeds back into the search.

The procedure and the latest numbers are in ``docs/calibration.md``. Engine changes move
the numbers; rerun this after any change to spread, moisture or spotting.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

#: The engine's default ember rate (``Simulation(ember_rate=...)``), the untuned value.
ENGINE_EMBER_RATE = 0.005

#: Starting point: the untuned model.
START: dict[str, float] = {"ember_rate": ENGINE_EMBER_RATE, "wind_factor": 1.0, "rh_offset": 0.0}

#: Candidate values per knob, searched in this order.
GRID: dict[str, tuple[float, ...]] = {
    "ember_rate": (0.0, 0.0025, 0.005, 0.01, 0.02),
    "wind_factor": (0.6, 0.8, 1.0, 1.2, 1.4),
    "rh_offset": (-10.0, 0.0, 10.0, 20.0),
}


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---- one replay, in a worker process ----------------------------------------------------

_LOADED: dict[tuple[str, str], Any] = {}


def _load(key: str, set_name: str, weather_model: str = "era5"):
    """(set entry, fire record, scenario, weather) for one fire, cached per process. The
    weather is from ``weather_model`` (``ReplayConfig.weather_model``)."""
    if (key, weather_model) not in _LOADED:
        from simfire import replay
        from simfire.data import fire_set, fires, landfire
        from simfire.scenario import Scenario

        f = next(e for e in fire_set.get(set_name) if e.key == key)
        rec = fires.fetch(f.irwin_id)
        scn = Scenario.from_landfire(f.bbox, name=f.key, layers=landfire.prefire_layers(f.year))
        cfg = dataclasses.replace(_config(f, {}, 0), weather_model=weather_model)
        wx = replay.fetch_weather(rec, cfg)
        _LOADED[key, weather_model] = (f, rec, scn, wx)
    return _LOADED[key, weather_model]


def _config(f, knobs: dict[str, float], seed: int):
    from simfire import replay
    from simfire.data import fire_set

    return replay.ReplayConfig(start=f.start, max_hours=fire_set.SET_MAX_HOURS, seed=seed, **knobs)


def _run_one(task: tuple[str, str, tuple[tuple[str, float], ...], int]) -> dict[str, Any]:
    """Replay one fire with one set of knobs and one ember seed; the observations as dicts."""
    set_name, key, knobs, seed = task
    from simfire import replay

    f, rec, scn, wx = _load(key, set_name)
    res = replay.run(rec, scn, wx, _config(f, dict(knobs), seed))
    return {
        "observations": [
            {**dataclasses.asdict(o), "time": o.time.isoformat()} for o in res.observations
        ]
    }


# ---- scoring ------------------------------------------------------------------------------


#: A fire's growth phase ends at the first scored perimeter whose observed area reaches this
#: fraction of the largest observed area scored. Later perimeters mostly measure containment,
#: which the simulation doesn't model (no suppression), so the fit objective leaves them out.
GROWTH_FRACTION = 0.9


def growth_phase(obs_ha) -> int:
    """How many leading perimeters (areas ``obs_ha``, oldest first) are the growth phase.

    Not the same as :func:`simfire.replay.free_phase` (N24), which ends before the first
    perimeter that grew < 5% over the largest earlier one. The growth phase looks ahead to the
    largest area and can end while the fire still grows (Thompson, Kartar) or run past a
    stall (Lake, Airport). N2's fit objective and its recorded numbers use this one, so it stays."""
    obs_ha = np.asarray(obs_ha, dtype=float)
    return int(np.argmax(obs_ha >= GROWTH_FRACTION * obs_ha.max())) + 1


def fire_score(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Skill of one fire over its seeds. Per perimeter, the median over seeds of Dice and of
    the simulated area. Then, over all scored perimeters: the median Dice (``dice_median``,
    as in :func:`simfire.replay.ensemble_summary`), the last Dice and the last area ratio
    (simulated / observed); and over the growth phase (:func:`growth_phase`): the median
    Dice (``growth_dice``) and the area ratio at its last perimeter (``growth_area_ratio``).
    """
    obs = [r["observations"] for r in runs]
    dice = np.median([[o["dice"] for o in ob] for ob in obs], axis=0)
    sim_ha = np.median([[o["sim_ha"] for o in ob] for ob in obs], axis=0)
    obs_ha = np.array([o["obs_ha"] for o in obs[0]])
    ratio = sim_ha / np.maximum(obs_ha, 1e-9)
    n = growth_phase(obs_ha)
    return {
        "hours": [round(o["hours"], 2) for o in obs[0]],
        "obs_ha": obs_ha.tolist(),
        "sim_ha": sim_ha.tolist(),
        "dice": dice.tolist(),
        "area_ratio": ratio.tolist(),
        "growth_perimeters": n,
        "growth_dice": float(np.median(dice[:n])),
        "growth_area_ratio": float(ratio[n - 1]),
        "dice_median": float(np.median(dice)),
        "dice_last": float(dice[-1]),
        "area_ratio_last": float(ratio[-1]),
        "edge_runs": sum(any(o["sim_at_edge"] for o in ob) for ob in obs),
        "runs": len(obs),
    }


def _geomean(xs) -> float:
    return float(math.exp(np.mean(np.log(np.maximum(xs, 1e-6)))))


def set_score(fires: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Summary over fires. ``growth_dice_mean`` (the fit objective) is the mean of per-fire
    growth-phase Dice; ``dice_mean`` and ``dice_median`` summarize per-fire median Dice over
    all scored perimeters (the held-out set's headline number). Area ratios are geometric
    means over fires (1 = right size on average; misses in both directions can cancel)."""
    f = list(fires.values())
    return {
        "growth_dice_mean": float(np.mean([s["growth_dice"] for s in f])),
        "dice_mean": float(np.mean([s["dice_median"] for s in f])),
        "dice_median": float(np.median([s["dice_median"] for s in f])),
        "growth_area_ratio_geomean": _geomean([s["growth_area_ratio"] for s in f]),
        "area_ratio_geomean": _geomean([s["area_ratio_last"] for s in f]),
    }


#: The score the search maximizes (a key of :func:`set_score`).
OBJECTIVE = "growth_dice_mean"


class Evaluator:
    """Scores knob settings on a fire set, remembering every result."""

    def __init__(self, set_name: str, keys: list[str], seeds: int, pool: ProcessPoolExecutor):
        self.set_name, self.keys, self.seeds, self.pool = set_name, keys, seeds, pool
        self.cache: dict[tuple, dict[str, Any]] = {}

    def __call__(self, knobs: dict[str, float]) -> dict[str, Any]:
        k = tuple(sorted(knobs.items()))
        if k not in self.cache:
            t0 = time.perf_counter()
            tasks = [(self.set_name, key, k, s) for key in self.keys for s in range(self.seeds)]
            out = list(self.pool.map(_run_one, tasks))  # results in task order
            fires = {
                key: fire_score(out[i * self.seeds : (i + 1) * self.seeds])
                for i, key in enumerate(self.keys)
            }
            self.cache[k] = {"knobs": dict(knobs), "fires": fires, **set_score(fires)}
            r = self.cache[k]
            _say(
                f"  {self.set_name} {_fmt(knobs)}: growth Dice {r['growth_dice_mean']:.4f} "
                f"(area ratio {r['growth_area_ratio_geomean']:.2f}), all-perimeter Dice "
                f"{r['dice_mean']:.4f} ({time.perf_counter() - t0:.0f} s)"
            )
        return self.cache[k]


def _fmt(knobs: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in knobs.items())


def coordinate_search(
    evaluate, start: dict[str, float], grid: dict[str, tuple[float, ...]], passes: int
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Maximize ``evaluate(knobs)[OBJECTIVE]`` one knob at a time over ``grid``.

    Returns the best knobs and the trace of every (pass, knobs, score) step.
    """
    best = dict(start)
    best_score = evaluate(best)[OBJECTIVE]
    trace = [{"pass": 0, "knobs": dict(best), OBJECTIVE: best_score}]
    for p in range(1, passes + 1):
        changed = False
        for name, values in grid.items():
            for v in values:
                cand = {**best, name: v}
                score = evaluate(cand)[OBJECTIVE]
                trace.append({"pass": p, "knobs": cand, OBJECTIVE: score})
                if score > best_score:
                    best, best_score, changed = cand, score, True
        if not changed:
            break
    return best, trace


# ---- report -------------------------------------------------------------------------------


def _table(title: str, before: dict[str, Any], after: dict[str, Any]) -> str:
    rows = [
        f"\n{title} (untuned -> fitted)",
        "",
        "| Fire | Growth Dice | Growth area ratio | Dice median, all | Dice last | "
        "Area ratio last |",
        "|---|---|---|---|---|---|",
    ]

    def pair(key: str, fmt: str, b: dict, a: dict) -> str:
        return f"{b[key]:{fmt}} → {a[key]:{fmt}}"

    for key, b in before["fires"].items():
        a = after["fires"][key]
        rows.append(
            f"| {key} ({b['growth_perimeters']}/{len(b['hours'])}) "
            f"| {pair('growth_dice', '.3f', b, a)} | {pair('growth_area_ratio', '.2f', b, a)} "
            f"| {pair('dice_median', '.3f', b, a)} | {pair('dice_last', '.3f', b, a)} "
            f"| {pair('area_ratio_last', '.2f', b, a)} |"
        )
    rows.append(
        f"| **mean** (area ratios: geometric mean) "
        f"| {pair('growth_dice_mean', '.3f', before, after)} "
        f"| {pair('growth_area_ratio_geomean', '.2f', before, after)} "
        f"| {pair('dice_mean', '.3f', before, after)} | "
        f"| {pair('area_ratio_geomean', '.2f', before, after)} |"
    )
    rows.append(f"| **median** | | | {pair('dice_median', '.3f', before, after)} | | |")
    rows.append("\n(n/m after a fire: n of its m scored perimeters are the growth phase.)")
    return "\n".join(rows)


def _per_perimeter(title: str, before: dict[str, Any], after: dict[str, Any]) -> str:
    rows = [
        f"\n{title}: Dice and simulated/observed area per perimeter (untuned -> fitted; "
        "* growth phase)"
    ]
    for key, b in before["fires"].items():
        a = after["fires"][key]
        rows.append(f"  {key}")
        for i, h in enumerate(b["hours"]):
            mark = "*" if i < b["growth_perimeters"] else " "
            rows.append(
                f"   {mark}{h:6.1f} h  obs {b['obs_ha'][i]:9,.0f} ha  Dice {b['dice'][i]:.3f} -> "
                f"{a['dice'][i]:.3f}  area ratio {b['area_ratio'][i]:5.2f} -> "
                f"{a['area_ratio'][i]:5.2f}"
            )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    from simfire.data import fire_set

    ap = argparse.ArgumentParser(prog="python -m simfire.calibrate", description=__doc__)
    ap.add_argument("--fit", default="fit", help="fire set to fit on")
    ap.add_argument("--holdout", default="holdout", help="fire set to score before and after")
    ap.add_argument("--only", help="comma-separated fit-set keys to use (default: all)")
    ap.add_argument("--seeds", type=int, default=2, help="ember seeds per fit replay")
    ap.add_argument("--holdout-seeds", type=int, default=3, help="ember seeds per held-out replay")
    ap.add_argument("--passes", type=int, default=2, help="coordinate-search passes")
    ap.add_argument(
        "--workers", type=int, default=min(3, os.cpu_count() or 1), help="parallel replays"
    )
    ap.add_argument("--no-holdout", action="store_true", help="fit only")
    ap.add_argument("--json", help="write every score and the search trace here")
    args = ap.parse_args(argv)
    if args.seeds < 1 or args.holdout_seeds < 1 or args.passes < 1 or args.workers < 1:
        ap.error("--seeds, --holdout-seeds, --passes and --workers must be >= 1")

    fit_keys = [f.key for f in fire_set.get(args.fit) if f.scored]
    if args.only:
        only = args.only.split(",")
        if unknown := set(only) - set(fit_keys):
            ap.error(f"not in set {args.fit}: {sorted(unknown)}")
        fit_keys = [k for k in fit_keys if k in only]
    hold = fire_set.get(args.holdout)
    hold_keys = [f.key for f in hold if f.scored]
    shared = {f.irwin_id for f in fire_set.get(args.fit) if f.key in fit_keys} & {
        f.irwin_id for f in hold
    }
    if shared:
        ap.error(f"fit and held-out sets share fires {sorted(shared)}; refusing to calibrate")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        _say(f"fitting on {args.fit} ({', '.join(fit_keys)}), {args.seeds} seeds per fire")
        fit = Evaluator(args.fit, fit_keys, args.seeds, pool)
        best, trace = coordinate_search(fit, START, GRID, args.passes)
        _say(f"fitted: {_fmt(best)}")
        report: dict[str, Any] = {
            "procedure": {
                "fit_set": args.fit,
                "fit_fires": fit_keys,
                "seeds": args.seeds,
                "passes": args.passes,
                "start": START,
                "grid": GRID,
                "objective": OBJECTIVE,
                "growth_fraction": GROWTH_FRACTION,
            },
            "fitted": best,
            "trace": trace,
            "fit": {"untuned": fit(START), "fitted": fit(best)},
        }
        print(f"fitted knobs: {_fmt(best)}")
        print(_table(f"fit set ({args.fit}, {args.seeds} seeds)", fit(START), fit(best)))
        if not args.no_holdout:
            _say(f"scoring {args.holdout} ({len(hold_keys)} fires), {args.holdout_seeds} seeds")
            held = Evaluator(args.holdout, hold_keys, args.holdout_seeds, pool)
            report["holdout"] = {"untuned": held(START), "fitted": held(best)}
            print(
                _table(
                    f"held-out set ({args.holdout}, {args.holdout_seeds} seeds)",
                    held(START),
                    held(best),
                )
            )
            print(_per_perimeter("held-out", held(START), held(best)))
        print(_per_perimeter("fit", fit(START), fit(best)))
    _say(f"done in {time.perf_counter() - t0:.0f} s")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
