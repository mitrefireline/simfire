"""Choose the wind-perturbation spread of replay ensembles on the fit set (N25).

Run it with ``simfire ensemble-fit`` or ``uv run python -m simfire.ensemble_fit`` (``--help``
for options). It reads the fit and held-out fires, LANDFIRE clips and ERA5 and HRRR weather
from the cache (:func:`simfire.calibrate._load`).

For every fit fire, weather condition (:data:`CONDITIONS`) and spread on a small grid
(:data:`DIR_SDS` × :data:`SPEED_SIGMAS`, constant per member), it runs the members of a
wind-uncertainty ensemble (:func:`simfire.ensemble.replay_ensemble`: member ``k`` has
:class:`~simfire.replay.WindMember` index ``k`` and ember seed ``k``), and the plain replay
of each condition. Runs stop after the free phase (``score_until="held"``, N24), the
phase every score here uses.

Scores (:func:`simfire.ensemble.score_replay_ensemble`), per fire on the burnable cells of
its grid minus the start cells (:func:`simfire.probscore.replay_domain`), pooled over the
free-phase perimeters:

* **Brier skill** against the plain ERA5 replay (the current default output) treated as a
  0/1 forecast. The objective is its mean over fires.
* AUC, the reliability table (pooled over fires), and the Dice of the ``p >= 0.5``
  footprint against the plain run's Dice.

The chosen setting is the (condition, spread) with the best mean Brier skill; ties go to
the earlier condition and the smaller spread. With six fit fires the choice can fit noise,
so it is also cross-validated, leave one fire out: the choice is made on five fires and the
sixth is scored with it.

Stages (``--stage``): ``fit`` (the grid and LOFO), ``size`` (one fire at the chosen spread
with ``2 N`` members against ``N``, to check the probabilities are stable), ``corr`` (the
chosen spread with AR(1) perturbations, as a sensitivity check; not chosen from), and
``holdout`` (the held-out set once with the chosen setting, for the record; nothing from it
feeds back). ``all`` runs them in order.

Runs are seeded and cached in ``--out/runs`` (one compressed file per run: the burned masks
at each free-phase perimeter), keyed by the code version and the full settings, so an
interrupted study resumes and other code never reuses a run.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import os
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

#: Weather sources, in tie-break order (``ReplayConfig.weather_model``).
CONDITIONS = ("era5", "hrrr")
#: Direction offset sds (degrees) and speed log-sds searched, smallest first.
DIR_SDS = (0.0, 15.0, 30.0, 45.0)
SPEED_SIGMAS = (0.0, 0.2, 0.35)
#: Correlation times (hours) of the AR(1) sensitivity stage.
CORR_HOURS = (6.0, 24.0)
#: The reference forecast of every Brier skill score here.
REFERENCE = "era5"


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def spreads() -> list[tuple[float, float]]:
    """The grid, in tie-break order (smaller direction sd first, then smaller speed sd)."""
    return [(d, s) for d in DIR_SDS for s in SPEED_SIGMAS]


# ---- runs ---------------------------------------------------------------------------------


def run_config(set_name: str, fire: str, weather: str, member: dict[str, Any] | None):
    """(set entry, :class:`~simfire.replay.ReplayConfig`) of one run: the plain free-phase
    replay with seed 0 when ``member`` is None, else the ensemble member with those
    :class:`~simfire.replay.WindMember` fields (ember seed = its index)."""
    from simfire import calibrate, replay
    from simfire.data import fire_set

    f = next(e for e in fire_set.get(set_name) if e.key == fire)
    wm = None if member is None else replay.WindMember(**member)
    cfg = dataclasses.replace(
        calibrate._config(f, {}, 0 if wm is None else wm.seed + wm.index),
        weather_model=weather,
        score_until="held",
        wind_member=wm,
    )
    return f, cfg


def run_settings(set_name: str, fire: str, weather: str, member) -> dict[str, Any]:
    """Everything a run depends on, stored with it and hashed into its cache key."""
    from simfire.refit import code_version

    f, cfg = run_config(set_name, fire, weather, member)
    return {
        "code": code_version(),
        "set": set_name,
        "fire": dataclasses.asdict(f),
        "config": dataclasses.asdict(cfg),
    }


#: Fuel spin-ups per (set, fire, weather) in this worker process (wind never reaches the
#: moisture model, so every run of a fire under one weather source resumes the same state).
_SPINUP: dict[tuple[str, str, str], dict[str, Any]] = {}


def _pack(masks: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack([np.packbits(np.asarray(m, bool).ravel()) for m in masks])


def _unpack(packed: np.ndarray, shape: tuple[int, int]) -> list[np.ndarray]:
    n = shape[0] * shape[1]
    return [np.unpackbits(row, count=n).reshape(shape).astype(bool) for row in packed]


def _one_run(task: tuple[str, str, str, str]) -> bytes:
    """One free-phase run in a worker: (set, fire, weather, member JSON or "null"). Returns a
    compressed npz: the burned masks per scored perimeter, and for a plain run also the
    observed masks and the start cells; ``meta`` holds hours, Dice and held flags."""
    from simfire import calibrate, replay

    set_name, fire, weather, member = task
    f, cfg = run_config(set_name, fire, weather, json.loads(member))
    _, rec, scn, wx = calibrate._load(fire, set_name, weather)
    state = _SPINUP.get((set_name, fire, weather))
    res = replay.run(rec, scn, wx, cfg, keep_spinup=state is None, spinup=state, keep_burned=True)
    if state is None:
        _SPINUP[set_name, fire, weather] = res.spinup
    meta = {
        "hours": [o.hours for o in res.observations],
        "dice": [o.dice for o in res.observations],
        "sim_ha": [o.sim_ha for o in res.observations],
        "obs_ha": [o.obs_ha for o in res.observations],
        "held": res.held,
        "shape": list(scn.landscape.shape),
        "cell_ha": scn.landscape.cell_size**2 / 1e4,
    }
    arrays = {"burned": _pack(res.burned)}
    if cfg.wind_member is None:
        arrays["observed"] = _pack(res.observed)
        arrays["start"] = _pack([res.start_cells])
        arrays["fuel"] = np.asarray(scn.landscape.fuel, np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, meta=np.array(json.dumps(meta)), **arrays)
    return buf.getvalue()


class Runs:
    """Runs keyed by their :func:`run_settings`, on disk under ``cache_dir``; :meth:`ensure`
    runs the missing ones in parallel."""

    def __init__(self, set_name: str, pool: ProcessPoolExecutor, cache_dir: Path):
        self.set_name, self.pool, self.cache_dir = set_name, pool, Path(cache_dir)
        self.ran = 0

    def _path(self, fire: str, weather: str, member) -> Path:
        text = json.dumps(run_settings(self.set_name, fire, weather, member), sort_keys=True)
        key = hashlib.sha256(text.encode()).hexdigest()[:32]
        return self.cache_dir / f"{key}.npz"

    def ensure(self, items: Sequence[tuple[str, str, dict | None]]) -> None:
        todo = {}
        for fire, weather, member in items:
            p = self._path(fire, weather, member)
            if p not in todo and not p.exists():
                todo[p] = (self.set_name, fire, weather, json.dumps(member, sort_keys=True))
        if not todo:
            return
        t0 = time.perf_counter()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tasks = list(todo.items())
        for (p, _), data in zip(tasks, self.pool.map(_one_run, [t for _, t in tasks]), strict=True):
            tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
            self.ran += 1
        _say(f"  ran {len(todo)} replays in {time.perf_counter() - t0:.0f} s")

    def load(self, fire: str, weather: str, member) -> dict[str, Any]:
        with np.load(self._path(fire, weather, member)) as z:
            out = {k: z[k] for k in z.files}
        out["meta"] = json.loads(str(out["meta"]))
        return out


def member_fields(spread, index: int) -> dict[str, Any]:
    """The :class:`~simfire.replay.WindMember` fields of member ``index`` (ensemble seed 0)."""
    return dataclasses.asdict(spread.member(0, index))


# ---- scoring ------------------------------------------------------------------------------


class Fire:
    """One fire's plain runs (per condition), observed masks and scoring domain."""

    def __init__(self, runs: Runs, fire: str):
        from simfire import probscore

        self.key = fire
        self.plain = {w: runs.load(fire, w, None) for w in CONDITIONS}
        ref = self.plain[REFERENCE]
        meta = ref["meta"]
        self.shape = tuple(meta["shape"])
        self.held = meta["held"]
        for w, r in self.plain.items():
            if r["meta"]["held"] != self.held or r["meta"]["hours"] != meta["hours"]:
                raise RuntimeError(f"{fire}: {w} scores other perimeters than {REFERENCE}")
        self.observed = _unpack(ref["observed"], self.shape)
        self.domain = probscore.replay_domain(ref["fuel"], _unpack(ref["start"], self.shape)[0])
        self.det = {w: _unpack(r["burned"], self.shape) for w, r in self.plain.items()}

    def counts(self, runs: Runs, weather: str, spread, n: int, start: int = 0) -> list[np.ndarray]:
        """Per free-phase perimeter, how many of members ``start .. start+n-1`` burned each cell."""
        out = [np.zeros(self.shape, np.uint16) for _ in self.held]
        for k in range(start, start + n):
            burned = _unpack(
                runs.load(self.key, weather, member_fields(spread, k))["burned"], self.shape
            )
            for c, b in zip(out, burned, strict=True):
                c += b
        return out

    def score(self, counts: list[np.ndarray], n: int, weather: str) -> dict[str, Any]:
        """Scores against the :data:`REFERENCE` plain run, plus the Brier skill against the
        same condition's plain run (``brier_skill_own``) and its Dice median."""
        from simfire import ensemble, probscore

        prob = [c / n for c in counts]
        s = ensemble.score_replay_ensemble(
            prob, self.det[REFERENCE], self.observed, self.held, self.domain, phase="free"
        )
        m = s["perimeters"]
        own = [probscore.domain_values(a, self.domain) for a in self.det[weather][:m]]
        obs = [probscore.domain_values(a, self.domain) for a in self.observed[:m]]
        bs_own = probscore.brier(np.concatenate(own), np.concatenate(obs))
        s["brier_own"] = bs_own
        s["brier_skill_own"] = probscore.brier_skill(s["brier"], bs_own)
        s["dice_own_median"] = float(
            np.median(
                [
                    probscore.dice(d, o)
                    for d, o in zip(self.det[weather][:m], self.observed[:m], strict=True)
                ]
            )
        )
        return s


def _mean(xs) -> float | None:
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else None


def set_means(per_fire: dict[str, dict[str, Any]]) -> dict[str, Any]:
    f = list(per_fire.values())
    return {
        "brier_skill_mean": _mean(s["brier_skill"] for s in f),
        "brier_skill_median": float(np.median([s["brier_skill"] for s in f])),
        "brier_skill_own_mean": _mean(s["brier_skill_own"] for s in f),
        "auc_mean": _mean(s["auc"] for s in f),
        "auc_det_mean": _mean(s["auc_det"] for s in f),
        "dice_p50_mean": _mean(s["dice_p50_median"] for s in f),
        "dice_det_mean": _mean(s["dice_det_median"] for s in f),
        "dice_own_mean": _mean(s["dice_own_median"] for s in f),
    }


def _slim(s: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in s.items() if k not in ("dice_p50", "dice_det")}


def fit_stage(runs: Runs, fires: Sequence[str], n: int) -> dict[str, Any]:
    """Every (condition, spread) on every fit fire, the choice and leave-one-fire-out."""
    from simfire import probscore
    from simfire.ensemble import WindSpread

    items = [(f, w, None) for f in fires for w in CONDITIONS]
    items += [
        (f, w, member_fields(WindSpread(d, s), k))
        for w in CONDITIONS
        for d, s in spreads()
        for f in fires
        for k in range(n)
    ]
    runs.ensure(items)
    loaded = {f: Fire(runs, f) for f in fires}
    grid: dict[str, Any] = {}
    for w in CONDITIONS:
        for d, s in spreads():
            name = f"{w} {d:g}/{s:g}"
            per = {}
            for f in fires:
                per[f] = loaded[f].score(loaded[f].counts(runs, w, WindSpread(d, s), n), n, w)
            rel = probscore.merge_reliability([p["reliability"] for p in per.values()])
            grid[name] = {
                "weather": w,
                "dir_sd": d,
                "speed_sigma": s,
                "fires": {f: _slim(p) for f, p in per.items()},
                "reliability": rel,
                **set_means(per),
            }
            _say(f"{name}: Brier skill mean {grid[name]['brier_skill_mean']:+.4f}")
    era5_only = [nm for nm in grid if grid[nm]["weather"] == "era5"]
    return {
        "fires": list(fires),
        "members": n,
        "grid": grid,
        "chosen": choose(grid, fires),
        "chosen_era5": choose(grid, fires, era5_only),
        "lofo": leave_one_out(grid, fires),
    }


def choose(grid: dict[str, Any], subset: Sequence[str], names: Sequence[str] | None = None) -> str:
    """The setting of ``grid`` (``names``, default all, in tie-break order) with the best
    mean Brier skill over the fires ``subset``. Ties keep the earlier name: ``grid`` is built
    ERA5 first, then smaller direction sd, then smaller speed sd (:func:`spreads`)."""
    best = None
    for name in grid if names is None else names:
        v = float(np.mean([grid[name]["fires"][f]["brier_skill"] for f in subset]))
        if best is None or v > best[0]:
            best = (v, name)
    if best is None:
        raise ValueError("no setting to choose from")
    return best[1]


def leave_one_out(grid: dict[str, Any], fires: Sequence[str]) -> dict[str, Any]:
    """Per fire: the setting :func:`choose` picks on the other fires (from all of ``grid``,
    and from its ERA5 settings only), and the left-out fire's scores under each."""
    era5_only = [nm for nm in grid if grid[nm]["weather"] == "era5"]
    out = {}
    for left in fires:
        rest = [f for f in fires if f != left]
        pick, pick_e = choose(grid, rest), choose(grid, rest, era5_only)
        out[left] = {
            "chosen": pick,
            "score": grid[pick]["fires"][left],
            "chosen_era5": pick_e,
            "score_era5": grid[pick_e]["fires"][left],
        }
    return out


def size_stage(runs: Runs, fire: str, weather: str, spread, n: int) -> dict[str, Any]:
    """``n`` members against ``2 n`` (and the two halves against each other) on one fire."""
    runs.ensure(
        [(fire, weather, None)] + [(fire, weather, member_fields(spread, k)) for k in range(2 * n)]
    )
    f = Fire(runs, fire)
    first, second = f.counts(runs, weather, spread, n), f.counts(runs, weather, spread, n, start=n)
    both = [a + b for a, b in zip(first, second, strict=True)]
    m = f.score(first, n, weather)["perimeters"]
    sel = f.domain

    def diff(a, b, na, nb):
        d = np.concatenate(
            [np.abs(x[sel] / na - y[sel] / nb) for x, y in zip(a[:m], b[:m], strict=True)]
        )
        active = np.concatenate(
            [(x[sel] > 0) | (y[sel] > 0) for x, y in zip(a[:m], b[:m], strict=True)]
        )
        return {
            "max": float(d.max()),
            "mean_where_any": float(d[active].mean()) if active.any() else 0.0,
        }

    s1, s2, s12 = (f.score(c, k, weather) for c, k in ((first, n), (second, n), (both, 2 * n)))
    return {
        "fire": fire,
        "weather": weather,
        "spread": dataclasses.asdict(spread),
        "n": n,
        "scores": {"first": _slim(s1), "second": _slim(s2), "both": _slim(s12)},
        "n_vs_2n": diff(first, both, n, 2 * n),
        "half_vs_half": diff(first, second, n, n),
    }


def ensemble_stage(
    runs: Runs, fires: Sequence[str], weather: str, spread, n: int
) -> dict[str, Any]:
    """One (condition, spread) on ``fires``: per fire scores and the means."""
    from simfire import probscore

    items = [(f, w, None) for f in fires for w in CONDITIONS]
    items += [(f, weather, member_fields(spread, k)) for f in fires for k in range(n)]
    runs.ensure(items)
    per = {}
    for f in fires:
        fire = Fire(runs, f)
        per[f] = fire.score(fire.counts(runs, weather, spread, n), n, weather)
    return {
        "weather": weather,
        "spread": dataclasses.asdict(spread),
        "members": n,
        "fires": {f: _slim(p) for f, p in per.items()},
        "reliability": probscore.merge_reliability([p["reliability"] for p in per.values()]),
        **set_means(per),
    }


# ---- report -------------------------------------------------------------------------------


def _f(v, fmt: str) -> str:
    return "–" if v is None else format(v, fmt)


def _row(name: str, r: dict[str, Any]) -> str:
    return (
        f"| {name} | {_f(r['brier_skill_mean'], '+.3f')} ({_f(r['brier_skill_median'], '+.3f')}) "
        f"| {_f(r['brier_skill_own_mean'], '+.3f')} | {_f(r['auc_mean'], '.3f')} / "
        f"{_f(r['auc_det_mean'], '.3f')} | {_f(r['dice_p50_mean'], '.3f')} / "
        f"{_f(r['dice_det_mean'], '.3f')} |"
    )


HEAD = (
    "| Setting | Brier skill vs plain ERA5, mean (median) | vs own plain run | AUC ens / plain "
    "ERA5 | Dice p≥0.5 / plain ERA5 |\n|---|---|---|---|---|"
)


def _fire_rows(fires: dict[str, dict[str, Any]]) -> list[str]:
    out = [
        "| Fire | Free perimeters | Observed share of domain | Brier ens / plain ERA5 | Brier "
        "skill | AUC ens / plain | Dice p≥0.5 / plain |",
        "|---|---|---|---|---|---|---|",
    ]
    for f, s in fires.items():
        out.append(
            f"| {f} | {s['perimeters']} | {s['observed_share']:.3f} | {s['brier']:.4f} / "
            f"{s['brier_det']:.4f} | {_f(s['brier_skill'], '+.3f')} | {_f(s['auc'], '.3f')} / "
            f"{_f(s['auc_det'], '.3f')} | {s['dice_p50_median']:.3f} / {s['dice_det_median']:.3f} |"
        )
    return out


def report(rep: dict[str, Any]) -> str:
    from simfire import probscore

    parts = []
    if fit := rep.get("fit"):
        n = fit["members"]
        parts += [
            f"## Fit set, free phase, {n} members (fires: {', '.join(fit['fires'])})",
            "",
            "Setting = condition and direction sd (°) / speed log-sd. Brier skill is per fire "
            "against the plain ERA5 replay (0/1), then mean (median) over fires; 'own' is "
            "against the same condition's plain run. AUC and Dice are means over fires.",
            "",
            HEAD,
        ]
        for name, r in fit["grid"].items():
            mark = " **(chosen)**" if name == fit["chosen"] else ""
            parts.append(_row(name + mark, r))
        lofo = fit["lofo"]

        def lofo_mean(key, field):
            return _mean(lofo[f][field][key] for f in fit["fires"])

        parts += [
            "",
            "### Leave one fire out",
            "",
            "| Left out | Chosen on the other five | Brier skill | AUC | Dice p≥0.5 / plain "
            "| ERA5 only: chosen | Brier skill |",
            "|---|---|---|---|---|---|---|",
        ]
        for f, r in lofo.items():
            s, e = r["score"], r["score_era5"]
            parts.append(
                f"| {f} | {r['chosen']} | {_f(s['brier_skill'], '+.3f')} | {_f(s['auc'], '.3f')} "
                f"| {s['dice_p50_median']:.3f} / {s['dice_det_median']:.3f} | {r['chosen_era5']} "
                f"| {_f(e['brier_skill'], '+.3f')} |"
            )
        parts.append(
            f"| **Mean** | | {_f(lofo_mean('brier_skill', 'score'), '+.3f')} "
            f"| {_f(lofo_mean('auc', 'score'), '.3f')} "
            f"| {_f(lofo_mean('dice_p50_median', 'score'), '.3f')} / "
            f"{_f(lofo_mean('dice_det_median', 'score'), '.3f')} | "
            f"| {_f(lofo_mean('brier_skill', 'score_era5'), '+.3f')} |"
        )
        ch = fit["grid"][fit["chosen"]]
        parts += [
            "",
            f"### Per fire, chosen setting ({fit['chosen']})",
            "",
            *_fire_rows(ch["fires"]),
            "",
            f"### Reliability, chosen setting, fit fires pooled ({fit['chosen']})",
            "",
            probscore.reliability_markdown(ch["reliability"]),
        ]
        zero = fit["grid"].get("era5 0/0")
        if zero:
            parts += [
                "",
                "### Per fire, ember seeds only (era5 0/0)",
                "",
                *_fire_rows(zero["fires"]),
            ]
    if size := rep.get("size"):
        parts += [
            "",
            f"## Ensemble size: {size['fire']}, {size['weather']}, {size['n']} vs "
            f"{2 * size['n']} members",
            "",
            f"|p(N) − p(2N)|: max {size['n_vs_2n']['max']:.3f}, mean over cells either burns "
            f"{size['n_vs_2n']['mean_where_any']:.4f}. Two disjoint halves of N: max "
            f"{size['half_vs_half']['max']:.3f}, "
            f"mean {size['half_vs_half']['mean_where_any']:.4f}.",
            "",
            "| Members | Brier skill | AUC | Dice p≥0.5 |",
            "|---|---|---|---|",
        ]
        for k, s in size["scores"].items():
            parts.append(
                f"| {k} | {_f(s['brier_skill'], '+.4f')} | {_f(s['auc'], '.4f')} | "
                f"{s['dice_p50_median']:.4f} |"
            )
    if corr := rep.get("corr"):
        parts += [
            "",
            "## AR(1) perturbations at the chosen spread (sensitivity, not chosen from)",
            "",
            HEAD,
        ]
        for name, r in corr.items():
            parts.append(_row(name, r))
    if hold := rep.get("holdout"):
        parts += [
            "",
            f"## Held-out set, once ({hold['weather']}, {hold['spread']['dir_sd']:g}° / "
            f"{hold['spread']['speed_sigma']:g}, {hold['members']} members)",
            "",
            HEAD,
            _row("ensemble", hold),
            "",
            *_fire_rows(hold["fires"]),
            "",
            "### Reliability, held-out fires pooled",
            "",
            probscore.reliability_markdown(hold["reliability"]),
        ]
    return "\n".join(parts)


# ---- command line --------------------------------------------------------------------------

STAGES = ("fit", "size", "corr", "holdout")


def add_arguments(ap) -> None:
    ap.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    ap.add_argument("--fit", default="fit", help="fire set to choose the spread on")
    ap.add_argument("--holdout", default="holdout", help="fire set scored once at the end")
    ap.add_argument("--only", help="comma-separated fit-set keys to use (default: all)")
    ap.add_argument("--members", type=int, default=32, help="ensemble members")
    ap.add_argument("--size-fire", default="kartar-2026", help="fire of the size stage")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument(
        "--out",
        default=str(Path.home() / ".cache" / "simfire" / "n25"),
        help="folder for report.json, report.md and the run cache (runs/)",
    )


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(args) -> int:
    from simfire.data import fire_set
    from simfire.ensemble import WindSpread
    from simfire.refit import code_version, git_state

    if min(args.members, args.workers) < 1:
        raise SystemExit("--members and --workers must be >= 1")
    fit_keys = [f.key for f in fire_set.get(args.fit) if f.scored]
    if args.only:
        only = args.only.split(",")
        if unknown := set(only) - set(fit_keys):
            raise SystemExit(f"not in set {args.fit}: {sorted(unknown)}")
        fit_keys = [k for k in fit_keys if k in only]
    hold_ids = {f.irwin_id for f in fire_set.get(args.holdout)}
    if shared := {f.irwin_id for f in fire_set.get(args.fit) if f.key in fit_keys} & hold_ids:
        raise SystemExit(f"fit and held-out sets share fires {sorted(shared)}")
    out = Path(args.out)
    path = out / "report.json"
    procedure = {
        "fit_set": args.fit,
        "fit_fires": fit_keys,
        "holdout_set": args.holdout,
        "members": args.members,
        "conditions": list(CONDITIONS),
        "dir_sds": list(DIR_SDS),
        "speed_sigmas": list(SPEED_SIGMAS),
        "reference": REFERENCE,
    }
    stages = STAGES if args.stage == "all" else (args.stage,)
    rep: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    if "fit" in stages:
        rep = {}
    elif rep.get("procedure") not in (None, procedure):
        raise SystemExit(
            f"{path} was made with other settings; rerun --stage fit or use another --out"
        )
    rep["procedure"] = procedure
    rep.setdefault("code", {})
    rep.setdefault("git", {})
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fit_runs = Runs(args.fit, pool, out / "runs")
        if "fit" in stages:
            rep["fit"] = fit_stage(fit_runs, fit_keys, args.members)
            rep["code"]["fit"] = code_version()
            rep["git"]["fit"] = git_state()
            _write_atomic(path, json.dumps(rep, indent=1))
        if "fit" not in rep:
            raise SystemExit("run --stage fit first: the later stages use its chosen setting")
        ch = rep["fit"]["grid"][rep["fit"]["chosen"]]
        weather, spread = ch["weather"], WindSpread(ch["dir_sd"], ch["speed_sigma"])
        if "size" in stages:
            rep["size"] = size_stage(fit_runs, args.size_fire, weather, spread, args.members)
            rep["code"]["size"] = code_version()
            rep["git"]["size"] = git_state()
            _write_atomic(path, json.dumps(rep, indent=1))
        if "corr" in stages:
            rep["corr"] = {}
            for c in CORR_HOURS:
                sp = dataclasses.replace(spread, corr_hours=c)
                r = ensemble_stage(fit_runs, fit_keys, weather, sp, args.members)
                rep["corr"][f"{rep['fit']['chosen']}, AR(1) {c:g} h"] = r
            rep["corr"][f"{rep['fit']['chosen']}, constant"] = ch
            rep["code"]["corr"] = code_version()
            rep["git"]["corr"] = git_state()
            _write_atomic(path, json.dumps(rep, indent=1))
        if "holdout" in stages:
            keys = [f.key for f in fire_set.get(args.holdout) if f.scored]
            hold_runs = Runs(args.holdout, pool, out / "runs")
            rep["holdout"] = ensemble_stage(hold_runs, keys, weather, spread, args.members)
            rep["code"]["holdout"] = code_version()
            rep["git"]["holdout"] = git_state()
            _write_atomic(path, json.dumps(rep, indent=1))
    md = report(rep)
    _write_atomic(out / "report.md", md + "\n")
    print(md)
    _say(f"done in {time.perf_counter() - t0:.0f} s; {out / 'report.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="simfire ensemble-fit", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
