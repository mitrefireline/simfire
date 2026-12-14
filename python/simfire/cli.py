"""Command line interface: ``simfire fetch``, ``run``, ``replay``, ``export-web``, ``burnmd``,
RL tools."""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import sys
import time
from pathlib import Path

import numpy as np

from simfire import Moisture, Scenario, mph
from simfire.data.weather import MODELS as WEATHER_MODELS
from simfire.replay import SCORE_UNTIL

#: Default spread of ``simfire replay --ensemble``: the best mean free-phase Brier skill on
#: the fit set (``simfire ensemble-fit``, ERA5, constant per member; N25).
ENSEMBLE_WIND_FROM_SD = 45.0
ENSEMBLE_WIND_SPEED_SIGMA = 0.35

MOISTURE = {
    "very-dry": Moisture.very_dry,
    "dry": Moisture.dry,
    "moderate": Moisture.moderate,
    "wet": Moisture.wet,
}


def _fetch(args: argparse.Namespace) -> int:
    from simfire.data import fires

    scn = Scenario.from_landfire(
        args.bbox, name=fires.slug(args.name), progress=lambda m: print(m, file=sys.stderr)
    )
    out = scn.save(args.out)
    h, w = scn.landscape.shape
    print(f"saved {scn.name}: {w}x{h} cells at {scn.landscape.cell_size:g} m -> {out}")
    return 0


def _load(args: argparse.Namespace) -> Scenario:
    if args.scenario:
        return Scenario.load(args.scenario)
    return Scenario.procedural(args.size, args.size, seed=args.seed)


def _ignition(scn: Scenario, args: argparse.Namespace) -> tuple[int, int]:
    if args.ignite_lonlat:
        lon, lat = (float(v) for v in args.ignite_lonlat.split(","))
        return scn.lonlat_to_cell(lon, lat)
    if args.ignite:
        x, y = (int(v) for v in args.ignite.split(","))
        return x, y
    # Default: the burnable cell nearest the center.
    h, w = scn.landscape.shape
    ys, xs = np.nonzero(scn.simulation().rate_of_spread > 0)
    k = np.argmin((xs - w / 2) ** 2 + (ys - h / 2) ** 2)
    return int(xs[k]), int(ys[k])


def month_day(text: str) -> float:
    """Day of the year (1-365) for ``MM-DD``, counted in a non-leap year; Feb 29 is day 59.5,
    between Feb 28 and Mar 1. An argparse type: bad input is a usage error."""
    try:
        month, day = (int(v) for v in text.split("-"))
        # Validate against a leap year so Feb 29 is accepted.
        doy = datetime.date(2024, month, day).timetuple().tm_yday
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected MM-DD, got {text!r}") from e
    if month == 2 and day == 29:
        return 59.5
    return float(doy - 1 if month > 2 else doy)


def positive_int(text: str) -> int:
    """An argparse type for counts that must be at least 1."""
    try:
        n = int(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from e
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def positive_float(text: str) -> float:
    """An argparse type for durations that must be above zero."""
    try:
        v = float(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from e
    if not v > 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {text}")
    return v


def non_negative_float(text: str) -> float:
    """An argparse type for spreads that must be zero or more."""
    try:
        v = float(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from e
    if not v >= 0:
        raise argparse.ArgumentTypeError(f"must be zero or more, got {text}")
    return v


def _moisture_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments for the dead fuel moisture model, if it is on."""
    if not args.moisture_model:
        return {}
    kw: dict = {
        "moisture_model": True,
        "relative_humidity": args.rh,
        "cloud_cover": args.cloud / 100,
        "start_hour": args.start_hour,
        "day_of_year": args.date,
    }
    if args.diurnal:
        tmin, tmax, rhmin, rhmax = (float(v) for v in args.diurnal.split(","))
        kw["diurnal"] = (tmin, tmax, rhmin, rhmax)
    return kw


def _run(args: argparse.Namespace) -> int:
    from simfire import viz

    scn = _load(args)
    kwargs = {
        "wind_speed": mph(args.wind_mph),
        # Degrees from true north; the engine reads them from grid north.
        "wind_from": scn.grid_wind_from(args.wind_from),
        "moisture": MOISTURE[args.moisture](),
        "air_temperature": args.air_temp,
        "spotting": not args.no_spotting,
        "crown_fire": not args.no_crown_fire,
        "acceleration": 0.0 if args.no_acceleration else 0.115,
        "foliar_moisture": args.foliar_moisture / 100,
        "seed": args.seed,
        **_moisture_kwargs(args),
    }
    if args.ensemble:
        return _run_ensemble(scn, args, kwargs)
    sim = scn.simulation(**kwargs)
    x, y = _ignition(scn, args)
    if not sim.ignite(x, y):
        print(f"cell ({x}, {y}) cannot burn (fuel {scn.landscape.fuel[y, x]})", file=sys.stderr)
        return 1
    t0 = time.perf_counter()
    minutes = args.hours * 60
    out = Path(args.out)
    if out.suffix.lower() in {".gif", ".webp"}:
        viz.animate(sim, out, minutes=minutes, frame_minutes=args.frame_minutes, scale=args.scale)
    else:
        sim.advance(minutes)
        viz.save_png(viz.render(sim), out, scale=args.scale)
    dt = time.perf_counter() - t0
    print(
        f"{scn.name}: ignited ({x}, {y}); after {args.hours:g} h "
        f"burned {sim.burned_area_ha:,.0f} ha, {sim.spot_fires} spot fires, "
        f"{int((sim.crown_state == 2).sum())} crowning cells "
        f"({dt:.2f} s) -> {out}"
    )
    if args.out_dir:
        from simfire import outputs

        manifest = outputs.write_outputs(
            sim, scn, args.out_dir, perimeter_interval=args.perimeter_interval
        )
        _report_outputs(manifest, args.out_dir)
    return 0


def _run_ensemble(scn: Scenario, args: argparse.Namespace, kwargs: dict) -> int:
    """``run --ensemble N``: burn probability and arrival percentiles over perturbed inputs."""
    from simfire import ensemble

    x, y = _ignition(scn, args)
    if not scn.simulation().ignite(x, y):
        print(f"cell ({x}, {y}) cannot burn (fuel {scn.landscape.fuel[y, x]})", file=sys.stderr)
        return 1
    perturbation = ensemble.Perturbation(
        wind_speed_sigma=args.wind_speed_sigma,
        wind_from_sd=args.wind_from_sd,
        moisture_sigma=args.moisture_sigma,
        ember_seeds=not args.same_ember_seed,
    )
    t0 = time.perf_counter()
    result = ensemble.run_ensemble(
        scn, (x, y), n=args.ensemble, minutes=args.hours * 60, perturbation=perturbation, **kwargs
    )
    dt = time.perf_counter() - t0
    manifest = ensemble.write_ensemble(
        result, scn, args.out_dir, perimeter_interval=args.perimeter_interval, scale=args.scale
    )
    print(
        f"{scn.name}: ignited ({x}, {y}); after {args.hours:g} h, "
        f"{ensemble.summary(result, scn.landscape.cell_size)} ({dt:.2f} s)"
    )
    files = [r["file"] for r in manifest["rasters"].values()]
    files += [p["file"] for p in (manifest["perimeters"] or {}).values()]
    if manifest["preview"]:
        files.append(manifest["preview"])
    print(f"ensemble outputs -> {args.out_dir}: {', '.join(files)}")
    for note in manifest["notes"]:
        print(f"note: {note}", file=sys.stderr)
    return 0


def _report_outputs(manifest: dict, out_dir: str) -> None:
    files = [r["file"] for r in manifest["rasters"].values()]
    if manifest.get("perimeters"):
        files.append(manifest["perimeters"]["file"])
    print(f"GIS outputs -> {out_dir}: {', '.join(files)}")
    for note in manifest.get("notes", []):
        print(f"note: {note}", file=sys.stderr)


def _export_web(args: argparse.Namespace) -> int:
    from simfire.scenario import Scenario

    if args.replay:
        return _export_web_replay(args)
    if not args.scenario:
        raise SystemExit("export-web needs --scenario or --replay")
    from simfire.data import fires

    scn = Scenario.load(args.scenario)
    scn.name = fires.slug(scn.name)
    ignition = _ignition(scn, args) if (args.ignite or args.ignite_lonlat) else None
    path = scn.export_web(args.out, ignition=ignition)
    print(f"{scn.name}: {scn.landscape.width}x{scn.landscape.height} -> {path}")
    return 0


def _export_web_replay(args: argparse.Namespace) -> int:
    """``export-web --replay``: a historical fire for the viewer's Replay mode."""
    import json

    from simfire import replay
    from simfire.data import fires, landfire

    def say(msg: str) -> None:
        print(msg, file=sys.stderr)

    src = Path(args.replay)
    scn = wx = None
    if src.is_dir():
        fire, scn, wx = replay.load_bundle(src)
    elif src.suffix == ".json" and src.exists():
        fire = fires.FireRecord.load(src)
    else:  # an IRWIN ID or incident name (needs the network unless cached)
        fire = fires.fetch(
            args.replay, year=args.year, state=args.state, refresh=args.refresh, progress=say
        )
    if args.scenario:
        scn = Scenario.load(args.scenario)
    if scn is None:
        layers = landfire.prefire_layers(fire.year)
        scn = Scenario.from_landfire(
            fire.bbox(pad_km=args.pad_km),
            name=fires.slug(f"{fire.name}-{fire.year}"),
            layers=layers,
            progress=say,
        )
    # The name becomes viewer file names and a URL.
    scn.name = fires.slug(args.name or scn.name)
    cfg = replay.ReplayConfig(
        moisture=args.moisture,
        spinup_hours=args.spinup_hours,
        start=args.start,
        ignition=args.ignition,
        max_hours=args.max_hours,
        seed=args.seed,
        spotting=not args.no_spotting,
        crown_fire=not args.no_crown_fire,
        weather_model=args.weather_model,
    )
    if wx is not None and wx.model != cfg.weather_model:
        say(
            f"the bundle's weather.json is {wx.model}; fetching {cfg.weather_model} weather "
            "instead (--weather-model)"
        )
        wx = None
    if wx is None:
        wx = replay.fetch_weather(fire, cfg)
    path = replay.export_web(fire, scn, wx, args.out, cfg, progress=say)
    block = json.loads(path.read_text())["replay"]
    print(
        f"{fire.name} {fire.year} ({fire.irwin_id}): {scn.landscape.width}x"
        f"{scn.landscape.height}, {len(block['perimeters'])} perimeters, "
        f"{len(block['weather']['rows'])} weather hours -> {path}"
    )
    return 0


def _replay(args: argparse.Namespace) -> int:
    import json

    from simfire import replay, viz
    from simfire.data import fires, landfire

    def say(msg: str) -> None:
        print(msg, file=sys.stderr)

    if args.set:
        return _replay_set(args)
    treatments: list = []
    if args.burnmd:
        from simfire.data import burnmd

        try:
            st, yr, name = args.burnmd.split("/", 2)
            bfire = burnmd.load_fire(st, int(yr), name, root=args.burnmd_root)
        except (ValueError, KeyError) as e:
            raise SystemExit(f"--burnmd {args.burnmd!r}: {e} (expected STATE/YEAR/NAME)") from e
        if not bfire.irwin_ids:
            raise SystemExit(f"BurnMD fire {bfire.key} has no IRWIN ID")
        irwin = bfire.irwin_ids[0]
        if args.perimeters == "burnmd":
            fire = burnmd.fire_record(bfire, fires.incident(irwin, refresh=args.refresh))
        else:
            fire = fires.fetch(irwin, refresh=args.refresh, progress=say)
        if args.mitigations != "none":
            treatments, counts = burnmd.schedule(bfire, args.mitigations)
            segs = {k: n for k, n in counts.items() if k.startswith("segments at ")}
            left = {k: n for k, n in counts.items() if k not in segs}
            say(
                f"BurnMD {bfire.key}: {len(treatments)} line treatments at "
                f"{args.mitigations} time"
                + "".join(f", {n} {why}" for why, n in sorted(segs.items()))
                + "; left out: "
                + (", ".join(f"{n} {why}" for why, n in sorted(left.items())) or "none")
            )
            if left.get("date only"):
                say(
                    f"  {left['date only']} lines have a date but no time of day; "
                    "applying them at midnight UTC could precede the line, so they are not used"
                )
    else:
        fire = fires.fetch(
            args.fire, year=args.year, state=args.state, refresh=args.refresh, progress=say
        )
    say(
        f"{fire.name} ({fire.irwin_id}): discovered {fire.discovery:%Y-%m-%d %H:%M} UTC, "
        f"{len(fire.perimeters)} perimeters"
    )
    if args.scenario:
        scn = Scenario.load(args.scenario)
    else:
        layers = landfire.prefire_layers(fire.year)
        say(f"LANDFIRE layers: {', '.join(layers)}")
        scn = Scenario.from_landfire(
            fire.bbox(pad_km=args.pad_km),
            name=fires.slug(f"{fire.name}-{fire.year}"),
            layers=layers,
            progress=say,
        )
        if args.save_scenario:
            scn.save(args.save_scenario)
    h, w = scn.landscape.shape
    say(f"grid {w}x{h} at {scn.landscape.cell_size:g} m")

    cfg = replay.ReplayConfig(
        moisture=args.moisture,
        spinup_hours=args.spinup_hours,
        start=args.start,
        ignition=args.ignition,
        max_hours=args.max_hours,
        seed=args.seed,
        spotting=not args.no_spotting,
        crown_fire=not args.no_crown_fire,
        wind_model=args.wind_model,
        wind_mesh=args.wind_mesh,
        weather_model=args.weather_model,
        score_until=args.score_until,
    )
    wx = replay.fetch_weather(fire, cfg)
    if args.ensemble:
        return _replay_ensemble(fire, scn, wx, cfg, args, treatments)
    results = []
    for k in range(args.seeds):
        t0 = time.perf_counter()
        cfg_k = dataclasses.replace(cfg, seed=args.seed + k)
        result = replay.run(
            fire, scn, wx, cfg_k, progress=say if k == 0 else None, treatments=treatments
        )
        results.append(result)
        print(
            f"{fire.name} {fire.year}: replay from {cfg.start}, seed {cfg_k.seed} "
            f"({time.perf_counter() - t0:.1f} s)"
        )
        print(result.table())
    if len(results) > 1:
        print(f"\nensemble of {len(results)} seeds (ember draws differ):")
        print(replay.ensemble_table(results))
    if args.json:
        summary = {"weather": wx.source, "runs": [r.summary() for r in results]}
        Path(args.json).write_text(json.dumps(summary, indent=2))
    if args.png:
        viz.save_png(replay.overlay(result, scale=args.scale), args.png)
        print(f"overlay (observed perimeter in cyan) -> {args.png}")
    return 0


def _replay_set(args: argparse.Namespace) -> int:
    """Replay every fire of a named set (:mod:`simfire.data.fire_set`) and tabulate skill."""
    import json

    from simfire import ensemble, replay, viz
    from simfire.data import fire_set, fires, landfire

    def say(msg: str) -> None:
        print(msg, file=sys.stderr)

    entries = fire_set.get(args.set)
    if args.only:
        keys = set(args.only.split(","))
        if unknown := keys - {f.key for f in entries}:
            raise SystemExit(f"not in set {args.set}: {sorted(unknown)}")
        entries = tuple(f for f in entries if f.key in keys)
    png_dir = Path(args.png) if args.png else None
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
    rows, runs, ens_rows = [], {}, []
    for f in entries:
        fire = fires.fetch(f.irwin_id, refresh=args.refresh, progress=say)
        scn = Scenario.from_landfire(
            f.bbox, name=f.key, layers=landfire.prefire_layers(f.year), progress=say
        )
        if args.save_scenario:
            scn.save(Path(args.save_scenario) / f.key)
        h, w = scn.landscape.shape
        if not f.scored:
            say(f"{f.key}: {w}x{h} cells, final perimeter only (viewer landscape, not scored)")
            continue
        cfg = replay.ReplayConfig(
            moisture=args.moisture,
            spinup_hours=args.spinup_hours,
            start=f.start,
            ignition=args.ignition,
            max_hours=args.max_hours or fire_set.SET_MAX_HOURS,
            spotting=not args.no_spotting,
            crown_fire=not args.no_crown_fire,
            wind_model=args.wind_model,
            wind_mesh=args.wind_mesh,
            weather_model=args.weather_model,
            score_until=args.score_until,
        )
        wx = replay.fetch_weather(fire, cfg)
        t0 = time.perf_counter()
        if args.ensemble:
            ens = ensemble.replay_ensemble(
                fire,
                scn,
                wx,
                dataclasses.replace(cfg, seed=args.seed),
                n=args.ensemble,
                spread=_wind_spread(args),
            )
            print(f"\n{f.key}: {w}x{h} cells, {ens.n} members ({time.perf_counter() - t0:.0f} s)")
            print(ens.table())
            ens_rows.append((f, ens.scores("free"), ens.scores("all")))
            runs[f.key] = ens.summary()
            if png_dir:
                png = png_dir / f"{f.key}.png"
                viz.save_png(replay.overlay(ens.deterministic, scale=args.scale), png)
            continue
        results = [
            replay.run(fire, scn, wx, dataclasses.replace(cfg, seed=args.seed + k))
            for k in range(args.seeds)
        ]
        s = replay.ensemble_summary(results)
        print(f"\n{f.key}: {w}x{h} cells, {len(results)} seeds ({time.perf_counter() - t0:.0f} s)")
        print(replay.ensemble_table(results))
        rows.append((f, w, h, s))
        runs[f.key] = {"summary": s, "runs": [r.summary() for r in results]}
        if png_dir:
            viz.save_png(replay.overlay(results[0], scale=args.scale), png_dir / f"{f.key}.png")
    if ens_rows:
        print(f"\n{args.set}: wind ensemble of {args.ensemble}, {_wind_spread(args).label()}\n")
        print(_ensemble_set_table(ens_rows))
    if args.json:
        Path(args.json).write_text(json.dumps(runs, indent=2))
    if not rows:
        return 0
    hours = args.max_hours or fire_set.SET_MAX_HOURS
    until = ", scored to the end of the free phase" * (args.score_until == "held")
    print(f"\n{args.set}: {args.seeds} seeds, perimeters up to {hours:g} h{until}, untuned\n")
    print(
        "| Fire | Fuels | Grid | Perimeters (h) | Observed ha | Simulated ha, median "
        "[range] | Dice median | Dice last | Runs at edge | Free-phase Dice median "
        "| Free phase / free / held perimeters | Held overshoot (× last observed) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for f, w, h, s in rows:
        lo, hi = s["sim_ha_range"]
        ratio = s["held_excess_ratio"]
        print(
            f"| {f.name.title()} {f.year} | {f.fuels.split(',')[0]} | {w}×{h} | "
            f"{s['perimeters']} ({s['first_hours']:.0f}–{s['last_hours']:.0f}) | "
            f"{s['obs_ha']:,.0f} | {s['sim_ha']:,.0f} [{lo:,.0f}–{hi:,.0f}] | "
            f"{s['dice_median']:.2f} | {s['dice_last']:.2f} | {s['edge_runs']}/{s['runs']} | "
            f"{s['free_phase_dice_median']:.2f} | {s['free_phase_perimeters']} / "
            f"{s['free_perimeters']} / {s['held_perimeters']} | "
            f"{s['held_excess_ha']:,.0f} ha ({'–' if ratio is None else f'{ratio:.2f}'}×) |"
        )
    return 0


def _wind_spread(args: argparse.Namespace):
    from simfire.ensemble import WindSpread

    return WindSpread(args.wind_from_sd, args.wind_speed_sigma, args.wind_corr_hours)


def _replay_ensemble(fire, scn, wx, cfg, args: argparse.Namespace, treatments) -> int:
    """``replay --ensemble N`` for one fire: the plain run, the members, scores, outputs."""
    import json

    from simfire import ensemble, probscore

    def say(msg: str) -> None:
        print(msg, file=sys.stderr)

    spread = _wind_spread(args)
    t0 = time.perf_counter()
    ens = ensemble.replay_ensemble(
        fire,
        scn,
        wx,
        cfg,
        n=args.ensemble,
        spread=spread,
        progress=say,
        keep_arrival=bool(args.out_dir),
        treatments=treatments,
    )
    print(
        f"{fire.name} {fire.year}: replay from {cfg.start}, wind ensemble of {ens.n} "
        f"({spread.label()}; {time.perf_counter() - t0:.1f} s)"
    )
    print(ens.table())
    print("\nreliability, free phase (cells of every free-phase perimeter pooled):")
    print(probscore.reliability_markdown(ens.scores("free")["reliability"]))
    if args.json:
        summary = {"weather": wx.source, "ensemble": ens.summary()}
        Path(args.json).write_text(json.dumps(summary, indent=2))
    if args.out_dir:
        manifest = ensemble.write_ensemble(ens.burn_probability_result(), scn, args.out_dir)
        files = [r["file"] for r in manifest["rasters"].values()]
        print(
            f"burn probability at the last scored perimeter -> {args.out_dir}: {', '.join(files)}"
        )
    if args.png:
        from simfire import replay, viz

        viz.save_png(replay.overlay(ens.deterministic, scale=args.scale), args.png)
    return 0


def _ensemble_set_table(rows) -> str:
    """Markdown: per fire, the free-phase and all-perimeter probabilistic scores."""

    def f(v, fmt):
        return "–" if v is None else format(v, fmt)

    out = [
        "| Fire | Free perimeters | Brier skill, free (all) | AUC ens / det, free | "
        "Dice p>=0.5 / det, free | Brier ens / det, free |",
        "|---|---|---|---|---|---|",
    ]
    for fire, s, a in rows:
        out.append(
            f"| {fire.name.title()} {fire.year} | {s['perimeters']} | "
            f"{f(s['brier_skill'], '+.3f')} ({f(a['brier_skill'], '+.3f')}) | "
            f"{f(s['auc'], '.3f')} / {f(s['auc_det'], '.3f')} | "
            f"{s['dice_p50_median']:.3f} / {s['dice_det_median']:.3f} | "
            f"{s['brier']:.4f} / {s['brier_det']:.4f} |"
        )

    def mean(key, which=1):
        v = [r[which][key] for r in rows if r[which][key] is not None]
        return float(np.mean(v)) if v else None

    out.append(
        f"| **Mean** | | {f(mean('brier_skill'), '+.3f')} ({f(mean('brier_skill', 2), '+.3f')}) "
        f"| {f(mean('auc'), '.3f')} / {f(mean('auc_det'), '.3f')} "
        f"| {mean('dice_p50_median'):.3f} / {mean('dice_det_median'):.3f} | |"
    )
    return "\n".join(out)


def _rl_baselines(args: argparse.Namespace) -> int:
    from simfire.rl import (
        ContourPolicy,
        MinCutPolicy,
        NoAction,
        PerimeterPolicy,
        RandomPolicy,
        TaskConfig,
        evaluate,
    )

    cfg = TaskConfig(size=args.size, resource=args.resource, n_agents=args.agents)
    policies = {
        "none": NoAction(),
        "random": RandomPolicy(0),
        "direct attack": PerimeterPolicy(),
        "contour": ContourPolicy(),
        "min cut": MinCutPolicy(),
    }
    if args.checkpoint:
        from simfire.rl.ppo import PPOPolicy

        policies["ppo"] = PPOPolicy.load(args.checkpoint)
    # Training draws episode seeds at random from [0, 2^31), so a small evaluation range
    # is effectively unseen by any trained policy.
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    print(f"{args.agents} x {args.resource}, {args.size}² cells, {args.seeds} episodes")
    print(f"{'policy':14s} {'return':>8s} {'saved ha':>9s} {'burnovers':>9s}")
    for name, policy in policies.items():
        r = evaluate(policy, cfg, seeds)
        ret = np.mean([x["return"] for x in r])
        saved = np.mean([x["saved_ha"] for x in r])
        burnovers = sum(x["burned_over"] for x in r)
        print(f"{name:14s} {ret:8.1f} {saved:9.1f} {burnovers:9d}")
    return 0


def _checkpoint_groups(specs: list[str]) -> dict[str, list[str]]:
    """``NAME=a.pt,b.pt`` (or a glob, ``NAME=runs/*.best.pt``) pools training runs under one
    policy name; a bare path is a policy of one run, named after the file."""
    import glob

    groups: dict[str, list[str]] = {}
    for spec in specs:
        name, sep, rest = spec.partition("=")
        if not sep:
            name, rest = Path(spec).stem, spec
        paths = []
        for part in filter(None, rest.split(",")):
            found = sorted(glob.glob(part)) if any(c in part for c in "*?[") else [part]
            if not found:
                raise SystemExit(f"--checkpoint {spec}: nothing matches {part}")
            paths.extend(found)
        if not paths:
            raise SystemExit(f"--checkpoint {spec}: no checkpoint paths")
        groups.setdefault(name, []).extend(paths)
    return groups


def _rl_bench(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict

    from simfire.rl import bench

    policies = {}
    for name, paths in _checkpoint_groups(args.checkpoint or []).items():
        from simfire.rl.ppo import PPOPolicy

        policies[name] = [PPOPolicy.load(path) for path in paths]
    seeds = range(bench.TEST_SEEDS.start, bench.TEST_SEEDS.start + args.seeds)
    scores = bench.run(policies, tracks=args.tracks or tuple(bench.TRACKS), seeds=seeds)
    print(bench.table(scores))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps([asdict(s) for s in scores], indent=1))
    return 0


def _rl_train(args: argparse.Namespace) -> int:
    from simfire.rl import PerimeterPolicy, TaskConfig
    from simfire.rl.ppo import NetConfig, PPOConfig, PPOPolicy, dagger, save, train

    task = TaskConfig(size=args.size, resource=args.resource, n_agents=args.agents)
    net_cfg = NetConfig() if args.arch == "resnet" else NetConfig(arch="cnn", zooms=(1,))
    cfg = PPOConfig(
        total_steps=args.steps,
        n_envs=args.envs,
        seed=args.seed,
        device=args.device,
        lr=args.lr,
        entropy=args.entropy,
        shield=not args.no_shield,
        target_kl=args.target_kl or None,
        eval_every=args.eval_every,
        net=net_cfg,
    )
    out = Path(args.out)
    if args.init:
        init = PPOPolicy.load(args.init).net
    elif args.warm_start == "dagger":
        init = dagger(
            PerimeterPolicy(),
            task,
            net_config=net_cfg,
            demo_episodes=args.demo_episodes,
            rounds=args.dagger_rounds,
            seed=args.seed,
            device=args.device,
        )
        save(init, out.with_suffix(".dagger.pt"), task, [])
    else:
        init = None
    if not args.steps:  # imitation only
        if init is None:
            raise SystemExit("--steps 0 needs --warm-start dagger or --init")
        save(init, out, task, [])
        print(f"saved {out}")
        return 0
    logdir = args.logdir or f"logs/tb/{out.stem}"
    train(task, cfg, net=init, out=out, logdir=logdir)
    best = out.with_suffix(".best.pt")
    print(f"saved {out} and {best} (best on validation seeds); TensorBoard logs in {logdir}")
    return 0


def _firms(args: argparse.Namespace) -> int:
    import json

    from simfire.data import firms

    keys = args.only.split(",") if args.only else None
    out = firms.fetch_set(
        args.set,
        keys,
        offline=args.offline,
        progress=lambda msg: print(msg, file=sys.stderr, flush=True),
    )
    print("| Fire | Detections | Kept | Low confidence | First kept (h after discovery) |")
    print("|---|---|---|---|---|")
    for key, s in out.items():
        first = "–" if s["first_kept_hours"] is None else f"{s['first_kept_hours']:+.1f}"
        print(f"| {key} | {s['detections']} | {s['kept']} | {s['low_confidence']} | {first} |")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


def _burnmd(args: argparse.Namespace) -> int:
    import json

    from simfire.data import burnmd

    if args.fire:
        if not (args.state and args.year):
            raise SystemExit("--fire needs --state and --year")
        fire = burnmd.load_fire(args.state, args.year, args.fire, root=args.root)
        print(f"{fire.key}  IRWIN {', '.join(fire.irwin_ids) or '-'}")
        print(f"start {fire.start}  origin {fire.origin}  contained {fire.contained}")
        print(f"{len(fire.perimeters)} perimeters:")
        for p in fire.perimeters:
            print(f"  {p.time}  {p.acres:10.0f} ac  {p.map_method}")
        mit = fire.mitigations
        timed = sum(bool(ln.vertex_times) for ln in mit)
        print(
            f"{len(fire.lines)} lines, {len(mit)} mitigations ({timed} with vertex time estimates):"
        )
        for ln in mit:
            km = f"{ln.length_m / 1000:6.2f} km" if ln.length_m else "      ? km"
            print(f"  {ln.time}  {km}  {ln.kind:9s}  {ln.category}")
        if args.geojson:
            Path(args.geojson).write_text(json.dumps(burnmd.to_geojson(fire)))
            print(f"wrote {args.geojson}")
        return 0
    if args.geojson:
        raise SystemExit("--geojson needs --fire")
    fires = [
        f
        for f in burnmd.list_fires(args.root, args.state, args.year)
        if f.n_perimeter_times >= args.min_perimeters
    ]
    head = f"{'state':12s} {'year':4s} {'fire':24s} {'perimeters':>10s} {'mitig.':>6s}"
    print(f"{head} {'timed':>5s}  start / IRWIN")
    for f in fires:
        print(
            f"{f.state:12s} {f.year:4d} {f.name[:24]:24s} {f.n_perimeter_times:10d} "
            f"{f.n_mitigation_lines:6d} {f.n_timed_lines:5d}  {f.start or '-'}  "
            f"{(f.irwin_ids or ('-',))[0]}"
        )
    print(f"{len(fires)} fires")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="simfire", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download LANDFIRE data into a scenario directory")
    f.add_argument(
        "--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"), required=True
    )
    f.add_argument("--name", default="landfire", help="scenario name (slugified)")
    f.add_argument("--out", required=True, help="scenario directory to create")
    f.set_defaults(func=_fetch)

    r = sub.add_parser("run", help="run a fire and save a PNG, GIF or WebP")
    r.add_argument("--scenario", help="scenario directory (default: procedural)")
    r.add_argument("--size", type=int, default=256, help="procedural landscape size (cells)")
    r.add_argument("--seed", type=int, default=0, help="terrain and ember seed")
    ig = r.add_mutually_exclusive_group()
    ig.add_argument("--ignite", help="ignition cell as x,y (column,row); default: center")
    ig.add_argument("--ignite-lonlat", help="ignition point as lon,lat (georeferenced scenarios)")
    r.add_argument("--wind-mph", type=float, default=10.0, help="20-ft wind speed")
    r.add_argument(
        "--wind-from",
        type=float,
        default=270.0,
        help="degrees the wind blows from (true north on a georeferenced scenario)",
    )
    r.add_argument("--moisture", choices=sorted(MOISTURE), default="dry")
    r.add_argument("--air-temp", type=float, default=25.0, help="air temperature, °C")
    r.add_argument("--no-spotting", action="store_true", help="disable ember spotting")
    r.add_argument("--no-crown-fire", action="store_true", help="keep fire on the surface")
    r.add_argument("--no-acceleration", action="store_true", help="new fires start at full rate")
    r.add_argument("--foliar-moisture", type=float, default=100.0, help="foliar moisture, %%")
    r.add_argument(
        "--moisture-model",
        action="store_true",
        help="model dead fuel moisture from weather, sun and terrain (--moisture sets 10/100-h)",
    )
    r.add_argument("--rh", type=float, default=20.0, help="relative humidity, %% (moisture model)")
    r.add_argument("--cloud", type=float, default=0.0, help="cloud cover, %% (moisture model)")
    r.add_argument(
        "--diurnal",
        metavar="TMIN,TMAX,RHMIN,RHMAX",
        help="daily temperature (°C) and humidity (%%) cycle; overrides --air-temp and --rh",
    )
    r.add_argument("--start-hour", type=float, default=13.0, help="local solar time at start")
    r.add_argument(
        "--date", type=month_day, default="07-15", help="MM-DD of the run (sun position)"
    )
    r.add_argument("--hours", type=float, default=6.0)
    r.add_argument("--frame-minutes", type=float, default=10.0)
    r.add_argument("--scale", type=int, default=2)
    r.add_argument("--out", default="fire.gif")
    r.add_argument(
        "--out-dir",
        help="also write GIS outputs here: GeoTIFFs (arrival time, flame length, intensity, "
        "spread rate, crown fire, burn state) and WGS84 GeoJSON perimeters",
    )
    r.add_argument(
        "--perimeter-interval",
        type=positive_float,
        metavar="MIN",
        help="with --out-dir: a perimeter every MIN minutes as well as the final one",
    )
    en = r.add_argument_group(
        "burn-probability ensemble (an uncalibrated spread of inputs, not a forecast)"
    )
    en.add_argument(
        "--ensemble",
        type=positive_int,
        metavar="N",
        help="run N members with perturbed wind and dead fuel moisture and write burn "
        "probability and arrival percentiles into --out-dir instead of --out; keeps every "
        "member's arrival times, about 4*N*rows*cols bytes (twice that while writing)",
    )
    en.add_argument(
        "--wind-speed-sigma",
        type=non_negative_float,
        default=0.2,
        help="log-sd of the wind speed factor (lognormal, median 1); 0 turns it off",
    )
    en.add_argument(
        "--wind-from-sd",
        type=non_negative_float,
        default=15.0,
        help="sd of the wind direction, degrees",
    )
    en.add_argument(
        "--moisture-sigma",
        type=non_negative_float,
        default=0.15,
        help="log-sd of the factor on dead fuel moistures (lognormal, median 1)",
    )
    en.add_argument(
        "--same-ember-seed",
        action="store_true",
        help="every member uses --seed for embers (default: member k uses seed + k)",
    )
    r.set_defaults(func=_run)

    e = sub.add_parser("export-web", help="export a scenario for the browser viewer (web/)")
    e.add_argument(
        "--scenario", help="scenario directory (with --replay: use it instead of LANDFIRE)"
    )
    eg = e.add_mutually_exclusive_group()
    eg.add_argument("--ignite", help="suggested ignition cell as x,y")
    eg.add_argument("--ignite-lonlat", help="suggested ignition point as lon,lat")
    e.add_argument("--out", default="web/scenarios", help="viewer scenario directory")
    er = e.add_argument_group("historical replay (the viewer's Replay mode)")
    er.add_argument(
        "--replay",
        metavar="FIRE",
        help="a fire directory (fire.json, optional landfire.tif and weather.json, as in "
        "tests/data/replay_post_2024), a saved fire JSON, or a WFIGS incident name or IRWIN ID",
    )
    er.add_argument("--name", help="viewer scenario name (default: <fire>-<year>), slugified")
    er.add_argument(
        "--refresh", action="store_true", help="download the WFIGS perimeters again (not cached)"
    )
    er.add_argument("--year", type=int, default=2024, help="discovery year (to pick by name)")
    er.add_argument("--state", default="CA", help="state of origin (to pick by name)")
    er.add_argument("--pad-km", type=float, default=3.0, help="minimum margin around the fire")
    er.add_argument("--start", choices=["origin", "perimeter"], default="origin")
    er.add_argument(
        "--ignition",
        choices=["region", "nearest"],
        default="nearest",
        help="origin start, early first perimeter: 'nearest' (default) lights its burnable "
        "cell nearest the origin; 'region' (opt-in, N29) does too, unless another "
        "connected burnable region holds more of that perimeter: then its cell there",
    )
    er.add_argument("--moisture", choices=sorted(MOISTURE), default="dry")
    er.add_argument("--spinup-hours", type=float, default=240.0, help="fuel conditioning")
    er.add_argument("--max-hours", type=float, help="score perimeters up to this many hours")
    er.add_argument("--seed", type=int, default=0, help="ember seed")
    er.add_argument("--no-spotting", action="store_true")
    er.add_argument("--no-crown-fire", action="store_true")
    er.add_argument(
        "--weather-model",
        choices=sorted(WEATHER_MODELS),
        default="era5",
        help="hourly weather source: era5 (Open-Meteo archive) or hrrr (NOAA HRRR, 2018 on, "
        "contiguous US); a fire directory's weather.json is era5",
    )
    e.set_defaults(func=_export_web)

    rp = sub.add_parser(
        "replay", help="replay a historical fire with observed weather and score it"
    )
    rp.add_argument("--fire", default="Post", help="WFIGS incident name or IRWIN ID")
    rp.add_argument(
        "--set",
        help="replay a named fire set instead (e.g. holdout; see simfire.data.fire_set); "
        "--png and --save-scenario then name directories",
    )
    rp.add_argument("--only", help="with --set: comma-separated fire keys to run")
    rp.add_argument(
        "--refresh", action="store_true", help="download the WFIGS perimeters again (not cached)"
    )
    rp.add_argument("--year", type=int, default=2024, help="discovery year (to pick by name)")
    rp.add_argument("--state", default="CA", help="state of origin (to pick by name)")
    rp.add_argument("--scenario", help="use this scenario directory instead of LANDFIRE")
    rp.add_argument("--save-scenario", help="save the fetched LANDFIRE scenario here")
    rp.add_argument("--pad-km", type=float, default=3.0, help="minimum margin around the fire")
    rp.add_argument(
        "--start",
        choices=["origin", "perimeter"],
        default="origin",
        help="ignite the point of origin, or burn the earliest perimeter",
    )
    rp.add_argument(
        "--ignition",
        choices=["region", "nearest"],
        default="nearest",
        help="origin start, early first perimeter: 'nearest' (default) lights its burnable "
        "cell nearest the origin; 'region' (opt-in, N29) does too, unless another "
        "connected burnable region holds more of that perimeter: then its cell there",
    )
    rp.add_argument(
        "--moisture",
        choices=sorted(MOISTURE),
        default="dry",
        help="live fuel moisture and starting 10/100-h moisture (dead fuels then follow "
        "the weather)",
    )
    rp.add_argument("--spinup-hours", type=float, default=240.0, help="fuel conditioning")
    rp.add_argument("--max-hours", type=float, help="score perimeters up to this many hours")
    rp.add_argument("--seed", type=int, default=0, help="ember seed (first of --seeds)")
    rp.add_argument("--seeds", type=positive_int, default=1, help="run this many ember seeds")
    rp.add_argument("--no-spotting", action="store_true")
    rp.add_argument("--no-crown-fire", action="store_true")
    rp.add_argument(
        "--wind-model",
        choices=["uniform", "terrain"],
        default="uniform",
        help="terrain: downscale each hour's wind over the terrain (WindNinja's "
        "mass-conserving solver, simfire.wind)",
    )
    rp.add_argument(
        "--wind-mesh",
        type=float,
        default=120.0,
        help="terrain wind mesh spacing, m (with --wind-model terrain)",
    )
    rp.add_argument(
        "--weather-model",
        choices=sorted(WEATHER_MODELS),
        default="era5",
        help="hourly weather source: era5 (Open-Meteo archive, the default) or hrrr (NOAA "
        "HRRR 3 km via Open-Meteo's Historical Forecast API, 2018 on, contiguous US)",
    )
    bg = rp.add_argument_group("BurnMD (2018-2021 fires; see simfire.data.burnmd)")
    bg.add_argument(
        "--burnmd",
        metavar="STATE/YEAR/NAME",
        help="the BurnMD incident to replay, e.g. Nevada/2020/Poodle (replaces --fire)",
    )
    bg.add_argument("--burnmd-root", help="extracted BurnMD directory (default: the cache)")
    bg.add_argument(
        "--perimeters",
        choices=["wfigs", "burnmd"],
        default="wfigs",
        help="score against WFIGS perimeters, or BurnMD's (discovery and origin from IRWIN)",
    )
    bg.add_argument(
        "--mitigations",
        choices=["none", "mapped", "estimated"],
        default="none",
        help="apply BurnMD's suppression lines as treatments: at the time each was mapped, "
        "or (sensitivity only) at MITRE's estimated build times",
    )
    rp.add_argument(
        "--score-until",
        choices=list(SCORE_UNTIL),
        default="end",
        help="end (default): score every perimeter; held: stop after the free phase, the "
        "perimeters before the observed fire first grew < 5%% (N24; shorter runs)",
    )
    rp.add_argument("--json", help="write the scores as JSON here")
    rp.add_argument("--png", help="write a PNG of the last perimeter over the simulation")
    rp.add_argument("--scale", type=int, default=1)
    we = rp.add_argument_group(
        "wind-uncertainty ensemble (N25; opt-in): burn probability from perturbed wind, "
        "scored against the observed perimeters"
    )
    we.add_argument(
        "--ensemble",
        type=positive_int,
        metavar="N",
        help="after the plain replay, run N members whose hourly wind direction and speed "
        "are perturbed (member k: ember seed --seed + k), and score the burn probability "
        "(Brier skill against the plain run, reliability, AUC, Dice of p >= 0.5) on the free "
        "phase and on every perimeter",
    )
    we.add_argument(
        "--wind-from-sd",
        type=non_negative_float,
        default=ENSEMBLE_WIND_FROM_SD,
        metavar="DEG",
        help="sd of the offset added to the wind direction, degrees (default "
        f"{ENSEMBLE_WIND_FROM_SD:g}, chosen on the fit set; N25)",
    )
    we.add_argument(
        "--wind-speed-sigma",
        type=non_negative_float,
        default=ENSEMBLE_WIND_SPEED_SIGMA,
        metavar="S",
        help="log-sd of the factor on the wind speed (lognormal, median 1; default "
        f"{ENSEMBLE_WIND_SPEED_SIGMA:g}, chosen on the fit set)",
    )
    we.add_argument(
        "--wind-corr-hours",
        type=positive_float,
        metavar="H",
        help="let each member's offset and factor drift as an AR(1) series with this "
        "correlation time (default: constant over the run)",
    )
    we.add_argument(
        "--out-dir",
        help="single fire: write the burn probability and arrival percentiles at the last "
        "scored perimeter here (as `simfire run --ensemble`), plus ensemble.json",
    )
    rp.set_defaults(func=_replay)

    bm = sub.add_parser(
        "burnmd", help="list fires in a local BurnMD extract, or show one (read-only)"
    )
    bm.add_argument("--root", help="extracted BurnMD directory (default: the simfire cache)")
    bm.add_argument("--state", help="state folder name, e.g. California")
    bm.add_argument("--year", type=int)
    bm.add_argument("--min-perimeters", type=int, default=0, help="distinct perimeter times")
    bm.add_argument("--fire", help="show this fire (needs --state and --year)")
    bm.add_argument("--geojson", help="with --fire: write perimeters and lines here")
    bm.set_defaults(func=_burnmd)

    fm = sub.add_parser(
        "firms",
        help="fetch and cache NASA FIRMS VIIRS detections for a fire set (needs a MAP_KEY)",
    )
    fm.add_argument("--set", default="fit", help="fire set (simfire.data.fire_set), e.g. fit")
    fm.add_argument("--only", help="comma-separated fire keys (default: every scored fire)")
    fm.add_argument("--offline", action="store_true", help="read the cache only")
    fm.add_argument("--json", help="write the per-fire summary here")
    fm.set_defaults(func=_firms)

    from simfire import diagnose

    dg = sub.add_parser(
        "diagnose",
        help="split each replay's error into direction, rate, timing, held, fuel and ignition",
    )
    diagnose.add_arguments(dg)
    dg.set_defaults(func=diagnose.run)

    from simfire import refit

    rf = sub.add_parser(
        "refit",
        help="refit global replay knobs on the fit set's free phase, with leave-one-fire-out (N27)",
    )
    refit.add_arguments(rf)
    rf.set_defaults(func=refit.run)

    from simfire import ensemble_fit

    ef = sub.add_parser(
        "ensemble-fit",
        help="choose the wind spread of replay ensembles by Brier skill on the fit set's "
        "free phase, with leave-one-fire-out (N25)",
    )
    ensemble_fit.add_arguments(ef)
    ef.set_defaults(func=ensemble_fit.run)

    b = sub.add_parser("rl-baselines", help="score the baseline policies on the RL task")
    b.add_argument("--size", type=int, default=64)
    b.add_argument("--resource", choices=["crew", "dozer"], default="dozer")
    b.add_argument("--agents", type=int, default=1)
    b.add_argument("--seeds", type=positive_int, default=20)
    b.add_argument("--seed-start", type=int, default=0, help="first evaluation seed")
    b.add_argument("--checkpoint", help="also score a PPO checkpoint from rl-train")
    b.set_defaults(func=_rl_baselines)

    bb = sub.add_parser("rl-bench", help="benchmark policies on fixed tracks and held-out seeds")
    bb.add_argument(
        "--checkpoint",
        action="append",
        metavar="[NAME=]PATHS",
        help="PPO checkpoint (repeatable). NAME=a.pt,b.pt or NAME='runs/*.pt' pools several "
        "training runs of one policy; the CIs then cover run-to-run variance too",
    )
    bb.add_argument("--tracks", nargs="+", help="subset of tracks (default: all)")
    bb.add_argument("--seeds", type=positive_int, default=40, help="test episodes per track")
    bb.add_argument("--json", help="also write the scores as JSON")
    bb.set_defaults(func=_rl_bench)

    t = sub.add_parser("rl-train", help="train a PPO policy on the RL task (needs [train])")
    t.add_argument("--size", type=int, default=64)
    t.add_argument("--resource", choices=["crew", "dozer"], default="dozer")
    t.add_argument("--agents", type=int, default=1)
    t.add_argument("--steps", type=int, default=1_000_000)
    t.add_argument("--envs", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    t.add_argument("--init", help="start from this checkpoint (e.g. a behavior-cloned net)")
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--entropy", type=float, default=0.01, help="entropy bonus coefficient")
    t.add_argument("--no-shield", action="store_true", help="allow moves into flames")
    t.add_argument("--arch", choices=["resnet", "cnn"], default="resnet")
    t.add_argument(
        "--warm-start",
        choices=["dagger", "none"],
        default="dagger",
        help="imitate the direct-attack planner (BC + DAgger) before PPO",
    )
    t.add_argument("--demo-episodes", type=int, default=250)
    t.add_argument("--dagger-rounds", type=int, default=4)
    t.add_argument("--target-kl", type=float, default=0.03, help="0 disables KL early stop")
    t.add_argument("--eval-every", type=int, default=25, help="iterations between validations")
    t.add_argument("--logdir", help="TensorBoard directory (default: logs/tb/<out stem>)")
    t.add_argument("--out", default="out/ppo/dozer.pt")
    t.set_defaults(func=_rl_train)

    subparsers = {"run": r, "export-web": e, "replay": rp}
    args = p.parse_args(argv)
    if args.cmd in subparsers:
        _reject_ignored(subparsers[args.cmd], args)
    if args.cmd == "run" and args.ensemble and not args.out_dir:
        r.error("--ensemble needs --out-dir")
    return args.func(args)


#: Options each command would silently ignore, as (options, condition under which they are
#: ignored, reason). Each check fires only when an option differs from its default.
_IGNORED: dict[str, list[tuple[tuple[str, ...], object, str]]] = {
    "run": [
        (("size",), lambda a: a.scenario, "--size sets the procedural landscape; --scenario given"),
        (
            ("rh", "cloud", "diurnal", "start_hour", "date"),
            lambda a: not a.moisture_model,
            "only the dead fuel moisture model uses these; add --moisture-model",
        ),
        (
            ("perimeter_interval",),
            lambda a: not a.out_dir,
            "perimeters are GIS outputs; add --out-dir",
        ),
        (
            ("wind_speed_sigma", "wind_from_sd", "moisture_sigma", "same_ember_seed"),
            lambda a: not a.ensemble,
            "these set the ensemble's perturbations; add --ensemble N",
        ),
        (
            ("out", "frame_minutes"),
            lambda a: a.ensemble,
            "an ensemble writes its rasters, perimeters and PNG preview into --out-dir",
        ),
    ],
    "export-web": [
        (
            (
                "name",
                "refresh",
                "year",
                "state",
                "pad_km",
                "start",
                "moisture",
                "spinup_hours",
                "max_hours",
                "seed",
                "no_spotting",
                "no_crown_fire",
                "weather_model",
            ),
            lambda a: not a.replay,
            "these configure --replay",
        ),
        (
            ("ignite", "ignite_lonlat"),
            lambda a: a.replay,
            "a replay ignites at the fire's origin or first perimeter",
        ),
    ],
    "replay": [
        (("only",), lambda a: not a.set, "--only picks fires from --set"),
        (
            ("fire", "year", "state", "scenario", "pad_km", "start", "burnmd"),
            lambda a: a.set,
            "--set fixes each fire, its LANDFIRE box and its start",
        ),
        (("fire", "year", "state"), lambda a: a.burnmd, "--burnmd names the fire"),
        (
            ("burnmd_root", "perimeters", "mitigations"),
            lambda a: not a.burnmd,
            "these read a BurnMD incident; add --burnmd",
        ),
        (
            ("save_scenario",),
            lambda a: a.scenario,
            "--save-scenario saves the LANDFIRE download; --scenario skips it",
        ),
        (
            ("wind_mesh",),
            lambda a: a.wind_model != "terrain",
            "--wind-mesh sets the terrain wind mesh (--wind-model terrain)",
        ),
        (
            ("wind_from_sd", "wind_speed_sigma", "wind_corr_hours", "out_dir"),
            lambda a: not a.ensemble,
            "these set the wind-uncertainty ensemble; add --ensemble N",
        ),
        (("seeds",), lambda a: a.ensemble, "--ensemble gives each member its own ember seed"),
        (("out_dir",), lambda a: a.set, "--out-dir writes one fire's burn probability"),
    ],
}


def _reject_ignored(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit with a usage error if an option was given that this combination would ignore."""
    for names, ignored_if, why in _IGNORED.get(args.cmd, []):
        if not ignored_if(args):  # type: ignore[operator]
            continue
        given = [n for n in names if getattr(args, n) != _default(parser, n)]
        if given:
            flags = ", ".join("--" + n.replace("_", "-") for n in given)
            parser.error(f"{flags} would be ignored: {why}")


def _default(parser: argparse.ArgumentParser, dest: str):
    """An option's default as parsed (argparse converts string defaults with ``type``)."""
    action = next(a for a in parser._actions if a.dest == dest)
    if isinstance(action.default, str) and callable(action.type):
        return action.type(action.default)
    return action.default


if __name__ == "__main__":
    raise SystemExit(main())
