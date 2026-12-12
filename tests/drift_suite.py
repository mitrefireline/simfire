"""Drift suite: whole-fire summary metrics pinned in ``tests/data/drift_reference.json``.

``behave_parity.rs`` pins single-point fire behavior. This pins what a whole run produces
(burned area over time, arrival-time quantiles, crown and spot activity, and skill against
a real fire), so a change anywhere in the engine or the replay pipeline that moves results
shows up as a diff. ``tests/test_drift.py`` checks it in the default suite.

Cases:

* ``post-2024``: the 2024 Post Fire replay (``simfire replay``'s default) on a cropped,
  checked-in copy of its pre-fire LANDFIRE data, WFIGS perimeters and Open-Meteo weather
  (``tests/data/replay_post_2024/``), scored up to 44 h after discovery. Post is in the
  held-out set (:mod:`simfire.data.fire_set`); it was pinned here before the sets existed.
* ``apple-acres-2025``: the same for a fit-set fire (``tests/data/replay_apple_acres_2025/``),
  a grass fire in north-central Washington scored over its first-day run (up to 13 h).
* ``procedural-*``: synthetic landscapes with fixed seeds covering wind-driven spread with
  crown fire and spotting, the dead fuel moisture model with a daily cycle and a wind
  shift, and pure surface spread.

When a change is meant to move results, regenerate the reference and explain why in the
commit:

    uv run python tests/drift_suite.py --update

``--make-fixtures`` rebuilds the Post Fire fixture from the network (WFIGS, Open-Meteo and
LANDFIRE, which needs the LANDFIRE email setting); it should rarely be needed.
``--make-fit-fixture`` rebuilds the Apple Acres fixture from the fit set's cached data under
``~/.cache/simfire`` (what ``simfire replay --set fit`` downloads). Run it offline, e.g. with
``HTTPS_PROXY=http://127.0.0.1:9``, so a missing cache file fails instead of downloading.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
REFERENCE = DATA / "drift_reference.json"
POST = DATA / "replay_post_2024"
APPLE_ACRES = DATA / "replay_apple_acres_2025"
#: Hours after discovery the Apple Acres case scores: its first-day run (perimeters at 4.8,
#: 11.4 and 12.2 h; the next is at 80 h).
APPLE_ACRES_HOURS = 13.0

#: Relative tolerance on areas, times and counts; absolute tolerance on skill scores.
REL_TOL = 1e-3
ABS_TOL = 1e-3


def _run_metrics(sim, checkpoints_h: list[float]) -> dict[str, float]:
    """Burned area at each checkpoint, then arrival quantiles and fire activity at the end."""
    out: dict[str, float] = {}
    t0 = sim.time
    for h in checkpoints_h:
        sim.advance(t0 + h * 60 - sim.time)
        out[f"burned_ha_{h:g}h"] = sim.burned_area_ha
    arrival = sim.arrival[sim.arrival <= sim.time] - t0
    for q in (10, 50, 90):
        out[f"arrival_p{q}_min"] = float(np.percentile(arrival, q))
    out["max_flame_length_m"] = float(sim.flame_length.max())
    out["crowning_cells"] = int((sim.crown_state == 2).sum())
    out["torching_cells"] = int((sim.crown_state == 1).sum())
    out["spot_fires"] = sim.spot_fires
    return out


def case_procedural_wind() -> dict[str, float]:
    from simfire import Moisture, Scenario

    scn = Scenario.procedural(160, 160, seed=11)
    sim = scn.simulation(wind_speed=6.0, wind_from=250, moisture=Moisture.dry(), seed=3)
    assert sim.ignite(40, 90)
    return _run_metrics(sim, [1, 3, 6])


def case_procedural_moisture_model() -> dict[str, float]:
    from simfire import Moisture, Scenario

    scn = Scenario.procedural(160, 160, seed=23)
    sim = scn.simulation(
        wind_speed=4.0,
        wind_from=200,
        moisture=Moisture.moderate(),
        moisture_model=True,
        diurnal=(12.0, 31.0, 14.0, 65.0),
        latitude=38.0,
        day_of_year=220.0,
        start_hour=11.0,
        seed=5,
    )
    sim.schedule_weather(
        300,
        wind_speed=7.0,
        wind_from=300,
        moisture=Moisture.moderate(),
        diurnal=(12.0, 31.0, 14.0, 65.0),
    )
    assert sim.ignite(80, 80)
    return _run_metrics(sim, [2, 6, 12])


def case_procedural_surface() -> dict[str, float]:
    from simfire import Moisture, Scenario

    scn = Scenario.procedural(128, 128, seed=5)
    sim = scn.simulation(
        wind_speed=9.0,
        wind_from=315,
        moisture=Moisture.very_dry(),
        spotting=False,
        crown_fire=False,
        acceleration=0.0,
    )
    assert sim.ignite(30, 30)
    return _run_metrics(sim, [1, 2, 4])


def _replay_case(directory: Path, name: str, config) -> dict[str, float]:
    from simfire import Scenario, replay
    from simfire.data import fires, weather

    scn = Scenario.from_geotiff(directory / "landfire.tif", name=name)
    fire = fires.FireRecord.load(directory / "fire.json")
    wx = weather.HourlyWeather.from_open_meteo(json.loads((directory / "weather.json").read_text()))
    res = replay.run(fire, scn, wx, config)
    out: dict[str, float] = {"ignition_x": res.ignition_cell[0], "ignition_y": res.ignition_cell[1]}
    for o in res.observations:
        key = f"{o.hours:.1f}h"
        out[f"obs_ha_{key}"] = o.obs_ha
        out[f"sim_ha_{key}"] = o.sim_ha
        out[f"dice_{key}"] = o.dice
        out[f"jaccard_{key}"] = o.jaccard
    out["spot_fires"] = res.sim.spot_fires
    out["crowning_cells"] = int((res.sim.crown_state == 2).sum())
    return out


def case_post_2024() -> dict[str, float]:
    from simfire import replay

    return _replay_case(POST, "post-2024", replay.ReplayConfig(max_hours=44))


def case_apple_acres_2025() -> dict[str, float]:
    from simfire import replay

    return _replay_case(
        APPLE_ACRES, "apple-acres-2025", replay.ReplayConfig(max_hours=APPLE_ACRES_HOURS)
    )


CASES: dict[str, Callable[[], dict[str, float]]] = {
    "post-2024": case_post_2024,
    "apple-acres-2025": case_apple_acres_2025,
    "procedural-wind": case_procedural_wind,
    "procedural-moisture-model": case_procedural_moisture_model,
    "procedural-surface": case_procedural_surface,
}


def compare(name: str, got: dict[str, float], ref: dict[str, float]) -> list[str]:
    """Human-readable differences beyond tolerance (empty if none)."""
    diffs = []
    for key in sorted(set(got) | set(ref)):
        if key not in ref:
            diffs.append(f"{name}.{key}: new metric {got[key]!r} (not in reference)")
        elif key not in got:
            diffs.append(f"{name}.{key}: missing (reference {ref[key]!r})")
        else:
            a, b = float(got[key]), float(ref[key])
            is_skill = key.startswith(("dice", "jaccard"))
            ok = (
                math.isclose(a, b, abs_tol=ABS_TOL)
                if is_skill
                else math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-9)
            )
            if not ok:
                diffs.append(f"{name}.{key}: {a:.6g} vs reference {b:.6g} ({a - b:+.6g})")
    return diffs


def _keep_perimeters(fire, max_hours: float) -> None:
    """Keep the perimeters the suite scores, with coordinates rounded to ~1 m."""
    keep = [p for p in fire.perimeters if p.time - fire.discovery <= dt.timedelta(hours=max_hours)]
    for p in keep:
        p.geometry = json.loads(json.dumps(p.geometry), parse_float=lambda s: round(float(s), 5))
    fire.perimeters = keep


def _crop_landfire(src: Path, fire, out_path: Path) -> None:
    """Write the LANDFIRE clip ``src`` cropped to a tight frame around ``fire``."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds

    with rasterio.open(src) as ds:
        win = from_bounds(
            *transform_bounds("EPSG:4326", ds.crs, *fire.bbox(pad_km=1.0, pad_frac=0.1)),
            ds.transform,
        )
        win = win.round_offsets().round_lengths()
        data = ds.read(window=win)
        profile = ds.profile | {
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": ds.window_transform(win),
            "compress": "deflate",
            "predictor": 2,
            "zlevel": 9,
            "tiled": True,
        }
        with rasterio.open(out_path, "w", **profile) as out:
            out.write(data)
            out.descriptions = ds.descriptions


def make_fixtures() -> None:
    """Rebuild ``tests/data/replay_post_2024`` from the network (see the module docstring)."""
    from simfire.data import fires, landfire, weather
    from simfire.replay import weather_request

    fire = fires.fetch("Post", year=2024, state="CA")
    _keep_perimeters(fire, 44)
    POST.mkdir(parents=True, exist_ok=True)
    fire.save(POST / "fire.json")
    # Crop the same LANDFIRE request `simfire replay` makes to a tighter frame.
    src = landfire.fetch(fire.bbox(), layers=landfire.prefire_layers(fire.year))
    _crop_landfire(src, fire, POST / "landfire.tif")
    data = weather.fetch_json(*weather_request(fire))
    (POST / "weather.json").write_text(json.dumps(data))
    print(f"wrote {POST}")


def make_fit_fixture() -> None:
    """Rebuild ``tests/data/replay_apple_acres_2025`` from the fit set's cached fire record,
    LANDFIRE clip and weather (the requests ``simfire replay --set fit`` makes)."""
    from simfire.data import fire_set, fires, landfire, weather
    from simfire.replay import ReplayConfig, weather_request

    f = next(e for e in fire_set.FIT if e.key == "apple-acres-2025")
    fire = fires.fetch(f.irwin_id)
    set_config = ReplayConfig(start=f.start, max_hours=fire_set.SET_MAX_HOURS)
    data = weather.fetch_json(*weather_request(fire, set_config))
    src = landfire.fetch(f.bbox, layers=landfire.prefire_layers(f.year))
    _keep_perimeters(fire, APPLE_ACRES_HOURS)
    APPLE_ACRES.mkdir(parents=True, exist_ok=True)
    fire.save(APPLE_ACRES / "fire.json")
    _crop_landfire(src, fire, APPLE_ACRES / "landfire.tif")
    # The cached series runs to a day after the fire's last perimeter; end it where a request
    # for the kept perimeters would (the end of the day after the last one, UTC).
    if data.get("utc_offset_seconds"):
        raise ValueError("expected Open-Meteo times in GMT")
    end = (fire.perimeters[-1].time + dt.timedelta(days=2)).date().isoformat()
    n = sum(t < end for t in data["hourly"]["time"])
    data["hourly"] = {k: v[:n] for k, v in data["hourly"].items()}
    weather.HourlyWeather.from_open_meteo(data)  # still a valid response
    (APPLE_ACRES / "weather.json").write_text(json.dumps(data))
    print(f"wrote {APPLE_ACRES}")


def compute() -> dict[str, dict[str, float]]:
    return {name: fn() for name, fn in CASES.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--update", action="store_true", help=f"rewrite {REFERENCE.name}")
    p.add_argument("--make-fixtures", action="store_true", help="rebuild the Post Fire fixture")
    p.add_argument(
        "--make-fit-fixture",
        action="store_true",
        help="rebuild the Apple Acres fixture from the cache",
    )
    args = p.parse_args()
    if args.make_fixtures:
        make_fixtures()
    if args.make_fit_fixture:
        make_fit_fixture()
    results = compute()
    ref = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
    diffs = [d for name, got in results.items() for d in compare(name, got, ref.get(name, {}))]
    print("\n".join(diffs) or "no drift")
    if args.update:
        # Print what moved first (above) so it can go in the commit message (AGENTS rule 1).
        REFERENCE.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        print(f"wrote {REFERENCE}")
        return 0
    return 1 if diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
