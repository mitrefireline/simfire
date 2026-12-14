# SimFire v3

Fast wildfire spread simulation on real landscapes, built for interactive exploration and
reinforcement-learning research. The core is a Rust engine with Python bindings and a
WebAssembly build that runs in a browser. Its fire-behavior equations match BehavePlus case by
case. How closely whole simulated fires match real ones is measured and reported, shortfalls
included, in the [validation report](docs/validation.md). It is a research tool, not an
operational forecasting system.

**[Live demo](https://cameronhilton.github.io/simfire/)** (the engine in your browser, nothing
to install) · **[Docs site](https://cameronhilton.github.io/simfire/docs/)**

<p align="center">
  <img src="assets/julian_santa_ana.jpg" width="560"
       alt="Simulated 4-hour Santa Ana wind fire near Julian, California on LANDFIRE fuels and terrain">
  <br><em>The first 4 hours of a 25 mph northeast-wind fire near Julian, CA, on real LANDFIRE 2025
  fuels, canopy and terrain. Timber torches and crowns (black), embers start spot fires ahead of
  the front, and roads stop the fire only where its flames are too short to breach them.</em>
</p>

> **SimFire v3 is an independent fork and ground-up rewrite of [MITRE SimFire](https://github.com/mitrefireline/simfire)**,
> created at The MITRE Corporation by Michael Doyle, Michael Threet, Marissa Dotter, Chris Kempis,
> Alex Tapley, Tim Welsh, Dhanuj Gandikota, Lauren Schambach and Aidan Fennelly as part of the
> MITRE Fireline project. Their v2 code is on the `main` branch and in git history; v3 lives on
> the `v3` branch. SimFire v3 was written by [Cameron Hilton](https://github.com/cameronhilton), with Claude
> (Anthropic) as a coding agent.
> This fork is not affiliated with or endorsed by MITRE. See
> [Credits and license](#credits-and-license) and [NOTICE](NOTICE).
>
> Coming from v2 or SimHarness? v2 scripts can run on v3 through `simfire.compat.v2`, which
> keeps v2's `FireSimulation` and `Config` interface. The [migration guide](docs/guide/migrating.md)
> maps each v2 call, config key and SimHarness concept to v3.

## See it

<table>
  <tr>
    <td width="50%"><img src="docs/media/viewer-julian.gif" alt="A fire spreading across the Julian landscape in the browser viewer, with a dozer line built ahead of it"></td>
    <td width="50%"><img src="docs/media/viewer-3d.jpg" alt="The same fire draped over a 3D terrain mesh"></td>
  </tr>
  <tr>
    <td><em>The browser viewer: a 15 mph fire near Julian, a dozer line cut across its run, and a
    live comparison with the same fire left alone (green: cells the line saved). Embers and long
    flames breach much of it.</em></td>
    <td><em>The same run on a WebGL2 terrain mesh.</em></td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/media/viewer-replay.jpg" alt="The 2024 Post Fire replayed in the viewer against its mapped perimeters, with a score table"></td>
  </tr>
  <tr>
    <td colspan="2"><em>Historical replay: the 2024 Post Fire with the weather it burned in, scored
    against each mapped perimeter (cyan outline; blue missed, violet false alarm). No fitting, no
    suppression.</em></td>
  </tr>
</table>

All media are from real runs. [tools/readme_media.py](tools/readme_media.py) regenerates the
viewer images.

## What changed from MITRE SimFire v2

v2 is a Python/pygame simulator built to feed MITRE's SimHarness RL harness. By late 2026 its
pinned dependencies no longer installed on current Python, and the LANDFIRE page it scraped
had gone away ([design §1](docs/design.md#1-why-a-rewrite)). v3 keeps the goal and the license and replaces
the implementation:

| | SimFire v2 (MITRE, `main`) | SimFire v3 (this fork, `v3`) |
|---|---|---|
| Engine | Python; fire state is a list of pygame sprites, updated per cell in Python | Rust; event-driven minimum-travel-time spread ([engine.rs](crates/simfire-core/src/engine.rs)) |
| Speed, 512² grid | 125 ms per step and 4.6 s to initialize on v2's functional chaparral config ([benchmark](docs/design.md#12-performance)) | ~0.06–0.08 ms per simulated minute with spotting and crown fire on, on the v3 bench's procedural landscape (`cargo run --release -p simfire-core --example bench`). Different workloads, so not a like-for-like ratio |
| Surface fire | Rothermel with the 1-h fuel class only, no midflame wind adjustment | Rothermel/Albini ported from USFS [`behave`](https://github.com/firelab/behave); matches BehavePlus on 31,800 cases |
| Crown fire, spotting, acceleration | — | Van Wagner / Rothermel / Scott & Reinhardt crown fire (3,360 parity cases), Albini spotting with Schroeder ignition, Alexander acceleration |
| Fuel moisture | One value set in the config | Optional per-cell dead fuel moisture following sun, slope, shade and a daily cycle (NFDRS 1978) |
| Real landscapes | LANDFIRE client broken (old endpoint returns 404) | LANDFIRE Product Service v2 client, 30 m fuels, canopy and terrain for any CONUS box, cached |
| Real fires | BurnMD historical data layer | `simfire replay`: WFIGS perimeters and Open-Meteo hourly weather, scored with Sørensen-Dice; a fixed held-out set of 10 fires that nothing is tuned on |
| Suppression | Fire line, scratch line and wet line cells that fire does not cross | Hand lines, dozer lines and roads with real widths that hold or get breached by flame length (Wilson 1988); wet lines and retardant |
| Viewer | pygame window | Static web page, ~220 KB WebAssembly engine: 2D and 3D, what-if compare, time scrubber, share links, GeoJSON export |
| RL | SimHarness (Ray RLlib 2.10, Python 3.9) | Gymnasium and PettingZoo environments in-package, classical baselines, BC + DAgger + PPO training (tested on Apple GPUs via MPS), `rl-bench` with bootstrap CIs |
| Outputs | GIF, spread graph | GeoTIFF rasters, GeoJSON perimeters, FSPro-style burn-probability ensembles |
| Testing | pytest | One gate: cargo fmt/clippy/test, BehavePlus parity, a whole-fire drift suite, ruff, pytest, an optional headless-browser smoke test |

## Features

- **Fire behavior that matches BehavePlus.** Rothermel (1972) surface fire with Albini (1976)
  multi-size-class weighting, dynamic herbaceous curing, wind adjustment factors and elliptical
  fire shape, ported from the USFS [`behave`](https://github.com/firelab/behave) engine. It
  matches behave on 31,800 surface-fire test cases (every standard fuel model, each on a grid
  of 4 moisture scenarios, 4–5 wind speeds, 3 slopes, 3 wind directions and 2 canopy settings,
  with Rothermel's wind limit off and on), and on its crown fire and spotting models too. All 13 Anderson and 40 Scott & Burgan fuel models
  are included. That checks the equations, not whole fires: on ten held-out historical fires,
  untuned and without suppression, the median per-fire Sørensen-Dice is 0.48 (0.14–0.73), and
  simulated fires often run too far, too early or the wrong way. Calibration, a second weather
  source and terrain wind have not improved that so far
  ([validation](docs/validation.md)).
- **Event-driven minimum-travel-time spread.** Each cell records the fire's arrival time,
  processed in time order on a multi-ring neighbor stencil
  ([engine.rs](crates/simfire-core/src/engine.rs)), so there are no octagon artifacts and step
  size does not change the result.
- **Barriers that behave like barriers.** Hand lines, dozer lines and roads have real widths.
  They hold unless the flame length is long enough to breach them (Wilson 1988). Wet lines and
  retardant slow spread, and can wear off after a set time.
- **Crown fire and ember spotting.** Fires torch and crown where LANDFIRE has canopy fuel, and
  evaluate crowning in every spread direction, so backing fires stay on the ground while the
  head runs through the canopy. Burning cells launch embers downwind, up to Albini's maximum
  spotting distance, and each ember lights with Schroeder's ignition probability. Runs stay
  reproducible from a seed.
- **Fire acceleration and fuel moisture.** New fires build up to their equilibrium rate
  (Alexander 1985). With `moisture_model=True`, dead fuels dry and wet per cell with
  temperature, humidity, the sun on each slope and canopy shade
  ([moisture.rs](crates/simfire-core/src/moisture.rs)).
- **Real data in one call.** LANDFIRE fuels, canopy and elevation for any CONUS bounding box;
  WFIGS perimeters and Open-Meteo weather for historical fires.
- **Counterfactuals are cheap.** `sim.copy()` shares the landscape, so "what if we had cut this
  line" is one copy and one more run, in Python, in the viewer, and in the RL reward.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs/)).

```bash
uv sync --all-extras                     # builds the Rust extension into .venv
uv run simfire run --size 320 --seed 4 --wind-mph 14 --wind-from 240 --hours 8 --out fire.gif
```

On real terrain:

```bash
# LANDFIRE requires an email address per request (no key). Set it once:
export SIMFIRE_LANDFIRE_EMAIL=you@example.com
uv run simfire fetch --bbox -116.70 32.98 -116.52 33.12 --name julian --out scenarios/julian
uv run simfire run --scenario scenarios/julian --ignite-lonlat=-116.585,33.095 \
    --wind-mph 25 --wind-from 45 --moisture very-dry --hours 8 --out julian.gif
```

In the browser (the picker's gallery already has Julian, the Post Fire and two more replays,
checked in under `web/gallery/`, so the exports are optional):

```bash
tools/build_web.sh                       # needs: rustup target add wasm32-unknown-unknown
uv run simfire export-web --scenario scenarios/julian --ignite-lonlat=-116.585,33.095
uv run simfire export-web --replay tests/data/replay_post_2024   # checked-in Post Fire data
python3 -m http.server -d web 8765       # open http://localhost:8765
```

From Python:

```python
import simfire
from simfire import viz

scn = simfire.Scenario.from_landfire((-116.70, 32.98, -116.52, 33.12), name="julian")
sim = scn.simulation(wind_speed=simfire.mph(25), wind_from=45, moisture=simfire.Moisture.very_dry())
sim.ignite(*scn.lonlat_to_cell(-116.585, 33.095))
sim.advance(120)                                     # minutes
sim.apply_treatment([(x, 150) for x in range(300, 380)], "dozer")
counterfactual = sim.copy()                          # cheap: the landscape is shared
sim.advance(6 * 60)

sim.arrival          # float32 [rows, cols]: fire arrival time in minutes (inf = unburned)
sim.burn_state       # uint8: 0 unburned, 1 burning, 2 burned
sim.flame_length     # float32: flame length (m) when each cell ignited
viz.save_png(viz.render(sim), "julian.png")
```

Units are SI: meters, minutes, and 20-ft wind in m/s (use `simfire.mph()` / `simfire.kmh()`)
with the meteorological "from" direction. Row 0 is north.

Reinforcement learning:

```python
from simfire.rl import FireEnv
env = FireEnv(size=64, resource="dozer")     # ~7,000 steps/s at 64²
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Documentation

| Guide | What's in it |
|---|---|
| [Browser viewer](docs/guide/viewer.md) | Tools, map layers, 3D, what-if compare, share links, replay mode, scenario gallery |
| [Historical replay](docs/guide/replay.md) | `simfire replay`, the Post Fire example, the held-out set of 10 fires and its untuned scores, the drift suite |
| [Reinforcement learning](docs/guide/rl.md) | Environments, reward, baselines, PPO training, `rl-bench` results |
| [GIS outputs and burn probability](docs/guide/outputs.md) | GeoTIFF/GeoJSON outputs and FSPro-style ensembles |
| [Migrating from v2 and SimHarness](docs/guide/migrating.md) | The `simfire.compat.v2` compatibility layer, v2 API and config mapping, what changed and why, SimHarness → `simfire.rl` |
| [Design](docs/design.md) | Why v3 is a rewrite, the architecture, key decisions and their reasons |
| [Validation](docs/validation.md) | BehavePlus parity, the drift suite, and skill on real fires: what helped and what didn't |
| [Roadmap](docs/roadmap.md) | Open work, hardware and scaling, feature ideas, comparators |
| [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) | The fire science the models implement |

## Tech stack

- **Engine:** Rust (2024 edition), no unsafe-heavy dependencies; optional `rayon` parallelism.
- **Python:** 3.11+, bindings with [PyO3](https://pyo3.rs/) built by [maturin](https://www.maturin.rs/),
  managed with [uv](https://docs.astral.sh/uv/). Data: rasterio, pyproj, httpx. Viz: matplotlib,
  Pillow. RL: Gymnasium, PettingZoo, SciPy; training: PyTorch (MPS on Apple GPUs), TensorBoard.
- **Browser:** the engine compiled to `wasm32-unknown-unknown` behind a C ABI, plus vanilla
  JavaScript and WebGL2. No framework, no bundler.
- **References:** BehavePlus (`behave`, C++) generates the parity data; a WindNinja port backs
  the opt-in terrain wind model.

## Layout

| Path | What |
|---|---|
| `crates/simfire-core` | Rust engine: fuels, surface and crown fire, spotting, moisture, landscape, spread, procedural terrain |
| `crates/simfire-py` | PyO3 bindings (`simfire._core`) |
| `crates/simfire-wasm` | C-ABI WebAssembly build of the engine and renderer for `web/` |
| `web` | Browser viewer (vanilla JS, no build step beyond `tools/build_web.sh`) |
| `python/simfire` | Python API: scenarios, data clients (LANDFIRE, WFIGS, Open-Meteo), historical replay, rendering, CLI, `rl` environments and training |
| `tests`, `crates/*/tests` | pytest suite, drift suite, BehavePlus parity tests |
| `tools` | The gate, web build, scenario gallery builder, fuel-table generator, BehavePlus oracle, viewer smoke test, README media |
| `docs` | Design, validation, roadmap, user guides |

## Development

```bash
tools/check.sh            # the full gate: Rust fmt/clippy/tests, extension build, ruff, pytest
tools/check.sh --fast     # Rust and ruff only
tools/check.sh --web      # also build the viewer and drive it in headless Chromium
tools/build_site.sh       # the GitHub Pages site (viewer + docs) into _site/
cargo run --release -p simfire-core --example bench
uv run pytest -m network  # live LANDFIRE, WFIGS and Open-Meteo tests
uv run python tests/drift_suite.py   # whole-fire drift report (--update to accept a change)
```

Physics changes must keep the BehavePlus parity tests passing, and changes that move whole-fire
results regenerate the drift reference with a reason in the commit. Coding agents (and people)
should read [AGENTS.md](AGENTS.md) first: it is the operating contract for this repo (setup,
the gate, engineering rules, generated files, git and approvals). `CLAUDE.md` points to it.

## Roadmap

Next up: a containment model and more fit fires for historical replay, better wind input at
the fire, and RL that generalizes across tracks and beats its direct-attack teacher (pooled PPO
now only matches it). Windows, CUDA and multi-GPU training are untested.
See [docs/roadmap.md](docs/roadmap.md).

## Credits and license

SimFire v3 was written by [Cameron Hilton](https://github.com/cameronhilton), with Claude (Anthropic) as a coding agent.

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). SimFire was originally developed by
The MITRE Corporation as part of the [MITRE Fireline](https://github.com/mitrefireline) project:

> Copyright ©2023 The MITRE Corporation. ALL RIGHTS RESERVED. Approved for Public Release; Distribution Unlimited. Public Release Case Number 22-3261.

Thank you to its authors: Michael Doyle, Michael Threet, Marissa Dotter,
Chris Kempis, Alex Tapley, Tim Welsh, Dhanuj Gandikota, Lauren Schambach and Aidan Fennelly. v3 is an
independent fork, not affiliated with or endorsed by MITRE; [NOTICE](NOTICE) states what it changed.
If this code is used in a deployment or embedded in another project, MITRE asks that you email
opensource@mitre.org. If you cite this work, please cite the original SimFire too
([CITATION.cff](CITATION.cff)). v3's RL environments replace MITRE's
[SimHarness](https://github.com/mitrefireline/simharness), by the same team.

The surface fire, crown fire and spotting models are ports of the public-domain USFS Missoula Fire
Sciences Laboratory [`behave`](https://github.com/firelab/behave) library (the BehavePlus engine),
which also generates the fuel table and the parity references. The terrain wind model is a port of
[WindNinja](https://github.com/firelab/windninja)'s mass-conserving solver. The fire science behind
them (Rothermel, Albini, Anderson, Scott and Burgan, Van Wagner, Finney and others) is cited in
[ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md).

Data: fuels and terrain from [LANDFIRE](https://landfire.gov/) (U.S. Department of the Interior and
USDA Forest Service); fire perimeters from the National Interagency Fire Center (NIFC) WFIGS;
historical weather by [Open-Meteo.com](https://open-meteo.com/)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); its free API is for non-commercial
use), from Copernicus ERA5 and ECMWF IFS; contains modified Copernicus Climate Change Service
information 2026.
