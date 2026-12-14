# SimFire v3 design

_Part of the [SimFire v3 docs](../README.md#documentation). This page covers why v3 is a
rewrite, how it is built, and the main decisions with their reasons. How well it matches
BehavePlus and real fires is in [validation.md](validation.md). Open work is in
[roadmap.md](roadmap.md)._

SimFire v3 was written by [Cameron Hilton](https://github.com/cameronhilton), with Claude (Anthropic) as a
coding agent: nearly all commits were co-authored with it, every change since the gate
(`tools/check.sh`) was added early in the branch went through it, and larger changes were reviewed by separate AI-agent sessions that had not
written the code. `AGENTS.md` is the contract those agents work under. It is a
rewrite of MITRE's SimFire v2 and folds in the role of MITRE's SimHarness. Both MITRE projects
are by the MITRE Fireline team (see the [README](../README.md#credits-and-license) and
[NOTICE](../NOTICE)).

## 1. Why a rewrite

In December 2026, `simfire` at `04905b1` (last commit Nov 2024) and `simharness` at `0ffdd5d`
(last commit Aug 2024) were installed, run and read on a current machine. Most of what follows
is ecosystem drift since they were written, not a judgement on the original design: v2 and
SimHarness did what they were built for, and the concept they set out (an open,
Rothermel-based, RL-friendly wildfire simulator on real landscapes) is the one v3 keeps.

### 1.1 Running v2 in 2026

| Check | Result |
|---|---|
| `pip install -e .` on Python 3.12 with the project's constraints | Fails: `reportlab ^3.6` builds from source, and its build downloads fonts from a URL that now returns HTTP 403 |
| Install with the latest versions of the same dependencies | `import simfire` fails: setuptools removed `pkg_resources` |
| ...after patching that | `geotiff` (unmaintained) pins `zarr==2.12`, which breaks against current `numcodecs` |
| ...after pinning `numcodecs<0.13` | 35 of 97 tests fail: reportlab 4 needs a cairo backend, used only to rasterize a contour SVG |
| ...after replacing that SVG step with a direct matplotlib render | 94 of 97 pass. The 3 failures are all LANDFIRE |
| LANDFIRE via the `landfire` client (last release Mar 2023) | `ProductSearch` scrapes `lfps.usgs.gov/helpdocs/productstable.html`, which now returns 404. LANDFIRE moved to a new LFPS v2 job API, which also requires an email parameter. Every operational and historical scenario fails |
| Other API breakage | `collections.Sequence` (removed in Python 3.10), `scipy.ndimage.morphology` (removed), pydantic-v1 config in the `landfire` client |
| BurnMD historical dataset | Still downloadable (362 MB `BurnMD.zip` via Git LFS on `mitrefireline/burnmd`) |
| Current data endpoints | NIFC WFIGS perimeters, USGS 3DEP elevation and NOAA HRRR on AWS all respond |
| SimHarness dependency resolution | Resolves only on Python 3.9 or 3.11; no `ray==2.10` wheels for 3.12 |
| `pip-audit` on both `poetry.lock` files | simfire: 237 advisory entries across 22 packages; simharness: 474 across 38 (some are duplicate aliases). The locks need a full refresh either way |

### 1.2 Performance

Functional config, chaparral, headless, on an Apple M4 Pro. The prototype was a naive NumPy
stencil with the *same physics* as v2, written only to measure where the time went.

| Grid | v2 init | v2 ms/step | NumPy prototype init | Prototype ms/step |
|---|---|---|---|---|
| 128² | 0.39 s | 23 ms | 3 ms | 0.16 ms |
| 256² | 1.17 s | 50 ms | 12 ms | 0.52 ms |
| 512² | 4.63 s | **125 ms** | 47 ms | **2.0 ms** |
| 1024² | – | – | 0.2 s | 8 ms |
| 2048² | – | – | 0.8 s | 32 ms |

Profile of v2 at 256², 150 steps: about 80% of the time is in
`FireManager._get_new_locs._filter_function` (2.5 million Python calls, one per neighbor per
burning cell per step), then `dataclasses.astuple` on the object array of `Fuel` dataclasses,
and a networkx graph updated every step. Cost per step grows with the front at about 11 µs per
burning cell. For RL this meant roughly 20–40 env steps/s per worker, with a second
"benchmark" simulation run in lockstep for the reward.

The v3 engine runs a 512² grid at about 0.06–0.08 ms per simulated minute with spotting and
crown fire on (`cargo run --release -p simfire-core --example bench`). That bench is a
different workload (a procedural landscape, very dry fuels, a 12 h fire in 1-minute steps), so
the two timings are not a like-for-like ratio; they show the order of magnitude. Engine speed is
no longer a limit: RL env stepping is under 10% of training time.

### 1.3 Problems found and how v3 addresses them

**SimFire v2: structure**

| Found | v3 |
|---|---|
| Rendering objects are the simulation state: `FireManager.sprites` holds one `pygame.sprite.Sprite` per burning cell, with Python work per sprite per step; a `headless` flag is threaded through every constructor | The state is an arrival-time raster in Rust. Rendering is separate (`viz.py`, the wasm renderer) |
| `terrain.fuels` is an `ndarray[object]` of `Fuel` dataclasses; reading needs `astuple` per cell | Fuels are a `u8` fuel-model index plus lookup tables |
| `Config` (1,143 lines) parses YAML, downloads LANDFIRE, generates terrain and wind and picks random boxes in its constructor; 4.6 s at 512², costly for RL resets | `Scenario` bundles are fetched once and cached; a `Simulation` is built from a landscape in milliseconds, and `copy()` shares the landscape |
| `_save_data` re-reads and rewrites the whole fire-map history every step (O(n²)) | One arrival-time raster describes a whole run; outputs are written once ([outputs guide](guide/outputs.md)) |
| Terrain background: matplotlib contour → SVG → svglib → reportlab → PIL, with `sys.stdout` redirected; every frame held as a PIL image | Direct NumPy/matplotlib rendering; the browser viewer draws from engine buffers |
| CFD wind loads `pregenerated_wind_files/*.npy` from a relative path; `SF_HOME` set as a side effect | Paths are explicit; caches live under `~/.cache/simfire` |
| Small defects: `set_layer_types({"fuel": ...})` raises `KeyError`; `update_agent_positions` rescans the grid per agent; `binary_dilation(fuel == 91, [[5,5,5]])` dilates urban cells horizontally only; hard-coded LANDFIRE year index | Code replaced; the compatibility layer keeps the public names ([migration guide](guide/migrating.md)) |
| Tooling from 2022: Poetry with `python = "~3.9"`, mypy 0.991, flake8/black/isort, a leftover GitLab CI, and a CI step that installs Poetry with `curl -sSkL` (TLS verification off) | uv and PEP 621 on Python 3.11+, ruff, one local gate (`tools/check.sh`), GitHub Actions on Linux and macOS |

**SimFire v2: physics simplifications.** These matter once results are compared with real
fires. The Rothermel
formula in v2's `world/rothermel.py` is a faithful single-size-class implementation and was a
good starting point.

| Found | Effect | v3 |
|---|---|---|
| Real data fetched in EPSG:4326, then every pixel treated as a 30 m square | At 38°N a 0.000277° pixel is about 31 m N–S but 24 m E–W, so E–W distances are off by about 25% | Data is reprojected to a metric grid; grids far from true north are refused, and wind is rotated by grid convergence (N12) |
| Only the 1-hour dead fuel load, FBFM13 only | Ignores 10-h, 100-h and live fuels; LANDFIRE's main product is now FBFM40 | Albini (1976) multi-size-class Rothermel ported from `behave`; all 13 Anderson and 40 Scott & Burgan models |
| Wind used directly as midflame wind, no wind adjustment factor or wind limit | Spread too fast under strong wind | 20-ft wind → midflame by the wind adjustment factor; optional wind limit; parity with BehavePlus |
| Spread accumulated as `rate_of_spread[y, x] = R` with duplicate indices | Last write wins when several neighbors feed a cell | Minimum travel time: each cell takes its earliest arrival |
| No distance correction for diagonals; ignition when `burn_amount > pixel_scale` | Diagonals about 41% too fast; octagon-shaped fires | True distances on a multi-ring stencil (`engine.rs`) and elliptical spread |
| `max_fire_duration` counted in frames | Burnout depends on `update_rate` | Residence time from the fuel; results don't depend on step size |
| Default fuel moisture 0.001 (0.1%) | Everything burns | Moisture scenarios per size class, plus an optional per-cell dead moisture model |
| Control lines subtract a constant (980/490/245 ft/min) and are one cell wide | Effectively binary; fire slips diagonally through | Lines and roads have widths in meters and hold unless flame length breaches them (Wilson 1988); wet lines and retardant scale the rate and can expire |
| No spotting, crown fire, time-varying weather, diurnal moisture or production rates | Fine for a first version, but these drive mitigation decisions | Crown fire, ember spotting, acceleration, weather schedules, moisture model; crews and dozers build line at production rates in the RL task |

**SimHarness**

| Found | v3 |
|---|---|
| End-of-life stack: Python 3.9, Ray 2.10, RLlib's old API stack (`ModelV2`, `RolloutWorker`, `WorkerSet`, `DefaultCallbacks`...), deprecated or removed in current Ray, so moving on is a port, not an upgrade | Gymnasium and PettingZoo environments with no Ray; a small PyTorch PPO trainer |
| Dependency specs disagree: `requirements.txt` (simfire 1.5.9, gymnasium 0.26.3, torch 1.13+cu116) vs `pyproject.toml` (simfire ~2, gymnasium 0.28.1, torch ^2.1); the CUDA wheels don't exist on macOS | One lock file (`uv.lock`); RL deps in optional extras |
| Two environment hierarchies (`reactive.py`/`reactive_marl.py`, 1,750 lines; `fire_harness.py` and subclasses, 1,160 lines) and a 900-line callback managing simulator state across Ray workers | One `FireTask` shared by `FireEnv` and `FireParallelEnv` |
| 365 FIXME/TODO markers and 2 test files across about 10k lines | Covered by the gate's pytest suite, including the official Gymnasium and PettingZoo API checkers |
| The counterfactual reward runs a full second simulation in lockstep, doubling cost although the no-action outcome is deterministic per scenario | The no-action baseline is computed once per episode; `copy()` makes counterfactuals cheap |
| Aim 3.17 tracking (38 advisories in the lock); a Hydra tree of about 25 YAML files | TensorBoard; dataclass configs and CLI flags |

### 1.4 What v3 keeps

- The concept: an open, Rothermel-based, RL-friendly wildfire simulator where crews and dozers
  move and dig line while a fire spreads on real terrain.
- Real-world grounding: LANDFIRE fuels and topography, and historical fires (WFIGS perimeters;
  MITRE's BurnMD as an optional source, see [validation.md](validation.md#burnmd-n20)).
- The simple Python API (`sim.run("2h")`, `update_mitigation(...)`,
  `update_agent_positions(...)`, `get_attribute_data()`), kept as a compatibility layer
  (`simfire.compat.v2`).
- SimHarness's RL framing: movement and interaction actions, multiple agents, rewards against a
  no-action baseline, evaluation on fixed scenarios.

## 2. Architecture

```
crates/simfire-core/   Rust engine: fuels, surface and crown fire, spotting, moisture,
                       terrain wind, landscape, minimum-travel-time spread, procedural terrain
crates/simfire-py/     PyO3 bindings → simfire._core
crates/simfire-wasm/   C-ABI WebAssembly build of the engine and renderer for web/
python/simfire/        Python API, data pipeline, replay and scoring, outputs, CLI
  data/                LANDFIRE, WFIGS, Open-Meteo, FIRMS, BurnMD, the fit and held-out sets
  rl/                  Gymnasium/PettingZoo envs, baselines, BC/DAgger/PPO, benchmark
  compat/              the v2 compatibility layer
web/                   static viewer (vanilla JS, WebGL2), checked-in scenario gallery
tools/                 the gate, web build, generators, BehavePlus and WindNinja oracles
```

### 2.1 Engine

- **State is a fire arrival-time field** (one float per cell). Burning means arrival ≤ now <
  arrival + residence time. A whole run is one raster, scrubbing a timeline is free, and the
  perimeter at any time is one threshold.
- **Event-driven minimum-travel-time spread**, as in FlamMap's MTT: cells ignite in time order
  over a multi-ring neighbor stencil with true distances and elliptical spread (head rate from
  Rothermel, length-to-width from wind). `advance(dt)` processes events up to the new time, so
  results don't depend on step size, and weather can change mid-run (FlamMap's MTT holds it
  constant). The stencil and the edge-cost rules are documented in
  [`engine.rs`](../crates/simfire-core/src/engine.rs).
- **Fire behavior** ported from USFS `behave`: Rothermel (1972) with Albini (1976)
  multi-size-class weighting, dynamic herbaceous curing, wind adjustment factor, optional wind
  limit, slope ([`surface.rs`](../crates/simfire-core/src/surface.rs),
  [`fuel.rs`](../crates/simfire-core/src/fuel.rs)). Crown fire after Scott and Reinhardt,
  evaluated per spread direction ([`crown.rs`](../crates/simfire-core/src/crown.rs)). Ember
  spotting with Albini distances and Schroeder ignition probability, with opt-in terrain
  correction and torching-tree spotting ([`spotting.rs`](../crates/simfire-core/src/spotting.rs)).
  Alexander (1985) acceleration from each ignition or spot landing.
- **Dead fuel moisture** (opt-in): per-cell 1/10/100-h moisture relaxing toward Simard EMC
  with NFDRS 1978 sun conditioning by slope, aspect, cloud and canopy shade, an optional daily
  cycle, and rain; updated on a fixed clock ([`moisture.rs`](../crates/simfire-core/src/moisture.rs)).
- **Terrain wind** (opt-in): a port of WindNinja's mass-conserving solver
  ([`wind.rs`](../crates/simfire-core/src/wind.rs)).
- **Treatments**: hand lines, dozer lines and roads with widths that hold unless flame length
  breaches them (Wilson 1988); wet lines and retardant that scale the rate and can expire. The
  current list is in `engine.rs`.
- **Determinism**: a keyed counter-based RNG ([`rng.rs`](../crates/simfire-core/src/rng.rs));
  a run is reproducible from (scenario, seed, actions). `copy()` clones a simulation and shares
  the landscape.

### 2.2 Data pipeline (Python)

- A **scenario bundle** is a small directory per area: `scenario.json` (CRS, transform,
  resolution, provenance) plus rasters for fuel model, elevation, slope, aspect and canopy
  layers, on a metric grid. Content is cached locally, so runs and RL never touch the network
  after the first fetch.
- **Sources**: LANDFIRE Product Service v2 (a small `httpx` client replacing the `landfire`
  package; it needs a contact email, read from the environment or a local config and never
  committed), NIFC WFIGS perimeters, Open-Meteo hourly ERA5 and HRRR weather, NASA FIRMS VIIRS
  detections (optional, needs a key), MITRE BurnMD (optional, read from a local extract).
- `geotiff`, `landfire`, `svglib`, `reportlab`, `noise`, `wurlitzer` and `opencv` are replaced
  by rasterio, pyproj, httpx and the engine's own procedural noise.
- **Outputs**: GeoTIFF rasters and GeoJSON perimeters, burn-probability ensembles, PNG/GIF/WebP
  ([outputs guide](guide/outputs.md)).

### 2.3 Viewer

A static page running the wasm engine locally, with no server and no build step beyond
`tools/build_web.sh`: ignite, draw lines, change wind and moisture, snapshot and what-if
compare, base layers, a 3D terrain view, a time scrubber, share links that replay a run, replay
mode against observed perimeters, and a checked-in gallery ([viewer guide](guide/viewer.md)).
It matches the native engine bit for bit ([validation.md](validation.md#viewer-against-native)).
The original plan called for TypeScript, Vite and a MapLibre basemap; vanilla JS with no
bundler proved enough, and a basemap is on the [roadmap](roadmap.md).

### 2.4 Reinforcement learning

`simfire.rl` has a Gymnasium `FireEnv` and a PettingZoo `FireParallelEnv` over one `FireTask`.
Crews and dozers move or build line at production rates; a burnover ends the episode; the
reward is the drop in forecast final burned area against the no-action baseline, so an
episode's return is the hectares saved. Classical baselines (direct attack, min cut with MPC
replanning), BC + DAgger + PPO training and a benchmark with bootstrap CIs are in the
[RL guide](guide/rl.md).

## 3. Key decisions

**Rust engine with Python bindings and a wasm build.** Options weighed in December 2026:

| Option | Speed vs v2 | Browser | Batched RL | Verdict |
|---|---|---|---|---|
| Fix Python + NumPy/Numba | 50–100× | Needs a separate JS port | GIL-bound | A stopgap |
| JAX (vmap on GPU) | Large on CUDA | No | Excellent on CUDA | Weak on Apple Silicon (experimental Metal backend) |
| **Rust core + PyO3 + WASM** | Orders of magnitude (§1.2; different workloads) | Same engine in the browser | Threads without the GIL | **Chosen** |
| TypeScript only | ~Numba | Yes | Awkward | Loses the Python and RL ecosystem |

One deterministic engine serves Python (RL, notebooks, data), the browser and the CLI. The
engine is small (a grid, a priority queue and the fire-behavior math), which suits a Rust
crate; maturin builds wheels and the wasm build has no imports. Python stays for geospatial
data, RL training and notebooks.

**BehavePlus as the oracle, not v2.** The plan's first phase was to stabilize v2 and record
golden outputs to compare against. It was skipped: v2's physics has the simplifications in §1.3, so
matching it would pin them. USFS `behave` (public domain, the BehavePlus engine) is
the reference instead. `tools/behave_oracle/` generates the fuel table and case-level parity
CSVs, and the Rust tests compare against them. Matching behave proves the equations, not the
spread, which is why historical replay exists ([validation.md](validation.md)).

**Units.** SI at every engine boundary (meters, minutes, m/s 20-ft wind, meteorological "from"
direction). Imperial units appear only inside the Rothermel math, behind named constants.
Python callers convert with `simfire.units`.

**Determinism.** A run is reproducible from (scenario, seed, actions): a keyed RNG, a
total-order event heap, no wall clock and no hash-map iteration order in the engine. Spotting
is seeded and step-size invariant. One limit: the engine calls the platform's `libm`, and
Apple's and glibc's differ in the last bit for some inputs, so results agree across platforms
to rounding, not bit for bit (measured in
[validation.md](validation.md#cross-platform-results)). GPU/MPS training is not bitwise
reproducible; CPU training is, and a test pins it.

**Dead fuel moisture: NFDRS 1978, not Nelson (2000).** FARSITE and FlamMap use Nelson. The
reference implementation (NFDRS4 `deadfuelmoisture.cpp`) is GPL-2.0, which is incompatible
with this Apache-2.0 repo, so v3 uses NFDRS 1978 timelags with terrain sun conditioning. A
clean-room port from the paper is on the [roadmap](roadmap.md).

**Terrain wind: port WindNinja's solver (option C).** WindNinja (USFS) is public domain with
BSD-licensed outside contributions, so it can be read and ported.

| Option | Effort | Pros | Cons |
|---|---|---|---|
| A. Shell out to the WindNinja CLI in the pipeline | ~1 day | Validated, standard | Heavy native build (GDAL, Boost, OpenFOAM); slow external step; not in the browser or on mid-run weather changes |
| B. Terrain weighting heuristic (curvature speed-up, slope deflection) | < 1 hour | Trivial | No validation; can't show it beats uniform wind |
| **C. Port the mass-conserving solver to Rust**, with WindNinja as the oracle | ~1–2 days | Plugs into the per-cell wind grid; Python, CLI and wasm; no runtime dependency | WindNinja needed once to make references; no momentum solver |

C was chosen, with A used only to make the reference outputs (`tools/windninja_oracle/`). On
coarse meshes the port averages the DEM over each mesh block where WindNinja samples one point;
that is kept as a modelling choice, pinned per real crop by the parity test (given WindNinja's
point samples, the two agree to float32 rounding). Terrain wind stays opt-in
because it does not improve replay skill ([validation.md](validation.md#terrain-wind-n3)).

**Defaults change only on fit-set evidence.** Every replay knob, weather source and ignition
rule added during validation ships opt-in unless the fit set supports it, and the held-out set
is never tuned on. So far no default has changed ([validation.md](validation.md)).

**Scenario gallery checked into git.** A few real landscapes should open in the viewer without
the CLI or a LANDFIRE email. Bundles are ≤ 600 cells a side, gzip-compressed with a fixed
header (byte-identical on rebuild), about 4 MB in total, regenerated from cached data by
`tools/build_gallery.py` (manifest `GALLERY` in `python/simfire/gallery.py`). Replay bundles
use a lossless palette encoding for the fuel-moisture spin-up to fit the budget. The
alternative, hosting bundles elsewhere, adds a service to maintain.

**Backward compatibility: a thin layer and a guide, not v2-identical numbers.** v3 replaces v2's
physics simplifications (§1.3), so matching v2's results would mean re-adding them. v3 matches
BehavePlus case by case; v2 was not scored on the historical fire set. `simfire.compat.v2`
keeps v2's `Config` and `FireSimulation` names, signatures and return shapes on the new engine,
runs v2's example configs unchanged, and refuses with the v3 alternative what it can't honor
(Perlin or CFD wind, historical layers, `save_data`, the spread graph, 4-neighbor spread). The
native API stays the primary one. The [migration guide](guide/migrating.md) maps each v2 call,
config key and SimHarness concept.

**SimHarness folded into the package (`simfire.rl`).** MITRE kept the simulator and the RL
harness apart, likely for good reasons: different audiences (fire modelers vs RL researchers),
heavy RL dependencies (Ray, torch, Aim) that simulator users shouldn't need, separate release
cadences, and a harness meant to be generic over simulators. v3 folds them anyway:

- Version skew broke the old pair: SimHarness pinned simfire 1.5.9 in one file and ~2 in
  another, and needs a Python version simfire's dependencies no longer support.
- The environment needs engine internals: cheap `copy()` for the no-action baseline, arrival
  times for burnover checks and observations, production rates on the engine's treatments.
  A stable public API for all of that would be most of the engine's surface.
- Optional extras keep the default install light: the base package depends on NumPy only;
  the `rl` extra adds Gymnasium, PettingZoo and SciPy, and `train` adds PyTorch and
  TensorBoard (see `pyproject.toml`).
- The boundary is narrow: `python/simfire/rl/` imports only the engine bindings
  (`simfire._core`) from the rest of the package, so splitting it back into its own package
  later is a mechanical move.

**No Ray, a small PPO trainer.** Once the environment is fast, training is bound by the network
passes, not the simulator, and a single-process PyTorch trainer (CleanRL style) on one GPU is
enough for the current tracks. Scaling beyond one machine is on the
[roadmap](roadmap.md#hardware-and-scaling).

**Secrets and personal data stay out of the repo.** The LANDFIRE email and the FIRMS key are
read from the environment or `~/.config/simfire/config.toml`, redacted from logs and errors,
and never written to caches, fixtures or docs.

## 4. Work items

Code comments, tests and the guides cite work items by ID. Results of the validation items are
in [validation.md](validation.md); open items are in [roadmap.md](roadmap.md).

| ID | What | Where |
|---|---|---|
| N1 | Fit and held-out fire sets; a fit-set fire in the drift suite | [validation.md](validation.md#historical-fires) |
| N1b | Viewer replay overlay with live Dice | [viewer guide](guide/viewer.md) |
| N2 | Calibration of global knobs, round one (negative) | [validation.md](validation.md#calibration-n2-n27) |
| N3 | Terrain-aware wind (WindNinja port) | [validation.md](validation.md#terrain-wind-n3) |
| N4a | Wet line and retardant expiry (opt-in, exact-time events) | `engine.rs` |
| N4b | Spotting distance terrain correction (behave's ridge/valley correction, opt-in) | [validation.md](validation.md#physics-parity-with-behaveplus) |
| N4c | Rain in the dead fuel moisture model | `moisture.rs` |
| N4d | Torching-tree spotting (opt-in, all 14 behave species) | [validation.md](validation.md#physics-parity-with-behaveplus) |
| N4e | `is_extinguished` respects scheduled weather and expiries | `engine.rs` |
| N4f | Nelson dead fuel moisture, clean-room | [roadmap](roadmap.md) |
| N5 | RL generalization | [roadmap](roadmap.md) |
| N6 | Long jobs in their own worktree. CI (`.github/workflows/ci.yml`, ubuntu and macOS) runs fmt, clippy on core and wasm, the Rust tests, ruff, the pytest suite and the wasm build; the local gate adds clippy on the bindings and the opt-in web smoke test | [AGENTS.md](../AGENTS.md) |
| N7 | RL burnover check covers the whole path and fast fronts | [RL guide](guide/rl.md) |
| N8 | Spread after changing conditions; longer stencil moves across one-cell barriers | [validation.md](validation.md#spread-after-changing-conditions-n8) |
| N9 | Input validation and binding drift | `crates/simfire-core/tests/validation.rs` |
| N10 | RL task semantics: terminal horizon, progress observation, min-cut thickness, device recorded | [RL guide](guide/rl.md) |
| N11 | Benchmark statistics pooled over training runs | [RL guide](guide/rl.md) |
| N12 | Data pipeline robustness: grid convergence, safe names and paths, cache refresh, atomic writes, CLI checks | `python/simfire/` |
| N13 | Wind-limit parity with behave | [validation.md](validation.md#physics-parity-with-behaveplus) |
| N14 | Headless-browser smoke test (`tools/check.sh --web`) | `tools/web_smoke.py` |
| N15 | GIS outputs (GeoTIFF, GeoJSON) | [outputs guide](guide/outputs.md) |
| N16 | Burn-probability ensembles | [outputs guide](guide/outputs.md) |
| N17 | Viewer basics: share links, time scrubber, scale bar, ABI check, GeoJSON export | [viewer guide](guide/viewer.md) |
| N18 | Scenario gallery | §3 above, [viewer guide](guide/viewer.md) |
| N19 | Replay spin-up precomputed at export; About panel; 3D compass | [viewer guide](guide/viewer.md) |
| N20 | BurnMD investigation and a with/without-lines replay | [validation.md](validation.md#burnmd-n20) |
| N21 | `simfire serve` (on hold) | [roadmap](roadmap.md) |
| N22 | Error breakdown per fire (`simfire diagnose`) | [validation.md](validation.md#where-the-error-comes-from-n22) |
| N23 | HRRR weather (opt-in) | [validation.md](validation.md#weather-source-hrrr-n23) |
| N24 | Free and held phases in scoring | [validation.md](validation.md#free-and-held-phases-n24) |
| N25 | Wind-uncertainty ensembles | [validation.md](validation.md#wind-uncertainty-ensembles-n25) |
| N26 | Cured cropland as fuel | [roadmap](roadmap.md) |
| N27 | Calibration, round two (negative) | [validation.md](validation.md#calibration-n2-n27) |
| N28 | Satellite detections (NASA FIRMS) for diagnosis | [validation.md](validation.md#satellite-detections-n28) |
| N29 | Ignition-region rule (opt-in) | [validation.md](validation.md#ignition-region-rule-n29) |
| N30 | Containment model | [roadmap](roadmap.md) |
| N31 | v2 and SimHarness migration path | §3 above, [migration guide](guide/migrating.md) |

**Independent review.** Early in v3 (2026-12-10), four read-only AI-agent reviewers (Claude
sessions that had not written the code; engine physics, bindings and viewer, Python package,
RL) reviewed the branch. They
found the physics ports faithful line by line against behave, no memory-safety issue in the C
ABI and no security issue in the data clients beyond unsanitized fire names used as paths. The
serious findings were in how spread and RL episodes behave over time: burnovers were
undercounted, cells ignited early after a change in conditions, and longer stencil moves leaked
through one-cell wet lines. The viewer and Python findings were fixed directly; the rest became
N7–N13 above, all done.
