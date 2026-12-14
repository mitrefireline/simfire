# Migrating from SimFire v2 and SimHarness

_Part of the [SimFire v3 docs](../../README.md#documentation)._

SimFire v3 replaces MITRE's [SimFire v2](https://github.com/mitrefireline/simfire) (on this
repository's `main` branch) and [SimHarness](https://github.com/mitrefireline/simharness). This
page covers moving code from either one. Part 1 is for SimFire v2 scripts, and part 2 is for
SimHarness training setups.

The short version:

- v2 scripts can run nearly unchanged on `simfire.compat.v2`, a thin compatibility layer that
  keeps v2's `FireSimulation` and `Config` interface.
- Results will differ from v2. v3 replaces v2's physics simplifications
  ([below](#what-changed-and-why)), so the same config gives a different fire. v3's fire
  behavior matches BehavePlus case by case; v2 was not scored on the historical fire set, so
  the two aren't compared on real fires.
- For new code, use the native API (`simfire.Simulation`, `simfire.Scenario`, `simfire.rl`).
  The tables below give the native equivalent of every v2 call.

## Part 1: from SimFire v2

### Install

| | v2 | v3 |
|---|---|---|
| Python | 3.9 (Poetry, pinned 2022 dependencies) | 3.11 or newer |
| Display | pygame window | none needed: headless by design, plus a [browser viewer](viewer.md) |
| Build | pure Python | Rust engine with Python bindings, built by maturin |
| Package | `simfire` 2.x on PyPI | not on PyPI yet: install from the `v3` branch |

```bash
# Needs uv (https://docs.astral.sh/uv/) and a Rust toolchain (https://rustup.rs/).
# Clone this repository, check out the v3 branch, and from its root:
uv sync --all-extras          # builds the engine into .venv; [compat] brings PyYAML for v2 configs
```

The optional extras are `data` (LANDFIRE, perimeters, weather), `viz` (images, GIFs), `rl`
(environments), `train` (PyTorch and TensorBoard) and `compat` (PyYAML, for v2 YAML configs).
`all` includes all of them except `train`.

### Run a v2 script on v3

Change the imports. Nothing else changes for scripts that use only the public interface:

```python
# v2
from simfire.sim.simulation import FireSimulation
from simfire.utils.config import Config
from simfire.enums import BurnStatus

# v3
from simfire.compat.v2 import BurnStatus, Config, FireSimulation

config = Config("configs/functional_config.yml")          # v2's own example config
sim = FireSimulation(config)
sim.update_mitigation([(x, 40, BurnStatus.FIRELINE) for x in range(60)])
fire_map, active = sim.run("2h")                           # BurnStatus codes, rows x columns
data = sim.get_attribute_data()                            # w_0, sigma, delta, M_x, elevation, wind
```

v2's `configs/functional_config.yml` runs as is. The other example configs use features v3
doesn't port (Perlin or CFD wind, BurnMD layers, the per-step data writer). Each of those is
refused with an error that names the key and the v3 alternative. The layer warns once
(`V2CompatWarning`) about settings it honors only approximately. The underlying v3 simulation
is `sim.native`, for anything the v2 interface can't express.

Pass v3-only options through the config:

```python
config = Config("my_config.yml",
                engine_options={"spotting": False, "crown_fire": False, "seed": 7},
                allow_network=False,          # operational terrain: cached LANDFIRE only
                cache_dir=None)               # default: ~/.cache/simfire/landfire
```

### Concepts

| v2 | v3 |
|---|---|
| `FireSimulation` + `Config` (YAML) | `simfire.Simulation(landscape, **weather_and_options)`; a `simfire.Scenario` holds a landscape plus georeferencing |
| `fire_map` (one `BurnStatus` code per pixel) | `sim.burn_state` (unburned, burning, burned), `sim.arrival` (minutes), `sim.treatment`, `sim.flame_length` and more; codes in [`_core.pyi`](../../python/simfire/_core.pyi) |
| Pixel, `pixel_scale` in feet | Cell, `cell_size` in meters |
| Update (`update_rate` minutes per frame) | None: `advance(minutes)` runs event-driven spread to any time, and the step size doesn't change the result |
| Functional layers (`perlin`, `gaussian`, `flat`, `chaparral`) | `Landscape.procedural(...)`, or any NumPy fuel and elevation arrays via `Landscape(fuel, elevation, cell_size)` |
| Operational layers (LANDFIRE) | `Scenario.from_landfire(bbox)` / `simfire fetch` (30 m FBFM40 fuels, canopy, elevation) |
| Historical layers (BurnMD) | `simfire replay` (WFIGS perimeters, LANDFIRE, hourly weather), with `--burnmd` for BurnMD fires ([replay guide](replay.md)) |
| Fuel as `w_0`, `sigma`, `delta`, `M_x` per pixel | A fuel model number per cell (13 Anderson + 40 Scott & Burgan), every size class used; `simfire.fuel_models()` lists them |
| `environment.moisture` | `simfire.Moisture(dead_1h, dead_10h, dead_100h, live_herb, live_woody)`, or the per-cell moisture model (`moisture_model=True`) |
| Wind (midflame, ft/min, "toward" direction) | 20-ft wind in m/s (`simfire.mph()`), meteorological "from" direction; `set_weather` / `schedule_weather`; optional terrain wind |
| Fireline, scratch line, wet line | Treatments with real widths and flame-length breaching (`apply_treatment(cells, kind)`; kinds in [`_core.pyi`](../../python/simfire/_core.pyi)) |
| Agents (sprites) | `simfire.rl` resources: crews and dozers that move, build line at production rates, and can be burned over |
| `rendering = True` (pygame) | `simfire.viz.render` / `viz.animate`, `simfire run --out fire.gif`, and the browser viewer |

### API

Each v2 method, what `simfire.compat.v2` does with it, and the native v3 call.

| v2 | `simfire.compat.v2` | Native v3 |
|---|---|---|
| `Config(path)` / `Config(config_dict=...)` | Same; translates keys ([table](#config-keys)) | `Scenario.procedural(...)`, `Scenario.from_landfire(bbox)`, `Scenario.load(dir)`; weather and options are `Simulation` arguments |
| `FireSimulation(config)` | Same; `treatments=` maps the three line codes to other v3 treatment kinds | `scn.simulation(wind_speed=..., wind_from=..., moisture=...)` then `sim.ignite(x, y)` |
| `run(time)` → `(fire_map, active)` | Same. An `int` counts updates of `update_rate` minutes; a string (`"2h"`, `"1h 30m"`) is a duration. Stops at `runtime` or when the fire is out | `sim.advance(minutes)`; `sim.is_extinguished` |
| `fire_map` | Same `BurnStatus` codes, rebuilt from `burn_state` and the lines | `sim.burn_state`, `sim.treatment`, `sim.arrival` |
| `update_mitigation([(x, y, code)])` | Same. `FIRELINE` → dozer line, `SCRATCHLINE` → hand line, `WETLINE` → wet line. Other codes are skipped with a warning, as in v2. Burning or burned cells can't be treated | `sim.apply_treatment([(x, y), ...], "dozer")` (kinds in `_core.pyi`) |
| `load_mitigation(map)` | Adds the map's lines. v3 can't erase lines or mark ground burned, so cells marked `BURNING`/`BURNED` are ignited now (with a warning) | `apply_treatment` per kind; `ignite` |
| `update_agent_positions([(x, y, id)])` | Same bookkeeping (`agent_positions`, `agents`); the fire ignores agents, as in v2 | `simfire.rl` resources move, dig and get burned over |
| `get_actions()` | Same: `{"fireline": 3, "scratchline": 4, "wetline": 5}` | Treatment kinds; RL action space `MultiDiscrete([9, 2])` |
| `get_attribute_data()` | Same keys, shapes, units and dtypes. `w_0`, `sigma`, `delta`, `M_x` are **derived** from the fuel table (below), not inputs. Wind set through `engine_options` (`wind_speed`, `wind_from`, `wind_grid`) is reported in place of `wind.simple` | `sim.landscape.fuel`, `.elevation` (m), `simfire.fuel_models()` |
| `get_attribute_bounds()` | Same values as v2 (wind speed bounds in mph, as in v2, though the data is ft/min) | none |
| `supported_attributes()`, `get_disaster_categories()`, `disaster_categories` | Same | none |
| `get_seeds()` / `set_seeds()` | Same keys where they apply (`elevation`, `fuel`, `fire_initial_position`) plus `spotting`, v3's ember seed. As in v2, changes apply at the next `reset()` | `Landscape.procedural(seed=...)`, `Simulation(seed=...)` |
| `set_fire_initial_position((x, y))` | Same; applies at `reset()`, as in v2 | `sim.ignite(x, y)`, at any time, any number of times |
| `get_layer_types()` / `set_layer_types()` | Same (either key alone works, fixing v2's `KeyError`) | Choose `Scenario.procedural` or `Scenario.from_landfire` |
| `reset()` | Same | A new `Simulation`, or `sim.copy()` of a saved state (cheap: the landscape is shared) |
| `save_gif(path)` | Same path rules. Frames are recorded after each `run()` while `simulation.record` (or `sim.record`) is true, and drawn by v3's renderer | `viz.animate(sim, "fire.gif", minutes=...)`, `simfire run --out fire.gif` |
| `sim.terrain.fuels`, `sim.terrain.elevations` | `fuels`: per-cell `Fuel` objects (`w_0`, `delta`, `M_x`, `sigma`, derived as in `get_attribute_data`); `elevations` in feet | `sim.landscape.fuel`, `sim.landscape.elevation` (m) |
| `config.lat_long_box`, `config.landfire_lat_long_box` | For operational configs: `points` (top-left first, as in v2), `center`, `bbox`, `fuel`, `topography` (m). `None` for functional configs | The bounding box you pass to `Scenario.from_landfire(bbox)` |
| `config.display` | An object with v2's fields (`fire_size`, `agent_size`, ...); no effect | none |
| `save_spread_graph()` | Raises `NotImplementedError` | `sim.arrival` (arrival minutes per cell); `simfire run --out-dir` writes an arrival-time GeoTIFF and GeoJSON perimeters ([outputs guide](outputs.md)) |
| `rendering = True` | Raises `NotImplementedError` (no pygame window) | `viz.render(sim)`, `viz.animate`, the [browser viewer](viewer.md) |

The same fire with the compat layer and natively. The two give identical burn states and
arrival times (12,698 cells burned or burning after 2 hours, checked on 2026-12-12):

```python
# simfire.compat.v2
from simfire.compat.v2 import BurnStatus, Config, FireSimulation

sim = FireSimulation(Config("configs/functional_config.yml"))
sim.update_mitigation([(x, 40, BurnStatus.FIRELINE) for x in range(60)])
fire_map, active = sim.run("2h")
```

```python
# native v3
import numpy as np
import simfire
from simfire import viz

cell = 50 * 0.3048  # v2's pixel_scale of 50 ft, in meters
z = simfire.Landscape.procedural(225, 225, cell_size=cell, seed=827, road=False).elevation
z = z.astype(float)
feet = 100 + (z - z.min()) / np.ptp(z) * 200  # rescaled to range_min..range_max, as the compat layer does
elevation = (feet * 0.3048).astype(np.float32)
land = simfire.Landscape(np.full((225, 225), 4, np.uint8), elevation, cell)  # fuel model 4
sim = simfire.Simulation(
    land,
    wind_speed=simfire.mph(7),
    wind_from=270,  # v2's direction 90 blows toward the east, so it comes from the west
    moisture=simfire.Moisture(dead_1h=0.03, dead_10h=0.04, dead_100h=0.05),
)
sim.ignite(16, 16)
sim.apply_treatment([(x, 40) for x in range(60)], "dozer")
viz.animate(sim, "fire.gif", minutes=120)   # advances the run and saves a GIF
sim.burn_state                               # 0 unburned, 1 burning, 2 burned
```

**Derived fuel attributes.** v3 has no per-cell `w_0`, `sigma`, `delta` or `M_x` inputs: each
cell has a standard fuel model, and the engine uses all of the model's size classes, live and
dead. `get_attribute_data()` summarizes each cell's model the way v2's single size class did.
`w_0` is the 1-h dead load (lb/ft²), and `delta` is the fuel bed depth (ft). `M_x` is the dead
fuel moisture of extinction. `sigma` is Rothermel's surface-area-weighted characteristic SAV
over all classes, in ft²/ft³. Dynamic models are taken uncured. For Anderson model 4
(chaparral) this gives v2's preset values, including `sigma` = 1739. Non-burnable cells get
v2's placeholders. Changing these arrays changes nothing in the simulation.

### Config keys

| v2 key | Translation |
|---|---|
| `area.screen_size` `[rows, columns]` | Grid shape (operational data overrides it, as in v2) |
| `area.pixel_scale` (feet) | Cell size in meters (× 0.3048). With operational data it reads `int(30 / 0.3048)` = 98, as in v2 |
| `display.*` | Accepted as `config.display`, no effect (pygame sprite sizes) |
| `simulation.update_rate` | Minutes per update, for `run(int)` |
| `simulation.runtime` (`"24h"`) | Simulation end; `run` returns `active=False` after it |
| `simulation.headless` | Accepted; v3 is always headless |
| `simulation.record` | Record a frame per `run()` for `save_gif` |
| `simulation.sf_home` | Default `save_gif` directory, `<sf_home>/gifs` |
| `simulation.data_type` | Accepted, no effect without `save_data` |
| `mitigation.ros_attenuation` | `true`: v3's line physics (lines hold unless flames are long enough to breach them; wet lines slow spread). `false` (v2: lines zero the spread rate): lines never breach and wet lines stop spread (`breach_factor=0`, `wetline_factor=0`). Embers can still cross lines unless `spotting` is off |
| `operational.latitude`, `longitude` (top-left corner), `height`, `width` (m) | A LANDFIRE request through v3's client and cache: north and west edges at the corner, the east edge corrected for latitude. Opt-in network: `Config(..., allow_network=True)`; otherwise only cached data loads, and the error names the bounding box and layers |
| `operational.year` | The newest LANDFIRE fuel version up to that year (LFPS no longer serves v2's 2019, 2020 and 2022) |
| `operational.resolution` | Must be 30 (LANDFIRE's) |
| `terrain.topography.type: functional`, `perlin` | v3's procedural terrain from `seed`, rescaled to `range_min`–`range_max` feet. v2's octave settings are not reproduced (warned) |
| `terrain.topography.functional.gaussian` | v2's Gaussian hill formula (`amplitude` in feet, centers and widths in cells) |
| `terrain.topography.functional.flat` | Flat terrain at 0 |
| `terrain.fuel.type: functional`, `chaparral` | Anderson fuel model 4 in every cell. v2 drew random fuel parameters from the seed; v3 uses the published model, so the seed has no effect (warned) |
| `terrain.*.type: operational` | LANDFIRE fuels and canopy, or elevation; can mix with functional layers, as v2's `mix_config.yml` does |
| `terrain.fuel.burn_probability` | Accepted, no effect (v2 never built this layer either) |
| `fire.fire_initial_position` (`static` position, or `random` seed) | Ignition cell `(x, y)`; random starts use v2's draw, so a seed gives the same cell as in v2 |
| `fire.max_fire_duration` | Ignored (warned): each cell burns for its fuel's residence time, not a number of frames |
| `fire.diagonal_spread: true` | Accepted (v3 always spreads in every direction) |
| `environment.moisture` | 1-h dead fuel moisture; 10-h and 100-h get +1 and +2 points, live fuels v3's defaults |
| `wind.function: simple`, `speed` (mph), `direction` (°) | 20-ft wind speed, and `wind_from = direction + 180`. v2's direction is where the wind blows toward; v3's is where it comes from. v2 applied the speed directly as midflame wind, so the same number spreads fire more slowly in v3. `get_attribute_data()` reports the direction as configured, as v2 did |
| `wind.perlin`, `wind.cfd` blocks while `wind.function` is `simple` | Accepted and ignored, as in v2 |
| `historical` and `operational` sections no layer uses | Accepted and ignored, as in v2 (`operational` is read only when a layer type is `operational`) |

Refused, each with an `UnsupportedV2Feature` (a `ConfigError` and a `NotImplementedError`) naming
the alternative:

| v2 key | Use instead |
|---|---|
| `wind.function: perlin`, `wind.function: cfd`, `Config(cfd_precompute=True)` | A uniform `simple` wind, or a per-cell field passed as `engine_options={"wind_grid": (speed, wind_from)}`, for example the grid you get by calling the `DownscaledWind` that `Scenario.terrain_wind()` returns (a port of WindNinja's mass-conserving solver) with a speed and direction |
| `terrain.*.type: historical`, `fire.fire_initial_position.type: historical` | `simfire replay --fire NAME` or `simfire replay --burnmd STATE/YEAR/NAME --perimeters burnmd` ([replay guide](replay.md)) |
| `simulation.save_data: true` | Keep what you need from `run()`'s `fire_map`, or write GIS outputs with `simfire.outputs.write_outputs` / `simfire run --out-dir` |
| `simulation.draw_spread_graph: true` | Arrival times (`sim.native.arrival`, `--out-dir`) |
| `fire.diagonal_spread: false` | None. v3 has no 4-neighbour mode, and needs none to avoid v2's diagonal error |
| `operational.seed` (a random CONUS box) | Choose the box: `operational.latitude`/`longitude`, or `simfire fetch --bbox W S E N` |
| `operational.resolution` other than 30 | 30 |
| Any key v2 didn't have | Fix the typo (unknown keys are errors, not ignored) |

### What changed and why

v3 is not a port of v2's physics. The review in the [design doc](../design.md#13-problems-found-and-how-v3-addresses-them)
found these simplifications in v2, and v3 replaces each one:

- **East–west distances on real data.** v2 fetched LANDFIRE in latitude/longitude and treated
  each pixel as a 30 m square. At 38°N a pixel is only about 24 m wide, so east–west spread was
  about 25% off, and the error changed with latitude. v3 works on LANDFIRE's equal-area 30 m
  grid.
- **Diagonal speed.** v2 spread to the 8 neighbors without correcting for the longer diagonal
  distance. Diagonal spread was about 41% too fast, which is why v2's fires are octagons. v3
  computes each cell's arrival time over true distances on a neighbor stencil
  ([engine.rs](../../crates/simfire-core/src/engine.rs)), and the step size doesn't change the result.
- **Last write wins.** When several burning cells fed the same cell in one update, v2 kept
  whichever rate was written last, an arbitrary choice. v3 takes the earliest arrival.
- **Moisture of 0.1%.** v2's operational default was 0.001, far drier than real fuel, so
  everything burned. v3 has moisture presets (`Moisture.dry()` and others) and an optional
  model of dead fuel moisture by weather, sun and slope.
- **Lines as binary barriers.** v2 subtracted a constant from the spread rate on line cells.
  Its lines were one pixel wide whatever `pixel_scale` was, and fire could slip through them
  diagonally. v3's lines have real widths. They hold unless flames are long enough to cross
  them (Wilson 1988), and fire can't squeeze between diagonal cells.
- Also: v2 used only the 1-h fuel class, treated the wind as midflame wind with no adjustment,
  and counted burnout in frames. v3 uses every size class, applies a wind adjustment factor, and
  burns each cell for its fuel's residence time.

The surface fire model is a port of the USFS `behave` library and matches BehavePlus on
31,800 test cases. v3 also adds crown fire, ember spotting, fire acceleration and changing
weather. The same scenario gives different burned areas in v2 and v3. Don't compare v3 results
to v2 baselines.

### What isn't supported

| v2 feature | Alternative |
|---|---|
| pygame window (`rendering`, `headless: false`) | `viz.render` / `viz.animate`, `simfire run --out fire.gif`, the [browser viewer](viewer.md) (2D/3D, what-if compare, replay) |
| Spread graph | Arrival-time rasters and perimeters ([outputs guide](outputs.md)) |
| Per-step data writer (`save_data`, npy/h5/jsonl) | Your own loop over `run()`, or `write_outputs` at the end |
| Perlin wind, CFD wind | Uniform wind, scheduled weather changes (`schedule_weather`), terrain wind (WindNinja port), or any per-cell wind grid |
| BurnMD historical layers in the config | `simfire replay`, including `--burnmd` |
| Random operational locations | Pick bounding boxes yourself |
| `max_fire_duration`, 4-neighbour spread | Fuel residence time; no 4-neighbour mode |
| Production-rate tables in `simfire.enums` (hand line, dozer, air tanker, helicopter) | `simfire.rl` uses one production rate per resource type ([task.py](../../python/simfire/rl/task.py)); aircraft aren't modeled yet (retardant cells can be applied directly) |

### Data sources

Everything that touches the network is opt-in. The default test suite blocks outside
connections, and downloads are cached under `~/.cache/simfire` (or `$SIMFIRE_CACHE`).

| Source | Used for | Access and license |
|---|---|---|
| [LANDFIRE](https://landfire.gov/) Product Service (LFPS) v2 job API | Fuels (FBFM40), canopy, elevation (`simfire fetch`, `Scenario.from_landfire`, compat `operational`) | No key, but each request needs an email address: `SIMFIRE_LANDFIRE_EMAIL` or `landfire_email` in `~/.config/simfire/config.toml`. v2's client scraped a page that no longer exists. U.S. Government data, public domain |
| NIFC WFIGS perimeters | Historical replay | Public ArcGIS REST service, no key |
| [Open-Meteo](https://open-meteo.com/) | Hourly historical weather (ERA5; optional HRRR) | No key. The free API is for non-commercial use. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): credit "Weather data by Open-Meteo.com" when you publish results |
| [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | Optional satellite fire detections for diagnosis | Optional free MAP_KEY: `SIMFIRE_FIRMS_KEY` or `firms_map_key` in `config.toml` |
| BurnMD (MITRE) | Optional: fires with mapped suppression lines | A local copy you download; the reader never fetches it |

## Part 2: from SimHarness

SimHarness wrapped v2 in RLlib environments. v3's environments are in the package
(`simfire.rl`, the `rl` extra). They use Gymnasium and PettingZoo, have no Ray dependency, and
train on one machine, including Apple GPUs. The [RL guide](rl.md) has the details and the
benchmark results.

### Concepts

| SimHarness | v3 |
|---|---|
| `ReactiveHarness`, `FireHarness` (one agent) | `simfire.rl.FireEnv` (Gymnasium) |
| `MultiAgentFireHarness`, `MultiAgentComplexObsReactiveHarness`, `MARLReactiveHarness` | `simfire.rl.FireParallelEnv` (PettingZoo parallel API; agents share the reward) |
| `DamageAwareReactiveHarness` (ends the episode when the agents cause more damage than no action) | Burnover: a resource caught by the fire ends the episode with a penalty. The reward already measures damage against no action |
| `benchmark_sim`: a second simulation run in lockstep for the reward | A no-action baseline run once per episode and cached (`sim.copy()` shares the landscape) |
| `AreaSavedReward`, `AreaSavedPropReward` (damage versus the benchmark, as a fraction) | Hectares saved versus no action: `TaskConfig(reward="forecast")` (default; credits a line when it's built) or `reward="saved"` (credits as the fire spreads). Both sum to the same episode total. `info["saved_ha"]` |
| `SimpleReward` penalties | `burnover_penalty`, `line_cost` in `TaskConfig` |
| `movements: [none, up, down, left, right]` | 8 compass moves plus stay |
| `interactions: [fireline, wetline, scratchline, none]` | Dig or don't. The line type comes from the resource: crews build hand line, dozers build dozer line |
| `agent_speed` (actions per simulation step) | Production rates: a step is the time to build one cell of line; walking covers several cells per step (`RESOURCES` in [task.py](../../python/simfire/rl/task.py)) |
| `attributes: [fire_map, elevation, w_0, sigma, ...]`, `normalized_attributes` | Observation `grid` channels (burning, burned, line, spread rate, elevation, own and other resources, fire age), all normalized, plus `wind` and `progress` vectors ([env.py](../../python/simfire/rl/env.py)) |
| Agent initializers (`FixedPositionAgentInitializer`, ...) | Resources start a seeded distance from the ignition on its upwind side, or anywhere (`start_anywhere`, `start_distance`) |
| Fire-start generator and sampler (`fire_initial_position.generator`, `query`) | Each `reset(seed)` draws a procedural landscape, ignition, wind and moisture |
| RLlib algorithms (DQN, PPO, ...) | `simfire rl-train`: behavior cloning of a direct-attack planner, DAgger, then PPO (`simfire.rl.ppo`) |
| Hydra configs (`conf/*.yaml`, `cli.mode=train`) | CLI flags (`simfire rl-train --size 64 --resource dozer --agents 1 --steps 1000000 --lr 1e-4`) or `TaskConfig` / `PPOConfig` in Python |
| Aim tracking | TensorBoard: `tensorboard --logdir logs/tb` |
| RLlib evaluation on fixed fires | `simfire rl-bench`: fixed tracks and 40 test seeds, IQM with bootstrap CIs, burnover rate, a normalized score, and a paired comparison with direct attack. `simfire rl-baselines` scores the classical baselines |
| `render_env` callback | `env.render()` with `render_mode="rgb_array"` |

### A minimal loop

```python
from simfire.rl import FireEnv, PerimeterPolicy, TaskConfig, evaluate

env = FireEnv(size=64, resource="dozer")          # or FireEnv(TaskConfig(...))
obs, info = env.reset(seed=0)                     # obs: {"grid", "wind", "progress"}
done = False
while not done:
    action = env.action_space.sample()            # [move 0-8, dig 0/1]; your policy here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["saved_ha"], info["burned_over"])

# Score a policy (anything with reset(task) and act(task)) on fixed seeds:
results = evaluate(PerimeterPolicy(), TaskConfig(size=64, resource="dozer"), seeds=range(10))
```

Several resources:

```python
from simfire.rl import FireParallelEnv

env = FireParallelEnv(size=64, resource="crew", n_agents=3)
obs, infos = env.reset(seed=0)
actions = {agent: env.action_space(agent).sample() for agent in env.agents}
obs, rewards, terminations, truncations, infos = env.step(actions)
```

Training and evaluation from the command line (needs the `train` extra):

```bash
uv run simfire rl-train --seed 0 --lr 1e-4 --entropy 0.003 --out out/ppo/dozer.pt
uv run tensorboard --logdir logs/tb
uv run simfire rl-bench --checkpoint 'ppo=out/ppo/dozer*.best.pt'
```

Both environments follow the standard Gymnasium and PettingZoo APIs, so other training
libraries can drive them as well. Only the built-in trainer is tested here.

### Not ported, and the nearest equivalent

| SimHarness | Nearest in v3 |
|---|---|
| Mixed local/global rewards (`MixedLocalAreaSavedReward`, `mixing_coefficient`) | One shared reward. Per-agent credit would be a new reward on `FireTask`; the info dict has the pieces (`saved_ha`, `burned_over`, `line_cells`) |
| `bench_fire_map` observation channels | The `rate of spread` and `fire age` channels; the cached baseline is in the task (`FireTask`) if you want to add it as a channel |
| RLlib's algorithm zoo (DQN, APPO, ...) and `tune` sweeps | PPO with BC/DAgger warm start. For other algorithms, use any library that accepts Gymnasium or PettingZoo environments |
| Distributed training on a Ray cluster | Vectorized environments in one process (`--envs`). Episodes are fast (thousands of steps per second at 64²), so one machine is enough for the published results |
| Episodes on real landscapes (operational and BurnMD locations) | Not yet: RL episodes are procedural. Real terrain and weather episodes are open work ([roadmap](../roadmap.md#reinforcement-learning), N5) |
