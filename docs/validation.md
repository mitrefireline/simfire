# Validation

_Part of the [SimFire v3 docs](../README.md#documentation). How the engine is checked against
reference implementations, and how well it reproduces real fires. Figures are as of v3
`aad3aba` (December 2026) unless a section says otherwise. How to run the replays is in the
[replay guide](guide/replay.md); the design is in [design.md](design.md)._

**Summary.**

- The fire-behavior equations match BehavePlus's engine (USFS `behave`) case by case: surface
  fire, crown fire and spotting. The terrain wind solver matches WindNinja. These tests are
  part of the gate.
- Real fires are a different matter. On ten held-out historical fires, untuned and with no
  suppression, the median per-fire Sørensen-Dice is about 0.48 (0.14–0.73), and simulated
  fires often run too far, too early or in the wrong direction. Every attempt so far to improve
  that with global calibration, another weather source or terrain wind has failed to help the
  fit set, so no default has changed. The largest errors are wind direction at the fire,
  ignition placement and the missing suppression.

## Physics: parity with BehavePlus

`tools/behave_oracle/` builds small C++ programs against
[`firelab/behave`](https://github.com/firelab/behave) (the commit is recorded in its README)
and writes reference CSVs. `crates/simfire-core/tests/` compares the Rust engine against them:

| Model | Cases | Test |
|---|---|---|
| Surface fire (Rothermel/Albini): every standard fuel model on a grid of 4 moisture scenarios, 4–5 wind speeds, 3 slopes, 3 wind directions and 2 canopy settings, wind limit off and on | 31,800 (19,080 with the limit on, 2,763 of which hit the cap); head-fire direction within 1e-3° (behave's 4-decimal output) except where behave snaps it to 0 | `behave_parity.rs` |
| Crown fire (Van Wagner initiation, Rothermel 1991 crown rate, Scott & Reinhardt crown fraction burned), 12 fuel models × 5 moisture scenarios (two too wet for fuel model 10, the crown fuel) × wind × slope × direction × 4 canopies | 3,360 | `crown_parity.rs` |
| Maximum spotting distance (Albini surface and active crown) and Schroeder ignition probability | 360 | `spot_parity.rs` |
| Spotting over terrain (behave's ridge/valley correction) and torching-tree spotting (all 14 species, flat and mountain) | 5,016 (1,800 surface, 192 crown, 3,024 torching); max abs error 1.0e-4 m (crown), 1.5e-6 m otherwise | `spot_parity.rs` |

The fuel table (`fuel_table.rs`) is generated from behave by `tools/gen_fuel_table.py`. Any
change to `surface.rs`, `fuel.rs` or the spread math must keep these tests green
([AGENTS.md](../AGENTS.md), rule 1).

Two engine inputs are assumptions, not behave outputs: the spotting terrain correction reads
its ridge-to-valley relief from the elevation profile downwind of the burning cell (see
`spotting.rs`), and torching-tree species, DBH and tree count are landscape-wide settings
(ponderosa pine, 0.3 m, 5 trees by default), not mapped from LANDFIRE EVT.

### What each model adds on one landscape

Sanity checks on the Julian landscape (LANDFIRE, 25 mph northeast wind, very dry fuels) as
each model landed; they show size of effect, not accuracy. Ember spotting: 2.5–6.5k ha in 8 h
against 0.7k without. Crown fire: 8.6k ha in 8 h against 2.5k surface-only. Acceleration: 1.7k
ha in 4 h against 4.6k without. Moisture model: 8.7k ha in 8 h from a 13:00 ignition against
4.5k from 01:00. The ember rate (0.005 per MW per m) is a rough setting from this landscape,
not fitted to observed fires; both calibration searches (N2, N27) picked `ember_rate` 0 on the
fit set, by margins within seed noise, so the default was left alone.

### Terrain wind against WindNinja (N3)

`tools/windninja_oracle/` (a Docker build of WindNinja's CLI) generated 12 cases: a Gaussian
hill under strong and light wind, a ridge with a saddle, DEM crops from the Post and Chelan
Hills fires, brush, trees with a 10 m input wind, a 10 m output, a light wind at 62° N, and
three cases on a 120 m mesh. The case files hold WindNinja's float32 input DEM and output
exactly. With the mesh on the DEM cells, `wind.rs` matches WindNinja to at most 1.3e-6 m/s in
speed and 2e-5° in direction, which is float32 rounding (`windninja_parity.rs`; bounds 1e-4 m/s
and 1e-3°). The roughness, height and latitude cases exist so that dropping or swapping those
inputs fails the test. On the 120 m mesh, a block-constant hill and the two real crops
resampled the way WindNinja samples them match to the same precision. Without that resampling,
the port averages the DEM over each mesh block where WindNinja samples one point. That moves
the 20-ft wind on the Post crop by a median 0.105 m/s (p95 0.375, max 0.707; direction p95
2.1°, max 6.7° at 8 m/s), and on the steeper Chelan crop by 0.058 (p95 0.221, max 0.497;
direction p95 1.7°, max 4.3° at 5 m/s). That is a deliberate modelling difference. The test pins
it per crop as a regression check. It is not a bound for other terrain: an independent review
measured larger differences on a steep canyon. WindNinja's loose stopping rule leaves its own
fields within p95 0.02–0.12 m/s of a converged solve.

Runtime on an M4 Pro: with the mesh on 30 m cells, 256² takes about 1.6–2.0 s per solve and 512²
about 7.8 s (the preconditioner is sequential); an independent review measured 20–22 s and
about 1 GB at 512² on a shared 4-vCPU machine. On a 120 m mesh, 512² takes 0.37 s.

Replay's `DownscaledWind` combines two basis solves per speed bin. Its bins are 10% of the speed
wide below 5 m/s and 0.5 m/s above, and the combined field stays within 1% of a direct solve
(`tests/test_wind.py`). It pads the DEM by 8 mesh cells of edge-replicated terrain, because
WindNinja's fixed side boundaries slow the wind 4–6 mesh cells deep. Its basis cache is bounded.

### Spread after changing conditions (N8)

`changing_conditions.rs` pins that a fire under wind W1, then W2, matches the same fire with W2
applied at the same time by another route, that a stall adds no progress, and that a one-cell
wet line with factor 0 holds against every stencil move. Six of its seven tests fail on the engine
before N8. That fix made the drift suite's procedural cases burn 1–19% less (later arrivals)
and was re-baselined with that reason.

### Resolution and step size

The same fire on 30, 15, 10, 5 and 2 m grids burns within about 1% of the same area, with the
head within one cell of rate × time (GR2, SH5, TU5; `tests/test_simulation.py::test_results_converge_across_cell_sizes`).
Results don't depend on the step size: spotting, acceleration, moisture updates and treatment
expiries are all exact-time events. Fine grids are limited by fuel data and by Rothermel's
assumptions below a few meters, not by the engine.

### Cross-platform results

The engine calls the platform `libm`. Apple's and glibc's differ in the last bit for some
inputs (`tan`, `acos` in the solar and moisture math). On a dry-weather moisture-model run,
macOS arm64 against Linux glibc 2.41 (arm64 and x86_64 agree bit for bit): the same 7,225 cells
burn, 3,957 arrival times differ by at most 3.1e-4 min, and 10-h moisture by at most 1e-8. The
moisture pin (`dry_weather_pin.bin`) therefore compares with tolerances about 30× and 1,000×
above that noise. A pure-Rust `libm` would make results bit-identical across platforms
([roadmap](roadmap.md)).

### Viewer against native

The wasm build runs the same engine: the Julian 8 h fire burns 8,640.81 ha in both. The
viewer's replay mode reproduces `simfire replay`'s Dice exactly on the Post Fire, and the
headless smoke test checks Dice == reference on a gallery replay. The fuel-moisture spin-up
computed in wasm matches the native one to float32 rounding (3,804 of 646,323 values differ, by
at most 1.7e-7 relative); both give identical Dice.

### Drift suite

`tests/drift_suite.py` pins whole-fire results in `tests/data/drift_reference.json`, from the
engine through the replay pipeline: three seeded procedural runs, the 2024 Post Fire (held-out
set) on a cropped checked-in fixture, and the first-day run of the 2025 Apple Acres Fire (fit
set) on a 113 KB fixture. `tests/test_drift.py` fails with a diff if anything moves; an intended
change regenerates the reference with the reason in the commit.

## Historical fires

Matching behave proves the equations, not the spread. `simfire replay` runs a real fire with
the weather it burned in and scores the simulation against NIFC WFIGS perimeters with
Sørensen-Dice ([replay guide](guide/replay.md)). Inputs: pre-fire LANDFIRE (the newest version
older than the fire), hourly weather at the origin from Open-Meteo (ERA5-based by default), a
10-day fuel-moisture spin-up, ignition at the reported origin (moved inside the first perimeter
when that was mapped within a day), scoring to 120 h. Nothing is fitted per fire, and there is
no suppression in the simulation.

### Fit and held-out sets (N1)

Two disjoint sets were fixed in `python/simfire/data/fire_set.py` *before* any tuning:

- **Fit set** (6 fires): Lake 2024, Airport 2024 (starts from a perimeter), Thompson 2024,
  Kartar 2026, Chelan Hills 2026, Apple Acres 2025. Anything chosen (knob values, weather
  source, ignition rule) is chosen on these, with leave-one-fire-out where there is a choice.
- **Held-out set** (10 scored fires plus one landscape): Post, Sites, Franklin, Mountain, Borel,
  Bridge and Basin 2024, York 2023 (California); Lower Sugarloaf 2025 and Pearl Hill 2026
  (north-central Washington); grass, chaparral, shrub-steppe, desert grass-shrub and conifer.
  The 2020 Valley Fire has only a final perimeter and is a viewer landscape, not scored.

**Rule: never tune on the held-out set.** Held-out numbers are run once per study, for the
record, after the choice is made on the fit set, and nothing is chosen from them. Where a study
looked at the held-out set more than once, its section says so.

### Baseline skill

Held-out set, first run, 5 ember seeds, untuned: median per-fire Dice **0.48** (0.14 Pearl
Hill to 0.73 Mountain, which starts from a perimeter). The simulation overshoots in 5 of 10
fires (> 1.5× the observed area), at least one run reaches the grid edge in 7 of 10 (so its area
is a lower bound), and it under-predicts Post (half the real rate on the first night), York's
first two days and Pearl Hill (LANDFIRE maps cropland as non-burnable). Bridge burns the right
area two days early. The per-fire table is in the
[replay guide](guide/replay.md#held-out-set); it predates the N8 spread fix.

On the current engine (3 seeds), the reference numbers used by every later study are:

| Set | Mean per-fire Dice, all perimeters | Mean free-phase Dice ([N24](#free-and-held-phases-n24)) |
|---|---|---|
| Fit (6 fires) | 0.388 | 0.325 |
| Held-out (10 fires) | 0.479 | 0.435 |

The 2024 Post Fire alone (5 seeds): Dice median 0.50 at 5 h, 0.40 at 22 h, 0.42 at 43 h, with
the simulated area about half the observed through the first night, because reanalysis winds
miss the local Gorman winds.

### Where the error comes from (N22)

`simfire diagnose` splits each fire's error into direction (bearing of simulated vs observed
growth from the ignition cell), rate (area ratio while free-burning), timing and late overshoot.
Fit set, 3 seeds, untuned, 120 h. Errors are simulated minus observed; "held" intervals are
those where the observed fire grew < 5%.

| Fire | Direction error, first interval / free median | Wind minus observed growth bearing, first interval | Growth area ratio | Growth Dice raw → best rotation | Held: sim growth / beyond observed (× final scar) | Scar on non-burnable (agriculture) | Ignition offset | First perimeter in ignition region | Timing at first perimeter |
|---|---|---|---|---|---|---|---|---|---|
| Lake 2024 | −112° / 112° | −88° | 4.19 | 0.03 → 0.11 | 2,835 / 2,835 ha (0.23×) | 4% (0%) | 0 m | 55% | 13.4 h late |
| Airport 2024 (perimeter start) | +37° / 43° | −19° | 1.11 | 0.22 → 0.30 | 6,418 / 6,418 ha (0.67×) | 5% (0%) | n/a | n/a | 2.1 h early |
| Thompson 2024 | −90° / 95° | +38° | 0.51 | 0.00 → 0.07 | 1,206 / 1,103 ha (0.72×) | 5% (0%) | 582 m | **7%** | 39 h late |
| Kartar 2026 | −109° / 99° | **−145°** | 0.91 | 0.03 → 0.14 | 16,526 / 16,526 ha (**3.48×**) | 2% (0%) | 0 m | 98% | 27 h late |
| Chelan Hills 2026 | +22° / 22° | +17° | **0.01** | 0.01 → 0.01 | 3,297 / 0 ha (catching up) | 7% (1%) | 277 m | 57% | never (> 99 h) |
| Apple Acres 2025 | +43° / 30° | +56° | 0.56 | 0.26 → 0.36 | 5,679 / 5,099 ha (**3.88×**) | 9% (0%) | 1,148 m | 92% | 0.3 h late |

No single cause:

1. **Thompson: ignition.** The reported origin is on urban fuel outside the first perimeter.
   The replay's rule picks a cell beside water and town whose burnable region holds only 7% of
   the first perimeter; the simulation fills that pocket and burns away from the real scar.
2. **Chelan Hills: rate under calm reanalysis weather.** Direction is fine, but Open-Meteo has
   0.5–1.4 m/s wind and RH 41–83% for the first 10 h while the real fire made 3,904 ha by
   12.7 h. Lighting 7 h earlier still gives only 158 ha.
3. **Kartar: direction.** The real first-day growth went WSW while the reanalysis wind pushed
   ESE, 145° apart, and the simulation follows the wind. Then the real fire stopped while the
   run grew to 3.5× the final scar.
4. **Lake: direction and rate together**, with a timing miss: the 2.2 h first perimeter is
   reached 13 h late, then the run grows 4× too fast in the wrong direction while the real fire
   was still growing slowly.
5. **Apple Acres: direction, then held overshoot.** The first 4.8 h are the right size (341 vs
   365 ha) but 43° off; after 11 h the real fire held at about 1,310 ha while the run added
   5,700 ha.
6. **Airport: held overshoot**, then direction.

Non-burnable cells are 2–9% of each fit scar and agriculture ≤ 1%, so cropland as fuel (N26)
isn't supported by the fit set. The held-out set, read once, shows the same patterns:
first-interval direction errors above 100° on Sites, Borel, Bridge and York, held overshoot of
1× the scar or more on Post and Franklin, and ignition regions holding little of the first
perimeter on Post (7%) and Pearl Hill (18%, origin 6.4 km away).

Limits: centroid bearings are crude for ring-shaped later growth and perimeter starts; the 5%
held rule misses partial containment (Lake); mapping times are upper bounds on arrival; the
wind is one reanalysis point, not what the fire saw.

### Ignition-region rule (N29)

With an origin start and a first perimeter mapped within 24 h, light the fire in the connected
burnable region (4-connected, ≥ 500 cells) holding the most of that perimeter, at its cell
nearest the origin; ties keep the old cell. Opt-in: `--ignition region`.

| Fire (fit) | Ignition moved | First perimeter in region | Dice median | Free growth Dice |
|---|---|---|---|---|
| Thompson 2024 | yes, 1.3 km | 7% → 59% | **0.049 → 0.512** | 0.000 → 0.041 |
| Lake, Kartar, Chelan Hills, Apple Acres | no | unchanged | identical in every seed | identical |
| Airport (perimeter start) | n/a | n/a | identical | identical |

Held-out, once: Pearl Hill 0.144 → 0.620 (but its free phase falls 0.196 → 0.095, so the gain
is a run catching up after the real fire stopped), Post 0.471 → 0.341 and Bridge 0.552 → 0.299;
mean 0.479 → 0.489. The losses share a pattern: the rule treats region borders as hard walls
and ignores region size, but on Post and Bridge flames breach those borders, and the winning
region wins by a small margin. A margin guard would have kept Post and Bridge, but it comes
from held-out fires and no fit fire tests it, so it was not adopted. **Decision:** the rule
ships opt-in on one fit fire of evidence; the default stays the nearest-cell rule until more
fit fires with moved ignitions exist.

### Free and held phases (N24)

Many fires stop growing after a day or two because crews hold them; the simulation has no
suppression and keeps going. A scored perimeter is **held** when the observed area grew < 5%
over the largest earlier one; the **free phase** is every perimeter before the first held one;
**free-phase Dice** is the median Dice over it; **held overshoot** is the simulated area added
in held intervals beyond the larger of the run's own area and the observed area so far. This is
a scoring change only; existing numbers and the drift reference are unchanged.

Fit set, ERA5, default ignition:

| Fire | Scored | Free phase (to h) | Free / held | Dice, all | **Free-phase Dice** | Held overshoot, ha (× last obs.) |
|---|---|---|---|---|---|---|
| Lake 2024 | 10 | 3 (48.1) | 7 / 3 | 0.366 | 0.389 | 2,835 (0.23×) |
| Airport 2024 (perimeter start) | 14 | 2 (11.3) | 4 / 10 | 0.669 | 0.769 | 6,418 (0.67×) |
| Thompson 2024 | 7 | 3 (51.0) | 3 / 4 | 0.049 | 0.057 | 1,103 (0.72×) |
| Kartar 2026 | 10 | 4 (68.6) | 4 / 6 | 0.457 | 0.416 | 16,526 (3.48×) |
| Chelan Hills 2026 | 6 | 1 (12.7) | 1 / 5 | 0.474 | **0.010** | 0 |
| Apple Acres 2025 | 5 | 2 (11.4) | 2 / 3 | 0.316 | 0.307 | 5,099 (3.88×) |
| **Mean** | | | | **0.388** | **0.325** | 1.50× |

Conditions compared on the same split (all-perimeter / free-phase mean): ERA5 0.388 / 0.325;
HRRR 0.362 / 0.302; HRRR + terrain wind 0.368 / 0.311; ERA5 with the region ignition rule
0.466 / 0.407 (all from Thompson). Held-out, once: ERA5 0.479 / 0.435, HRRR 0.466 / 0.442,
HRRR + terrain 0.475 / 0.449, region rule 0.489 / 0.418.

Held-out per fire, ERA5 (free-phase perimeters / free / held, and held overshoot × last
observed area): Post 5/5/2, 1.50×; Sites 5/5/7, 0.61×; Franklin 4/4/6, 1.11×; Mountain 2/2/8,
0.44×; Borel 3/8/5, 0.47×; Bridge 5/7/8, 0.69× (free-phase Dice 0.105: it runs on day 1, not
day 3); Basin 6/6/1, 0.97×; York 3/3/1, 0; Lower Sugarloaf 2/4/2, 0; Pearl Hill 2/2/8, 0.

What it says: all-perimeter Dice flatters slow runs as well as fast ones. Chelan Hills' 0.47 is
a run catching up with a fire that had stopped; its only free perimeter scores 0.01. Held
overshoot is concentrated in Kartar and Apple Acres, whose free-phase errors are mostly
direction, so a containment model alone would leave their free-phase scores where they are.
Limits: the free phase can be very short because the rule ignores elapsed time (Airport's ends
at 11.3 h on a redrawn perimeter 0.2 h after the previous one).

### Terrain wind (N3)

The WindNinja port, run on the fit and held-out sets with uniform wind as the baseline (3 seeds,
120 h, nothing fitted):

| Set | Growth-phase Dice | All-perimeter Dice | Growth area ratio |
|---|---|---|---|
| Fit, uniform → terrain | 0.300 → 0.299 | 0.388 → 0.390 | 0.46 → 0.45 |
| Held-out, uniform → terrain | 0.479 → 0.461 | 0.479 → 0.462 | 1.23 → 1.07 |

Rerun 2026-12-13 after `DownscaledWind` gained DEM padding and finer low-speed bins, and the
crown model's wet-fuel fix: uniform scores are unchanged, and terrain scores match the first
run to 3 decimals per fire except held-out all-perimeter Dice (0.461 → 0.462). The padding
changes the wind only near the frame edges, and the bins only light winds.

Per fire, all-perimeter Dice, uniform → terrain: fit Lake 0.366 → 0.360, Airport 0.669 → 0.674,
Thompson 0.049 → 0.049, Kartar 0.457 → 0.472, Chelan Hills 0.474 → 0.471, Apple Acres
0.316 → 0.316; held-out Post 0.471 → 0.364, Sites 0.372 → 0.402, Franklin 0.570 → 0.527,
Mountain 0.734 → 0.734, Borel 0.511 → 0.494, Bridge 0.552 → 0.531, Basin 0.463 → 0.435, York
0.462 → 0.447, Lower Sugarloaf 0.515 → 0.537, Pearl Hill 0.144 → 0.144.

Terrain wind mostly slows fires (lower ground under the domain-average wind). That helps
overshooting fires a little and hurts Post badly: its Gorman winds are a gap flow the
reanalysis point under-states, and downscaling a weak point wind does not create them.
**Default stays uniform.** Better wind *input* (a gridded field rather than one point) is the
open question.

### Weather source: HRRR (N23)

HRRR (3 km, hourly, from 2018) via Open-Meteo's Historical Forecast API, as one point like ERA5.
HRRR's first-12 h wind at the origin is stronger than ERA5's on 16 of 17 fires.

| Fire (fit) | Dice: ERA5 / HRRR / HRRR + terrain | Free growth Dice | First-interval direction error (°) | Free growth ratio | Held excess (× scar) |
|---|---|---|---|---|---|
| Lake 2024 | 0.366 / 0.258 / 0.279 | 0.034 / 0.007 / 0.007 | −112 / −120 / −124 | 4.02 / 6.12 / 5.76 | 0.23 / 0.48 / 0.40 |
| Airport 2024 | 0.669 / 0.603 / 0.610 | 0.216 / 0.116 / 0.156 | +37 / +36 / +38 | 0.89 / 1.12 / 1.06 | 0.67 / 0.74 / 1.02 |
| Thompson 2024 | 0.049 / 0.050 / 0.049 | 0 / 0 / 0 | −90 / −88 / −87 | 0.93 / 0.97 / 1.00 | 0.72 / 0.72 / 0.71 |
| Kartar 2026 | 0.457 / 0.378 / 0.390 | 0.031 / 0.038 / 0.038 | −109 / −110 / −108 | 1.42 / 2.50 / 2.41 | 3.48 / 3.12 / 3.21 |
| Chelan Hills 2026 | 0.474 / **0.571** / **0.571** | 0.010 / 0.079 / 0.078 | +22 / +17 / +18 | 0.01 / 0.05 / 0.05 | 0 / 0 / 0 |
| Apple Acres 2025 | 0.316 / 0.310 / 0.310 | 0.256 / 0.219 / 0.214 | +43 / +57 / +57 | 0.52 / 0.73 / 0.73 | 3.88 / 3.88 / 3.88 |
| **Mean** | **0.388 / 0.362 / 0.368** | 0.091 / 0.076 / 0.082 | median abs 66 / 72 / 72 | | |

HRRR doesn't fix direction where ERA5 was wrong (Kartar, Lake, Apple Acres), and its stronger
winds speed up fires that were already too fast. Its one gain is Chelan Hills' drier, windier
night. Held-out, once: 0.479 / 0.466 / 0.475; HRRR's first-night gap wind lifts Post's growth
Dice 0.07 → 0.24, but the run then overshoots. **ERA5 stays the default**; HRRR is opt-in for
single-fire studies where a 3 km wind matters. Station winds (RAWS) need an API token and were
not tried; a gridded HRRR field through the terrain solver is untested.

### Satellite detections (N28)

NASA FIRMS VIIRS 375 m detections (standard product, Suomi NPP, NOAA-20, NOAA-21), opt-in via
`simfire diagnose --firms`. VIIRS gives two windows a day (about 00:45–03:30 and 11:20–14:05
local solar time), not hourly, and its footprint covers 43–95% of the fit scars (grass that
burns out between passes is never seen). Where the first window is clean, its growth bearing
agrees with the perimeter-based bearing within 2–20°.

| Fire (fit) | Windows | Dice in scar: ERA5 / HRRR / region ignition | Timing in scar, h (sim − first detection), ERA5 / HRRR | Window direction error: ERA5 / HRRR / region |
|---|---|---|---|---|
| Lake 2024 | 8 | 0.42 / 0.40 / 0.42 | +9.2 / +0.8 | 103° / **26°** / 103° |
| Airport 2024 | 6 | 0.63 / 0.63 / 0.63 | +5.9 / +2.7 | 58° / 44° / 58° |
| Thompson 2024 | 5 | 0.06 / 0.06 / **0.44** | +8.7 / +8.5 | 102° / 97° / **12°** |
| Kartar 2026 | 9 | 0.36 / 0.30 / 0.36 | +35.8 / +26.4 | 127° / 95° / 127° |
| Chelan Hills 2026 | 4 | 0.39 / 0.46 / 0.39 | +22.8 / +4.7 | 41° / 29° / 41° |
| Apple Acres 2025 | 4 | 0.32 / 0.29 / 0.32 | +8.8 / +4.5 | 7° / 18° / 7° |
| **Mean** | | **0.36 / 0.36 / 0.43** | ERA5 late on all six | **73° / 52° / 58°** |

Findings: Lake's direction miss starts on day 2 (N22's first-interval error was really a timing
miss), Kartar's at the start. FIRMS backs the N29 fix on Thompson independently of the
perimeters. HRRR's direction is closer to FIRMS on 5 of 6 fires and its timing on all six; its
Dice loss is rate (too fast), not direction. Under ERA5 the simulation is late on every fit
fire (median +6 to +36 h inside the scar). FIRMS is usable for direction, coarsely for timing
(IQRs 3–30 h wide), and not for rate or area. Before wider use: other fires in the frame must be
masked (Airport has 236 detections from another fire), and cloud-hidden passes must be told
apart from no growth (Chelan Hills' first night). Held-out, once: Dice in scar averages 0.40,
mean window direction error 51°, late on 7 of the 9 fires with a timing figure, early on Sites
and Bridge.

### Calibration (N2, N27)

**Round one (N2):** three global knobs (`ember_rate`, `wind_factor`, `rh_offset`) by coordinate
search on the fit set. The search picked `ember_rate` 0 and left wind and RH untuned. Fit
growth-phase Dice 0.299 → 0.301 (within seed noise); held-out 0.479 → 0.470. No default changed.

**Round two (N27):** `simfire refit` with free-phase Dice as the objective, ERA5 and HRRR as
conditions, a wind factor, a global spread multiplier, one spread multiplier per Scott & Burgan
fuel group (opt-in `ReplayConfig.ros_factor`, applied in the engine after Rothermel) and the
ember rate; coordinate search, then leave-one-fire-out (LOFO); 7,131 free-phase replays.

| Setting | Knobs (full fit set) | In-sample free-phase Dice | LOFO free-phase Dice |
|---|---|---|---|
| ERA5, untuned (default) | – | 0.325 | 0.325 |
| ERA5 / global | wind ×1.2, ember 0 | 0.331 | 0.315 |
| ERA5 / per fuel group | wind ×1.2, GR ×2, timber ×0.5 | 0.353 | 0.254 |
| HRRR / global | wind ×0.7, ember 0 | 0.317 | 0.300 |
| HRRR / per fuel group | wind ×0.7, GR ×2, GS ×1.4, SH ×0.7, timber ×1.4 | **0.367** | 0.314 |
| Selected (weather and model chosen per fold) | | 0.367 | **0.256** |

Held-out, once, untuned ERA5 → selected: all-perimeter 0.479 → 0.422, free-phase 0.435 → 0.393
(Post collapses 0.471 → 0.035: its fitted run never breaches the roads around its ignition
region). Seed noise on the objective is ≤ 0.006.

What it says: **no knob setting is supported.** Each fuel-group multiplier is set by one fire
(grass ×2 by Apple Acres, HRRR's lead by Chelan Hills), and flips when that fire is left out.
Rate errors point both ways (Lake and Kartar too fast, Chelan Hills and Apple Acres too slow) in
the same fuels, so per-fuel knobs can't separate them. Direction error stays at 65–68° under
every setting. Barrier breaching depends on flame length, so a small global change can flip a
whole fire. **Every default stays.** `ros_factor` and `simfire refit` remain opt-in for when
there are several fit fires per fuel group.

### Wind-uncertainty ensembles (N25)

Each member offsets the wind direction by a constant N(0, sd) and scales the speed by a
lognormal factor for the whole run (an AR(1) option exists; constant scored better). Scored as
a burn-probability forecast on the free phase: Brier skill against the plain run as a 0/1
forecast, AUC and reliability. Grid on the fit set: direction sd 0–45°, speed log-sd 0–0.35,
ERA5 and HRRR, 24 members. ERA5 with 45° / 0.35 was chosen, and every LOFO fold chose it.

| Forecast | Fit Brier skill | Fit AUC | Fit Dice p ≥ 0.5 | Held-out Brier skill | Held-out AUC | Held-out Dice p ≥ 0.5 |
|---|---|---|---|---|---|---|
| Plain ERA5 run (0/1) | 0 | 0.653 | 0.325 | 0 | 0.784 | 0.442 |
| Wind ensemble, 45° / 0.35 | +0.099 | 0.769 | 0.329 | +0.162 | 0.890 | 0.423 |
| Plain run blurred, σ 1.2 km | +0.245 | 0.842 | 0.234 | +0.266 | 0.921 | 0.387 |
| Plain run blurred, σ 2.4 km | +0.263 | 0.844 | 0.148 | +0.280 | 0.923 | 0.220 |
| Ensemble blurred, σ 2.4 km | +0.235 | 0.836 | 0.160 | +0.283 | 0.932 | 0.225 |

The blur baseline was run after the main study in two passes (the first chose the edge of its
σ grid, so the grid was widened), and the held-out set was scored in both; neither pass changed
the conclusion.

What it says: the ensemble beats a single run as a probability forecast on every held-out fire,
most where N22 found direction misses (Kartar, Apple Acres; Post, Sites, Franklin, York). **But
a Gaussian blur of the single run, with no wind physics, scores better**, so the skill is mostly
hedging an overconfident footprint. The forecast is reliable below p ≈ 0.2 and overconfident
above it: cells forecast at 0.9–1 burn 46% (fit) and 40% (held-out) of the time. The p ≥ 0.5
footprint is no better than one run. 24 members leave about ±0.03 of sampling noise in one
fire's Brier skill; use 48 or more for a single fire you care about. Opt-in, defaults
unchanged; the guide says to read the reliability table, not Brier skill alone.

### BurnMD (N20)

MITRE's Burn Mitigation Dataset (`mitrefireline/burnmd`, Apache-2.0; Dotter et al., ICLR 2023
Climate Change AI workshop) was read as a possible source of suppression lines. The extract
holds 224 incidents (11 western states, 2018–2021) as NIFC operational NIFS data with MITRE's
additions: perimeters (149 fires with ≥ 3 times), mitigation lines (after de-versioning, 7,387
that map to an engine treatment: dozer, hand line, retardant, foam), origins and start dates.
Findings that matter for replay:

- Each line carries the time it was mapped (in 57% of lines), not when it was built; MITRE's
  per-vertex build times are back-calculated estimates (the paper says so), and most are
  truncated in the DBF field. Times are UTC (checked against WFIGS to the second on 45 fires);
  2018–2019 times are dates only. Widths are on 9% of lines.
- The only overlap with our sets is Valley 2020 (held-out, final perimeter only in WFIGS;
  BurnMD has 8 perimeters). All other set fires postdate BurnMD.
- Risks: lines are mapped after the fact (often days in), and completed lines often trace the
  final perimeter, so applying them early is hindsight and would inflate skill.

**Poodle 2020 with and without lines** (opt-in `simfire replay --burnmd ... --mitigations
mapped`, 5 seeds; BurnMD perimeters, since WFIGS has none; LF2016 fuels, 934×888 cells at
30 m): Dice identical at every perimeter with and without its 67 mapped lines (66 dozer,
1 hand, 95 km).

| Perimeter (UTC) | h | Observed ha | Simulated ha, median [range] | Dice | With lines at mapped time |
|---|---|---|---|---|---|
| Aug 14 17:50 | 43.6 | 214 | 14,245 [13,859–14,512] | 0.030 | identical |
| Aug 14 18:47 | 44.5 | 4,788 | 14,637 [14,251–14,887] | 0.448 | identical |
| Aug 15 20:28 | 70.2 | 5,501 | 33,524 [33,056–33,726] | 0.280 | identical |
| Aug 16 21:55 | 95.7 | 5,505 | 63,075 [61,966–63,208] | 0.160 | identical |
| Aug 17 22:16, last perimeter carried forward\* | 120.0 | 5,505 | 70,499 [70,379–70,524] | 0.144 | identical |

\* The fire had stopped by Aug 15, so the last perimeter was reused at 120 h to let later
lines act. That row came from a one-off script; `simfire replay --burnmd` scores only BurnMD's
own perimeters (the first four rows). The 214 ha perimeter is a partial record. All runs reach
the grid edge from 95.7 h, so those areas are lower bounds. A sensitivity run with MITRE's
back-calculated vertex times is also identical.
Every line is dated ≥ 70 h after discovery, the untreated simulation is already 3× the observed
area at 44 h, and by each line's time it had burned 99.6% of the line cells it reaches. 64% of
line length lies within 2 cells of the final perimeter. **Inconclusive, not a skill gain.**
Mapped-time lines can help only where the simulation is roughly on time and the lines predate
the scored run. Scoring Valley 2020 on its BurnMD perimeters (without lines) would turn a
final-only held-out fire into a scored one; that is open.

## RL benchmark

RL results (classical baselines, pooled PPO runs with bootstrap CIs) are in the
[RL guide](guide/rl.md). In short, the trained policy matches its direct-attack teacher on all
three benchmark tracks (every paired CI against direct attack contains zero) rather than
beating it, and it burns over more often with crews.
