# Historical replay

_Part of the [SimFire v3 docs](../../README.md#documentation)._

`simfire replay` runs a real fire with the weather it burned in and scores the simulation
against the mapped perimeters:

```bash
uv run simfire replay --fire Post --year 2024 --state CA --seeds 5 --png post.png
```

It fetches (and caches) the incident's perimeters from NIFC's public WFIGS services, LANDFIRE
fuels from the newest version that predates the fire (LF2023 for a 2024 fire, so the burn scar
isn't already in the fuel map), and hourly ERA5-based weather at the point of origin from the
Open-Meteo archive (10 m wind reduced to 20 ft by ÷1.15; `--weather-model hrrr` uses NOAA's
HRRR instead, see [below](#weather-source-era5-or-hrrr)). Open-Meteo's free API is for
non-commercial use (CC BY 4.0, "Weather data by Open-Meteo.com"). Dead fuel moisture is spun up
from 10 days of that weather before ignition. The fire is lit at the reported origin at
discovery, or with `--start perimeter` from the earliest perimeter. At each
perimeter time it reports Sørensen-Dice and Jaccard overlap of burned area and both areas.
Nothing is fitted to the fire, and there is no suppression in the simulation.

Reported origins are often approximate (a dispatch location) and sit on a road, in town or
just outside the scar. When the earliest perimeter was mapped within 24 h of discovery, the
fire is lit inside it instead. The replay looks at its burnable cells under the conditions at
ignition (after the spin-up) and groups them into connected regions, the cells surface fire
can reach from each other without breaching a road, stream or other non-burnable barrier
(4-connected; why is in the comment above `replay.burnable_regions`). It takes the burnable
cell inside the earliest perimeter nearest the origin whose region has at least 500 cells
(`--ignition nearest`, the default). The opt-in `--ignition region` (N29) goes one step
further: if another region holds more of the earliest perimeter, it moves to that region's
cell nearest the origin; otherwise nothing moves. A replay that falls
into a pocket beside the real scar can't burn into it (Thompson 2024 did; [validation N29](../validation.md#ignition-region-rule-n29)). The rule only counts perimeter cells per region: where flames breach the
barriers between regions, or the winning region is much smaller and wins by a few cells, the
old start can be the better one ([validation N29](../validation.md#ignition-region-rule-n29) has the held-out record).

The default example is the 2024 Post Fire near Gorman (6,300 ha of grass and shrub, mostly
wildland), 5 ember seeds, default ignition rule (the opt-in region rule moves Post's
ignition and scores lower on it, N29):

| Perimeter (UTC) | Hours | Observed ha | Simulated ha, median [range] | Dice, median [range] |
|---|---|---|---|---|
| Jun 16 01:47 | 5.0 | 816 | 459 [452–467] | 0.50 [0.49–0.52] |
| Jun 16 04:11 | 7.4 | 1,460 | 893 [837–910] | 0.54 [0.49–0.58] |
| Jun 16 18:53 | 22.1 | 4,932 | 2,177 [1,139–2,596] | 0.40 [0.26–0.49] |
| Jun 17 06:14 | 33.5 | 5,917 | 2,753 [1,949–5,691] | 0.44 [0.40–0.58] |
| Jun 17 16:13 | 43.4 | 6,310 | 2,837 [2,195–13,124] | 0.42 [0.40–0.49] |
| Jun 20 19:05 | 118.3 | 6,297 | 2,863 [2,655–21,309] | 0.40 [0.36–0.43] |

The simulation runs the right direction but at about half the real rate through the first
night. Reanalysis winds (5–7 m/s at 10 m) smooth out the local Gorman winds that drove the
real run. Two of five seeds throw embers across a barrier and keep burning well past
where crews held the real fire. Skill depends on the weather grid point and on single ember
draws, so compare ensembles, not single runs.

## Free and held perimeters

Many real fires stop growing after a day or two because crews hold them, but the
simulation keeps burning. So every replay also splits its scores by phase ([N24](../validation.md#free-and-held-phases-n24)):

- A scored perimeter is **held** when its observed area grew less than 5% over the largest
  earlier one (`replay.HELD_GROWTH`), so the real fire had (nearly) stopped. The first
  scored perimeter is never held. The rule reads only the observed areas, so it is the same
  in every run, and `simfire diagnose` uses the same function (`replay.held_flags`).
- The **free phase** is every perimeter before the first held one. A fire that stalls and
  then grows again has later free perimeters too, but they aren't in the free phase.
- The **free-phase Dice** is the median Dice over the free phase (for an ensemble: per
  perimeter the median over seeds, then the median over the free phase), the same
  aggregation as the all-perimeter median. A single perimeter, such as the last free one,
  would rest on one mapping time. The free-phase Dice scores the free-burning prediction
  (weather, spread, ignition).
- The **held overshoot** is the simulated area added in held intervals beyond the larger of
  where the run started the interval and the largest observed area so far, in hectares and
  as a multiple of the last scored perimeter's area. A run catching up with a fire it
  trailed adds nothing. The held overshoot measures the missing suppression.

`table()` and the ensemble table mark held perimeters `(held)` and end with a line holding
both scores. `summary()` (the `--json` output) has them under `phases`, and the `--set` table
adds three columns: free-phase Dice, the free-phase, free and held perimeter counts, and the
held overshoot. The all-perimeter numbers are unchanged. `--score-until held`
(`ReplayConfig.score_until`, opt-in; the default is `end`) stops scoring, and the run, after
the free phase. The scores up to that point are identical, and the run is shorter. The
viewer export marks each scored perimeter's `held` flag.

The free phase can be shorter than it looks. A perimeter redrawn soon after the previous one
with the same area counts as held: Airport 2024's free phase ends at 11.3 h because of a
second perimeter 0.2 h later, and Lake 2024's ends at 48 h because of a 5 h stall before it
grew again. All-perimeter Dice can also flatter a slow run. Once the real fire stops, a
trailing simulation catches up and scores well. Chelan Hills 2026 scores 0.47 on all
perimeters but 0.01 on its free phase.

## Held-out set

One fire says little about skill, so `simfire.data.fire_set` names a fixed set of eleven
fires from California and north-central Washington, with IRWIN IDs, frames and start modes
checked in. Ten have WFIGS daily perimeters and are scored. The eleventh, the 2020 Valley Fire
in San Diego County, has only a final perimeter, so it is fetched as a landscape for the viewer
and left out of the scores. The set is **held out**: nothing was tuned on it, and the numbers
below are what the engine produced on the first run. Don't calibrate against these fires.

```bash
uv run simfire replay --set holdout --seeds 5 --png out/holdout --json out/holdout/scores.json
uv run simfire replay --set holdout --only basin-2024,york-2023   # a subset
```

Each fire is scored on its perimeters up to 120 h after ignition, because later ones mostly
measure suppression, which the simulation doesn't have. Perimeters smaller than half of an
earlier one are WFIGS placeholder or partial records and are skipped. Fuel shares are the
LANDFIRE FBFM40 groups inside the final perimeter (GR grass, GS grass-shrub, SH shrub, TU timber
understory, TL timber litter, NB non-burnable). Results for 5 ember seeds, untuned (Dec 2026),
with the default ignition rule (the opt-in region rule moves Post, Bridge and Pearl Hill,
see [validation N29](../validation.md#ignition-region-rule-n29)):

| Fire | Fuels in the scar | Scored (h) | Observed ha | Simulated ha, median [range] | Dice median | Dice last | Runs at edge | What goes wrong |
|---|---|---|---|---|---|---|---|---|
| Post 2024 (CA) | GS 56%, SH 26%, NB 11% | 7 (5–118) | 6,297 | 2,863 [2,655–21,309] | 0.42 | 0.40 | 2/5 | Half the real rate on the first night; 2 seeds spot across a barrier |
| Sites 2024 (CA) | SH 78%, GR 13% | 12 (10–119) | 7,754 | 38,288 [27,620–39,344] | 0.34 | 0.33 | 3/5 | Three times too big by 10 h; keeps running east and south past where the real fire stopped |
| Franklin 2024 (CA) | GS 52%, SH 22%, NB 9% | 10 (12–69) | 1,717 | 4,946 [4,946–5,582] | 0.56 | 0.46 | 5/5 | Good through 20 h (Dice 0.70), then burns north and inland, away from the coast |
| Mountain 2024 (CA)\* | GS 53%, GR 31%, NB 9% | 10 (3–102) | 8,379 | 13,040 [13,040–13,040] | 0.73 | 0.71 | 0/5 | Starts from the 4,200 ha perimeter, which inflates Dice; then about 1.6× too big |
| Borel 2024 (CA) | SH 36%, GR 22%, TU 22%, GS 15% | 13 (5–116) | 23,747 | 54,297 [48,052–64,032] | 0.46 | 0.48 | 5/5 | Three times too fast on day 1; close during the day-3 run (Dice 0.51); 2.3× by 116 h |
| Bridge 2024 (CA) | SH 31%, GS 29%, TU 28% | 15 (5–120) | 21,303 | 28,823 [28,723–43,418] | 0.56 | 0.58 | 5/5 | Runs on day 1 instead of day 3 (6,000 vs 1,200 ha at 30 h, Dice 0.09); right size after the real blowup |
| Basin 2024 (CA) | GS 37%, SH 19%, TU 19%, GR 18% | 7 (29–117) | 5,337 | 27,744 [27,742–27,810] | 0.45 | 0.31 | 5/5 | Best start in the set (Dice 0.81, 0.71), then keeps growing to 5× the observed area |
| York 2023 (CA, NV) | GR 66%, GS 33% | 4 (6–105) | 39,147 | 47,253 [47,248–47,287] | 0.50 | 0.65 | 5/5 | Far too slow in the first two days (9,400 vs 27,800 ha at 43 h), then catches up |
| Lower Sugarloaf 2025 (WA) | TU 48%, SH 14%, TL 10%, NB 10% | 6 (38–107) | 3,686 | 5,096 [5,096–5,096] | 0.51 | 0.52 | 0/5 | The closest on size throughout (0.7–2.3× observed) |
| Pearl Hill 2026 (WA) | GR 52%, GS 33%, NB 6% | 10 (20–86) | 3,280 | 1,312 [1,312–1,312] | 0.14 | 0.14 | 0/5 | Stops at cropland that LANDFIRE maps as non-burnable; the real fire ran east through it |

\* Mountain has no reported point of origin, so it starts from its first perimeter (2.8 h).

This table predates the [free/held split](#free-and-held-perimeters). `--set` now also prints
free-phase Dice, perimeter counts and held overshoot per fire. For this set (3 seeds, from the
stored diagnose runs), the split is in [validation N24](../validation.md#free-and-held-phases-n24).

Across the ten fires, the median per-fire Dice is 0.48 (range 0.14–0.73). Without suppression
the simulation usually overshoots: in 5 of 10 fires it ends more than 1.5× the observed area,
and in 7 of 10 at least one run reaches the grid edge, which makes its area a lower bound.
Three fires under-predict. Post runs at half the real rate. York's real early run was far
faster than the simulation under reanalysis wind. On Pearl Hill the fuel map can't carry fire
through the fields. Timing errors are as large as size errors: Bridge burns the right area two
days early, so its Dice is near zero until the real fire catches up. Ember seeds change the
outcome only for Post, Borel and Bridge, so most of the differences come from the inputs
(weather point, fuel map, ignition), not from chance.

`tests/drift_suite.py` pins whole-fire results (this replay on a cropped checked-in copy of
its data, plus procedural scenarios with fixed seeds) in `tests/data/drift_reference.json`,
and `tests/test_drift.py` fails with a diff if they move. After an intended change:
`uv run python tests/drift_suite.py --update`, with the reason in the commit.

### Where the error comes from

`simfire diagnose` replays every scored fire of a set (fires, LANDFIRE and weather from the
cache, like the replay) and splits each one's error into parts, per scored perimeter:

```bash
HTTPS_PROXY=http://127.0.0.1:9 uv run simfire diagnose --set fit --seeds 3 \
    --json ~/.cache/simfire/n22/fit.json --md ~/.cache/simfire/n22/fit.md
```

- **Direction:** the bearing from the ignition cell to the centroid of observed growth
  (the cells burned since the previous scored perimeter, or since ignition) against that of
  simulated growth, and the mean wind over the interval (speed-weighted direction it blew
  toward, mean 20-ft speed) from the replay's weather.
- **Rate:** simulated/observed area, cumulative and for the growth alone, and the growth's
  Dice before and after the best rotation of the simulated growth about the ignition cell
  (full circle, 5° steps). A big gain from rotation means the size is right and the direction
  wrong.
- **Timing:** the hour the simulation first covers each observed area, against the
  perimeter's hour.
- **Held:** intervals where the observed area grew less than 5% (the replay's
  [held rule](#free-and-held-perimeters)), how much the simulation grew in them, and how
  much of that lies beyond the observed area (overshoot after the real fire stopped, not a
  trailing run catching up). It also reports the free-phase Dice.
- **Fuel and ignition:** the share of the observed scar on LANDFIRE non-burnable cells
  (agriculture separately), the distance from the reported origin to the cell the replay
  ignited, and the size of the burnable region connected to it.

The masks come from the run's arrival times, so the replay's own scores are unchanged.
Medians over seeds; the JSON keeps every run. Like the held-out scores, a held-out
diagnosis is for the record: don't pick fixes from it. The definitions and thresholds are in
`python/simfire/diagnose.py`; the fit-set results are in [validation N22](../validation.md#where-the-error-comes-from-n22).
`--weather-model` and `--wind-model` (and `--wind-mesh`) take the replay's options, so a set
can be diagnosed under each weather source and wind model.

### Weather source: ERA5 or HRRR

`--weather-model` (`ReplayConfig.weather_model`) picks where the hourly weather comes from:

- `era5` (the default): the Open-Meteo archive, ERA5/ERA5-Land reanalysis blended with ECMWF
  IFS, a 9–25 km grid cell.
- `hrrr`: NOAA's High-Resolution Rapid Refresh (3 km, hourly) from Open-Meteo's Historical
  Forecast API, stitched from the first hours of each hourly run. No key. It covers the
  contiguous US from 2018-01-01 on.

```bash
uv run simfire replay --fire Post --year 2024 --state CA --weather-model hrrr --seeds 5
uv run simfire diagnose --set fit --weather-model hrrr --wind-model terrain
```

Both give the same six variables (temperature, RH, 10 m wind speed and direction, cloud
cover, precipitation), and both get the same ÷1.15 reduction to the 20-ft wind. Each model
has its own cache entries, so an HRRR fetch never replaces a cached ERA5 response. Weather
is never mixed between models: if HRRR lacks any hour of the request (before 2018, or outside
its domain), the fetch fails, names the hours, and suggests `era5`. `replay.run` refuses
weather from a model other than the config's. A fire directory's `weather.json` is ERA5;
`export-web --replay DIR --weather-model hrrr` fetches HRRR instead and says so. The viewer
export records the model in `replay.config.weather_model` and `replay.weather.source.model`.
Open-Meteo's CC BY 4.0 terms and attribution apply to both sources. HRRR itself is NOAA data
(see `NOTICE`). Whether HRRR improves skill is in [validation N23](../validation.md#weather-source-hrrr-n23).

### Satellite detections (NASA FIRMS)

Perimeters come once or twice a day. NASA FIRMS adds the VIIRS 375 m active fire
detections from three polar-orbiting satellites (Suomi NPP, NOAA-20, NOAA-21): the pixels
that held an active fire when a satellite passed. `simfire diagnose --firms` compares each
run with them. It is opt-in: without `--firms` nothing changes, and the replay's own scores
and the drift suite never read FIRMS.

**Key.** The FIRMS API needs a free MAP_KEY (request one at
<https://firms.modaps.eosdis.nasa.gov/api/map_key/>). Set it in the environment or in the
config file the LANDFIRE email uses; never put it in the repository:

```bash
export SIMFIRE_FIRMS_KEY=<MAP_KEY>
# or, in ~/.config/simfire/config.toml:
# firms_map_key = "<MAP_KEY>"
```

FIRMS puts the key in the URL path, so the client never prints a URL: errors, retries and
the `httpx` request log show `<MAP_KEY>` instead.

**Fetch once, then work offline.** `simfire firms` downloads every scored fire of a set
over its window (one day before discovery to 144 h after it) in its set frame, for all three
satellites, and caches one CSV per source, frame and UTC day under
`~/.cache/simfire/firms/`. It uses the standard (archived) product where FIRMS has it and
near-real-time data after that. `diagnose --firms` reads only that cache.

```bash
uv run simfire firms --set fit            # 6 requests a fire; --offline reads the cache
HTTPS_PROXY=http://127.0.0.1:9 uv run simfire diagnose --set fit --seeds 3 --firms \
    --json ~/.cache/simfire/n28/fit-era5.json --md ~/.cache/simfire/n28/fit-era5.md
```

**Filter.** Low-confidence detections are dropped (daytime pixels with sun glint or a weak
anomaly), and so are standard-product rows not typed "presumed vegetation fire". Every other
detection is kept, including those away from the fire's final perimeter (other fires, false
alarms, or a perimeter mapped too small). They are counted in the report, never masked.

**What it measures.** Each detection marks the 30 m cells inside its footprint (scan × track,
about 0.4–0.8 km) with its time, and a cell's earliest time is its observed first detection.
Against that map, per run:

- per overpass: Dice of the simulated burned area against the cumulative detected
  footprint, raw and clipped to the final perimeter;
- per overpass window (passes less than 3 h apart): the bearing of newly detected cells
  against that of the simulated growth, from the ignition cell, as for perimeters;
- timing: simulated arrival minus first detection per cell, median and IQR over the cells
  both reached, with the cells only one of them reached.

**Biases.** Read first detection as an upper bound on arrival at overpass resolution, not an
hourly arrival time:

- VIIRS passes come in two windows a day, near 01:30 and 13:30 local solar time, each with
  3–6 passes within about three hours. Nothing is seen in the 9–11 h between windows,
  including most of the afternoon burning period.
- Clouds and thick smoke hide the fire. A window without detections may mean the fire was
  out, hidden, or too cool to detect; FIRMS lists detections, not passes, so these can't be
  told apart.
- Grass fires that burn through between passes are never hot at a pass. On the fit fires the
  footprint covers 43–95% of the final perimeter, so the detected area is a lower bound and
  many cells have no detection time at all.
- A footprint lights up when fire fills part of it, so a 30 m cell can be "detected" up to a
  pixel (about 375 m) ahead of the fire. The raw footprint overshoots the burned area; the
  clipped Dice removes the overshoot outside the final perimeter.

The fit-set results and what they say are in [validation N28](../validation.md#satellite-detections-n28). The FIRMS
acknowledgment is in `NOTICE` and `ACKNOWLEDGMENTS.md`.

### Calibration knobs and `simfire refit`

`ReplayConfig` has a few global knobs, all opt-in. Their defaults are the untuned model, and
none is a CLI flag of `simfire replay`: they exist for calibration.

| Field | What it does |
|---|---|
| `wind_factor` | Multiplier on the 20-ft wind (and so on the midflame, crown-fire and spotting winds) |
| `ros_factor` | Multiplier on the surface spread rate per fuel group, e.g. `{"GR": 0.7, "SH": 1.4}`. Groups are Scott & Burgan's (`replay.FUEL_GROUPS`: GR, GS, SH, TU, TL, SB, with Anderson's 13 in their own family); groups left out keep 1. The engine applies it to the Rothermel rate, not inside it (`Simulation(ros_adjustment=...)`, by fuel model number). Everything downstream of the surface rate follows it: fireline intensity and flame length (so barrier breaching and ember spotting), whether a cell torches, the crown fraction burned and the torching rate. Only the active crown fire rate itself is not scaled. The viewer export refuses it |
| `ember_rate` | Embers per MW of fireline intensity per m of front (None: the engine's) |
| `rh_offset` | Percentage points added to relative humidity (a stand-in for a dead-moisture offset) |

`python -m simfire.calibrate` is the first round (N2: ember rate, wind, RH on all
perimeters). `simfire refit` is the second (N27). It fits on the fit set only, and
scores the free phase only (the perimeters before the observed fire was first held), so
overshoot after containment is never fitted:

```bash
HTTPS_PROXY=http://127.0.0.1:9 uv run simfire refit --workers 12   # all stages, cached data only
uv run simfire refit --stage fit      # just the searches and leave-one-fire-out
```

- **Objective:** mean over fit fires of the free-phase Dice (3 ember seeds by default).
  Rate (free-phase area ratio, geometric mean) and direction (growth-centroid bearing error
  over free intervals) are reported, not fitted.
- **Searched:** the weather source (`era5`, `hrrr`) as a condition; `wind_factor`; a
  spread multiplier for every fuel (`ros_all`); in the `group` model also one each for GR,
  GS, SH and timber (TU and TL together); and `ember_rate`. Coordinate search over the grids
  in `simfire.refit.GRID`, one value per knob for every fire.
- **Overfitting check:** leave one fire out. Each fit fire is scored with the knobs, weather
  and model chosen on the other five. Read that number, not the in-sample one.
- **Then:** `--stage diagnose` replays the fit set to 120 h untuned (ERA5, HRRR) and with
  the selected knobs, with the FIRMS comparison (direction per overpass window, timing,
  cells only the simulation reached; FIRMS is a diagnostic, not a target).
  `--stage holdout` scores the held-out set once, untuned against selected, for the record.

Output goes to `~/.cache/simfire/n27/` (`--out`): `report.md`, `report.json` and `runs/`,
one file per finished replay so an interrupted run resumes. Each file holds the replay's
full settings and the code version (a hash of the `simfire` sources and the compiled
engine), and its name is their hash, so a run made by other code or settings is never
reused. A later `--stage` refuses a `report.json` made with other options. The results are in [validation N27](../validation.md#calibration-n2-n27). No knob default has changed.

### Wind-uncertainty ensembles

The single largest per-fire error is wind direction ([N22, N28](../validation.md#where-the-error-comes-from-n22)): the weather source's
wind can run 40–145° off the way the fire actually grew. An ensemble turns that uncertainty
into a burn probability instead of one confident, wrong footprint. It is opt-in; without
`--ensemble` a replay is exactly what it was.

```bash
uv run simfire replay --fire Post --ensemble 32                    # spread from the fit set
uv run simfire replay --fire Post --ensemble 32 --wind-from-sd 45 --wind-speed-sigma 0.35
uv run simfire replay --fire Post --ensemble 32 --out-dir out/post-ens   # GeoTIFFs too
uv run simfire replay --set fit --ensemble 32 --json out/fit-ens.json   # a table per set
```

The plain replay runs first (with `--seed`), then N members. Member `k` adds an offset to
every hour's wind direction and multiplies every hour's speed by a factor, and uses the
ember seed `--seed + k`:

- **Direction:** offset `N(0, --wind-from-sd)` degrees.
- **Speed:** factor `exp(N(0, --wind-speed-sigma))`, a lognormal with median 1.
- **In time:** by default each member's offset and factor are **constant over the run**.
  The errors this is meant to cover are persistent: on Kartar the reanalysis wind blew the
  wrong way for the whole first day, not for an hour. A fast-varying error would average
  out over a burning period and hardly spread the outcomes. `--wind-corr-hours H` makes them
  an AR(1) series instead (lag-1 correlation `exp(-1/H)`), for a slowly drifting error.
- **Reproducible:** draws come from `(--seed, k)`, so a run of 64 members contains the run
  of 32, and a zero spread gives an ensemble of ember seeds only. Members resume the plain
  run's fuel spin-up, which is exact, since wind doesn't reach the moisture model.

The defaults of `--wind-from-sd` (45°) and `--wind-speed-sigma` (0.35) were chosen on the
fit set (`simfire ensemble-fit`, below). Nothing else, including the weather source, changes.

**How much to trust it.** On the fit and held-out sets the ensemble beats the single run
as a probability forecast (positive Brier skill on every held-out fire, higher AUC). Above
about 0.2 it is overconfident, though: cells it gives 0.9 or more burn less than half the
time. And a plain Gaussian blur of the single run's footprint scores clearly better on
both Brier skill and AUC (held-out Brier skill +0.27 to +0.28 against the ensemble's +0.16),
with no extra runs. Treat the burn probability as a spread of plausible footprints under wind error, not
a calibrated forecast. The numbers are in [validation N25](../validation.md#wind-uncertainty-ensembles-n25).

**What it prints.** Per scored perimeter: the plain run's Dice, the Dice of the `p ≥ 0.5`
footprint and the members' Dice. Then one line of scores for the free phase (the default
for every score here; N24) and one for all perimeters, and the free-phase reliability
table. `--out-dir` writes the burn probability and arrival-time percentiles at the last
scored perimeter with the same writers as `simfire run --ensemble` (`burn_probability.tif`,
`arrival_p10/p50/p90.tif`, P50/P90 perimeters, `ensemble.json`).

**The scoring domain.** Every probabilistic score is over the **burnable cells of the
simulation grid** (a fuel model with any fuel load; urban, water, agriculture, barren and
snow are out), **minus the cells the run started from** (the ignition cell, or the whole
seed perimeter of a perimeter start, which every run and the observation share). An
unburnable cell can't burn in any run, so it would add the same error to every forecast or
a free correct negative; leaving them out keeps them from moving the skill. The domain
depends only on the landscape and the fire, never on the weather or a run. Each free-phase
perimeter's cells are pooled as separate forecasts ("burned by this perimeter's time").
Dice, by contrast, is over the whole grid exactly as the replay's Dice, so the two Dice
numbers compare directly with the rest of this guide.

**What the scores mean.**

| Score | Reads as | Good |
|---|---|---|
| Brier score | Mean of (p − burned)² over the domain. For the plain run (p = 0 or 1) it is the share of cells it gets wrong | lower; 0 is perfect |
| Brier skill | 1 − Brier(ensemble) / Brier(plain run). The share of the plain run's squared error the ensemble removes | > 0 beats the plain run; 1 is perfect; < 0 is worse |
| AUC | The chance a cell that burned got a higher probability than one that didn't (ties half). A plain run's AUC is (hit rate + correct-rejection rate) / 2 | 0.5 is no skill, 1 a perfect ranking; ignores calibration |
| Dice of p ≥ 0.5 | The "more likely than not" footprint scored like a single run | compare with the plain run's Dice |

Brier skill against a 0/1 run rewards hedging: wherever the plain run is wrong, any
probability short of certainty is less wrong. So a positive skill alone says the ensemble
is less overconfident, not that it is sharper. Read it with the reliability table and AUC:
a useful ensemble is reliable *and* separates burned from unburned cells (AUC well above the
plain run's).

**Reading a reliability table.** Cells are binned by forecast probability (`0` on its own,
then (0, 0.1], (0.1, 0.2], …, (0.9, 1]). Each row gives how many cells fell in the bin, their
mean forecast, and the share of them that actually burned. In a reliable forecast the last
two columns match: of the cells given about 30%, about 30% burned.

- Observed **below** the forecast in the high bins: overconfident (it burns where the fire
  didn't go). More spread, or a rate bias, is the usual cause.
- Observed **above** the forecast in the low bins, especially in `0`: the fire burned where
  no member went. Spread too small, or a miss the perturbation can't reach (a 140° wind
  error with a 30° sd, a wrong ignition, an under-predicted rate).
- Few cells in the middle bins: the ensemble is nearly deterministic.

The `0` bin is most of the domain and almost never burns, so it dominates the cell counts;
judge calibration on the other rows.

**Choosing the spread: `simfire ensemble-fit`.** On the fit set only, for ERA5 and HRRR
weather, it runs a grid of direction sds (0, 15, 30, 45°) and speed log-sds (0, 0.2,
0.35), `--members` each (32 by default; the N25 study used 24), free phase only, and picks the (weather, spread) with the best mean
Brier skill against the plain ERA5 replay (the current default output). It reports
leave-one-fire-out as `simfire refit` does, a size check (N against 2N members on one fire),
AR(1) perturbations at the chosen spread as a sensitivity check, and the held-out set once
for the record:

```bash
HTTPS_PROXY=http://127.0.0.1:9 uv run simfire ensemble-fit --workers 6   # cached data only
```

Output goes to `~/.cache/simfire/n25/` (`report.md`, `report.json`, `runs/`: one compressed
file per run holding its burned masks, named by the hash of the code version and its full
settings). `report.json` also records, per stage, the code version and the git commit with a
dirty flag (`refit.git_state()`; `simfire refit` records the same). Any change to a `simfire`
source gives a new code version, so runs are then recomputed. The key doesn't cover the
cached input data: after re-fetching fires, LANDFIRE or weather, clear `runs/`. The results
are in [validation N25](../validation.md#wind-uncertainty-ensembles-n25).

## Documented suppression lines (BurnMD)

For 2018–2021 fires in MITRE's BurnMD (read from a local extract, see
`simfire.data.burnmd`), a replay can apply the dozer, hand, retardant and foam lines crews
mapped, as engine treatments:

```bash
uv run simfire replay --burnmd Nevada/2020/Poodle --perimeters burnmd --mitigations mapped --seeds 5
```

- `--burnmd STATE/YEAR/NAME` picks the incident. `--perimeters burnmd` scores against
  BurnMD's perimeters (before 2021 WFIGS has at most the final one, the perimeter the lines
  are most likely to trace), with the discovery time and origin taken
  from the incident's IRWIN record. `--perimeters wfigs` (the default) uses WFIGS.
- `--mitigations mapped` applies each line when the simulation clock reaches its mapped
  time (`LineDateTi`), never earlier. Cells the simulated fire already burned are left
  alone. Line widths are the engine's global ones (`SimConfig` in
  `crates/simfire-core/src/engine.rs`), not the line's. Kinds follow
  `burnmd.TREATMENT_KIND`; burnouts, contained edges and roads are left out and counted.
  Lines with a date but no time of day (all of 2018–2019, stored as midnight) are left
  out too: applied at midnight UTC they could go in up to a day early.
- `--mitigations estimated` uses MITRE's back-calculated per-vertex build times instead.
  These are estimates, not observations, and most are cut off, so use it only as a
  labelled sensitivity run.
- BurnMD times are UTC: its perimeter times match WFIGS's to the second.

Default is off; without `--mitigations` the replay is unchanged. In Python:
`replay.run(..., treatments=burnmd.schedule(fire)[0])`, and `result.treatments` reports
per line how many of its cells were already burned when it went in.

Beware the leakage: completed lines are mapped late and often trace the final perimeter,
so a line can only stop a simulation that is not already past it, and any skill it adds
after the real fire stopped mostly measures the line's position, not the model. On Poodle
2020 every line was mapped 70 h or more after discovery, when the untreated simulation had
already burned 99.6% of the line cells, so skill was identical with and without lines
(details: [validation N20](../validation.md#burnmd-n20)). That table's 120 h row,
which carries the last perimeter forward, came from a one-off script, not from this
command, which scores only BurnMD's own perimeters.
