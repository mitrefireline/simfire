# Roadmap

_Part of the [SimFire v3 docs](../README.md#documentation). Open work and ideas, roughly in
priority order within each section. Item IDs (N5, N30...) match [design.md](design.md#4-work-items)
and the code comments. What has been tried and what it showed is in
[validation.md](validation.md); read it before starting anything on fire realism._

## Fire realism

The current bottleneck is not the engine's speed or its equations but evidence that simulated
fires match real ones ([validation.md](validation.md)). The largest errors are wind direction
at the fire, ignition placement and the missing suppression.

- **N30: containment model.** Stop or slow simulated growth where crews held the real fire, so
  held-phase scores measure something. Inputs must exist at simulation time only: e.g. a hold
  probability by fuel group, time of day, fire age and distance to roads or ridges, fitted on
  the fit set's free/held split (N24). Never the observed final perimeter or any perimeter
  later than the simulation clock. Score with N24's split, so a model that only trims held
  overshoot can't hide a worse free-phase prediction. Risky: the obvious designs (stop at the
  final scar, or when the observed area stops growing) read future perimeters and would fit
  the answer.
- **More fit fires.** Six fit fires are too few: every calibration so far (N2, N27) and the
  ignition-region rule (N29) rested on one or two fires. Several fit fires per fuel group are
  needed before a fuel multiplier can be fitted, and more fires with moved ignitions before the
  region rule could become the default. Open question: is a CONUS-only set of 6–10 fires enough
  for a first public skill number, or should it reach 15–20 fires before results are quoted?
- **Better wind input.** Direction is the largest free-burning error on 3–4 of 6 fit fires, and
  neither ERA5 nor HRRR at one point fixes it. Untested: a gridded HRRR field (NOAA's GRIB2
  archive on AWS) through the terrain solver as a multi-point initialization; station winds
  (RAWS via Synoptic, which needs an API token); per-fire wind error statistics to set ensemble
  spread instead of a fixed sd (N25).
- **N26: cured cropland as fuel.** LANDFIRE maps farmland as non-burnable, but dryland wheat
  burns in July–August (Pearl Hill). Not supported by the fit set (non-burnable is 2–9% of each
  fit scar, agriculture ≤ 1%), so it needs fit fires that burn through cropland first.
- **Valley 2020 on BurnMD perimeters.** Scoring this held-out fire (without lines) on BurnMD's
  8 perimeters would turn a final-only fire into a scored one, score-only, with nothing chosen
  from it (N20).
- **Satellite detections.** FIRMS in the viewer; masking other fires in the frame; telling
  cloud-hidden passes from no growth (needs the overpass schedule or a cloud mask); GOES
  (2 km, from 2022) to fill the 8–11 h gaps between VIIRS windows (N28).
- **N24 follow-up:** a minimum interval length or growth rate per hour in the held rule, so a
  redrawn perimeter doesn't end the free phase (this would change N22's held counts).

## Engine

- **N4f: Nelson (2000) dead fuel moisture,** clean-room from the paper. The reference
  implementation is GPL-2.0 and must not be consulted. Acceptance: matches the published curves.
- **Known gaps:** foliar moisture is one value per weather period; procedural terrain is
  single-threaded; the moisture model measures aspect from grid north rather than true north;
  rain wets every cell alike (no canopy interception); wind rotation uses the grid-centre
  convergence only (not per cell); torching-tree species, DBH and count are landscape-wide,
  not from LANDFIRE EVT.
- **Terrain wind:** a parallel preconditioner (512² on 30 m cells takes about 8 s per solve);
  per-cell roughness; diurnal and stability terms; wasm and viewer support.
- **Cross-platform determinism:** results differ across platforms in the last bit because the
  engine calls the system `libm` ([validation.md](validation.md#cross-platform-results)).
  Switching the transcendental calls to the pure-Rust `libm` crate would make runs bit-identical
  everywhere, at some speed cost and with a drift-suite re-baseline.
- **Post-frontal combustion and a smoke source term** (BURNUP or Albini residence time; checked
  against FOFEM or BURNUP).
- **Values at risk:** building footprints (Microsoft or Overture) and a structure ignition
  probability from flame length, ember density and separation (PHOENIX and ELMFIRE style),
  checked against CAL FIRE DINS points.
- **Pluggable spread models** (a `SpreadModel` trait behind the MTT solver) for the Canadian FBP
  and Australian models, with Cell2Fire and Prometheus as oracles; Pyretechnics as a second
  parity oracle for US models.
- **Stochastic weather and ignitions** (FSim style: ERC-conditioned synthetic seasons, an
  ignition density layer from FPA-FOD), for annual burn probability and RL episode diversity.
- **Differentiable spread:** arrival times are differentiable almost everywhere with respect to
  spread rates (backtrack the solver's predecessor tree), which would allow gradient-based
  calibration and a smooth counterpart of the min-cut line planner.

## Reinforcement learning

- **N5: generalization.** Train across tracks and map sizes, then real-terrain bundles and
  historical weather. Acceptance: normalized score ≥ 0.9 on all three benchmark tracks from
  `simfire rl-bench`. The pooled policy meets that on point estimates but not on the CI lower
  bounds (crews 0.72), and it matches its direct-attack teacher rather than beating it.
- Weather that changes within an episode; partial observability (agents see only detected fire,
  e.g. at IR flight or VIIRS times); multi-agent training (MAPPO).
- SimHarness features not yet ported ([migration guide](guide/migrating.md#not-ported-and-the-nearest-equivalent)):
  episodes on real landscapes, mixed local/global and per-agent rewards, per-fuel production-rate
  tables (NWCG), aircraft.
- Ideas: event-time decisions (act every 15–60 sim-min or at triggers) instead of fixed ticks;
  parametric line actions (anchor plus waypoints, built at production rate, overrun-able);
  resource dispatch as a hierarchical policy; pre-season fuel treatment as a one-step
  combinatorial problem; expected-arrival and small-ensemble uncertainty channels; a
  firefighter exposure penalty (line built where flame length > 2.4 m); potential-based shaping
  on expected arrival at assets, with the unshaped metric always reported; more baselines
  (anchor-and-flank heuristic, DPV-greedy, MPC/CEM over engine clones); curriculum from flat 64²
  to real fires; domain randomization over ember rate and moisture; credit assignment by
  counterfactual replay with engine clones; a versioned benchmark with tracks for initial
  attack, extended attack and pre-season treatment, including BurnMD scenarios for continuity
  with the v2 paper; comparing learned line placements with real dozer lines.

## Hardware and scaling

| | Status |
|---|---|
| macOS, Apple Silicon | Development platform: the full gate, the viewer and all training runs |
| Linux x86_64 and Linux arm64 | Rust tests run in Docker (glibc 2.41); results match macOS to `libm` rounding ([validation.md](validation.md#cross-platform-results)) |
| CI | GitHub Actions on `ubuntu-latest` and `macos-latest`: fmt, clippy on core and wasm, the Rust tests, ruff, the pytest suite (Python 3.11 and 3.13) and the wasm build. The local gate adds clippy on the bindings and the opt-in web smoke test |
| Windows | Untested |
| CUDA training | Untested. `pick_device` (`python/simfire/rl/ppo.py`) prefers MPS, then CUDA, then CPU, so CUDA should be picked up, but no run has used it |
| Multi-GPU | Not supported |

How it scales today:

- **Engine:** one simulation's spread runs on one thread (the event loop is sequential). The
  `parallel` Cargo feature (rayon, on by default in the Python build, off in wasm) parallelizes
  per-cell setup (fuel beds and spread tables) and the terrain wind solver's matrix products.
- **Python bindings** release the GIL during solver calls (`advance`, terrain generation and
  terrain wind), so separate simulations can run on separate Python threads.
- **PPO** (`simfire rl-train`) steps its environments one by one in a single Python process,
  then runs the network on one device. Training is bound by the network passes (about 650
  steps/s on an M4 Pro), not the engine.
- **Checkpoints** load with `map_location="cpu"`, so a checkpoint trained on any device loads
  anywhere.
- **Replay studies** (`simfire refit`, `simfire ensemble-fit`) parallelize across worker
  processes.

Plan:

1. A batched or multi-process vector environment (Gymnasium `AsyncVectorEnv`, or a Rust
   `VectorEnv` that steps many tasks across threads with the GIL released and returns one NumPy
   batch).
2. Multi-GPU training with PyTorch DDP or a trainer library (e.g. PufferLib or TorchRL) rather
   than more custom code; CUDA runs on Linux in CI or on a cloud box to validate the CUDA path.
3. Mixed precision (AMP) for the network passes.
4. A Windows build in CI (maturin produces Windows wheels; untried).

## Viewer and product

- **N21: `simfire serve`** (on hold until other features land): a local viewer with a "new
  map" form (draw a box) that fetches LANDFIRE with the operator's configured email and exports
  a bundle. Public hosting can't fetch for visitors, because LFPS needs a contact email per
  request; the alternative is pre-tiled bundles on object storage.
- **Basemap** (MapLibre with satellite and topo tiles under the simulation; the bundle's corner
  coordinates already geolocate the grid).
- **Browser burn-probability ensembles** in wasm workers, with P10/P50/P90 arrival contours (a
  "cone of uncertainty"). The Python ensembles exist (N16).
- **Policy playback:** export a trained policy to ONNX and run it in the viewer.
- **Jupyter widget** embedding the viewer (`sim.show()`), and video export (`sim.export("run.mp4")`).
- **Incident-commander game mode:** a budget of crews and aircraft with real production rates,
  travel times from roads, shift limits and a timer, scored on structures saved and cost, with
  the min-cut planner or an RL policy as an optional advisor; shareable seeds and daily
  challenges.
- **"Explain this run":** per-cell provenance (surface, crown run or spot from which cell) and
  major-path tracing back to the ignition, with optional LLM narration over that provenance.
- **Prescribed-fire planner:** ignition patterns, prescription windows (hours when flame length
  < 1.2 m and no spotting outside the unit), holding-line risk.
- **`simfire dataset`:** generate labelled (landscape, weather, arrival-time) tensors with exact
  provenance as training data for ML emulators, and a learned surrogate for batched GPU
  ensembles.
- **Live incident mode (research toy):** current WFIGS incidents plus the HRRR forecast,
  projected 24–48 h with ensemble bands, watermarked as non-operational.
- **Home and neighborhood what-ifs** at 1–5 m (fuels classified from NAIP imagery, building
  footprints, painted defensible space). This would be advice to property owners: ship it only
  as educational, show uncertainty prominently, point to official assessments, never imply an
  official or insurance-grade rating, and let users correct imagery-guessed fuels. Needs
  structure ignition first.
- **Community and WUI view:** burn-probability ensembles around a town, parcels and roads ranked
  by exposure, evacuation clocks ("fire reaches this road in P10/P50/P90 of X hours").
- **Visualization:** day/night lighting tied to the moisture clock; smoke (particles with plume
  rise, a 2D advection grid, a Gaussian plume for a rough PM2.5 estimate; real smoke forecasting
  is out of scope); canopy as instanced trees or 3DEP LiDAR points on the 3D view; animated
  crews, dozers and aircraft along the lines they build; time-lapse export; spotting heatmap and
  isochrone layers; several observed perimeters at once in replay mode.
- **Historical resources:** ICS-209 daily resource counts and ADS-B aircraft tracks (check
  licensing) replayed beside the simulation.
- **Education:** guided labs on slope vs wind, moisture of extinction, crowning thresholds and
  spotting using the parity-tested equations; side-by-side panes with one slider changed.
- **Accessibility and touch:** colorblind-safe palettes, keyboard-only line drawing, tablet
  layout.

## Housekeeping

- **NASA FIRMS credit:** `NOTICE` and `ACKNOWLEDGMENTS.md` carry the Suomi NPP product's DOI
  (VIIRS/NPP Active Fires 6-Min L2 Swath 375m V002, `10.5067/VIIRS/VNP14IMG.002`) and link
  NASA's LANCE citation and disclaimer page. Still to add: the DOIs of the NOAA-20 and NOAA-21
  VIIRS 375 m products, once confirmed from NASA's or the data catalog's own pages.
- **Study tooling follow-ups (minor):** the `simfire refit` spin-up fingerprint leaves out canopy
  cover and the weather values (it checks model, span and count only); the `refit` and
  `ensemble-fit` run keys leave out the cached input data (LANDFIRE, weather, perimeters), so
  clear `runs/` by hand after a re-fetch; later `refit` stages only warn on a code change.
  `ensemble-fit` runs can't be reused across code versions, because the engine binary isn't
  byte-reproducible.

## Comparators

The landscape v3 sits in (surveyed in December 2026 by an AI research agent (Claude), then
edited; items marked "unverified" were seen only as
abstracts). Two things set v3 apart: case-level parity with BehavePlus, and deterministic,
cloneable state that steps in microseconds, with Python RL bindings and a wasm target.

| Tool | Core method | What it has that SimFire lacks | Where SimFire is ahead |
|---|---|---|---|
| FARSITE / FlamMap / MTT (USFS) | Huygens wavelets; MTT | Nelson moisture conditioning; WindNinja gridded winds; post-frontal combustion; major-path outputs ([firelab](https://firelab.org/node/1215)) | Open source, scriptable, deterministic clones, weather that changes inside MTT (FlamMap's holds it constant, [NWS TA](https://www.weather.gov/media/wrh/online_publications/TAs/TA1006.pdf)) |
| FSPro / FSim (USFS) | MTT plus stochastic weather, Monte Carlo | Synthetic weather years; ignition model; statistical containment; national burn probability ([FSim](https://research.fs.usda.gov/firelab/projects/fsim)) | Hourly physics and spotting per fire; interactive |
| ELMFIRE | Eulerian level set | Stochastic ember transport; WUI building ignition; suppression module; operational forecasts ([docs](https://rallypointone.github.io/Elmfire.jl/dev/)) | Exact MTT arrival with no level-set diffusion; parity tests; RL bindings |
| Pyretechnics | Python/Cython ELMFIRE/GridFire equations | Space-time cube weather inputs ([docs](https://pyregence.github.io/pyretechnics)) | Speed, parity CSVs, determinism; a good second oracle |
| Prometheus (Canada) | Wavelets plus FBP | FBP fuel types, FWI ([NRCan](https://natural-resources.canada.ca/forest-forestry/wildland-fires/canada-fire-behaviour-prediction-system)) | Spotting, suppression, directional crown fire |
| Cell2Fire | Cell-based, parallel | Firebreak optimization with Downstream Protection Value ([arXiv 1905.09317](https://arxiv.org/pdf/1905.09317)) | Physics fidelity, interactivity |
| Spark (CSIRO) | GPU level set | Pluggable rate-of-spread functions; Australian models ([Spark](https://research.csiro.au/spark/about)) | Open licence; validated US fuel models |
| PHOENIX RapidFire (AU) | Huygens plus empirical | House-loss probability; suppression per cell ([AFAC](https://www.afac.com.au/fire-prediction-simulators)) | Open; built for RL |
| ForeFire | Front tracking | Coupling with the MesoNH atmosphere model ([JOSS](https://www.theoj.org/joss-papers/joss.08680/10.21105.joss.08680.pdf)) | Speed; parity |
| WRF-SFIRE | Level set coupled to WRF | Fire-atmosphere feedback; smoke; assimilation of moisture and detections ([arXiv 1309.0159](https://arxiv.org/pdf/1309.0159)) | Orders of magnitude faster; usable for RL |
| QUIC-Fire / FIRETEC | Fast 3D wind plus CA; full CFD | 3D fuels; fire-induced winds; prescribed-fire patterns ([OSTI](https://www.osti.gov/biblio/1581577)) | Landscape scale, speed |
| Technosylva | Commercial ensembles | Huge ensembles; consequence analysis | Open, transparent, reproducible |
| ML emulators | CNN, ConvLSTM, diffusion | Millisecond probabilistic rollouts; learning from VIIRS ([WildfireSpreadTS](https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf)) | Better used as a training-data generator for them |
| RL work | Mostly toy cellular automata | MITRE SimHarness and BurnMD ([fireline.mitre.org](https://fireline.mitre.org/)); DQN firebreaks ([arXiv 2404.08523](https://arxiv.org/abs/2404.08523v1)); helitack RL ([arXiv 2601.14238](https://arxiv.org/html/2601.14238v1)); replayable MARL credit (unverified, [arXiv 2611.31499](https://arxiv.org/pdf/2611.31499)) | Real physics and real landscapes |
