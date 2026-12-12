# Acknowledgments
_Updated 2026-12-12. The legal notices are in [NOTICE](NOTICE) and [LICENSE](LICENSE)._

SimFire v3 stands on other people's work. This page thanks them, and it is also the place to
check before citing a result from this repository.

## The original SimFire

SimFire was created at [The MITRE Corporation](https://www.mitre.org/) as part of the
[MITRE Fireline](https://github.com/mitrefireline) project and released as open source under
Apache-2.0 (Public Release Case Number 22-3261). v3 is an independent fork and rewrite. Its
goals came from MITRE's work: a fast wildfire simulator built for reinforcement learning, with
real-world terrain and fuels and a companion training harness
([SimHarness](https://github.com/mitrefireline/simharness)). This fork is not affiliated with
or endorsed by MITRE.

Thank you to the original SimFire authors and contributors:

- Michael Doyle ([@doyled-it](https://github.com/doyled-it))
- Michael Threet ([@michaelthreet](https://github.com/michaelthreet))
- Marissa Dotter ([@mdotter-mitre](https://github.com/mdotter-mitre))
- Chris Kempis ([@chris-kempis](https://github.com/chris-kempis))
- Alex Tapley ([@atapley](https://github.com/atapley))
- Tim Welsh
- Dhanuj Gandikota
- Lauren Schambach
- Aidan Fennelly ([@afennelly-mitre](https://github.com/afennelly-mitre))

The names come from the original `CITATION.cff`, `pyproject.toml` and git history. If you
contributed to the original SimFire and are missing here, or want your entry changed, please
open an issue.

v3 keeps v2's Python interface alive in `simfire.compat.v2` (`python/simfire/compat/v2.py`),
which ports v2's `FireSimulation` and `Config` API, enum values and attribute bounds so that
v2 scripts can run on the new engine, along with the terrain and lat/long-box attributes
that SimHarness reads
([migration guide](docs/guide/migrating.md)). Its tests run v2's own example configs.

If you use this code in a deployment or embed it in another project, MITRE asks that you email
opensource@mitre.org. Please also cite the original SimFire (see [CITATION.cff](CITATION.cff)).

## Fire science

The engine reimplements decades of public fire research by the USDA Forest Service and others.
The surface fire, crown fire and spotting code is a port of the USDA Forest Service Missoula
Fire Sciences Laboratory's [`behave`](https://github.com/firelab/behave) library, the
public-domain engine of BehavePlus, and is tested against it case by case. Thank you to its
authors and maintainers.

The terrain wind solver (`crates/simfire-core/src/wind.rs`, opt-in) is a port of the
conservation-of-mass solver in the Missoula Fire Sciences Laboratory's
[WindNinja](https://github.com/firelab/windninja) (public domain under 17 U.S.C. 105, outside
contributions BSD-3-Clause), and is tested against WindNinja's own output
(`tools/windninja_oracle/`). Thank you to Jason Forthofer, Kyle Shannon, Bret Butler, Natalie
Wagenbrenner and the WindNinja contributors.

The source files cite the exact equations they implement. The main works are:

- **Surface fire:**
  - Rothermel, R. C. (1972). *A mathematical model for predicting fire spread in wildland
    fuels.* USDA Forest Service Research Paper INT-115.
  - Albini, F. A. (1976). *Estimating wildfire behavior and effects.* USDA Forest Service
    General Technical Report INT-30.
  - Andrews, P. L. (2018). *The Rothermel surface fire spread model and associated developments:
    a comprehensive explanation.* USDA Forest Service General Technical Report RMRS-GTR-371.
- **Fuel models:**
  - Anderson, H. E. (1982). *Aids to determining fuel models for estimating fire behavior.* USDA
    Forest Service General Technical Report INT-122.
  - Scott, J. H., and Burgan, R. E. (2005). *Standard fire behavior fuel models: a comprehensive
    set for use with Rothermel's surface fire spread model.* USDA Forest Service General
    Technical Report RMRS-GTR-153.
- **Crown fire:**
  - Van Wagner, C. E. (1977). Conditions for the start and spread of crown fire. *Canadian
    Journal of Forest Research* 7(1): 23–34.
  - Rothermel, R. C. (1991). *Predicting behavior and size of crown fires in the Northern Rocky
    Mountains.* USDA Forest Service Research Paper INT-438.
  - Scott, J. H., and Reinhardt, E. D. (2001). *Assessing crown fire potential by linking models
    of surface and crown fire behavior.* USDA Forest Service Research Paper RMRS-RP-29.
  - Thomas, P. H. (1963). The size of flames from natural fires. *Ninth Symposium
    (International) on Combustion.*
- **Spotting:**
  - Albini, F. A. (1979). *Spot fire distance from burning trees: a predictive model.* USDA
    Forest Service General Technical Report INT-56.
  - Albini, F. A. (1983). *Potential spotting distance from wind-driven surface fires.* USDA
    Forest Service Research Paper INT-309.
  - Schroeder, M. J. (1969). *Ignition probability.*
- **Spread and fire shape:**
  - Finney, M. A. (2002). Fire growth using minimum travel time methods. *Canadian Journal of
    Forest Research* 32(8): 1420–1424.
  - Alexander, M. E. (1985), as used by FARSITE (Finney) for point-source fire acceleration;
    see `crates/simfire-core/src/engine.rs`.
- **Barriers:**
  - Wilson, A. A. G. (1988). Width of firebreak that is necessary to stop grass fires: some field
    experiments. *Canadian Journal of Forest Research* 18(6): 682–687.
- **Dead fuel moisture:**
  - Simard, A. J. (1968). *The moisture content of forest fuels.* Forest Fire Research Institute
    Information Report FF-X-14.
  - Bradshaw, L. S., Deeming, J. E., Burgan, R. E., and Cohen, J. D. (1983). *The 1978 National
    Fire-Danger Rating System: technical documentation.* USDA Forest Service General Technical
    Report INT-169.
  - Byram, G. M. (1963). An analysis of the drying process in forest fuel material.
- **Wind:**
  - Lawson, B. D., and Armitage, O. B. (2008). *Weather guide for the Canadian Forest Fire
    Danger Rating System.* Natural Resources Canada.
  - Forthofer, J. M., Butler, B. W., and Wagenbrenner, N. S. (2014). A comparison of three
    approaches for simulating fine-scale surface winds in support of wildland fire management.
    Part I. Model formulation and comparison against measurements. *International Journal of
    Wildland Fire* 23(7): 969–981.
  - Van Ulden, A. P., and Holtslag, A. A. M. (1985). Estimation of atmospheric boundary layer
    parameters for diffusion applications. *Journal of Climate and Applied Meteorology* 24:
    1196–1207 (the boundary-layer height and stability function WindNinja uses).

## Reinforcement learning

- Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Schulman, J., et al. (2016). High-dimensional continuous control using generalized advantage
  estimation. *ICLR*.
- Ross, S., Gordon, G., and Bagnell, D. (2011). A reduction of imitation learning and structured
  prediction to no-regret online learning (DAgger). *AISTATS*.
- Espeholt, L., et al. (2018). IMPALA. *ICML*.
- He, K., et al. (2016). Identity mappings in deep residual networks. *ECCV*.
- Liu, R., et al. (2018). An intriguing failing of convolutional neural networks and the
  CoordConv solution. *NeurIPS*.
- Andrychowicz, M., et al. (2021). What matters in on-policy reinforcement learning? *ICLR*.
- Agarwal, R., et al. (2021). Deep reinforcement learning at the edge of the statistical
  precipice. *NeurIPS*.

## Data

- **Fuels, canopy and terrain:** [LANDFIRE](https://landfire.gov/), a program of the U.S.
  Department of the Interior and the U.S. Department of Agriculture Forest Service.
- **Fire perimeters:** National Interagency Fire Center (NIFC), Wildland Fire Interagency
  Geospatial Services (WFIGS).
- **Fires with suppression lines (optional reader):** BurnMD, the Burn Mitigation Dataset by
  The MITRE Corporation ([mitrefireline/burnmd](https://github.com/mitrefireline/burnmd),
  Apache-2.0, © 2023 MITRE, Public Release Case Number 23-0837), built from NIFC's 2018–2021
  operational incident data. `python/simfire/data/burnmd.py` reads a local copy; none of the
  data is in this repository. Please cite Dotter, M., Schambach, L., Smith, S. and Welsh, T.
  (2023). *BurnMD: A Fire Projection and Mitigation Modeling Dataset.* Tackling Climate Change
  with Machine Learning workshop at ICLR 2023.
- **Historical weather:** [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), built on Copernicus ERA5 and
  ECMWF IFS (the archive API, the default). The ERA5-derived weather in `tests/data/` and
  `web/gallery/` contains modified Copernicus Climate Change Service information 2026.
  Open-Meteo's free API is for non-commercial use. The optional HRRR weather model
  (`--weather-model hrrr`) is NOAA NCEP's High-Resolution Rapid Refresh (3 km), a U.S.
  Government work ([NOAA disclaimer](https://www.weather.gov/disclaimer)), served through
  Open-Meteo's Historical Forecast API under the same CC BY 4.0 terms.
- **Satellite active fire detections (optional, `simfire firms`, `simfire diagnose --firms`):**
  Data from NASA's [Fire Information for Resource Management System (FIRMS)](https://firms.modaps.eosdis.nasa.gov/),
  part of NASA's Earth Science Data and Information System (ESDIS). The products used are the
  VIIRS 375 m active fire standard-processing sources `VIIRS_SNPP_SP`, `VIIRS_NOAA20_SP` and
  `VIIRS_NOAA21_SP` (Suomi NPP, NOAA-20 and NOAA-21); the client can also request the matching
  near-real-time (`_NRT`) sources. The detection algorithm is described in Schroeder, W.,
  Oliva, P., Giglio, L. and Csiszar, I. A. (2014). *The New VIIRS 375 m active fire detection
  data product: Algorithm description and initial assessment.* Remote Sensing of Environment
  143: 85–96, doi:10.1016/j.rse.2013.12.008. The Suomi NPP product is VIIRS/NPP Active Fires
  6-Min L2 Swath 375m V002,
  [doi:10.5067/VIIRS/VNP14IMG.002](https://doi.org/10.5067/VIIRS/VNP14IMG.002). NASA data are
  openly shared without restriction. NASA's LANCE page gives the
  [citation, acknowledgements](https://earthdata.nasa.gov/earth-observation-data/near-real-time/citation)
  and [disclaimer](https://earthdata.nasa.gov/earth-observation-data/near-real-time/citation#ed-lance-disclaimer)
  for the near-real-time data. The client
  (`python/simfire/data/firms.py`) caches detections locally; the repository holds only a
  small recorded test fixture (`tests/data/firms_apple_acres_2025/`).

## Open-source software

SimFire v3 is built with Rust, [rayon](https://github.com/rayon-rs/rayon),
[PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/), NumPy, SciPy,
[rasterio](https://rasterio.readthedocs.io/)/GDAL, pyproj, httpx, pyshp, Matplotlib, Pillow,
Gymnasium, PettingZoo, PyTorch and TensorBoard. Their licenses are listed in each package's
metadata (`Cargo.lock`, `uv.lock`).
