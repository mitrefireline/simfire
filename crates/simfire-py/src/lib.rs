//! Native module `simfire._core`. The public Python API lives in `python/simfire`.

use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::spotting::TreeSpecies;
use simfire_core::{
    Clock, DiurnalCycle, FuelCatalog, Moisture, SimConfig, Simulation, Treatment, Weather,
};

fn grid<'py, T: numpy::Element>(
    py: Python<'py>,
    h: usize,
    w: usize,
    v: Vec<T>,
) -> Bound<'py, PyArray2<T>> {
    Array2::from_shape_vec((h, w), v)
        .expect("shape")
        .into_pyarray(py)
}

fn owned<T: numpy::Element + Copy>(a: &PyReadonlyArray2<'_, T>) -> Vec<T> {
    a.as_array().iter().copied().collect()
}

/// Fuel moisture content by size class, as fractions (0.06 = 6%).
#[pyclass(
    name = "Moisture",
    module = "simfire._core",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
struct PyMoisture(Moisture);

#[pymethods]
impl PyMoisture {
    #[new]
    #[pyo3(signature = (dead_1h=0.06, dead_10h=0.07, dead_100h=0.08, live_herb=0.6, live_woody=0.9))]
    fn new(
        dead_1h: f64,
        dead_10h: f64,
        dead_100h: f64,
        live_herb: f64,
        live_woody: f64,
    ) -> PyResult<Self> {
        for v in [dead_1h, dead_10h, dead_100h, live_herb, live_woody] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(PyValueError::new_err(
                    "moisture values must be finite fractions >= 0",
                ));
            }
        }
        Ok(Self(Moisture::new(
            dead_1h, dead_10h, dead_100h, live_herb, live_woody,
        )))
    }
    /// Scott & Burgan scenario D1L1: very low dead moisture, fully cured herbaceous.
    #[staticmethod]
    fn very_dry() -> Self {
        Self(Moisture::VERY_DRY)
    }
    /// Scott & Burgan scenario D2L2.
    #[staticmethod]
    fn dry() -> Self {
        Self(Moisture::DRY)
    }
    /// Scott & Burgan scenario D3L3.
    #[staticmethod]
    fn moderate() -> Self {
        Self(Moisture::MODERATE)
    }
    /// Scott & Burgan scenario D4L4.
    #[staticmethod]
    fn wet() -> Self {
        Self(Moisture::WET)
    }
    #[getter]
    fn dead_1h(&self) -> f64 {
        self.0.dead_1h
    }
    #[getter]
    fn dead_10h(&self) -> f64 {
        self.0.dead_10h
    }
    #[getter]
    fn dead_100h(&self) -> f64 {
        self.0.dead_100h
    }
    #[getter]
    fn live_herb(&self) -> f64 {
        self.0.live_herb
    }
    #[getter]
    fn live_woody(&self) -> f64 {
        self.0.live_woody
    }
    fn __repr__(&self) -> String {
        let m = &self.0;
        format!(
            "Moisture(dead_1h={}, dead_10h={}, dead_100h={}, live_herb={}, live_woody={})",
            m.dead_1h, m.dead_10h, m.dead_100h, m.live_herb, m.live_woody
        )
    }
}

/// Gridded fuels, terrain and canopy. Row 0 is the northern edge; cells are square meters.
#[pyclass(name = "Landscape", module = "simfire._core", frozen, from_py_object)]
#[derive(Clone)]
struct PyLandscape(Arc<simfire_core::Landscape>);

#[pymethods]
impl PyLandscape {
    #[new]
    #[pyo3(signature = (fuel, elevation, cell_size, canopy_cover=None, canopy_height=None, canopy_base_height=None, canopy_bulk_density=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        fuel: PyReadonlyArray2<'_, u8>,
        elevation: PyReadonlyArray2<'_, f32>,
        cell_size: f64,
        canopy_cover: Option<PyReadonlyArray2<'_, f32>>,
        canopy_height: Option<PyReadonlyArray2<'_, f32>>,
        canopy_base_height: Option<PyReadonlyArray2<'_, f32>>,
        canopy_bulk_density: Option<PyReadonlyArray2<'_, f32>>,
    ) -> PyResult<Self> {
        let [h, w] = fuel.shape().try_into().expect("2-D");
        // The core checks only lengths; a transposed layer has the right length.
        let layers = [
            ("elevation", Some(&elevation)),
            ("canopy_cover", canopy_cover.as_ref()),
            ("canopy_height", canopy_height.as_ref()),
            ("canopy_base_height", canopy_base_height.as_ref()),
            ("canopy_bulk_density", canopy_bulk_density.as_ref()),
        ];
        for (name, layer) in layers {
            if let Some(a) = layer
                && a.shape() != [h, w]
            {
                return Err(PyValueError::new_err(format!(
                    "{name} shape {:?} != fuel shape {:?}",
                    a.shape(),
                    [h, w]
                )));
            }
        }
        let land = simfire_core::Landscape::new(
            w,
            h,
            cell_size,
            owned(&fuel),
            owned(&elevation),
            canopy_cover.as_ref().map(owned),
            canopy_height.as_ref().map(owned),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let land = if canopy_base_height.is_some() || canopy_bulk_density.is_some() {
            let zeros = || vec![0.0; w * h];
            land.with_crown_fuels(
                canopy_base_height.as_ref().map_or_else(zeros, owned),
                canopy_bulk_density.as_ref().map_or_else(zeros, owned),
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?
        } else {
            land
        };
        Ok(Self(Arc::new(land)))
    }

    /// Generate a seeded procedural landscape (fractal terrain, Scott & Burgan fuels).
    #[staticmethod]
    #[pyo3(signature = (width=256, height=256, *, cell_size=30.0, seed=0, relief=600.0, base_elevation=500.0, feature_scale=4000.0, road=true))]
    #[allow(clippy::too_many_arguments)]
    fn procedural(
        py: Python<'_>,
        width: usize,
        height: usize,
        cell_size: f64,
        seed: u64,
        relief: f64,
        base_elevation: f64,
        feature_scale: f64,
        road: bool,
    ) -> PyResult<Self> {
        let p = ProcgenParams {
            width,
            height,
            cell_size,
            seed,
            relief,
            base_elevation,
            feature_scale,
            road,
        };
        let land = py
            .detach(|| generate(&p))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self(Arc::new(land)))
    }

    #[getter]
    fn width(&self) -> usize {
        self.0.width()
    }
    #[getter]
    fn height(&self) -> usize {
        self.0.height()
    }
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.0.height(), self.0.width())
    }
    #[getter]
    fn cell_size(&self) -> f64 {
        self.0.cell_size()
    }
    #[getter]
    fn fuel<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        grid(py, self.0.height(), self.0.width(), self.0.fuel().to_vec())
    }
    #[getter]
    fn elevation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        grid(
            py,
            self.0.height(),
            self.0.width(),
            self.0.elevation().to_vec(),
        )
    }
    #[getter]
    fn canopy_cover<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        grid(
            py,
            self.0.height(),
            self.0.width(),
            self.0.canopy_cover().to_vec(),
        )
    }
    #[getter]
    fn canopy_height<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        grid(
            py,
            self.0.height(),
            self.0.width(),
            self.0.canopy_height().to_vec(),
        )
    }
    /// Canopy base height (m).
    #[getter]
    fn canopy_base_height<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        grid(
            py,
            self.0.height(),
            self.0.width(),
            self.0.canopy_base_height().to_vec(),
        )
    }
    /// Canopy bulk density (kg/m³).
    #[getter]
    fn canopy_bulk_density<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        grid(
            py,
            self.0.height(),
            self.0.width(),
            self.0.canopy_bulk_density().to_vec(),
        )
    }
    /// Slope in degrees.
    #[getter]
    fn slope<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let v = self
            .0
            .tan_slope()
            .iter()
            .map(|t| t.atan().to_degrees())
            .collect();
        grid(py, self.0.height(), self.0.width(), v)
    }
    /// Aspect (direction the slope faces) in degrees clockwise from north.
    #[getter]
    fn aspect<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let v = self
            .0
            .upslope()
            .iter()
            .map(|u| (u.to_degrees() + 180.0).rem_euclid(360.0))
            .collect();
        grid(py, self.0.height(), self.0.width(), v)
    }
    fn __repr__(&self) -> String {
        format!(
            "Landscape({}x{} cells, {} m)",
            self.0.width(),
            self.0.height(),
            self.0.cell_size()
        )
    }
}

fn parse_treatment(kind: &str) -> PyResult<Treatment> {
    match kind.to_ascii_lowercase().as_str() {
        "handline" | "fireline" | "line" => Ok(Treatment::Handline),
        "dozer" | "dozerline" | "dozer_line" => Ok(Treatment::DozerLine),
        "wetline" | "wet" => Ok(Treatment::Wetline),
        "retardant" => Ok(Treatment::Retardant),
        _ => Err(PyValueError::new_err(format!(
            "unknown treatment '{kind}': use handline, dozer, wetline or retardant"
        ))),
    }
}

/// Air and canopy conditions of a weather keyword set.
struct Air {
    temperature: f64,
    relative_humidity: f64,
    cloud_cover: f64,
    diurnal: Option<(f64, f64, f64, f64)>,
    foliar_moisture: f64,
    /// Rain rate, mm/h.
    precipitation: f64,
}

fn make_weather(
    land: &simfire_core::Landscape,
    wind_speed: f64,
    wind_from: f64,
    moisture: Option<PyMoisture>,
    air: Air,
    wind_grid: Option<(PyReadonlyArray2<'_, f32>, PyReadonlyArray2<'_, f32>)>,
) -> PyResult<Weather> {
    if !(0.0..=100.0).contains(&air.relative_humidity) {
        return Err(PyValueError::new_err(
            "relative_humidity must be in 0..100 (%)",
        ));
    }
    if !(0.0..=1.0).contains(&air.cloud_cover) {
        return Err(PyValueError::new_err("cloud_cover must be in 0..1"));
    }
    if !(air.precipitation.is_finite() && air.precipitation >= 0.0) {
        return Err(PyValueError::new_err(
            "precipitation must be finite and >= 0 (mm/h)",
        ));
    }
    if !(wind_speed.is_finite() && wind_speed >= 0.0) {
        return Err(PyValueError::new_err(
            "wind_speed must be finite and >= 0 (m/s)",
        ));
    }
    let wind_grid = match wind_grid {
        Some((s, d)) => {
            let want = [land.height(), land.width()];
            if s.shape() != want || d.shape() != want {
                return Err(PyValueError::new_err(format!(
                    "wind grids must have shape {want:?}"
                )));
            }
            Some(Arc::new((owned(&s), owned(&d))))
        }
        None => None,
    };
    Ok(Weather {
        wind_speed,
        wind_from,
        moisture: moisture.map_or_else(Moisture::default, |m| m.0),
        air_temperature: air.temperature,
        relative_humidity: air.relative_humidity,
        cloud_cover: air.cloud_cover,
        diurnal: air
            .diurnal
            .map(|(temp_min, temp_max, rh_min, rh_max)| DiurnalCycle {
                temp_min,
                temp_max,
                rh_min,
                rh_max,
            }),
        foliar_moisture: air.foliar_moisture,
        precipitation: air.precipitation,
        wind_grid,
    })
}

/// (speed, direction) grids.
type WindArrays<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);

/// Terrain-aware wind: WindNinja's mass-conserving solver (see `simfire_core::wind`),
/// meshed and assembled once for a landscape's elevation.
#[pyclass(name = "TerrainWind", module = "simfire._core", frozen)]
struct PyTerrainWind {
    solver: simfire_core::TerrainWind,
    shape: (usize, usize),
}

#[pymethods]
impl PyTerrainWind {
    #[new]
    #[pyo3(signature = (landscape, *, latitude=37.0, mesh_resolution=None, vegetation="grass", input_height=simfire_core::wind::HEIGHT_20FT, output_height=simfire_core::wind::HEIGHT_20FT, layers=20, tolerance=0.1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        landscape: &PyLandscape,
        latitude: f64,
        mesh_resolution: Option<f64>,
        vegetation: &str,
        input_height: f64,
        output_height: f64,
        layers: usize,
        tolerance: f64,
    ) -> PyResult<Self> {
        use simfire_core::wind::{Roughness, WindConfig};
        let roughness = match vegetation {
            "grass" => Roughness::GRASS,
            "brush" => Roughness::BRUSH,
            "trees" => Roughness::TREES,
            other => {
                return Err(PyValueError::new_err(format!(
                    "vegetation must be grass, brush or trees, got {other:?}"
                )));
            }
        };
        let config = WindConfig {
            input_height,
            output_height,
            roughness,
            latitude,
            mesh_resolution,
            layers,
            tolerance,
            ..WindConfig::default()
        };
        let land = landscape.0.clone();
        let solver = py
            .detach(|| simfire_core::TerrainWind::from_landscape(&land, config))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            solver,
            shape: (land.height(), land.width()),
        })
    }

    /// Mesh nodes as (columns, rows, layers).
    #[getter]
    fn mesh_shape(&self) -> (usize, usize, usize) {
        self.solver.mesh_shape()
    }

    /// Horizontal mesh spacing (m).
    #[getter]
    fn mesh_resolution(&self) -> f64 {
        self.solver.mesh_resolution()
    }

    /// 20-ft (output-height) wind for a domain-average wind of `speed` m/s blowing from
    /// `wind_from` degrees: (speed m/s, from-direction degrees) as 2-D float32 arrays, ready
    /// for `wind_grid`.
    fn solve<'py>(&self, py: Python<'py>, speed: f64, wind_from: f64) -> PyResult<WindArrays<'py>> {
        let field = py
            .detach(|| self.solver.solve(speed, wind_from))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let (h, w) = self.shape;
        Ok((grid(py, h, w, field.speed), grid(py, h, w, field.direction)))
    }
}

/// A fire spread simulation. Times are minutes; wind is 20-ft open wind in m/s with the
/// meteorological "from" direction in degrees.
#[pyclass(name = "Simulation", module = "simfire._core", from_py_object)]
#[derive(Clone)]
struct PySimulation(Simulation);

#[pymethods]
impl PySimulation {
    #[new]
    #[pyo3(signature = (landscape, *, wind_speed=0.0, wind_from=0.0, moisture=None, air_temperature=25.0, relative_humidity=20.0, cloud_cover=0.0, diurnal=None, foliar_moisture=1.0, precipitation=0.0, wind_grid=None, wind_limit=false, wetline_factor=0.25, retardant_factor=0.1, wetline_duration=f64::INFINITY, retardant_duration=f64::INFINITY, handline_width=1.0, dozer_width=4.0, road_width=8.0, breach_factor=1.5, crown_fire=true, spotting=true, seed=0, ember_rate=0.005, ember_spread_deg=10.0, spot_delay=5.0, acceleration=0.115, moisture_model=false, latitude=37.0, day_of_year=196.0, start_hour=13.0, moisture_step=60.0, spot_terrain=false, spot_terrain_half_length=1000.0, torching_tree_spotting=false, torching_species="ponderosa_pine", torching_dbh=0.3, torching_trees=5, ros_adjustment=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        landscape: &PyLandscape,
        wind_speed: f64,
        wind_from: f64,
        moisture: Option<PyMoisture>,
        air_temperature: f64,
        relative_humidity: f64,
        cloud_cover: f64,
        diurnal: Option<(f64, f64, f64, f64)>,
        foliar_moisture: f64,
        precipitation: f64,
        wind_grid: Option<(PyReadonlyArray2<'_, f32>, PyReadonlyArray2<'_, f32>)>,
        wind_limit: bool,
        wetline_factor: f64,
        retardant_factor: f64,
        wetline_duration: f64,
        retardant_duration: f64,
        handline_width: f64,
        dozer_width: f64,
        road_width: f64,
        breach_factor: f64,
        crown_fire: bool,
        spotting: bool,
        seed: u64,
        ember_rate: f64,
        ember_spread_deg: f64,
        spot_delay: f64,
        acceleration: f64,
        moisture_model: bool,
        latitude: f64,
        day_of_year: f64,
        start_hour: f64,
        moisture_step: f64,
        spot_terrain: bool,
        spot_terrain_half_length: f64,
        torching_tree_spotting: bool,
        torching_species: &str,
        torching_dbh: f64,
        torching_trees: u32,
        ros_adjustment: Option<std::collections::BTreeMap<u8, f64>>,
    ) -> PyResult<Self> {
        if !(moisture_step.is_finite() && moisture_step >= 1.0) {
            return Err(PyValueError::new_err("moisture_step must be >= 1 minute"));
        }
        if !(spot_terrain_half_length.is_finite() && spot_terrain_half_length >= 0.0) {
            return Err(PyValueError::new_err(
                "spot_terrain_half_length must be finite and >= 0",
            ));
        }
        if !(torching_dbh.is_finite() && torching_dbh > 0.0) {
            return Err(PyValueError::new_err("torching_dbh must be > 0 (m)"));
        }
        let torching_species = TreeSpecies::from_name(torching_species).ok_or_else(|| {
            let names: Vec<&str> = TreeSpecies::ALL.iter().map(|s| s.name()).collect();
            PyValueError::new_err(format!(
                "unknown torching_species {torching_species:?}; expected one of {names:?}"
            ))
        })?;
        let mut adjustment = [1.0; 256];
        let fuels = simfire_core::FuelCatalog::standard();
        for (fuel, f) in ros_adjustment.unwrap_or_default() {
            if fuels.get(fuel).is_none() {
                return Err(PyValueError::new_err(format!(
                    "ros_adjustment: {fuel} is not a fuel model number in the fuel table"
                )));
            }
            if !(f.is_finite() && f > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "ros_adjustment[{fuel}] must be finite and > 0, got {f}"
                )));
            }
            adjustment[fuel as usize] = f;
        }
        let weather = make_weather(
            &landscape.0,
            wind_speed,
            wind_from,
            moisture,
            Air {
                temperature: air_temperature,
                relative_humidity,
                cloud_cover,
                diurnal,
                foliar_moisture,
                precipitation,
            },
            wind_grid,
        )?;
        let config = SimConfig {
            wind_limit,
            wetline_factor,
            retardant_factor,
            wetline_duration,
            retardant_duration,
            handline_width,
            dozer_width,
            road_width,
            breach_factor,
            crown_fire,
            spotting,
            seed,
            ember_rate,
            ember_spread_deg,
            spot_delay,
            acceleration,
            moisture_model,
            clock: Clock {
                latitude,
                day_of_year,
                start_hour,
            },
            moisture_step,
            spot_terrain,
            spot_terrain_half_length,
            torching_tree_spotting,
            torching_species,
            torching_dbh,
            torching_trees,
            ros_adjustment: adjustment,
        };
        Ok(Self(Simulation::new(landscape.0.clone(), weather, config)))
    }

    /// Ignite cell (x=column, y=row) at the current time. Returns False if it can't burn.
    fn ignite(&mut self, x: usize, y: usize) -> PyResult<bool> {
        let land = self.0.landscape();
        if x >= land.width() || y >= land.height() {
            return Err(PyIndexError::new_err(format!(
                "({x}, {y}) is outside the {}x{} grid",
                land.width(),
                land.height()
            )));
        }
        Ok(self.0.ignite(x, y))
    }

    /// Advance the simulation by `minutes` (any step size gives identical results).
    fn advance(&mut self, py: Python<'_>, minutes: f64) -> PyResult<()> {
        if !minutes.is_finite() || minutes < 0.0 {
            return Err(PyValueError::new_err("minutes must be finite and >= 0"));
        }
        let sim = &mut self.0;
        py.detach(|| sim.try_advance(minutes))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Change the weather now.
    #[pyo3(signature = (*, wind_speed, wind_from, moisture=None, air_temperature=25.0, relative_humidity=20.0, cloud_cover=0.0, diurnal=None, foliar_moisture=1.0, precipitation=0.0, wind_grid=None))]
    #[allow(clippy::too_many_arguments)]
    fn set_weather(
        &mut self,
        wind_speed: f64,
        wind_from: f64,
        moisture: Option<PyMoisture>,
        air_temperature: f64,
        relative_humidity: f64,
        cloud_cover: f64,
        diurnal: Option<(f64, f64, f64, f64)>,
        foliar_moisture: f64,
        precipitation: f64,
        wind_grid: Option<(PyReadonlyArray2<'_, f32>, PyReadonlyArray2<'_, f32>)>,
    ) -> PyResult<()> {
        let w = make_weather(
            self.0.landscape(),
            wind_speed,
            wind_from,
            moisture,
            Air {
                temperature: air_temperature,
                relative_humidity,
                cloud_cover,
                diurnal,
                foliar_moisture,
                precipitation,
            },
            wind_grid,
        )?;
        self.0
            .try_set_weather(w)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Schedule a weather change at absolute time `at` (minutes).
    #[pyo3(signature = (at, *, wind_speed, wind_from, moisture=None, air_temperature=25.0, relative_humidity=20.0, cloud_cover=0.0, diurnal=None, foliar_moisture=1.0, precipitation=0.0, wind_grid=None))]
    #[allow(clippy::too_many_arguments)]
    fn schedule_weather(
        &mut self,
        at: f64,
        wind_speed: f64,
        wind_from: f64,
        moisture: Option<PyMoisture>,
        air_temperature: f64,
        relative_humidity: f64,
        cloud_cover: f64,
        diurnal: Option<(f64, f64, f64, f64)>,
        foliar_moisture: f64,
        precipitation: f64,
        wind_grid: Option<(PyReadonlyArray2<'_, f32>, PyReadonlyArray2<'_, f32>)>,
    ) -> PyResult<()> {
        let w = make_weather(
            self.0.landscape(),
            wind_speed,
            wind_from,
            moisture,
            Air {
                temperature: air_temperature,
                relative_humidity,
                cloud_cover,
                diurnal,
                foliar_moisture,
                precipitation,
            },
            wind_grid,
        )?;
        self.0
            .try_schedule_weather(at, w)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Treat cells given as a list of (x, y): kind is "handline" (alias "fireline"),
    /// "dozer", "wetline" or "retardant".
    fn apply_treatment(&mut self, cells: Vec<(usize, usize)>, kind: &str) -> PyResult<()> {
        let t = parse_treatment(kind)?;
        self.0.apply_treatment(&cells, t);
        Ok(())
    }

    fn copy(&self) -> Self {
        self.clone()
    }
    fn __copy__(&self) -> Self {
        self.clone()
    }
    fn __deepcopy__(&self, _memo: Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    #[getter]
    fn landscape(&self) -> PyLandscape {
        PyLandscape(self.0.landscape().clone())
    }
    /// Current simulation time (minutes).
    #[getter]
    fn time(&self) -> f64 {
        self.0.time()
    }
    #[getter]
    fn burned_cells(&self) -> usize {
        self.0.burned_cells()
    }
    #[getter]
    fn burned_area_ha(&self) -> f64 {
        self.0.burned_area_m2() / 1e4
    }
    /// Embers launched so far.
    #[getter]
    fn embers_launched(&self) -> usize {
        self.0.embers_launched()
    }
    /// Spot fires started by embers so far.
    #[getter]
    fn spot_fires(&self) -> usize {
        self.0.spot_fires()
    }
    #[getter]
    fn is_extinguished(&self) -> bool {
        self.0.is_extinguished()
    }
    /// Fire arrival time per cell (minutes, inf where unburned), as float32. The engine
    /// keeps f64 (the wasm `sim_arrival` returns it); float32 resolves about 0.008 min at
    /// 1e5 min, finer than any spread step.
    #[getter]
    fn arrival<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let l = self.0.landscape();
        grid(
            py,
            l.height(),
            l.width(),
            self.0.arrival().iter().map(|&t| t as f32).collect(),
        )
    }
    /// Burn state per cell: 0 unburned, 1 burning, 2 burned.
    #[getter]
    fn burn_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        let l = self.0.landscape();
        grid(py, l.height(), l.width(), self.0.burn_state())
    }
    /// Flame length (m) when each cell ignited.
    #[getter]
    fn flame_length<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let l = self.0.landscape();
        grid(py, l.height(), l.width(), self.0.flame_length().to_vec())
    }
    /// Fireline intensity (kW/m) when each cell ignited (0 where unburned).
    #[getter]
    fn fireline_intensity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let l = self.0.landscape();
        grid(
            py,
            l.height(),
            l.width(),
            self.0.fireline_intensity().to_vec(),
        )
    }
    /// How each cell burned: 0 surface (or unburned), 1 torching, 2 crowning.
    #[getter]
    fn crown_state<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        let l = self.0.landscape();
        grid(py, l.height(), l.width(), self.0.crown_state().to_vec())
    }
    /// Dead fuel moisture (fraction) per cell for `size_class` 0 (1-h), 1 (10-h) or
    /// 2 (100-h): the modeled state with `moisture_model=True`, else the weather's value.
    #[pyo3(signature = (size_class=0))]
    fn dead_moisture<'py>(
        &self,
        py: Python<'py>,
        size_class: usize,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if size_class > 2 {
            return Err(PyValueError::new_err("size_class must be 0, 1 or 2"));
        }
        let l = self.0.landscape();
        Ok(grid(
            py,
            l.height(),
            l.width(),
            self.0.dead_moisture(size_class),
        ))
    }
    /// The moisture model's state now, or None with the model off: a dict with `time`,
    /// `updated`, `next_update` (minutes), `rain_start` (minutes or None) and `dead`, a
    /// float32 array of shape (cells, 3) with the 1-h, 10-h and 100-h moisture per cell
    /// (row-major). Pass it to `resume_moisture` to continue a fuel spin-up exactly.
    fn moisture_state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(s) = self.0.moisture_state() else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("time", s.time)?;
        d.set_item("updated", s.updated)?;
        d.set_item("next_update", s.next_update)?;
        d.set_item("rain_start", s.rain_start)?;
        let n = s.dead.len();
        let flat: Vec<f32> = s.dead.into_iter().flatten().collect();
        d.set_item("dead", grid(py, n, 3, flat))?;
        Ok(Some(d))
    }

    /// Jump a simulation that has not started burning to `time` with a saved moisture
    /// state (see `moisture_state`): weather scheduled up to then takes effect, and the
    /// result matches advancing this simulation to `time`, if it was built the same way.
    #[pyo3(signature = (*, time, updated, next_update, rain_start, dead))]
    fn resume_moisture(
        &mut self,
        time: f64,
        updated: f64,
        next_update: f64,
        rain_start: Option<f64>,
        dead: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        if dead.shape()[1] != 3 {
            return Err(PyValueError::new_err("dead must have shape (cells, 3)"));
        }
        let v = owned(&dead);
        let state = simfire_core::MoistureState {
            time,
            updated,
            next_update,
            rain_start,
            dead: v.as_chunks::<3>().0.to_vec(),
        };
        self.0
            .try_resume_moisture(state)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Treatment per cell: 0 none, 1 handline, 2 wetline, 3 retardant, 4 dozer line.
    #[getter]
    fn treatment<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        let l = self.0.landscape();
        grid(py, l.height(), l.width(), self.0.treatment().to_vec())
    }
    /// Head fire rate of spread (m/min) per cell under current conditions.
    #[getter]
    fn rate_of_spread<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        let l = self.0.landscape();
        grid(py, l.height(), l.width(), self.0.rate_of_spread())
    }
    fn __repr__(&self) -> String {
        format!(
            "Simulation(t={:.1} min, burned={:.1} ha)",
            self.0.time(),
            self.0.burned_area_m2() / 1e4
        )
    }
}

/// All standard fuel models as a list of dicts (imperial units, as published).
#[pyfunction]
fn fuel_models(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    FuelCatalog::standard()
        .iter()
        .map(|m| {
            let d = PyDict::new(py);
            d.set_item("number", m.number)?;
            d.set_item("code", m.code)?;
            d.set_item("name", m.name)?;
            d.set_item("burnable", m.is_burnable())?;
            d.set_item("dynamic", m.dynamic)?;
            d.set_item("depth_ft", m.depth)?;
            d.set_item("mx_dead", m.mx_dead)?;
            d.set_item("load_1h", m.load_1h)?;
            d.set_item("load_10h", m.load_10h)?;
            d.set_item("load_100h", m.load_100h)?;
            d.set_item("load_herb", m.load_herb)?;
            d.set_item("load_woody", m.load_woody)?;
            d.set_item("sav_1h", m.sav_1h)?;
            d.set_item("sav_herb", m.sav_herb)?;
            d.set_item("sav_woody", m.sav_woody)?;
            d.set_item("heat_dead", m.heat_dead)?;
            d.set_item("heat_live", m.heat_live)?;
            Ok(d)
        })
        .collect()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMoisture>()?;
    m.add_class::<PyLandscape>()?;
    m.add_class::<PySimulation>()?;
    m.add_class::<PyTerrainWind>()?;
    m.add_function(wrap_pyfunction!(fuel_models, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
