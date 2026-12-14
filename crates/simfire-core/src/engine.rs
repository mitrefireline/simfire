//! Event-driven minimum-travel-time fire spread.
//!
//! The state of a run is a fire *arrival time* per cell. Fire travels between cell
//! centers along a 16-neighbor stencil; the travel time of an edge uses the elliptical
//! Rothermel spread rate of the source and destination cells in that edge's direction
//! (half the distance at each). Ignitions are processed in time order with a priority
//! queue (Dijkstra on a time-dependent graph), so `advance` is exact for any step size.
//!
//! Conditions change piecewise: on a weather change, a new treatment or a treatment wearing
//! off, pending edges keep the fraction of the distance they already covered and finish at
//! the new rate. Each burned cell on the fire's edge records the progress of every outgoing
//! edge up to the last change that touched it, so progress accumulates period by period
//! under the conditions that held in each (a stall adds none). Wet lines and retardant can expire after a set time
//! ([`SimConfig::wetline_duration`], [`SimConfig::retardant_duration`]); the expiry is an
//! event at an exact time, so it too is independent of step size.
//!
//! Where there is canopy fuel, each direction of spread can torch or crown (see
//! [`crate::crown`]): the surface fire's rate in that direction decides it, so backing and
//! flanking fires usually stay on the ground while the head fire runs through the canopy.
//!
//! New fires accelerate (Alexander 1985, as FARSITE's point-source acceleration): a fire
//! that started `τ` minutes ago spreads at `1 - exp(-a τ)` of its equilibrium rate, and its
//! intensity scales the same way. Every cell remembers when its fire (an ignition or a spot
//! fire) started, and edge travel times integrate the accelerating rate exactly.
//!
//! Burning cells also launch embers (see [`crate::spotting`]). Each ember is a separate
//! event that lands downwind and may start a new fire there, even across barriers. Every
//! random draw is keyed by `(seed, cell)`, so a run stays reproducible and independent of
//! step size. Opt-in options correct the spotting distance for terrain
//! ([`SimConfig::spot_terrain`]) and loft embers from torching cells with the torching-tree
//! model ([`SimConfig::torching_tree_spotting`]); both depend only on the cell, the landscape
//! and the weather in effect when it ignites, so they keep that invariance.
//!
//! With [`SimConfig::moisture_model`] on, dead fuel moisture is a per-cell state that
//! responds to air temperature, humidity and the sun over each cell's slope (see
//! [`crate::moisture`]). It is updated on a fixed clock (`moisture_step`) and at weather
//! changes, so it too is independent of step size. While the weather's `precipitation`
//! is above zero, dead fuels wet up toward the NFDRS 1978 rain values and dry back after.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, OnceLock};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::crown::{Canopy, CrownFire, thomas_flame_length};
use crate::fuel::{FuelCatalog, Moisture};
use crate::landscape::Landscape;
use crate::moisture::{
    Clock, DiurnalCycle, TIMELAG_MIN, emc_simard, fuel_level, rain_boundary, solar_exposure,
};
use crate::rng::Rng;
use crate::spotting::{
    TreeSpecies, active_crown_max_spot_distance, firebrand_ignition_probability,
    mountain_spot_distance, ridge_valley, surface_fire_max_spot_distance,
    torching_trees_max_spot_distance,
};
use crate::surface::{FT_PER_M, Fuelbed};

const M_PER_FT: f64 = 0.3048;
/// m/s -> ft/min
const FTPM_PER_MPS: f64 = FT_PER_M * 60.0;
/// BTU/ft/s -> kW/m
const KW_PER_M_PER_BTU_FT_S: f64 = 3.461_306;
/// Ember landing distances are exponential with this mean, as a fraction of the Albini
/// maximum spotting distance, truncated at the maximum.
const EMBER_DISTANCE_SCALE: f64 = 0.25;
/// Modeled dead fuel moisture is rounded to this (fraction) when choosing a fuelbed, so
/// cells with nearly equal moisture share one.
const DEAD_MOISTURE_QUANTUM: f64 = 0.001;

fn catalog() -> &'static FuelCatalog {
    static CATALOG: OnceLock<FuelCatalog> = OnceLock::new();
    CATALOG.get_or_init(FuelCatalog::standard)
}

/// Spread stencil, in three rings of 8 offsets each ordered around the compass:
/// adjacent cells, knight moves (which remove most of the octagonal bias of 8-neighbor
/// grids), and "breach" jumps over a one-cell-wide barrier (road, fireline, stream).
pub const STENCIL: [(i32, i32); 24] = [
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (1, -2),
    (2, -1),
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (0, -2),
    (2, -2),
    (2, 0),
    (2, 2),
    (0, 2),
    (-2, 2),
    (-2, 0),
    (-2, -2),
];

/// Index of the stencil offset pointing the opposite way.
#[inline]
const fn opposite(k: usize) -> usize {
    (k & !7) | ((k + 4) & 7)
}

/// Fuel model 10 (timber with litter and understory) is Rothermel's (1991) crown fuel.
const CROWN_FUEL_MODEL: u8 = 10;

/// LANDFIRE "urban/developed" fuel code: on a 30 m grid, single-cell lines of it are roads.
const NB_URBAN: u8 = 91;

/// Weather applied uniformly (or as a wind grid) from a point in time onward.
#[derive(Debug, Clone, PartialEq)]
pub struct Weather {
    /// 20-ft (6.1 m) open wind speed, m/s.
    pub wind_speed: f64,
    /// Meteorological direction the wind blows *from*, degrees clockwise from grid north
    /// (the landscape's up direction; Python's `Scenario.grid_wind_from` converts from true
    /// north).
    pub wind_from: f64,
    pub moisture: Moisture,
    /// Air temperature, °C (drives firebrand ignition probability and, with the moisture
    /// model on, dead fuel moisture).
    pub air_temperature: f64,
    /// Relative humidity, % (used by the moisture model).
    pub relative_humidity: f64,
    /// Cloud cover fraction, 0-1 (shades fuels in the moisture model).
    pub cloud_cover: f64,
    /// A daily temperature and humidity cycle that replaces `air_temperature` and
    /// `relative_humidity` while this weather is in effect.
    pub diurnal: Option<DiurnalCycle>,
    /// Foliar moisture content of the canopy, fraction (1.0 = 100%).
    pub foliar_moisture: f64,
    /// Precipitation rate, mm/h. With the moisture model on, any rain above zero wets the
    /// dead fuels (see [`crate::moisture::rain_boundary`]); otherwise unused.
    pub precipitation: f64,
    /// Optional per-cell wind (speed m/s, from-direction degrees) overriding the uniform wind.
    pub wind_grid: Option<Arc<(Vec<f32>, Vec<f32>)>>,
}

impl Default for Weather {
    fn default() -> Self {
        Self {
            wind_speed: 0.0,
            wind_from: 0.0,
            moisture: Moisture::default(),
            air_temperature: 25.0,
            relative_humidity: 20.0,
            cloud_cover: 0.0,
            diurnal: None,
            foliar_moisture: 1.0,
            precipitation: 0.0,
            wind_grid: None,
        }
    }
}

impl Weather {
    /// Check the weather against a landscape of `cells` cells: a wind grid must have one
    /// speed and one direction per cell.
    pub fn validate(&self, cells: usize) -> Result<(), SimError> {
        if let Some(g) = &self.wind_grid
            && (g.0.len() != cells || g.1.len() != cells)
        {
            return Err(SimError::WindGridLength {
                expected: cells,
                speed: g.0.len(),
                direction: g.1.len(),
            });
        }
        Ok(())
    }
}

/// Invalid input to a [`Simulation`].
#[derive(Debug, Clone, PartialEq)]
pub enum SimError {
    /// A time or duration that must be a finite number of minutes (and, for a step, not
    /// negative) was not.
    InvalidTime { what: &'static str, value: f64 },
    /// A wind grid whose speed or direction layer does not have one value per cell.
    WindGridLength {
        expected: usize,
        speed: usize,
        direction: usize,
    },
    /// A [`MoistureState`] that can't be resumed here (see
    /// [`Simulation::try_resume_moisture`]).
    MoistureState(&'static str),
}

/// The dead fuel moisture model's state at a moment, from
/// [`Simulation::moisture_state`]: everything the model needs to continue exactly.
#[derive(Debug, Clone, PartialEq)]
pub struct MoistureState {
    /// Simulation time of the state, minutes.
    pub time: f64,
    /// Time the moisture was last brought up to date (at or before `time`).
    pub updated: f64,
    /// Time of the next scheduled moisture update (after `time`).
    pub next_update: f64,
    /// When the current rain spell began, if it is raining.
    pub rain_start: Option<f64>,
    /// 1-h, 10-h and 100-h dead fuel moisture (fractions) per cell, row-major.
    pub dead: Vec<[f32; 3]>,
}

impl std::fmt::Display for SimError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTime { what, value } => write!(f, "invalid {what}: {value}"),
            Self::WindGridLength {
                expected,
                speed,
                direction,
            } => write!(
                f,
                "wind grid has {speed} speeds and {direction} directions, expected {expected} each"
            ),
            Self::MoistureState(why) => write!(f, "cannot resume the moisture state: {why}"),
        }
    }
}

impl std::error::Error for SimError {}

/// Suppression treatment applied to a cell.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Treatment {
    None = 0,
    /// Hand-dug line to mineral soil, `handline_width` wide.
    Handline = 1,
    /// Water-soaked fuel: spread rate multiplied by `wetline_factor`.
    Wetline = 2,
    /// Long-term retardant: spread rate multiplied by `retardant_factor`.
    Retardant = 3,
    /// Dozer line to mineral soil, `dozer_width` wide.
    DozerLine = 4,
}

impl Treatment {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::None,
            1 => Self::Handline,
            2 => Self::Wetline,
            3 => Self::Retardant,
            4 => Self::DozerLine,
            _ => return None,
        })
    }

    pub fn is_line(self) -> bool {
        matches!(self, Self::Handline | Self::DozerLine)
    }
}

/// Engine options. Barrier widths drive breaching: a one-cell-wide barrier holds only if
/// `width >= breach_factor * flame_length` (Wilson 1988 grass fuel break experiments).
#[derive(Debug, Clone, PartialEq)]
pub struct SimConfig {
    /// Apply Rothermel's wind speed limit (off by default, as in BehavePlus).
    pub wind_limit: bool,
    pub wetline_factor: f64,
    pub retardant_factor: f64,
    /// Minutes a wet line keeps its effect before the cell reverts to untreated fuel.
    /// Infinite (the default) means it never dries out.
    pub wetline_duration: f64,
    /// Minutes retardant keeps its effect. Infinite (the default) means it never wears off.
    pub retardant_duration: f64,
    /// Effective width (m) of a hand line.
    pub handline_width: f64,
    /// Effective width (m) of a dozer line.
    pub dozer_width: f64,
    /// Effective width (m) of a one-cell-wide LANDFIRE urban/developed feature (a road).
    pub road_width: f64,
    /// Barrier width needed per meter of flame length for a barrier to hold.
    pub breach_factor: f64,
    /// Let fires torch and crown where the landscape has canopy fuel.
    pub crown_fire: bool,
    /// Launch embers from burning cells.
    pub spotting: bool,
    /// Seed for the stochastic parts of the model (spotting).
    pub seed: u64,
    /// Expected embers launched per burning cell per MW/m of fireline intensity. The default
    /// is a rough calibration (Santa Ana runs near Julian, CA), not fitted to observed fires.
    pub ember_rate: f64,
    /// Standard deviation (degrees) of ember direction around downwind.
    pub ember_spread_deg: f64,
    /// Minutes from an ember landing to a spot fire that spreads.
    pub spot_delay: f64,
    /// Correct maximum spotting distances for terrain with behave's ridge/valley
    /// ("mountain") correction, its inputs derived from the elevation profile along the
    /// wind (see [`crate::spotting::ridge_valley`]). Off by default.
    pub spot_terrain: bool,
    /// How far (m) upwind and downwind of a burning cell the terrain profile for
    /// `spot_terrain` reaches. An assumption, not from behave or a fit.
    pub spot_terrain_half_length: f64,
    /// Torching cells loft embers with behave's torching-tree model (Albini 1979) instead
    /// of the surface fire model. Tree height comes from the canopy height layer; species,
    /// stem diameter and tree count from the `torching_*` fields. Off by default.
    pub torching_tree_spotting: bool,
    /// Species of the torching trees (LANDFIRE does not map species).
    pub torching_species: TreeSpecies,
    /// Stem diameter at breast height (m) of the torching trees.
    pub torching_dbh: f64,
    /// Number of trees torching together.
    pub torching_trees: u32,
    /// Fire acceleration constant, 1/min (Alexander 1985; FARSITE's default for point
    /// sources). 0 makes new fires spread at their equilibrium rate immediately.
    pub acceleration: f64,
    /// Model dead fuel moisture per cell from weather, sun and terrain instead of holding
    /// it at the weather's values. The 1-h class starts at its equilibrium; the 10-h and
    /// 100-h classes start at the weather's values.
    pub moisture_model: bool,
    /// Place, date and time of day, for the sun in the moisture model.
    pub clock: Clock,
    /// Minutes between moisture model updates.
    pub moisture_step: f64,
    /// Multiplier on the surface head fire rate of spread, indexed by fuel model number
    /// (FARSITE's rate-of-spread adjustment factors): applied after the Rothermel model, to
    /// the spread rate it gives, like a wet line's factor. Everything downstream of the
    /// surface rate uses the adjusted one: fireline intensity and flame length (so barrier
    /// breaching and ember spotting), whether a cell torches (against the unadjusted
    /// initiation rate), the crown fraction burned and the torching rate. Only the active
    /// crown fire rate and the crown thresholds themselves are not scaled. Each value must
    /// be finite and > 0; 1.0 everywhere (the default) is the plain model. A calibration
    /// knob (`simfire.refit`), not a physical parameter.
    pub ros_adjustment: [f64; 256],
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            wind_limit: false,
            wetline_factor: 0.25,
            retardant_factor: 0.1,
            wetline_duration: f64::INFINITY,
            retardant_duration: f64::INFINITY,
            handline_width: 1.0,
            dozer_width: 4.0,
            road_width: 8.0,
            breach_factor: 1.5,
            crown_fire: true,
            spotting: true,
            seed: 0,
            ember_rate: 0.005,
            ember_spread_deg: 10.0,
            spot_delay: 5.0,
            spot_terrain: false,
            spot_terrain_half_length: 1000.0,
            torching_tree_spotting: false,
            torching_species: TreeSpecies::PonderosaPine,
            torching_dbh: 0.3,
            torching_trees: 5,
            acceleration: 0.115,
            moisture_model: false,
            clock: Clock::default(),
            moisture_step: 60.0,
            ros_adjustment: [1.0; 256],
        }
    }
}

/// How a cell burned: on the surface, torching (passive crown fire) or crowning (active).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrownState {
    Surface = 0,
    Torching = 1,
    Crowning = 2,
}

/// Burn state of a cell at the current time.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BurnState {
    Unburned = 0,
    Burning = 1,
    Burned = 2,
}

/// Per-cell spread description (SI units): the surface fire ellipse plus, where there is
/// canopy fuel, the crown fire ellipse and the Scott & Reinhardt thresholds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CellSpread {
    /// Surface head fire rate of spread, m/min (0 = cannot burn).
    ros: f32,
    heading: f32,
    ecc: f32,
    /// Surface fireline intensity per unit spread rate, (BTU/ft/s) / (ft/min).
    intensity_per_ros: f32,
    /// Flame residence time, min.
    residence: f32,
    /// Active crown fire head rate, m/min (0 = no crown fuel).
    crown_ros: f32,
    crown_heading: f32,
    crown_ecc: f32,
    /// Surface spread rate (m/min) that starts torching, and that makes it fully crown.
    r_initiation: f32,
    r_sa: f32,
    /// The canopy can carry an active crown fire.
    active: bool,
    /// Canopy fireline intensity per unit spread rate, (BTU/ft/s) / (ft/min).
    canopy_intensity_per_ros: f32,
}

/// Fire behavior in one direction.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Behavior {
    /// Rate of spread, m/min.
    ros: f32,
    /// Flame length of the surface fire alone, m.
    surface_flame_length: f32,
    /// Fireline intensity, BTU/ft/s.
    intensity: f32,
    /// Flame length, m.
    flame_length: f32,
    crown: CrownState,
}

#[inline]
fn ellipse(ros: f32, ecc: f32, heading: f32, azimuth: f32) -> f32 {
    ros * (1.0 - ecc) / (1.0 - ecc * (azimuth - heading).cos())
}

impl CellSpread {
    /// Rate of spread (m/min) in direction `azimuth`, including any crown fire.
    #[inline]
    fn ros_at(&self, azimuth: f32) -> f32 {
        if self.ros <= 0.0 {
            return 0.0;
        }
        self.rate_at(azimuth).1
    }

    /// Surface rate, total rate (m/min), fireline intensity per unit rate and crown state
    /// in direction `azimuth`: [`Self::behavior_at`] without the flame lengths, which
    /// travel times don't need.
    #[inline]
    fn rate_at(&self, azimuth: f32) -> (f32, f32, f32, CrownState) {
        let rs = if self.ros <= 0.0 {
            0.0
        } else {
            ellipse(self.ros, self.ecc, self.heading, azimuth)
        };
        let (ros, ipr, crown) = if self.crown_ros > 0.0 && rs > 0.0 && rs >= self.r_initiation {
            let rc = ellipse(self.crown_ros, self.crown_ecc, self.crown_heading, azimuth);
            if self.active {
                (
                    rc,
                    self.intensity_per_ros + self.canopy_intensity_per_ros,
                    CrownState::Crowning,
                )
            } else {
                let den = self.r_sa - self.r_initiation;
                let cfb = if den > 1e-7 {
                    ((rs - self.r_initiation) / den).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (
                    rs + cfb * (rc - rs),
                    self.intensity_per_ros + cfb * self.canopy_intensity_per_ros,
                    CrownState::Torching,
                )
            }
        } else {
            (rs, self.intensity_per_ros, CrownState::Surface)
        };
        (rs, ros, ipr, crown)
    }

    /// Fire behavior in direction `azimuth`. The fire torches where the surface rate in that
    /// direction reaches R'initiation and crowns there if the canopy supports active crown
    /// fire (Scott & Reinhardt 2001, evaluated per direction as in FARSITE).
    #[inline]
    fn behavior_at(&self, azimuth: f32) -> Behavior {
        let (rs, ros, ipr, crown) = self.rate_at(azimuth);
        let byram = |i: f64| if i >= 1e-7 { 0.45 * i.powf(0.46) } else { 0.0 };
        let surface_flame = byram(rs as f64 * FT_PER_M * self.intensity_per_ros as f64);
        let intensity = ros as f64 * FT_PER_M * ipr as f64; // BTU/ft/s
        let flame_ft = match crown {
            CrownState::Surface => surface_flame,
            _ => thomas_flame_length(intensity),
        };
        Behavior {
            ros,
            surface_flame_length: (surface_flame * M_PER_FT) as f32,
            intensity: intensity as f32,
            flame_length: (flame_ft * M_PER_FT) as f32,
            crown,
        }
    }
}

/// Progress of a burned cell's outgoing edges (one per [`STENCIL`] offset), as fractions
/// of each edge's travel time, accumulated under the conditions of each period up to
/// `since`.
#[derive(Debug, Clone, Copy)]
struct EdgeProgress {
    since: f64,
    done: [f64; STENCIL.len()],
}

/// [`EdgeProgress`] of the cells that have one: a slot index per cell into a dense pool,
/// with freed slots reused (in a deterministic order). Cheaper than a hash map on the hot
/// path, where every burned cell gets an entry.
#[derive(Debug, Clone)]
struct ProgressTable {
    slot: Vec<u32>,
    entries: Vec<EdgeProgress>,
    free: Vec<u32>,
}

impl ProgressTable {
    const NONE: u32 = u32::MAX;

    fn new(cells: usize) -> Self {
        Self {
            slot: vec![Self::NONE; cells],
            entries: Vec::new(),
            free: Vec::new(),
        }
    }

    #[inline]
    fn get(&self, cell: usize) -> Option<&EdgeProgress> {
        match self.slot[cell] {
            Self::NONE => None,
            s => Some(&self.entries[s as usize]),
        }
    }

    fn insert(&mut self, cell: usize, p: EdgeProgress) {
        match self.slot[cell] {
            Self::NONE => {
                let s = match self.free.pop() {
                    Some(s) => {
                        self.entries[s as usize] = p;
                        s
                    }
                    None => {
                        self.entries.push(p);
                        (self.entries.len() - 1) as u32
                    }
                };
                self.slot[cell] = s;
            }
            s => self.entries[s as usize] = p,
        }
    }

    fn remove(&mut self, cell: usize) {
        let s = std::mem::replace(&mut self.slot[cell], Self::NONE);
        if s != Self::NONE {
            self.free.push(s);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Event {
    time: f64,
    cell: u32,
    stamp: u32,
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Event {}
impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Event {
    // Reversed so BinaryHeap pops the earliest event; ties broken by cell for determinism.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .time
            .total_cmp(&self.time)
            .then_with(|| other.cell.cmp(&self.cell))
    }
}

/// A fire spread simulation on a [`Landscape`]. Cheap to clone for counterfactual runs
/// (the landscape is shared).
#[derive(Debug, Clone)]
pub struct Simulation {
    land: Arc<Landscape>,
    config: SimConfig,
    now: f64,
    weather: Weather,
    schedule: Vec<(f64, Weather)>,
    /// Per-cell wind adjustment factor (static: depends on fuel depth and canopy).
    waf: Vec<f32>,
    /// Distinct fuelbeds under the current moisture; `bed_of` and `crown_bed_of` index it.
    beds: Vec<Fuelbed>,
    bed_of: Vec<u32>,
    crown_bed_of: Vec<u32>,
    /// Modeled dead fuel moisture (1-h, 10-h, 100-h fractions) per cell; empty unless the
    /// moisture model is on.
    dead: Vec<[f32; 3]>,
    /// Time the moisture state was last brought up to date, and the next scheduled update.
    moisture_time: f64,
    next_moisture: f64,
    /// When the current rain spell began, if it is raining.
    rain_start: Option<f64>,
    spread: Vec<CellSpread>,
    treatment: Vec<u8>,
    /// When each cell's treatment wears off (`inf` for permanent or no treatment).
    treated_until: Vec<f64>,
    /// Pending treatment expiries; an entry is stale unless it matches `treated_until`.
    expiries: BinaryHeap<Event>,
    /// Effective width (m) of each barrier cell; 0 where fire can enter the cell.
    barrier_width: Vec<f32>,
    arrival: Vec<f64>,
    tentative: Vec<f64>,
    source: Vec<u32>,
    stamp: Vec<u32>,
    flame_length: Vec<f32>,
    /// When the fire that burned each cell started (its ignition or spot fire landing).
    origin: Vec<f64>,
    /// Fireline intensity (kW/m) at the moment each cell ignited.
    intensity: Vec<f32>,
    crown_state: Vec<u8>,
    dwell: Vec<f32>,
    /// Burned cells that may still have unburned neighbors.
    frontier: Vec<u32>,
    /// Edge progress of frontier cells.
    progress: ProgressTable,
    heap: BinaryHeap<Event>,
    /// Embers in flight; `stamp` carries the key for the ember's ignition draw.
    embers: BinaryHeap<Event>,
    embers_launched: usize,
    spot_fires: usize,
    burned_cells: usize,
}

impl Simulation {
    /// # Panics
    /// If `weather` fails [`Weather::validate`] for this landscape.
    pub fn new(land: Arc<Landscape>, weather: Weather, config: SimConfig) -> Self {
        let n = land.len();
        if let Err(e) = weather.validate(n) {
            panic!("Simulation::new: {e}");
        }
        if let Some(f) = config
            .ros_adjustment
            .iter()
            .find(|f| !(f.is_finite() && **f > 0.0))
        {
            panic!("Simulation::new: ros_adjustment values must be finite and > 0, got {f}");
        }
        let cat = catalog();
        let waf = (0..n)
            .map(|i| {
                cat.get(land.fuel[i]).map_or(0.0, |fm| {
                    let bed = Fuelbed {
                        depth: fm.depth,
                        ..Default::default()
                    };
                    bed.wind_adjustment_factor(
                        land.canopy_cover[i] as f64,
                        land.canopy_height[i] as f64 * FT_PER_M,
                    ) as f32
                })
            })
            .collect();
        let mut sim = Self {
            land,
            config,
            now: 0.0,
            weather,
            schedule: Vec::new(),
            waf,
            beds: Vec::new(),
            bed_of: Vec::new(),
            crown_bed_of: Vec::new(),
            dead: Vec::new(),
            moisture_time: 0.0,
            next_moisture: f64::INFINITY,
            rain_start: None,
            spread: vec![CellSpread::default(); n],
            treatment: vec![0; n],
            treated_until: vec![f64::INFINITY; n],
            expiries: BinaryHeap::new(),
            barrier_width: vec![0.0; n],
            arrival: vec![f64::INFINITY; n],
            tentative: vec![f64::INFINITY; n],
            source: vec![u32::MAX; n],
            stamp: vec![0; n],
            flame_length: vec![0.0; n],
            origin: vec![f64::INFINITY; n],
            intensity: vec![0.0; n],
            crown_state: vec![0; n],
            dwell: vec![0.0; n],
            frontier: Vec::new(),
            progress: ProgressTable::new(n),
            heap: BinaryHeap::new(),
            embers: BinaryHeap::new(),
            embers_launched: 0,
            spot_fires: 0,
            burned_cells: 0,
        };
        sim.barrier_width = (0..n).map(|i| sim.compute_barrier_width(i)).collect();
        if sim.config.moisture_model {
            sim.init_moisture();
        }
        sim.recompute_all_spread();
        sim
    }

    pub fn landscape(&self) -> &Arc<Landscape> {
        &self.land
    }
    pub fn time(&self) -> f64 {
        self.now
    }
    pub fn weather(&self) -> &Weather {
        &self.weather
    }
    pub fn config(&self) -> &SimConfig {
        &self.config
    }
    /// Fire arrival time per cell in minutes (`inf` where unburned).
    pub fn arrival(&self) -> &[f64] {
        &self.arrival
    }
    /// Flame length (m) at the moment each cell ignited.
    pub fn flame_length(&self) -> &[f32] {
        &self.flame_length
    }
    /// Fireline intensity (kW/m) at the moment each cell ignited.
    pub fn fireline_intensity(&self) -> &[f32] {
        &self.intensity
    }
    /// How each burned cell burned, as a [`CrownState`] (0 for unburned cells).
    pub fn crown_state(&self) -> &[u8] {
        &self.crown_state
    }
    pub fn treatment(&self) -> &[u8] {
        &self.treatment
    }
    /// Effective barrier width (m) per cell; 0 where fire can enter the cell.
    pub fn barrier_width(&self) -> &[f32] {
        &self.barrier_width
    }
    pub fn burned_cells(&self) -> usize {
        self.burned_cells
    }
    pub fn burned_area_m2(&self) -> f64 {
        self.burned_cells as f64 * self.land.cell_size().powi(2)
    }
    /// Embers launched so far.
    pub fn embers_launched(&self) -> usize {
        self.embers_launched
    }
    /// Spot fires started by embers so far.
    pub fn spot_fires(&self) -> usize {
        self.spot_fires
    }
    /// True when the fire cannot spread any further: nothing is spreading or in flight, and
    /// no scheduled weather change or treatment expiry is left that could restart it (unless
    /// no burned cell borders unburned fuel). Moisture model updates are not counted: with
    /// the moisture model on, a stalled fire reports extinguished even though drying fuels
    /// could later let it resume.
    pub fn is_extinguished(&self) -> bool {
        // A heap entry is live only if it is the cell's latest and the cell is unburned
        // (a cell can burn by ember or ignition while an edge event for it is queued).
        self.burned_cells > 0
            && self.heap.iter().all(|e| {
                e.stamp != self.stamp[e.cell as usize] || self.arrival[e.cell as usize].is_finite()
            })
            && self
                .embers
                .iter()
                .all(|e| self.arrival[e.cell as usize].is_finite())
            && (!self.has_open_frontier()
                || (self.schedule.is_empty() && self.next_expiry().is_infinite()))
    }

    /// Some burned cell still borders unburned, burnable fuel.
    fn has_open_frontier(&self) -> bool {
        self.frontier.iter().any(|&a| {
            (0..STENCIL.len()).any(|k| {
                self.neighbor(a as usize, k).is_some_and(|b| {
                    self.arrival[b].is_infinite() && !self.spread_of_fuel_is_zero(b)
                })
            })
        })
    }

    /// Dead fuel moisture (fraction) per cell for class 0 (1-h), 1 (10-h) or 2 (100-h): the
    /// modeled state with the moisture model on, otherwise the weather's value.
    pub fn dead_moisture(&self, class: usize) -> Vec<f32> {
        let class = class.min(2);
        if self.dead.is_empty() {
            let m = &self.weather.moisture;
            let v = [m.dead_1h, m.dead_10h, m.dead_100h][class] as f32;
            vec![v; self.land.len()]
        } else {
            self.dead.iter().map(|d| d[class]).collect()
        }
    }

    /// The moisture model's state at the current time (`None` with the model off), to
    /// save a fuel spin-up and continue from it later with [`Self::try_resume_moisture`].
    pub fn moisture_state(&self) -> Option<MoistureState> {
        (!self.dead.is_empty()).then(|| MoistureState {
            time: self.now,
            updated: self.moisture_time,
            next_update: self.next_moisture,
            rain_start: self.rain_start,
            dead: self.dead.clone(),
        })
    }

    /// Jump a simulation that has not started burning to `state.time`, with the moisture
    /// model in `state`: weather changes scheduled at or before that time take effect (the
    /// last one is the weather now), and the moisture state replaces this one's. For a
    /// state taken from a simulation built the same way (landscape, weather, schedule and
    /// [`SimConfig::moisture_step`] and [`SimConfig::clock`]) and advanced to
    /// `state.time` before any ignition, the result is identical to advancing this one:
    /// before a fire, only the moisture model changes over time. Fire options (spotting,
    /// crown fire, acceleration, seed) don't affect the moisture model, so they may differ.
    ///
    /// Rejects a simulation with the moisture model off, any burned cell, ember or
    /// pending treatment expiry; a state of the wrong size, before the current time, or
    /// whose clock is not finite or not ahead of `state.updated`.
    pub fn try_resume_moisture(&mut self, state: MoistureState) -> Result<(), SimError> {
        let bad = |why: &'static str| Err(SimError::MoistureState(why));
        if self.dead.is_empty() {
            return bad("the moisture model is off");
        }
        if state.dead.len() != self.land.len() {
            return bad("state has a different number of cells");
        }
        if self.burned_cells > 0 || !self.embers.is_empty() || self.next_expiry().is_finite() {
            return bad("the simulation has started (burned cells, embers or treatments)");
        }
        let times = [state.time, state.updated, state.next_update];
        if times.iter().any(|t| !t.is_finite())
            || state
                .rain_start
                .is_some_and(|t| !t.is_finite() || t > state.time)
            || state.updated > state.time
            || state.next_update <= state.time
        {
            return bad("state clock is not consistent");
        }
        if state.time < self.now {
            return bad("state is earlier than the simulation");
        }
        if state
            .dead
            .iter()
            .flatten()
            .any(|m| !m.is_finite() || *m < 0.0)
        {
            return bad("state has a negative or non-finite moisture");
        }
        let due = self.schedule.partition_point(|(t, _)| *t <= state.time);
        if let Some((_, w)) = self.schedule.drain(..due).next_back() {
            self.weather = w;
        }
        self.now = state.time;
        self.moisture_time = state.updated;
        self.next_moisture = state.next_update;
        self.rain_start = state.rain_start;
        self.dead = state.dead;
        self.recompute_all_spread();
        Ok(())
    }

    /// Dead fuel moisture (fraction) of one cell; see [`Self::dead_moisture`].
    pub fn dead_moisture_at(&self, i: usize, class: usize) -> f64 {
        let class = class.min(2);
        match self.dead.get(i) {
            Some(d) => d[class] as f64,
            None => {
                let m = &self.weather.moisture;
                [m.dead_1h, m.dead_10h, m.dead_100h][class]
            }
        }
    }

    /// Air temperature (°C) and relative humidity (%) at time `t` under the current weather.
    pub fn air_at(&self, t: f64) -> (f64, f64) {
        match &self.weather.diurnal {
            Some(c) => c.at(self.config.clock.at(t).1),
            None => (self.weather.air_temperature, self.weather.relative_humidity),
        }
    }

    /// Head fire rate of spread (m/min) under current conditions, per cell, including
    /// torching and crowning.
    pub fn rate_of_spread(&self) -> Vec<f32> {
        self.spread.iter().map(|s| s.ros_at(s.heading)).collect()
    }

    /// Burn state of every cell at the current time.
    pub fn burn_state(&self) -> Vec<u8> {
        let now = self.now;
        self.arrival
            .iter()
            .zip(&self.dwell)
            .map(|(&t, &d)| {
                if t > now {
                    BurnState::Unburned as u8
                } else if now < t + d as f64 {
                    BurnState::Burning as u8
                } else {
                    BurnState::Burned as u8
                }
            })
            .collect()
    }

    /// Schedule a weather change at absolute time `at` (minutes).
    ///
    /// # Panics
    /// On the errors [`Self::try_schedule_weather`] returns.
    pub fn schedule_weather(&mut self, at: f64, weather: Weather) {
        if let Err(e) = self.try_schedule_weather(at, weather) {
            panic!("schedule_weather: {e}");
        }
    }

    /// Schedule a weather change at absolute time `at` (minutes). Rejects a NaN time (it
    /// would sort ahead of every later change and block them) and a weather that fails
    /// [`Weather::validate`]. A time already past applies at the next `advance`.
    pub fn try_schedule_weather(&mut self, at: f64, weather: Weather) -> Result<(), SimError> {
        if at.is_nan() {
            return Err(SimError::InvalidTime {
                what: "weather change time",
                value: at,
            });
        }
        weather.validate(self.land.len())?;
        let pos = self.schedule.partition_point(|(t, _)| *t <= at);
        self.schedule.insert(pos, (at, weather));
        Ok(())
    }

    /// Change weather immediately.
    ///
    /// # Panics
    /// If `weather` fails [`Weather::validate`] for this landscape.
    pub fn set_weather(&mut self, weather: Weather) {
        if let Err(e) = self.try_set_weather(weather) {
            panic!("set_weather: {e}");
        }
    }

    /// Change weather immediately, or reject a weather that fails [`Weather::validate`].
    pub fn try_set_weather(&mut self, weather: Weather) -> Result<(), SimError> {
        weather.validate(self.land.len())?;
        self.apply_weather(weather);
        Ok(())
    }

    fn apply_weather(&mut self, weather: Weather) {
        // Dead fuels dried (or wetted) under the old weather up to now.
        self.update_moisture(self.now);
        self.rain_start = if weather.precipitation > 0.0 {
            self.rain_start.or(Some(self.now))
        } else {
            None
        };
        self.weather = weather;
        let old = self.spread.clone();
        self.recompute_all_spread();
        self.rebuild_frontier(&|i| old[i]);
    }

    /// Ignite a cell at the current time. Returns false if it is unburnable or already burned.
    pub fn ignite(&mut self, x: usize, y: usize) -> bool {
        if x >= self.land.width() || y >= self.land.height() {
            return false;
        }
        let i = self.land.index(x, y);
        if self.arrival[i].is_finite() || self.spread[i].ros <= 0.0 {
            return false;
        }
        self.burn(i, self.now, None);
        true
    }

    /// Apply a treatment to cells. Treatments on burned cells are ignored. Re-applying a
    /// wet line or retardant to a cell that already has it restarts its duration.
    pub fn apply_treatment(&mut self, cells: &[(usize, usize)], kind: Treatment) {
        let duration = match kind {
            Treatment::Wetline => self.config.wetline_duration,
            Treatment::Retardant => self.config.retardant_duration,
            _ => f64::INFINITY,
        };
        let until = self.now + duration.max(0.0);
        let mut changed = Vec::with_capacity(cells.len());
        for &(x, y) in cells {
            if x >= self.land.width() || y >= self.land.height() {
                continue;
            }
            let i = self.land.index(x, y);
            if self.arrival[i] <= self.now {
                continue;
            }
            self.treated_until[i] = until;
            if until.is_finite() {
                self.expiries.push(Event {
                    time: until,
                    cell: i as u32,
                    stamp: 0,
                });
            }
            if self.treatment[i] != kind as u8 {
                changed.push(i);
            }
        }
        self.retreat(&changed, kind);
    }

    /// Time of the next pending treatment expiry (`inf` if none).
    fn next_expiry(&self) -> f64 {
        self.expiries
            .iter()
            .filter(|e| self.treated_until[e.cell as usize] == e.time)
            .map(|e| e.time)
            .fold(f64::INFINITY, f64::min)
    }

    /// Set the treatment of unburned cells (by index) and re-time the edges that change.
    fn retreat(&mut self, cells: &[usize], kind: Treatment) {
        let mut old: HashMap<usize, (CellSpread, f32)> = HashMap::new();
        for &i in cells {
            if self.arrival[i] <= self.now || self.treatment[i] == kind as u8 {
                continue;
            }
            old.entry(i)
                .or_insert((self.spread[i], self.barrier_width[i]));
            self.treatment[i] = kind as u8;
            self.barrier_width[i] = self.compute_barrier_width(i);
            self.spread[i] = self.cell_spread(i);
        }
        if old.is_empty() {
            return;
        }
        // Edges whose travel time can change: those ending at, or crossing, a changed cell.
        let (w, h) = (self.land.width() as i32, self.land.height() as i32);
        let mut targets: Vec<usize> = Vec::new();
        for &i in old.keys() {
            let (x, y) = ((i % w as usize) as i32, (i / w as usize) as i32);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w && ny < h {
                        targets.push((ny * w + nx) as usize);
                    }
                }
            }
        }
        targets.sort_unstable();
        targets.dedup();
        targets.retain(|&b| self.arrival[b].is_infinite());
        let old_spread = |c: usize| old.get(&c).map_or(self.spread[c], |o| o.0);
        let old_width = |c: usize| old.get(&c).map_or(self.barrier_width[c], |o| o.1);
        let checkpoints = self.checkpoints(&targets, &old_spread, &old_width);
        self.retime(&targets, checkpoints);
    }

    /// Advance the simulation by `minutes`, processing every ignition in time order.
    ///
    /// # Panics
    /// On the errors [`Self::try_advance`] returns.
    pub fn advance(&mut self, minutes: f64) {
        if let Err(e) = self.try_advance(minutes) {
            panic!("advance: {e}");
        }
    }

    /// Advance the simulation by `minutes`, which must be finite and not negative. An
    /// infinite step would never return with the moisture model on (its clock always has a
    /// next update), so it is rejected rather than treated as "run to the end".
    pub fn try_advance(&mut self, minutes: f64) -> Result<(), SimError> {
        if !(minutes.is_finite() && minutes >= 0.0) {
            return Err(SimError::InvalidTime {
                what: "advance step (minutes)",
                value: minutes,
            });
        }
        let target = self.now + minutes;
        loop {
            let next_weather = self.schedule.first().map_or(f64::INFINITY, |(t, _)| *t);
            let next_event = loop {
                match self.heap.peek() {
                    Some(e)
                        if e.stamp != self.stamp[e.cell as usize]
                            || self.arrival[e.cell as usize].is_finite() =>
                    {
                        self.heap.pop();
                    }
                    Some(e) => break e.time,
                    None => break f64::INFINITY,
                }
            };
            let next_ember = self.embers.peek().map_or(f64::INFINITY, |e| e.time);
            let next_expiry = loop {
                match self.expiries.peek() {
                    Some(e) if self.treated_until[e.cell as usize] != e.time => {
                        self.expiries.pop();
                    }
                    Some(e) => break e.time,
                    None => break f64::INFINITY,
                }
            };
            let next_weather = next_weather.min(self.next_moisture);
            if next_event <= target
                && next_event <= next_weather
                && next_event <= next_ember
                && next_event <= next_expiry
            {
                let e = self.heap.pop().expect("peeked");
                let src = self.source[e.cell as usize];
                self.burn(
                    e.cell as usize,
                    e.time,
                    (src != u32::MAX).then_some(src as usize),
                );
            } else if next_ember <= target
                && next_ember <= next_weather
                && next_ember <= next_expiry
            {
                let e = self.embers.pop().expect("peeked");
                self.land_ember(e);
            } else if next_expiry <= target && next_expiry <= next_weather {
                let mut cells = Vec::new();
                while let Some(e) = self.expiries.peek()
                    && e.time == next_expiry
                {
                    let i = e.cell as usize;
                    self.expiries.pop();
                    if self.treated_until[i] == next_expiry {
                        self.treated_until[i] = f64::INFINITY;
                        cells.push(i);
                    }
                }
                self.now = self.now.max(next_expiry);
                self.retreat(&cells, Treatment::None);
            } else if next_weather <= target {
                if self
                    .schedule
                    .first()
                    .is_some_and(|(t, _)| *t <= next_weather)
                {
                    let (t, w) = self.schedule.remove(0);
                    self.now = self.now.max(t);
                    self.apply_weather(w);
                } else {
                    self.now = self.now.max(next_weather);
                    self.update_moisture(next_weather);
                    let old = self.spread.clone();
                    self.recompute_all_spread();
                    self.rebuild_frontier(&|i| old[i]);
                }
            } else {
                break;
            }
        }
        self.now = target;
        Ok(())
    }

    // ---- internals -------------------------------------------------------------------

    fn spread_of_fuel_is_zero(&self, i: usize) -> bool {
        catalog()
            .get(self.land.fuel[i])
            .is_none_or(|fm| !fm.is_burnable())
    }

    fn compute_barrier_width(&self, i: usize) -> f32 {
        if self.spread_of_fuel_is_zero(i) {
            // Roads are usually much narrower than a cell; other non-burnable land (water,
            // rock, towns) spans the cell.
            let w = if self.land.fuel[i] == NB_URBAN {
                self.config.road_width
            } else {
                self.land.cell_size()
            };
            return w as f32;
        }
        match Treatment::from_u8(self.treatment[i]) {
            Some(Treatment::Handline) => self.config.handline_width as f32,
            Some(Treatment::DozerLine) => self.config.dozer_width as f32,
            _ => 0.0,
        }
    }

    fn cell_spread(&self, i: usize) -> CellSpread {
        let land = &self.land;
        let Some(_) = catalog().get(land.fuel[i]) else {
            return CellSpread::default();
        };
        let treat = self.treatment[i];
        if Treatment::from_u8(treat).is_some_and(Treatment::is_line) {
            return CellSpread::default();
        }
        let bed = &self.beds[self.bed_of[i] as usize];
        if !bed.is_burnable() {
            return CellSpread::default();
        }
        let (speed, from) = self.wind_at(i);
        let midflame = self.waf[i] as f64 * speed * FTPM_PER_MPS;
        let heading = (from + 180.0).to_radians();
        let s = bed.spread(
            midflame,
            heading,
            land.tan_slope[i] as f64,
            land.upslope[i] as f64,
            self.config.wind_limit,
        );
        let factor = self.treatment_factor(i) * self.config.ros_adjustment[land.fuel[i] as usize];
        let mut cell = CellSpread {
            ros: (s.ros_head * M_PER_FT * factor) as f32,
            heading: s.heading as f32,
            ecc: s.eccentricity as f32,
            intensity_per_ros: (s.reaction_intensity * s.residence_time / 60.0) as f32,
            residence: s.residence_time as f32,
            ..Default::default()
        };
        let canopy = Canopy {
            cover: land.canopy_cover[i] as f64,
            height: land.canopy_height[i] as f64,
            base_height: land.canopy_base_height[i] as f64,
            bulk_density: land.canopy_bulk_density[i] as f64,
            foliar_moisture: self.weather.foliar_moisture,
        };
        if self.config.crown_fire && canopy.bulk_density > 0.0 && canopy.height > canopy.base_height
        {
            let c = CrownFire::new(
                bed,
                &s,
                &self.beds[self.crown_bed_of[i] as usize],
                self.waf[i] as f64,
                speed * FTPM_PER_MPS,
                heading,
                land.tan_slope[i] as f64,
                land.upslope[i] as f64,
                &canopy,
                self.config.wind_limit,
            );
            // Wet crown fuel (fuel model 10 past extinction) has crown_ros == 0. The spread
            // engine keeps those cells as surface fire (Byram flame length) rather than
            // emitting torching/Thomas flame lengths.
            if c.crown_ros > 0.0 {
                cell.crown_ros = (c.crown_ros * M_PER_FT) as f32;
                cell.crown_heading = c.crown_heading as f32;
                cell.crown_ecc = c.crown_eccentricity as f32;
                cell.r_initiation = (c.r_initiation * M_PER_FT) as f32;
                cell.r_sa = (c.r_sa * M_PER_FT) as f32;
                cell.active = c.active;
                cell.canopy_intensity_per_ros = (c.canopy_hpa / 60.0) as f32;
            }
        }
        cell
    }

    /// Fraction of its equilibrium rate a fire reaches `age` minutes after it started.
    #[inline]
    fn accel_factor(&self, age: f64) -> f64 {
        let a = self.config.acceleration;
        if a <= 0.0 {
            1.0
        } else {
            1.0 - (-a * age.max(0.0)).exp()
        }
    }

    /// Flame length multiplier for a fire of `age`: intensity scales with the acceleration
    /// factor, and flame length goes as intensity^0.46 (Byram) or ^(2/3) (Thomas, crown).
    #[inline]
    fn flame_scale(&self, crown: CrownState, age: f64) -> f64 {
        let g = self.accel_factor(age);
        if g >= 1.0 {
            return 1.0;
        }
        match crown {
            CrownState::Surface => g.powf(0.46),
            _ => g.powf(2.0 / 3.0),
        }
    }

    /// Distance, in minutes at the equilibrium rate, that a fire covers between ages `t0`
    /// and `t1` (the integral of the acceleration factor).
    fn accel_distance(&self, t0: f64, t1: f64) -> f64 {
        let a = self.config.acceleration;
        if a <= 0.0 {
            return t1 - t0;
        }
        let (t0, t1) = (t0.max(0.0), t1.max(0.0));
        (t1 - t0) - ((-a * t0).exp() - (-a * t1).exp()) / a
    }

    /// Minutes an accelerating fire of `age` needs to cover `base` equilibrium minutes:
    /// solves `accel_distance(age, age + x) = base` by Newton's method, starting from the
    /// upper bound `base + e^(-a age) / a` (the function is convex, so it converges
    /// monotonically).
    fn accelerated(&self, base: f64, age: f64) -> f64 {
        let a = self.config.acceleration;
        if a <= 0.0 || !base.is_finite() || base <= 0.0 {
            return base;
        }
        let e0 = (-a * age.max(0.0)).exp();
        if e0 < 1e-9 {
            return base;
        }
        let mut x = base + e0 / a;
        for _ in 0..60 {
            let ex = (-a * x).exp();
            let f = x - e0 * (1.0 - ex) / a - base;
            let df = 1.0 - e0 * ex;
            if df <= 0.0 {
                break;
            }
            let step = f / df;
            x -= step;
            if step.abs() <= 1e-12 * (1.0 + x) {
                break;
            }
        }
        x
    }

    /// 20-ft wind (speed m/s, from-direction degrees) at cell `i`.
    fn wind_at(&self, i: usize) -> (f64, f64) {
        match &self.weather.wind_grid {
            Some(g) => (g.0[i] as f64, g.1[i] as f64),
            None => (self.weather.wind_speed, self.weather.wind_from),
        }
    }

    /// Multiplier on spread rate (and ember ignition) from wetline or retardant.
    fn treatment_factor(&self, i: usize) -> f64 {
        match Treatment::from_u8(self.treatment[i]) {
            Some(Treatment::Wetline) => self.config.wetline_factor,
            Some(Treatment::Retardant) => self.config.retardant_factor,
            _ => 1.0,
        }
    }

    /// Launch embers from cell `i`, which ignited at `t`. Embers are released while the
    /// cell burns, fly downwind, and land up to the Albini maximum spotting distance.
    ///
    /// Active crown fires loft embers through Albini's crown plume model; surface fires use
    /// his surface fire model with the surface flame length. Torching fires use the surface
    /// model too, or with [`SimConfig::torching_tree_spotting`] his torching-tree model.
    /// With [`SimConfig::spot_terrain`] the distance gets behave's ridge/valley correction.
    fn launch_embers(&mut self, i: usize, t: f64, b: &Behavior) {
        let cfg = &self.config;
        if !cfg.spotting || cfg.ember_rate <= 0.0 || b.intensity <= 0.0 {
            return;
        }
        let (speed, from) = self.wind_at(i);
        let land = &self.land;
        let intensity_kw = b.intensity as f64 * KW_PER_M_PER_BTU_FT_S;
        let downwind = (from + 180.0).to_radians();
        let mut d_max = if b.crown == CrownState::Crowning {
            active_crown_max_spot_distance(land.canopy_height[i] as f64, intensity_kw, speed)
        } else {
            let fuel_depth = catalog()
                .get(land.fuel[i])
                .map_or(0.0, |f| f.depth / FT_PER_M);
            let cover = (land.canopy_height[i] as f64).max(fuel_depth);
            if b.crown == CrownState::Torching && cfg.torching_tree_spotting {
                torching_trees_max_spot_distance(
                    cfg.torching_species,
                    cfg.torching_dbh,
                    land.canopy_height[i] as f64,
                    cfg.torching_trees,
                    speed,
                    cover,
                )
            } else {
                surface_fire_max_spot_distance(b.surface_flame_length as f64, speed, cover)
            }
        };
        if cfg.spot_terrain
            && d_max > 0.0
            && let Some(rv) = ridge_valley(land, i, downwind, cfg.spot_terrain_half_length)
        {
            d_max = mountain_spot_distance(d_max, &rv).max(0.0);
        }
        let cs = land.cell_size();
        // Embers that land within the spread stencil add nothing the spread doesn't.
        let d_min = 2.5 * cs;
        if d_max <= d_min {
            return;
        }
        let intensity_mw = intensity_kw / 1e3;
        let mut rng = Rng::keyed(cfg.seed, i as u64, 0);
        let n = rng.poisson(cfg.ember_rate * intensity_mw);
        let sigma = cfg.ember_spread_deg.to_radians();
        let tail = 1.0 - (-1.0 / EMBER_DISTANCE_SCALE).exp();
        let (w, h) = (land.width() as f64, land.height() as f64);
        let (x0, y0) = (
            (i % land.width()) as f64 + 0.5,
            (i / land.width()) as f64 + 0.5,
        );
        let dwell = self.dwell[i] as f64;
        for _ in 0..n {
            // Draw everything up front so each ember consumes the same numbers.
            let frac = -EMBER_DISTANCE_SCALE * (1.0 - rng.uniform() * tail).ln();
            let theta = downwind + sigma * rng.normal();
            let release = t + rng.uniform() * dwell;
            let key = rng.next_u64() as u32;
            let d = d_max * frac;
            if d < d_min {
                continue;
            }
            let (x, y) = (x0 + d * theta.sin() / cs, y0 - d * theta.cos() / cs);
            if x < 0.0 || y < 0.0 || x >= w || y >= h {
                continue;
            }
            let cell = land.index(x as usize, y as usize);
            let flight = d / (speed * 60.0);
            self.embers.push(Event {
                time: release + flight + cfg.spot_delay,
                cell: cell as u32,
                stamp: key,
            });
            self.embers_launched += 1;
        }
    }

    /// An ember lands: it may ignite the cell (Schroeder ignition probability).
    fn land_ember(&mut self, e: Event) {
        let c = e.cell as usize;
        if self.arrival[c].is_finite() || self.spread[c].ros <= 0.0 {
            return;
        }
        let dead_1h = self
            .dead
            .get(c)
            .map_or(self.weather.moisture.dead_1h, |d| d[0] as f64);
        let p = firebrand_ignition_probability(
            self.air_at(e.time).0,
            self.land.canopy_cover[c] as f64,
            dead_1h,
        ) * self.treatment_factor(c);
        let mut rng = Rng::keyed(self.config.seed, c as u64, 1 + e.stamp as u64);
        if rng.uniform() < p {
            self.burn(c, e.time, None);
            self.spot_fires += 1;
        }
    }

    /// Start the moisture model: 1-h fuels at their equilibrium now (or at the NFDRS rain
    /// value if it is raining), slower fuels at the weather's values.
    fn init_moisture(&mut self) {
        let m = self.weather.moisture;
        let (sun, (t, rh)) = (self.config.clock.sun(self.now), self.air_at(self.now));
        if self.weather.precipitation > 0.0 {
            self.rain_start = Some(self.now);
        }
        let raining = self.rain_start.is_some();
        self.dead = (0..self.land.len())
            .map(|i| {
                let (tf, hf) = fuel_level(t, rh, self.exposure(i, sun));
                [
                    if raining {
                        rain_boundary(0, 0.0) as f32
                    } else {
                        emc_simard(tf, hf) as f32
                    },
                    m.dead_10h as f32,
                    m.dead_100h as f32,
                ]
            })
            .collect();
        self.moisture_time = self.now;
        self.next_moisture = self.now + self.config.moisture_step.max(1.0);
    }

    /// Solar exposure of cell `i`'s fuels with the sun at `sun`.
    fn exposure(&self, i: usize, sun: (f64, f64)) -> f64 {
        solar_exposure(
            sun,
            self.land.tan_slope[i] as f64,
            self.land.upslope[i] as f64,
            self.weather.cloud_cover,
            self.land.canopy_cover[i] as f64,
        )
    }

    /// Bring the moisture state up to time `to` under the current weather, using the
    /// conditions at the middle of the interval. While it rains every class relaxes toward
    /// its rain value instead of the EMC. Moves the update clock past `to`.
    fn update_moisture(&mut self, to: f64) {
        if self.dead.is_empty() || to <= self.moisture_time {
            return;
        }
        let dt = to - self.moisture_time;
        let mid = self.moisture_time + 0.5 * dt;
        let (sun, (t, rh)) = (self.config.clock.sun(mid), self.air_at(mid));
        let decay = TIMELAG_MIN.map(|tau| (-dt / tau).exp());
        let n = self.dead.len();
        if let Some(start) = self.rain_start {
            let hours = (mid - start) / 60.0;
            let wet = [0, 1, 2].map(|k| rain_boundary(k, hours));
            for d in &mut self.dead {
                for k in 0..3 {
                    d[k] = (wet[k] + (d[k] as f64 - wet[k]) * decay[k]) as f32;
                }
            }
            return self.finish_moisture_update(to);
        }
        for i in 0..n {
            let (tf, hf) = fuel_level(t, rh, self.exposure(i, sun));
            let e = emc_simard(tf, hf);
            let d = &mut self.dead[i];
            for k in 0..3 {
                d[k] = (e + (d[k] as f64 - e) * decay[k]) as f32;
            }
        }
        self.finish_moisture_update(to);
    }

    fn finish_moisture_update(&mut self, to: f64) {
        self.moisture_time = to;
        let step = self.config.moisture_step.max(1.0);
        while self.next_moisture <= to {
            self.next_moisture += step;
        }
    }

    /// Dead moisture of cell `i` as used for its fuelbed.
    #[inline]
    fn cell_dead(&self, i: usize) -> [f64; 3] {
        match self.dead.get(i) {
            Some(d) => {
                d.map(|m| (m as f64 / DEAD_MOISTURE_QUANTUM).round() * DEAD_MOISTURE_QUANTUM)
            }
            None => {
                let m = &self.weather.moisture;
                [m.dead_1h, m.dead_10h, m.dead_100h]
            }
        }
    }

    fn recompute_all_spread(&mut self) {
        // A fuelbed depends only on (fuel model, moisture): build each distinct one once.
        // Indices are assigned in cell order, so the result is deterministic.
        let w = self.weather.moisture;
        let n = self.land.len();
        let mut index: HashMap<(u8, [u64; 3]), u32> = HashMap::new();
        let mut specs: Vec<(u8, Moisture)> = Vec::new();
        let mut intern = |f: u8, d: [f64; 3]| -> u32 {
            *index.entry((f, d.map(f64::to_bits))).or_insert_with(|| {
                specs.push((
                    f,
                    Moisture::new(d[0], d[1], d[2], w.live_herb, w.live_woody),
                ));
                (specs.len() - 1) as u32
            })
        };
        let mut bed_of = vec![u32::MAX; n];
        let mut crown_bed_of = vec![u32::MAX; n];
        for i in 0..n {
            let f = self.land.fuel[i];
            if catalog().get(f).is_none() {
                continue;
            }
            let d = self.cell_dead(i);
            bed_of[i] = intern(f, d);
            if self.config.crown_fire {
                crown_bed_of[i] = intern(CROWN_FUEL_MODEL, d);
            }
        }
        let build = |(f, m): &(u8, Moisture)| {
            catalog()
                .get(*f)
                .map_or_else(Fuelbed::default, |fm| Fuelbed::new(fm, m))
        };
        #[cfg(feature = "parallel")]
        let beds = specs.par_iter().map(build).collect();
        #[cfg(not(feature = "parallel"))]
        let beds = specs.iter().map(build).collect();
        self.beds = beds;
        self.bed_of = bed_of;
        self.crown_bed_of = crown_bed_of;
        let n = self.land.len();
        let this = &*self;
        #[cfg(feature = "parallel")]
        let spread: Vec<CellSpread> = (0..n)
            .into_par_iter()
            .map(|i| this.cell_spread(i))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let spread: Vec<CellSpread> = (0..n).map(|i| this.cell_spread(i)).collect();
        self.spread = spread;
    }

    /// Travel time (min) from burning cell `a` to cell `b` via stencil offset `k`.
    ///
    /// `width(c)` gives the barrier width of cell `c` (0 if passable). Paths that cross
    /// barrier cells are open only if the source's flame length in that direction is long
    /// enough to breach the barrier.
    ///
    /// The path is charged by the cells it runs through, at each cell's rate in the edge's
    /// direction:
    /// - Adjacent and diagonal edges: half the length in `a`, half in `b`. A diagonal
    ///   passes between two corner cells; it is open if either corner is open, needs a
    ///   breach if both are barriers, and is blocked if neither is open and one is
    ///   passable but cannot spread fire (rate 0: a wet line or retardant with factor 0, or
    ///   fuel too wet to burn).
    /// - Knight moves run a quarter of their length through each of four cells: `a`, the
    ///   cell beside `a`, the cell beside `b`, then `b`. A passable intermediate cell is
    ///   charged at its own rate, so a wet line or retardant slows the edge as much as it
    ///   would slow fire entering the cell, and a rate of 0 blocks it. A barrier cell
    ///   (breached, so the flames jump it) is charged at the rate of the endpoint beside
    ///   it. Over uniform fuel this is the same as half the length in each endpoint.
    /// - Breach jumps (`(0, 2)`, `(2, 2)`, ...) exist only to cross a barrier cell, which
    ///   is charged to the endpoints as before.
    ///
    /// Returns the time at the *equilibrium* rate; callers convert it with
    /// [`Self::accelerated`]. `age` is the age of `a`'s fire at departure, which scales the
    /// flame length used for breaching.
    #[inline]
    fn travel(
        &self,
        a: usize,
        b: usize,
        k: usize,
        sp: &impl Fn(usize) -> CellSpread,
        width: &impl Fn(usize) -> f32,
        age: f64,
    ) -> f64 {
        let (dx, dy) = STENCIL[k];
        let w = self.land.width() as i64;
        let (ax, ay) = ((a as i64) % w, (a as i64) / w);
        let cell = |x: i64, y: i64| (y * w + x) as usize;
        let (sx, sy) = (dx.signum() as i64, dy.signum() as i64);
        let azimuth = (dx as f32).atan2(-dy as f32);
        let (sa, sb) = (sp(a), sp(b));
        let (ra, rb) = (sa.ros_at(azimuth), sb.ros_at(azimuth));
        if ra <= 0.0 || rb <= 0.0 {
            return f64::INFINITY;
        }
        // Cells the path runs through between `a` and `b` (knight moves: beside `a`, then
        // beside `b`), and the width of the barrier the edge has to cross (0 = none).
        let mut between: Option<[usize; 2]> = None;
        let crossing = match (dx.abs(), dy.abs()) {
            (1, 1) => {
                let corners = [cell(ax + sx, ay), cell(ax, ay + sy)];
                let open = |c: usize| width(c) <= 0.0 && sp(c).ros_at(azimuth) > 0.0;
                if corners.iter().any(|&c| open(c)) {
                    0.0
                } else if corners.iter().any(|&c| width(c) <= 0.0) {
                    return f64::INFINITY; // squeezes past a cell that cannot burn
                } else {
                    width(corners[0]).min(width(corners[1]))
                }
            }
            (2, 1) => {
                let c = [cell(ax + sx, ay), cell(ax + sx, ay + sy)];
                between = Some(c);
                width(c[0]).max(width(c[1]))
            }
            (1, 2) => {
                let c = [cell(ax, ay + sy), cell(ax + sx, ay + sy)];
                between = Some(c);
                width(c[0]).max(width(c[1]))
            }
            (0, 2) | (2, 0) | (2, 2) => {
                let mid = width(cell(ax + sx, ay + sy));
                if mid <= 0.0 {
                    return f64::INFINITY; // only used to jump barriers
                }
                mid
            }
            _ => 0.0,
        };
        if crossing > 0.0 {
            let ba = sa.behavior_at(azimuth);
            let flame = ba.flame_length as f64 * self.flame_scale(ba.crown, age);
            if flame * self.config.breach_factor < crossing as f64 {
                return f64::INFINITY;
            }
        }
        let length = self.land.cell_size() * ((dx * dx + dy * dy) as f64).sqrt();
        let Some([c1, c2]) = between else {
            return 0.5 * length / ra as f64 + 0.5 * length / rb as f64;
        };
        let rate = |c: usize, beside: f32| {
            if width(c) > 0.0 {
                beside
            } else {
                sp(c).ros_at(azimuth)
            }
        };
        let (r1, r2) = (rate(c1, ra), rate(c2, rb));
        if r1 <= 0.0 || r2 <= 0.0 {
            return f64::INFINITY;
        }
        let quarter = 0.25 * length;
        quarter / ra as f64 + quarter / r1 as f64 + quarter / r2 as f64 + quarter / rb as f64
    }

    #[inline]
    fn neighbor(&self, i: usize, k: usize) -> Option<usize> {
        let (dx, dy) = STENCIL[k];
        let w = self.land.width() as i32;
        let (x, y) = ((i % w as usize) as i32 + dx, (i / w as usize) as i32 + dy);
        (x >= 0 && y >= 0 && x < w && y < self.land.height() as i32).then(|| (y * w + x) as usize)
    }

    fn burn(&mut self, i: usize, t: f64, src: Option<usize>) {
        self.arrival[i] = t;
        self.origin[i] = src.map_or(t, |a| self.origin[a]);
        self.burned_cells += 1;
        let s = self.spread[i];
        let azimuth = match src {
            Some(a) => {
                let (ax, ay) = (
                    (a % self.land.width()) as f32,
                    (a / self.land.width()) as f32,
                );
                let (bx, by) = (
                    (i % self.land.width()) as f32,
                    (i / self.land.width()) as f32,
                );
                (bx - ax).atan2(ay - by)
            }
            None => s.heading,
        };
        let mut b = s.behavior_at(azimuth);
        let ros = b.ros;
        let age = t - self.origin[i];
        b.intensity *= self.accel_factor(age) as f32;
        b.flame_length *= self.flame_scale(b.crown, age) as f32;
        b.surface_flame_length *= self.flame_scale(CrownState::Surface, age) as f32;
        self.flame_length[i] = b.flame_length;
        self.intensity[i] = (b.intensity as f64 * KW_PER_M_PER_BTU_FT_S) as f32;
        self.crown_state[i] = b.crown as u8;
        // Display/observation dwell: the longer of flame residence and front crossing time.
        let crossing = if ros > 0.0 {
            self.land.cell_size() as f32 / ros
        } else {
            0.0
        };
        self.dwell[i] = s.residence.max(crossing);
        self.frontier.push(i as u32);
        self.progress.insert(
            i,
            EdgeProgress {
                since: t,
                done: [0.0; STENCIL.len()],
            },
        );
        self.launch_embers(i, t, &b);

        let sp = |c: usize| self.spread[c];
        let width = |c: usize| self.barrier_width[c];
        let mut pushes = [(0usize, 0.0f64); STENCIL.len()];
        let mut n_push = 0;
        for k in 0..STENCIL.len() {
            let Some(b) = self.neighbor(i, k) else {
                continue;
            };
            if self.arrival[b].is_finite() {
                continue;
            }
            let base = self.travel(i, b, k, &sp, &width, age);
            // An accelerating fire never beats its equilibrium time (`accelerated` returns
            // at least `base`), so an edge that can't win at `base` skips the solve.
            if t + base >= self.tentative[b] {
                continue;
            }
            let cand = t + self.accelerated(base, age);
            if cand < self.tentative[b] {
                pushes[n_push] = (b, cand);
                n_push += 1;
            }
        }
        for &(b, cand) in &pushes[..n_push] {
            self.tentative[b] = cand;
            self.source[b] = i as u32;
            self.stamp[b] = self.stamp[b].wrapping_add(1);
            self.heap.push(Event {
                time: cand,
                cell: b as u32,
                stamp: self.stamp[b],
            });
        }
    }

    /// Bring the edge progress of burned cell `a` up to `self.now` under the conditions
    /// that held since its last checkpoint (`spread`, `width`). Each edge's progress grows
    /// by the equilibrium-rate distance covered (which carries the fire's acceleration)
    /// over that period's travel time; a blocked edge (infinite time) makes none.
    fn checkpoint(
        &self,
        a: usize,
        spread: &impl Fn(usize) -> CellSpread,
        width: &impl Fn(usize) -> f32,
    ) -> EdgeProgress {
        let mut p = self.progress.get(a).copied().unwrap_or(EdgeProgress {
            since: self.arrival[a],
            done: [0.0; STENCIL.len()],
        });
        let now = self.now;
        if now <= p.since {
            return p;
        }
        let origin = self.origin[a];
        let age = p.since - origin;
        let covered = self.accel_distance(age, now - origin);
        for (k, done) in p.done.iter_mut().enumerate() {
            let Some(b) = self.neighbor(a, k) else {
                continue;
            };
            if self.arrival[b].is_finite() || *done >= 1.0 {
                continue;
            }
            let t = self.travel(a, b, k, spread, width, age);
            if t.is_finite() && t > 0.0 {
                *done += covered / t;
            }
        }
        p.since = now;
        p
    }

    /// Checkpoints (see [`Self::checkpoint`]) for every burned neighbor of `targets`.
    fn checkpoints(
        &self,
        targets: &[usize],
        spread: &impl Fn(usize) -> CellSpread,
        width: &impl Fn(usize) -> f32,
    ) -> Vec<(u32, EdgeProgress)> {
        let now = self.now;
        let mut sources: Vec<usize> = targets
            .iter()
            .flat_map(|&b| (0..STENCIL.len()).filter_map(move |k| self.neighbor(b, k)))
            .filter(|&a| self.arrival[a] <= now)
            .collect();
        sources.sort_unstable();
        sources.dedup();
        sources
            .into_iter()
            .map(|a| (a as u32, self.checkpoint(a, spread, width)))
            .collect()
    }

    /// Store `checkpoints` and re-time the unburned `targets` under current conditions.
    fn retime(&mut self, targets: &[usize], checkpoints: Vec<(u32, EdgeProgress)>) {
        for (a, p) in checkpoints {
            self.progress.insert(a as usize, p);
        }
        let updates: Vec<_> = targets.iter().map(|&b| (b, self.best_arrival(b))).collect();
        for (b, best) in updates {
            self.set_tentative(b, best);
        }
    }

    /// Best arrival time for unburned cell `b` under the current conditions, from each
    /// burned neighbor's edge progress (checkpointed at `self.now`).
    fn best_arrival(&self, b: usize) -> (f64, u32) {
        let now = self.now;
        let cur = |c: usize| self.spread[c];
        let cur_width = |c: usize| self.barrier_width[c];
        let mut best = (f64::INFINITY, u32::MAX);
        for k in 0..STENCIL.len() {
            // Reverse edge: neighbor `a = b + STENCIL[k]` reaches `b` via the opposite offset.
            let Some(a) = self.neighbor(b, k) else {
                continue;
            };
            if self.arrival[a] > now {
                continue;
            }
            let kk = opposite(k);
            let age_now = now - self.origin[a];
            let new_t = self.travel(a, b, kk, &cur, &cur_width, age_now);
            if new_t.is_infinite() {
                continue;
            }
            let done = self.progress.get(a).map_or(0.0, |p| p.done[kk]);
            let remaining = (1.0 - done).clamp(0.0, 1.0);
            let cand = now + self.accelerated(remaining * new_t, age_now);
            if cand < best.0 {
                best = (cand, a as u32);
            }
        }
        best
    }

    fn set_tentative(&mut self, b: usize, (t, src): (f64, u32)) {
        self.tentative[b] = t;
        self.source[b] = src;
        self.stamp[b] = self.stamp[b].wrapping_add(1);
        if t.is_finite() {
            self.heap.push(Event {
                time: t,
                cell: b as u32,
                stamp: self.stamp[b],
            });
        }
    }

    /// Recompute all pending arrivals after a global change of conditions.
    fn rebuild_frontier(&mut self, old_spread: &impl Fn(usize) -> CellSpread) {
        let mut targets = Vec::new();
        let mut keep = Vec::with_capacity(self.frontier.len());
        for &a in &self.frontier {
            let a = a as usize;
            let mut open = false;
            for k in 0..STENCIL.len() {
                if let Some(b) = self.neighbor(a, k)
                    && self.arrival[b].is_infinite()
                    && !self.spread_of_fuel_is_zero(b)
                {
                    open = true;
                    targets.push(b);
                }
            }
            if open {
                keep.push(a as u32);
            } else {
                self.progress.remove(a);
            }
        }
        self.frontier = keep;
        targets.sort_unstable();
        targets.dedup();
        let width = |c: usize| self.barrier_width[c];
        let checkpoints = self.checkpoints(&targets, old_spread, &width);
        self.retime(&targets, checkpoints);
    }
}
