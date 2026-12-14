//! SimFire core: a fast, deterministic wildfire spread engine.
//!
//! * [`surface`] - Rothermel/Albini surface fire behavior (validated against USFS behave)
//! * [`crown`] - crown fire initiation and spread (Scott & Reinhardt, from USFS behave)
//! * [`landscape`] - gridded fuels, terrain and canopy
//! * [`engine`] - event-driven minimum-travel-time fire spread with mitigations
//! * [`moisture`] - dead fuel moisture from weather, sun and terrain (NFDRS 1978 timelags)
//! * [`spotting`] - ember spotting distance and firebrand ignition (from USFS behave)
//! * [`wind`] - terrain-aware wind: mass-conserving solver ported from USFS WindNinja

pub mod crown;
pub mod engine;
pub mod fuel;
mod fuel_table;
pub mod landscape;
pub mod moisture;
pub mod procgen;
mod rng;
pub mod spotting;
pub mod surface;
pub mod wind;

pub use crown::{Canopy, CrownFire, FireType};
pub use engine::{
    BurnState, CrownState, MoistureState, SimConfig, SimError, Simulation, Treatment, Weather,
};
pub use fuel::{FuelCatalog, FuelModel, Moisture};
pub use landscape::{Landscape, LandscapeError};
pub use moisture::{Clock, DiurnalCycle};
pub use surface::{Fuelbed, Spread};
pub use wind::{Roughness, TerrainWind, WindConfig, WindError, WindField};
