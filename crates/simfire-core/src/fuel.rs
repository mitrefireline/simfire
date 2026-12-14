//! Standard fire behavior fuel models (Anderson 13, Scott & Burgan 40, non-burnable).

use crate::fuel_table::STANDARD_FUEL_MODELS;

/// A fire behavior fuel model, in the imperial units used by the Rothermel equations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FuelModel {
    /// LANDFIRE / BehavePlus fuel model number (1-13, 91-99, 101-204).
    pub number: u8,
    pub code: &'static str,
    pub name: &'static str,
    /// Fuel bed depth (ft).
    pub depth: f64,
    /// Dead fuel moisture of extinction (fraction).
    pub mx_dead: f64,
    /// Heat content of dead / live fuel (BTU/lb).
    pub heat_dead: f64,
    pub heat_live: f64,
    /// Fuel loads (lb/ft^2).
    pub load_1h: f64,
    pub load_10h: f64,
    pub load_100h: f64,
    pub load_herb: f64,
    pub load_woody: f64,
    /// Surface-area-to-volume ratios (ft^2/ft^3). 10-h and 100-h are fixed at 109 and 30.
    pub sav_1h: f64,
    pub sav_herb: f64,
    pub sav_woody: f64,
    /// Dynamic models transfer live herbaceous load to dead as it cures.
    pub dynamic: bool,
}

impl FuelModel {
    pub fn is_burnable(&self) -> bool {
        self.load_1h + self.load_10h + self.load_100h + self.load_herb + self.load_woody > 0.0
    }
}

/// Lookup table from fuel model number to fuel model, covering all 256 `u8` codes.
/// Unknown codes map to `None` (treated as non-burnable).
pub struct FuelCatalog {
    models: [Option<FuelModel>; 256],
}

impl FuelCatalog {
    pub fn standard() -> Self {
        let mut models = [None; 256];
        for m in STANDARD_FUEL_MODELS {
            models[m.number as usize] = Some(m);
        }
        Self { models }
    }

    pub fn get(&self, number: u8) -> Option<&FuelModel> {
        self.models[number as usize].as_ref()
    }

    pub fn iter(&self) -> impl Iterator<Item = &FuelModel> {
        self.models.iter().flatten()
    }
}

impl Default for FuelCatalog {
    fn default() -> Self {
        Self::standard()
    }
}

/// Fuel moisture by size class (fractions, e.g. 0.06 = 6%).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Moisture {
    pub dead_1h: f64,
    pub dead_10h: f64,
    pub dead_100h: f64,
    pub live_herb: f64,
    pub live_woody: f64,
}

impl Moisture {
    pub const fn new(d1: f64, d10: f64, d100: f64, herb: f64, woody: f64) -> Self {
        Self {
            dead_1h: d1,
            dead_10h: d10,
            dead_100h: d100,
            live_herb: herb,
            live_woody: woody,
        }
    }

    /// Scott & Burgan (2005) moisture scenarios: D1L1 (very low dead, fully cured) etc.
    pub const VERY_DRY: Self = Self::new(0.03, 0.04, 0.05, 0.30, 0.60); // D1L1
    pub const DRY: Self = Self::new(0.06, 0.07, 0.08, 0.60, 0.90); // D2L2
    pub const MODERATE: Self = Self::new(0.09, 0.10, 0.11, 0.90, 1.20); // D3L3
    pub const WET: Self = Self::new(0.12, 0.13, 0.14, 1.20, 1.50); // D4L4
}

impl Default for Moisture {
    fn default() -> Self {
        Self::DRY
    }
}
