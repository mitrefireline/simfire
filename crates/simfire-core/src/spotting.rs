//! Ember spotting.
//!
//! Ported from the USFS `behave` library (public domain), the engine of BehavePlus, and
//! checked against it case by case (`tests/spot_parity.rs`):
//! - maximum spotting distance over flat terrain from a surface fire (Albini 1979, 1983;
//!   `Spot::calculateSpottingDistanceFromSurfaceFire`), from torching trees (Albini 1979;
//!   `Spot::calculateSpottingDistanceFromTorchingTrees`) and from an active crown fire
//!   (Albini's crown plume model; `Spot::calculateSpottingDistanceFromActiveCrown`)
//! - the "mountain" correction of a flat-terrain distance for a source on a ridge/valley
//!   profile (Albini 1983; `Spot::spotDistanceMountainTerrain`), from the source's
//!   [`SpotLocation`] and the ridge-to-valley elevation difference and horizontal distance
//! - the probability that a firebrand ignites the fuel it lands in (Schroeder 1969;
//!   `Ignite::calculateFirebrandIgnitionProbability`)
//!
//! Not from behave (assumptions of this engine):
//! - [`ridge_valley`] derives the mountain correction's inputs from the grid. behave takes
//!   them as user inputs that describe an idealized ridge/valley profile along the wind.
//!   Here they come from the elevation profile along the downwind line through the burning
//!   cell, `half_length` meters upwind and downwind of it: the relief is the highest minus
//!   the lowest sample, the ridge-to-valley distance is the horizontal distance between
//!   those two samples, and the location is the nearest of behave's four positions (ridge
//!   top in the top quarter of the relief, valley bottom in the bottom quarter, midslope
//!   between). A midslope source is windward when the cell's own slope rises downwind and
//!   leeward when it falls.
//! - The torching-tree model needs a tree species, a stem diameter and the number of trees
//!   torching together. LANDFIRE maps none of them, so the engine takes one value of each
//!   for the whole landscape from `SimConfig`, and the tree height from the canopy height
//!   layer.
//! - How many embers a burning cell launches and how far short of the maximum they land:
//!   the engine draws those from `SimConfig` parameters (see `engine.rs`).

use std::f64::consts::PI;

use crate::landscape::Landscape;
use crate::surface::FT_PER_M;

const MPH_PER_MPS: f64 = 3600.0 / 1609.344;
const M_PER_MILE: f64 = 1609.344;

/// Maximum flat-terrain spotting distance (m) for embers lofted by a surface fire.
///
/// `flame_length` in m, `wind_20ft` the 20-ft open wind in m/s, `cover_height` the height
/// (m) of the vegetation downwind that embers must clear.
pub fn surface_fire_max_spot_distance(flame_length: f64, wind_20ft: f64, cover_height: f64) -> f64 {
    let wind = wind_20ft * MPH_PER_MPS;
    let flame = flame_length * FT_PER_M;
    if wind <= 1e-7 || flame <= 1e-7 {
        return 0.0;
    }
    // Thermal energy as a function of wind, and Byram's intensity back from flame length.
    let f = 322.0 * (0.474 * wind).powf(-1.01);
    let byrams = (flame / 0.45).powf(1.0 / 0.46);
    if f * byrams < 1e-7 {
        return 0.0;
    }
    let firebrand_height = 1.055 * (f * byrams).sqrt(); // ft
    let critical = 2.2 * firebrand_height.powf(0.337) - 4.0;
    let cover = (cover_height * FT_PER_M).max(critical);
    if cover <= 1e-7 {
        return 0.0;
    }
    let drift = 0.000278 * wind * firebrand_height.powf(0.643);
    let ratio = firebrand_height / cover;
    let flat = 0.000718 * wind * cover.sqrt() * (0.362 + ratio.sqrt() / 2.0 * ratio.ln()) + drift;
    flat.max(0.0) * M_PER_MILE
}

/// Probability (0-1) that a firebrand ignites fine fuel with 1-h moisture `dead_1h`
/// (fraction), at `air_temperature` (°C) with `sun_shade` (fraction of fuel shaded, 0-1).
pub fn firebrand_ignition_probability(air_temperature: f64, sun_shade: f64, dead_1h: f64) -> f64 {
    // Fuel is warmer than air in the sun: +25 °F unshaded, +5 °F fully shaded.
    let air_f = air_temperature * 9.0 / 5.0 + 32.0;
    let fuel_f = air_f + 25.0 - 20.0 * sun_shade.clamp(0.0, 1.0);
    let t = (fuel_f - 32.0) * 5.0 / 9.0;
    let m = dead_1h;
    let heat_of_ignition = (144.51 - 0.26600 * t - 0.00058 * t * t - t * m
        + 18.5400 * (1.0 - (-15.1 * m).exp())
        + 640.000 * m)
        .min(400.0);
    let x = 0.1 * (400.0 - heat_of_ignition);
    (0.000048 * x.powf(4.3) / 50.0).clamp(0.0, 1.0)
}

/// Maximum flat-terrain spotting distance (m) from an active crown fire (Albini 1979 plume
/// model, behave `CrownFirebrandProcessor` with a 0.5 mm ember and 20-ft wind).
///
/// `canopy_height` in m, `intensity` the crown fireline intensity in kW/m (at least
/// 1000 kW/m, otherwise 0), `wind_20ft` in m/s.
pub fn active_crown_max_spot_distance(canopy_height: f64, intensity: f64, wind_20ft: f64) -> f64 {
    const WIND_HEIGHT: f64 = 6.096;
    const EMBER_DIAM_MM: f64 = 0.5;
    const DELTA_STEP: f64 = 0.2;
    let wind_kmh = wind_20ft * 3.6;
    let h = canopy_height;
    if !(h > 0.1 && wind_kmh > 0.1 && intensity >= 1000.0) {
        return 0.0;
    }
    // Wind at the canopy top (m/s).
    let canopy_wind = wind_kmh / (3.6 * (1.0 + (1.0 + 2.94 * (WIND_HEIGHT / h)).ln()));

    // Flame height above the canopy: solve y ln y = con by bisection.
    let con = 7.791e-03 * intensity / (h * canopy_wind);
    if !con.is_finite() {
        return 0.0; // an infinite intensity: no meaningful plume
    }
    // behave brackets the root with exp(con), which overflows past con ≈ 709 (a hot fire
    // under a low canopy in light wind); its bisection then never ends. con + e also
    // brackets the root (there ln y >= 1, so y ln y >= y > con), and takes over when
    // exp(con) is infinite. Below the overflow the result is behave's, bit for bit.
    let upper = con.exp();
    let (mut ylo, mut yhi) = (
        1.0_f64,
        if upper.is_finite() {
            upper
        } else {
            con + std::f64::consts::E
        },
    );
    let flame_ht = loop {
        let y = 0.5 * (ylo + yhi);
        let test = y * y.ln();
        if (test - con).abs() <= 1.0e-06 {
            break h * (y - 1.0) / 2.94;
        }
        // Stop once the midpoint hits a bound (1 ULP apart): for large con, 1 ULP of y is
        // wider than 1e-15 and shifts y ln y by more than 1e-6, so neither check above
        // would fire.
        if y == ylo || y == yhi || yhi - ylo < 1e-15 {
            break h * (y - 1.0) / 2.94; // converged as far as f64 allows
        }
        if test >= con {
            yhi = y;
        } else {
            ylo = y;
        }
    };

    // Plume boundary conditions at the flame tip (normalized by canopy height).
    let hf = flame_ht / h;
    let uc = canopy_wind / (9.82 * h).sqrt();
    let qfac = 0.00838 / (uc * uc);
    let rfc = 1.0 + 2.94 * hf;
    let log_rfc = rfc.ln();
    let fm0 = 0.468 * rfc * log_rfc;
    let uf = 1.3765 * (hf + rfc * log_rfc * log_rfc) / fm0;
    let ctn2f = rfc - 1.0 + rfc * log_rfc * log_rfc;
    let tang = 1.40 * hf / (uc * ctn2f.sqrt());
    let ang = tang.atan();
    let wf = tang * uf;
    let vf = (uf * uf + wf * wf).sqrt();
    let rhof = 0.6;
    let bf = fm0 / (rhof * vf);

    // Loft: climb plume layers until the vertical flow can no longer hold the ember.
    let dlosmm = 0.064 * h;
    let eta = (EMBER_DIAM_MM + dlosmm) / dlosmm;
    let xc2 = hf / ang.tan();
    let fmadd = 0.2735 * fm0;
    let hfarg = 1.0 + 2.94 * hf;
    let fmuadd = 0.3765 * (hf + hfarg * hfarg.ln() * hfarg.ln());
    let dmwfac = 2.0 * fm0 / (3.0 * uc * uc);
    let tratf = 2.0 * fm0 / 3.0;
    let (mut sing, mut cosg) = (ang.sin(), ang.cos());
    let (mut delx, mut delz) = (0.5 * bf * sing, 0.5 * bf * cosg);
    let (mut x, mut z, mut v) = (xc2, hf, vf);
    let mut fmw = fm0 * wf;
    let (mut xb_lo, mut zb_lo) = (delx, 0.0);
    let (mut xb_hi, mut zb_hi) = (xc2 + delx, hf - delz);
    let mut q_hi = 0.5 * rhof * wf * wf;
    let mut layer = 1u32;
    let (loft_x, loft_z) = loop {
        if q_hi < qfac * (zb_hi + eta) {
            break (xb_lo, zb_lo);
        }
        layer += 1;
        x += DELTA_STEP * cosg;
        let dz = DELTA_STEP * sing;
        z += dz;
        let zarg = 1.0 + 2.94 * z;
        let lz = zarg.ln();
        let fm = 0.34 * zarg * lz + fmadd;
        let fmu = z + 0.34 * zarg * lz * lz + fmuadd;
        let u = fmu / fm;
        fmw += (dmwfac / v) * dz;
        let w = fmw / fm;
        v = (u * u + w * w).sqrt();
        let trat = 1.0 + tratf / fm;
        let b = fm * trat / v;
        sing = w / v;
        cosg = u / v;
        delx = 0.5 * b * sing;
        delz = 0.5 * b * cosg;
        q_hi = 0.5 * w * w / trat;
        xb_lo = xb_hi;
        xb_hi = x + delx;
        zb_lo = zb_hi;
        zb_hi = z - delz;
        if layer as f64 * DELTA_STEP > 10000.0 {
            // behave stops here without setting the loft point; drift is from (0, 0).
            break (0.0, 0.0);
        }
    };

    // Downwind drift from the loft point.
    let f0 = 1.0 + 2.94 * loft_z;
    let f1 = (eta / (eta + loft_z)).sqrt();
    let f2 = (eta / (eta - 0.34)).sqrt();
    let f3 = f2 / f1;
    let f2log = ((f2 + 1.0) / (f2 - 1.0)).ln();
    let f3log = ((f3 + 1.0) / (f3 - 1.0)).ln();
    let f = 1.0 + f0.ln() - f1 + (f3log - f2log) / f3;
    let drift_x = 10.9 * f * uc * (loft_z + eta).sqrt();
    h * (loft_x + drift_x)
}

/// Where an ember source sits on a ridge/valley profile (behave's `SpotFireLocation`).
/// The discriminants are behave's enum values, which enter the correction's formula.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpotLocation {
    MidslopeWindward = 0,
    ValleyBottom = 1,
    MidslopeLeeward = 2,
    RidgeTop = 3,
}

impl SpotLocation {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::MidslopeWindward,
            1 => Self::ValleyBottom,
            2 => Self::MidslopeLeeward,
            3 => Self::RidgeTop,
            _ => return None,
        })
    }
}

/// Terrain inputs of behave's mountain correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RidgeValley {
    pub location: SpotLocation,
    /// Horizontal distance from ridge to valley, m.
    pub distance: f64,
    /// Elevation difference from ridge to valley, m.
    pub elevation: f64,
}

/// Correct a flat-terrain maximum spotting distance (m) for a source on a ridge/valley
/// profile (Albini 1983, behave `Spot::spotDistanceMountainTerrain`). Returns a horizontal
/// distance (m). Without relief it is the flat distance.
pub fn mountain_spot_distance(flat: f64, terrain: &RidgeValley) -> f64 {
    let rvd = terrain.distance / M_PER_MILE;
    let rve = terrain.elevation * FT_PER_M;
    if !(rve > 1e-7 && rvd > 1e-7) {
        return flat;
    }
    let phase = terrain.location as u8 as f64 * PI / 2.0;
    let a1 = flat / M_PER_MILE / rvd;
    let b1 = rve / (10.0 * PI) / 1000.0;
    // behave iterates exactly six times; this is its result, not a converged root.
    let mut x = a1;
    for _ in 0..6 {
        x = a1 - b1 * ((PI * x - phase).cos() - phase.cos());
    }
    x * rvd * M_PER_MILE
}

/// Tree species of behave's torching-tree spotting model (`SpotTreeSpecies`, same order).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeSpecies {
    EngelmannSpruce = 0,
    DouglasFir = 1,
    SubalpineFir = 2,
    WesternHemlock = 3,
    PonderosaPine = 4,
    LodgepolePine = 5,
    WesternWhitePine = 6,
    GrandFir = 7,
    BalsamFir = 8,
    SlashPine = 9,
    LongleafPine = 10,
    PondPine = 11,
    ShortleafPine = 12,
    LoblollyPine = 13,
}

impl TreeSpecies {
    pub const ALL: [Self; 14] = [
        Self::EngelmannSpruce,
        Self::DouglasFir,
        Self::SubalpineFir,
        Self::WesternHemlock,
        Self::PonderosaPine,
        Self::LodgepolePine,
        Self::WesternWhitePine,
        Self::GrandFir,
        Self::BalsamFir,
        Self::SlashPine,
        Self::LongleafPine,
        Self::PondPine,
        Self::ShortleafPine,
        Self::LoblollyPine,
    ];

    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(v as usize).copied()
    }

    /// Snake-case name, e.g. `"ponderosa_pine"`.
    pub fn name(self) -> &'static str {
        [
            "engelmann_spruce",
            "douglas_fir",
            "subalpine_fir",
            "western_hemlock",
            "ponderosa_pine",
            "lodgepole_pine",
            "western_white_pine",
            "grand_fir",
            "balsam_fir",
            "slash_pine",
            "longleaf_pine",
            "pond_pine",
            "shortleaf_pine",
            "loblolly_pine",
        ][self as usize]
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// Steady flame height (ft) is `a * DBH(in)^b * trees^0.4`: `(a, b)`.
    fn flame_height_params(self) -> (f64, f64) {
        use TreeSpecies::*;
        match self {
            EngelmannSpruce | DouglasFir | SubalpineFir | WesternHemlock => (15.7, 0.451),
            PonderosaPine | LodgepolePine | WesternWhitePine => (12.9, 0.453),
            GrandFir | BalsamFir => (16.5, 0.515),
            SlashPine | LongleafPine | PondPine | ShortleafPine | LoblollyPine => (2.71, 1.000),
        }
    }

    /// Steady flame duration is `a * DBH(in)^b * trees^-0.2`: `(a, b)`.
    fn flame_duration_params(self) -> (f64, f64) {
        use TreeSpecies::*;
        match self {
            EngelmannSpruce | PonderosaPine | LodgepolePine => (12.6, -0.256),
            DouglasFir | SubalpineFir | WesternWhitePine | GrandFir | BalsamFir => (10.7, -0.278),
            WesternHemlock => (6.30, -0.249),
            SlashPine | LongleafPine => (11.9, -0.389),
            PondPine | ShortleafPine => (7.91, -0.344),
            LoblollyPine => (13.5, -0.544),
        }
    }
}

/// Maximum flat-terrain spotting distance (m) from torching trees (Albini 1979, behave
/// `Spot::calculateSpottingDistanceFromTorchingTrees`).
///
/// `dbh` is the stem diameter at breast height (m), `tree_height` in m, `trees` the number
/// of trees torching together, `wind_20ft` the 20-ft open wind (m/s) and `cover_height`
/// the height (m) of the vegetation downwind.
pub fn torching_trees_max_spot_distance(
    species: TreeSpecies,
    dbh: f64,
    tree_height: f64,
    trees: u32,
    wind_20ft: f64,
    cover_height: f64,
) -> f64 {
    const IN_PER_FT: f64 = 12.0;
    /// Initial firebrand height is `a * duration^b * flame_height + tree_height / 2`, with
    /// `(a, b)` chosen by the ratio of tree height to flame height and the duration.
    const FIREBRAND_HEIGHT: [(f64, f64); 4] =
        [(4.24, 0.332), (3.64, 0.391), (2.78, 0.418), (4.70, 0.0)];
    let wind = wind_20ft * MPH_PER_MPS;
    let dbh = dbh * FT_PER_M * IN_PER_FT;
    let n = trees as f64;
    if !(wind > 1e-7 && dbh > 1e-7 && n >= 1.0) {
        return 0.0;
    }
    let tree_height = tree_height * FT_PER_M;
    let (ha, hb) = species.flame_height_params();
    let flame_height = ha * dbh.powf(hb) * n.powf(0.4); // ft
    let flame_ratio = tree_height / flame_height;
    let (da, db) = species.flame_duration_params();
    let duration = da * dbh.powf(db) * n.powf(-0.2);
    let regime = if flame_ratio >= 1.0 {
        0
    } else if flame_ratio >= 0.5 {
        1
    } else if duration < 3.5 {
        2
    } else {
        3
    };
    let (fa, fb) = FIREBRAND_HEIGHT[regime];
    let firebrand_height = fa * duration.powf(fb) * flame_height + tree_height / 2.0; // ft
    let critical = if firebrand_height < 1e-7 {
        0.0
    } else {
        2.2 * firebrand_height.powf(0.337) - 4.0
    };
    let cover = (cover_height * FT_PER_M).max(critical);
    if cover <= 1e-7 {
        return 0.0;
    }
    // Unlike the surface fire model, behave adds no firebrand drift here.
    let ratio = firebrand_height / cover;
    let flat = 0.000718 * wind * cover.sqrt() * (0.362 + ratio.sqrt() / 2.0 * ratio.ln());
    flat * M_PER_MILE
}

/// Inputs of the mountain correction for an ember source at cell `i`, from the terrain
/// along the downwind line through it. This derivation is an assumption of this engine,
/// not part of behave (see the module docs).
///
/// `downwind` is the azimuth the wind blows toward (radians clockwise from north) and
/// `half_length` how far (m) the profile reaches upwind and downwind of the cell. Samples
/// are one cell size apart, each read from the cell under the point. Points off the grid
/// are skipped. Returns `None` where the profile has no relief.
pub fn ridge_valley(
    land: &Landscape,
    i: usize,
    downwind: f64,
    half_length: f64,
) -> Option<RidgeValley> {
    let cs = land.cell_size();
    let (w, h) = (land.width() as f64, land.height() as f64);
    let (x0, y0) = (
        (i % land.width()) as f64 + 0.5,
        (i / land.width()) as f64 + 0.5,
    );
    // Grid steps per sample: x east, y south.
    let (dx, dy) = (downwind.sin(), -downwind.cos());
    let z0 = land.elevation[i] as f64;
    let k_max = (half_length / cs).round().max(0.0) as i64;
    // (elevation, signed distance downwind) of the lowest and highest samples. Ties keep
    // the most upwind sample.
    let (mut lo, mut hi) = ((z0, 0.0), (z0, 0.0));
    for k in -k_max..=k_max {
        let (x, y) = (x0 + k as f64 * dx, y0 + k as f64 * dy);
        if x < 0.0 || y < 0.0 || x >= w || y >= h {
            continue;
        }
        let z = land.elevation[land.index(x as usize, y as usize)] as f64;
        let s = k as f64 * cs;
        if z < lo.0 {
            lo = (z, s);
        }
        if z > hi.0 {
            hi = (z, s);
        }
    }
    let relief = hi.0 - lo.0;
    let distance = (hi.1 - lo.1).abs();
    if relief <= 0.0 || distance <= 0.0 {
        return None;
    }
    // Nearest of behave's positions: ridge top at the top of the relief, midslope halfway,
    // valley bottom at the bottom.
    let rel = (z0 - lo.0) / relief;
    let location = if rel > 0.75 {
        SpotLocation::RidgeTop
    } else if rel < 0.25 {
        SpotLocation::ValleyBottom
    } else {
        // Windward: the wind blows up the cell's own slope. A level cell falls back to
        // whether the ridge lies downwind of the valley.
        let rise = land.tan_slope[i] as f64 * (land.upslope[i] as f64 - downwind).cos();
        let windward = if rise != 0.0 { rise > 0.0 } else { hi.1 > lo.1 };
        if windward {
            SpotLocation::MidslopeWindward
        } else {
            SpotLocation::MidslopeLeeward
        }
    };
    Some(RidgeValley {
        location,
        distance,
        elevation: relief,
    })
}
