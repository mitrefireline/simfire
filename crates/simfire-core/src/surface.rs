//! Rothermel (1972) surface fire spread with Albini (1976) multi-size-class weighting.
//!
//! This is a port of the standard-fuel-model path of the USFS `behave` library
//! (BehavePlus engine, public domain): `SurfaceFuelbedIntermediates`,
//! `SurfaceFireReactionIntensity`, `SurfaceFire`, `WindAdjustmentFactor` and `FireSize`.
//! Internally everything is imperial (ft, min, lb, BTU) like the original equations;
//! the public engine API converts to SI.

use crate::fuel::{FuelModel, Moisture};

const MAX_PARTICLES: usize = 5;
const MAX_DEAD_CLASSES: usize = 4;
const MAX_LIVE_CLASSES: usize = 5;
const PARTICLE_DENSITY: f64 = 32.0; // lb/ft^3
const TOTAL_SILICA: f64 = 0.0555;
pub const FT_PER_M: f64 = 1.0 / 0.3048;
pub const FTPM_PER_MPH: f64 = 88.0;

/// Wind- and slope-independent properties of a fuel bed under a given moisture.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Fuelbed {
    /// No-wind, no-slope rate of spread (ft/min). Zero means the cell cannot burn.
    pub ros0: f64,
    /// Reaction intensity (BTU/ft^2/min).
    pub reaction_intensity: f64,
    pub packing_ratio: f64,
    pub relative_packing_ratio: f64,
    /// Characteristic surface-area-to-volume ratio (ft^2/ft^3).
    pub sigma: f64,
    /// Wind factor coefficients: phi_w = C * U^B * (beta/beta_op)^-E.
    pub wind_c: f64,
    pub wind_b: f64,
    pub wind_e: f64,
    /// Flame residence time (min), Anderson (1969): 384 / sigma.
    pub residence_time: f64,
    pub depth: f64,
}

/// Sums fraction-of-surface-area into Albini's five SAV size bins.
fn sav_bin(savr: f64) -> Option<usize> {
    match savr {
        s if s >= 1200.0 => Some(0),
        s if s >= 192.0 => Some(1),
        s if s >= 96.0 => Some(2),
        s if s >= 48.0 => Some(3),
        s if s >= 16.0 => Some(4),
        _ => None,
    }
}

impl Fuelbed {
    pub fn new(fm: &FuelModel, m: &Moisture) -> Self {
        if !fm.is_burnable() || fm.depth <= 0.0 {
            return Self::default();
        }
        let depth = fm.depth;
        let mut load_dead = [fm.load_1h, fm.load_10h, fm.load_100h, 0.0, 0.0];
        let mut load_live = [fm.load_herb, fm.load_woody, 0.0, 0.0, 0.0];
        let n_dead = if load_dead.iter().any(|&l| l > 0.0) {
            MAX_DEAD_CLASSES
        } else {
            0
        };
        let n_live = if load_live.iter().any(|&l| l > 0.0) {
            MAX_LIVE_CLASSES
        } else {
            0
        };
        let moist_dead = [m.dead_1h, m.dead_10h, m.dead_100h, m.dead_1h, 0.0];
        let moist_live = [m.live_herb, m.live_woody, 0.0, 0.0, 0.0];
        let savr_dead = [fm.sav_1h, 109.0, 30.0, fm.sav_herb, 0.0];
        let savr_live = [fm.sav_herb, fm.sav_woody, 0.0, 0.0, 0.0];

        if fm.dynamic {
            // Herbaceous curing: transfer live herb load to the dead herb class.
            let mh = m.live_herb;
            if mh < 0.30 {
                load_dead[3] = load_live[0];
                load_live[0] = 0.0;
            } else if mh <= 1.20 {
                load_dead[3] = load_live[0] * (1.333 - 1.11 * mh);
                load_live[0] -= load_dead[3];
            }
        }

        let heat_dead = [fm.heat_dead; MAX_PARTICLES];
        let heat_live = [fm.heat_live, fm.heat_live, fm.heat_live, 0.0, 0.0];
        let silica_dead = [0.01; MAX_PARTICLES];
        let silica_live = [0.01, 0.01, 0.0, 0.0, 0.0];

        // Fractions of total surface area (Rothermel 1972 eqs. 53-56).
        let area = |load: &[f64; 5], savr: &[f64; 5], n: usize| {
            let mut sa = [0.0; MAX_PARTICLES];
            for i in 0..n {
                sa[i] = load[i] * savr[i] / PARTICLE_DENSITY;
            }
            let total: f64 = sa.iter().sum();
            let frac = if total > 1e-7 {
                sa.map(|a| a / total)
            } else {
                [0.0; MAX_PARTICLES]
            };
            (total, frac)
        };
        let (sa_dead, f_dead) = area(&load_dead, &savr_dead, n_dead);
        let (sa_live, f_live) = area(&load_live, &savr_live, n_live);
        let f_life_dead = sa_dead / (sa_dead + sa_live);
        let f_life = [f_life_dead, 1.0 - f_life_dead];

        let size_sorted = |frac: &[f64; 5], savr: &[f64; 5]| {
            let mut bins = [0.0; 5];
            for i in 0..MAX_PARTICLES {
                if let Some(b) = sav_bin(savr[i]) {
                    bins[b] += frac[i];
                }
            }
            let mut out = [0.0; MAX_PARTICLES];
            for i in 0..MAX_PARTICLES {
                out[i] = sav_bin(savr[i]).map_or(0.0, |b| bins[b]);
            }
            out
        };
        let ss_dead = size_sorted(&f_dead, &savr_dead);
        let ss_live = size_sorted(&f_live, &savr_live);

        // Moisture of extinction: dead from the model, live from Albini (1976) p. 89.
        let mx_dead = fm.mx_dead;
        let mut mx_live = 0.0;
        if n_live != 0 {
            let (mut fine_dead, mut wm_fine_dead) = (0.0, 0.0);
            for i in 0..MAX_PARTICLES {
                if savr_dead[i] > 1e-7 {
                    let w = load_dead[i] * (-138.0 / savr_dead[i]).exp();
                    fine_dead += w;
                    wm_fine_dead += w * moist_dead[i];
                }
            }
            let fine_dead_moisture = if fine_dead > 1e-7 {
                wm_fine_dead / fine_dead
            } else {
                0.0
            };
            let mut fine_live = 0.0;
            for i in 0..n_live {
                if savr_live[i] > 1e-7 {
                    fine_live += load_live[i] * (-500.0 / savr_live[i]).exp();
                }
            }
            let ratio = if fine_live > 1e-7 {
                fine_dead / fine_live
            } else {
                0.0
            };
            mx_live = (2.9 * ratio * (1.0 - fine_dead_moisture / mx_dead) - 0.226).max(mx_dead);
        }

        // Weighted characteristic values per life state.
        let mut w_heat = [0.0; 2];
        let mut w_silica = [0.0; 2];
        let mut w_moist = [0.0; 2];
        let mut w_savr = [0.0; 2];
        let mut w_load = [0.0; 2];
        let mut total_load = 0.0;
        for i in 0..MAX_PARTICLES {
            if savr_dead[i] > 1e-7 {
                let wn = load_dead[i] * (1.0 - TOTAL_SILICA);
                w_heat[0] += f_dead[i] * heat_dead[i];
                w_silica[0] += f_dead[i] * silica_dead[i];
                w_moist[0] += f_dead[i] * moist_dead[i];
                w_savr[0] += f_dead[i] * savr_dead[i];
                w_load[0] += ss_dead[i] * wn;
                total_load += load_dead[i];
            }
            if savr_live[i] > 1e-7 {
                let wn = load_live[i] * (1.0 - TOTAL_SILICA);
                w_heat[1] += f_live[i] * heat_live[i];
                w_silica[1] += f_live[i] * silica_live[i];
                w_moist[1] += f_live[i] * moist_live[i];
                w_savr[1] += f_live[i] * savr_live[i];
                w_load[1] += ss_live[i] * wn;
                total_load += load_live[i];
            }
        }
        let sigma = f_life[0] * w_savr[0] + f_life[1] * w_savr[1];
        let bulk_density = total_load / depth;
        let packing_ratio: f64 = (0..MAX_PARTICLES)
            .map(|i| (load_dead[i] + load_live[i]) / (depth * PARTICLE_DENSITY))
            .sum();
        let beta_op = 3.348 / sigma.powf(0.8189);
        let rel_pack = packing_ratio / beta_op;

        // Heat sink (Rothermel eqs. 77-78).
        let mut heat_sink = 0.0;
        for i in 0..MAX_PARTICLES {
            if savr_dead[i] > 1e-7 {
                let qig = 250.0 + 1116.0 * moist_dead[i];
                heat_sink += f_life[0] * f_dead[i] * qig * (-138.0 / savr_dead[i]).exp();
            }
            if savr_live[i] > 1e-7 {
                let qig = 250.0 + 1116.0 * moist_live[i];
                heat_sink += f_life[1] * f_live[i] * qig * (-138.0 / savr_live[i]).exp();
            }
        }
        heat_sink *= bulk_density;
        let propagating_flux = if sigma < 1e-7 {
            0.0
        } else {
            ((0.792 + 0.681 * sigma.sqrt()) * (packing_ratio + 0.1)).exp()
                / (192.0 + 0.2595 * sigma)
        };

        // Reaction intensity (Rothermel eq. 27 with Albini's A).
        let aa = 133.0 / sigma.powf(0.7913);
        let s15 = sigma.powf(1.5);
        let gamma_max = s15 / (495.0 + 0.0594 * s15);
        let gamma = gamma_max * rel_pack.powf(aa) * (aa * (1.0 - rel_pack)).exp();
        let mx = [mx_dead, mx_live];
        let mut reaction_intensity = 0.0;
        for life in 0..2 {
            let rel_m = if mx[life] > 0.0 {
                w_moist[life] / mx[life]
            } else {
                0.0
            };
            let eta_m = if w_moist[life] >= mx[life] || rel_m > 1.0 {
                0.0
            } else {
                1.0 - 2.59 * rel_m + 5.11 * rel_m * rel_m - 3.52 * rel_m * rel_m * rel_m
            };
            let denom = w_silica[life].powf(0.19);
            let eta_s = if denom < 1e-6 {
                0.0
            } else {
                (0.174 / denom).min(1.0)
            };
            reaction_intensity += gamma * w_load[life] * w_heat[life] * eta_m * eta_s;
        }

        let ros0 = if heat_sink < 1e-7 {
            0.0
        } else {
            reaction_intensity * propagating_flux / heat_sink
        };
        Self {
            ros0,
            reaction_intensity,
            packing_ratio,
            relative_packing_ratio: rel_pack,
            sigma,
            wind_c: 7.47 * (-0.133 * sigma.powf(0.55)).exp(),
            wind_b: 0.02526 * sigma.powf(0.54),
            wind_e: 0.715 * (-0.000359 * sigma).exp(),
            residence_time: if sigma < 1e-7 { 0.0 } else { 384.0 / sigma },
            depth,
        }
    }

    pub fn is_burnable(&self) -> bool {
        self.ros0 > 0.0
    }

    /// Wind adjustment factor from 20-ft wind to midflame (Albini & Baughman 1979,
    /// as in behave without crown ratio). Canopy cover is a fraction, height in ft.
    pub fn wind_adjustment_factor(&self, canopy_cover: f64, canopy_height_ft: f64) -> f64 {
        let crown_fraction = canopy_cover * std::f64::consts::PI / 12.0;
        if canopy_cover < 1e-7 || crown_fraction < 0.05 || canopy_height_ft < 6.0 {
            if self.depth > 1e-7 {
                1.83 / ((20.0 + 0.36 * self.depth) / (0.13 * self.depth)).ln()
            } else {
                0.0
            }
        } else {
            let h = canopy_height_ft;
            0.555 / ((crown_fraction * h).sqrt() * ((20.0 + 0.36 * h) / (0.13 * h)).ln())
        }
    }

    /// Compute the spread ellipse for midflame wind and terrain slope.
    ///
    /// * `midflame_wind` - ft/min
    /// * `wind_heading` - azimuth (radians, clockwise from north) the wind blows *toward*
    /// * `tan_slope` - rise over run
    /// * `upslope` - azimuth (radians, clockwise from north) of steepest ascent
    pub fn spread(
        &self,
        midflame_wind: f64,
        wind_heading: f64,
        tan_slope: f64,
        upslope: f64,
        wind_limit: bool,
    ) -> Spread {
        if self.ros0 <= 0.0 {
            return Spread::default();
        }
        let phi_w = if midflame_wind.is_nan() || midflame_wind < 1e-7 {
            0.0
        } else if !midflame_wind.is_finite() {
            f64::INFINITY
        } else {
            midflame_wind.powf(self.wind_b)
                * self.wind_c
                * self.relative_packing_ratio.powf(-self.wind_e)
        };
        let wind_speed_limit = 0.9 * self.reaction_intensity;
        let phi_s =
            (5.275 * self.packing_ratio.powf(-0.3) * tan_slope * tan_slope).min(wind_speed_limit);

        // Vector sum of slope and wind contributions (behave calculateDirectionOfMaxSpread).
        let slope_rate = self.ros0 * phi_s;
        let wind_rate = self.ros0 * phi_w;
        let rel = wind_heading - upslope;
        let x = slope_rate + wind_rate * rel.cos();
        let y = wind_rate * rel.sin();
        let mut ros_head = self.ros0 + x.hypot(y);
        let heading = if x.hypot(y) > 1e-12 {
            upslope + y.atan2(x)
        } else {
            upslope
        };

        let phi_eff = ros_head / self.ros0 - 1.0;
        let mut eff_wind = ((phi_eff * self.relative_packing_ratio.powf(self.wind_e))
            / self.wind_c)
            .powf(1.0 / self.wind_b);
        if wind_limit && eff_wind > wind_speed_limit {
            eff_wind = wind_speed_limit;
            let phi = self.wind_c
                * wind_speed_limit.powf(self.wind_b)
                * self.relative_packing_ratio.powf(-self.wind_e);
            ros_head = self.ros0 * (1.0 + phi);
        }
        let u_mph = eff_wind / FTPM_PER_MPH;
        let lw = if u_mph > 1e-7 {
            (0.936 * (0.1147 * u_mph).exp() + 0.461 * (-0.0692 * u_mph).exp() - 0.397).min(8.0)
        } else {
            1.0
        };
        let ecc = if lw > 1.0 {
            (lw * lw - 1.0).sqrt() / lw
        } else {
            0.0
        };
        Spread {
            ros_head,
            heading: heading.rem_euclid(std::f64::consts::TAU),
            eccentricity: ecc,
            length_to_width: lw,
            effective_wind: eff_wind,
            reaction_intensity: self.reaction_intensity,
            residence_time: self.residence_time,
        }
    }
}

/// The elliptical spread description of a surface fire at a point.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Spread {
    /// Head fire rate of spread (ft/min).
    pub ros_head: f64,
    /// Direction of maximum spread (radians clockwise from north).
    pub heading: f64,
    pub eccentricity: f64,
    pub length_to_width: f64,
    /// Effective wind speed (ft/min).
    pub effective_wind: f64,
    pub reaction_intensity: f64,
    pub residence_time: f64,
}

impl Spread {
    /// Rate of spread (ft/min) from the ignition point in direction `azimuth`
    /// (behave "FromIgnitionPoint" mode).
    pub fn ros_at(&self, azimuth: f64) -> f64 {
        let e = self.eccentricity;
        self.ros_head * (1.0 - e) / (1.0 - e * (azimuth - self.heading).cos())
    }

    pub fn backing_ros(&self) -> f64 {
        let e = self.eccentricity;
        self.ros_head * (1.0 - e) / (1.0 + e)
    }

    pub fn flanking_ros(&self) -> f64 {
        (self.ros_head + self.backing_ros()) / self.length_to_width * 0.5
    }

    /// Byram fireline intensity (BTU/ft/s) for a given spread rate (ft/min).
    pub fn fireline_intensity(&self, ros: f64) -> f64 {
        ros * self.reaction_intensity * self.residence_time / 60.0
    }

    /// Byram flame length (ft) for a given spread rate (ft/min).
    pub fn flame_length(&self, ros: f64) -> f64 {
        let i = self.fireline_intensity(ros);
        if i < 1e-7 { 0.0 } else { 0.45 * i.powf(0.46) }
    }
}
