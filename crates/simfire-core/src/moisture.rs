//! Dead fuel moisture that responds to weather, sun and terrain.
//!
//! The model is the classic timelag one used by the 1978 US National Fire Danger Rating
//! System, made continuous in time and per cell:
//!
//! 1. Equilibrium moisture content (EMC) from air temperature and relative humidity at the
//!    fuel surface, using Simard (1968): [`emc_simard`].
//! 2. Fuel-level conditioning: sunlit fuels are warmer and drier than the shelter air. The
//!    NFDRS 1978 adjustment for a clear sky (+25 °F, RH × 0.75; Bradshaw et al. 1983,
//!    Table 2) is scaled by the solar exposure of the cell, which follows the sun's position
//!    over the cell's slope and aspect, cloud cover and canopy shade: [`solar_exposure`].
//! 3. Each dead class relaxes toward the EMC with its timelag (1, 10 and 100 hours):
//!    `m(t + dt) = E + (m(t) - E) exp(-dt / tau)`: [`relax`].
//!
//! 4. Rain: while it rains, each class relaxes with the same timelag toward a wet boundary
//!    value instead of the EMC: [`rain_boundary`]. After the rain stops the boundary is the
//!    EMC again, so fuels dry back through step 3.
//!
//! The rain values come from the NFDRS 1978 equations as published in Cohen and Deeming
//! (1985), pp. 4-5. NFDRS works on a daily (or 16 h + 8 h) step and uses a boundary
//! moisture that is the duration-weighted mean of the EMC over the dry hours and a wet
//! value over the `D` rain hours, `((24 - D) EMCBAR + D W(D)) / 24`:
//!
//! * 1-h: "If it is raining at the afternoon observation time: MC1 = 35.0" (p. 4), so
//!   `W = 35 %`.
//! * 10-h: the forecast boundaries `BNDRY1`, `BNDRY2` use `W(D) = 2.7 D + 76 %` (p. 4).
//! * 100-h: `BNDRYH` uses `W(D) = 0.5 D + 41 %` (p. 5).
//!
//! Here time is continuous, so the wet value applies at each instant of rain. For the
//! duration-dependent classes the instantaneous value `w(s)` at `s` hours into the rain is
//! chosen so that its integral over a rain spell of `D` hours equals the NFDRS term
//! `D W(D)`: `W(D) = a D + b` gives `w(s) = 2 a s + b`. The time-weighted boundary over a day
//! then matches NFDRS exactly; the response to it uses this module's exponential timelags
//! rather than NFDRS's fixed daily coefficients. `s` is capped at 24 hours, the NFDRS
//! averaging period. Rain is on or off: NFDRS uses rain duration, not amount, for all
//! three classes, so the rate only matters through whether it is above zero.
//!
//! All inputs here are SI (°C, %, fractions, degrees); the Simard equations work in °F
//! internally.
//!
//! References:
//! * Simard, A. J. (1968). The moisture content of forest fuels I. Forest Fire Research
//!   Institute Information Report FF-X-14, Ottawa.
//! * Bradshaw, L. S., Deeming, J. E., Burgan, R. E., Cohen, J. D. (1983). The 1978 National
//!   Fire-Danger Rating System: Technical Documentation. USDA FS GTR INT-169.
//! * Byram, G. M. (1963). An analysis of the drying process in forest fuel material.
//! * Cohen, J. D., Deeming, J. E. (1985). The National Fire-Danger Rating System: basic
//!   equations. USDA FS Gen. Tech. Rep. PSW-82, Pacific Southwest Forest and Range
//!   Experiment Station, Berkeley, CA. 16 p. (US government work, public domain.)

use std::f64::consts::PI;

/// Timelag of each dead class, minutes (1, 10 and 100 hours).
pub const TIMELAG_MIN: [f64; 3] = [60.0, 600.0, 6000.0];

/// NFDRS 1978 clear-sky fuel-level temperature increment, °F.
const SUN_DT_F: f64 = 25.0;
/// NFDRS 1978 clear-sky fuel-level relative humidity factor.
const SUN_RH_FACTOR: f64 = 0.75;

/// Equilibrium moisture content (fraction) of dead fuel at air temperature `temp_c` (°C)
/// and relative humidity `rh` (%), Simard (1968) as used in NFDRS 1978.
pub fn emc_simard(temp_c: f64, rh: f64) -> f64 {
    let t = temp_c * 9.0 / 5.0 + 32.0;
    let h = rh.clamp(0.0, 100.0);
    let pct = if h < 10.0 {
        0.03229 + 0.281073 * h - 0.000578 * h * t
    } else if h < 50.0 {
        2.22749 + 0.160107 * h - 0.01478 * t
    } else {
        21.0606 + 0.005565 * h * h - 0.00035 * h * t - 0.483199 * h
    };
    pct.max(0.0) / 100.0
}

/// Fuel-surface temperature (°C) and relative humidity (%) for fuels with solar
/// exposure `exposure` (0 = shaded or night, 1 = full clear-sky sun on flat ground).
pub fn fuel_level(temp_c: f64, rh: f64, exposure: f64) -> (f64, f64) {
    let s = exposure.clamp(0.0, 1.0);
    (
        temp_c + s * SUN_DT_F * 5.0 / 9.0,
        rh * (1.0 - s * (1.0 - SUN_RH_FACTOR)),
    )
}

/// Sun position for latitude `lat_deg`, day of year `doy` and local solar time `hour`
/// (0-24, solar noon at 12). Returns (cosine of the zenith angle, azimuth in radians
/// clockwise from north).
pub fn sun_position(lat_deg: f64, doy: f64, hour: f64) -> (f64, f64) {
    let decl = (23.45f64).to_radians() * (2.0 * PI * (284.0 + doy) / 365.0).sin();
    let lat = lat_deg.to_radians();
    let h = (15.0 * (hour - 12.0)).to_radians();
    let cos_z = lat.sin() * decl.sin() + lat.cos() * decl.cos() * h.cos();
    let az = (h.sin()).atan2(h.cos() * lat.sin() - decl.tan() * lat.cos()) + PI;
    (cos_z, az.rem_euclid(2.0 * PI))
}

/// Solar exposure of a fuel surface: the cosine of the sun's incidence on a slope with
/// `tan_slope` facing away from `upslope` (radians clockwise from north), times the clear
/// sky fraction `1 - cloud` and the canopy gap `1 - canopy_cover`. 0 at night.
pub fn solar_exposure(
    sun: (f64, f64),
    tan_slope: f64,
    upslope: f64,
    cloud: f64,
    canopy_cover: f64,
) -> f64 {
    let (cos_z, az) = sun;
    if cos_z <= 0.0 {
        return 0.0;
    }
    let sin_z = (1.0 - cos_z * cos_z).max(0.0).sqrt();
    let beta = tan_slope.atan();
    let aspect = upslope + PI;
    let cos_i = beta.cos() * cos_z + beta.sin() * sin_z * (az - aspect).cos();
    cos_i.max(0.0) * (1.0 - cloud.clamp(0.0, 1.0)) * (1.0 - canopy_cover.clamp(0.0, 1.0))
}

/// Rain-hour wet value of each dead class as `(slope, intercept)` of `w(s) = slope * s +
/// intercept`, fractions and hours. Cohen and Deeming (1985): 1-h `MC1 = 35.0` while raining
/// (p. 4); 10-h `2.7 D + 76` (`BNDRY1`/`BNDRY2`, p. 4); 100-h `0.5 D + 41` (`BNDRYH`, p. 5),
/// with the slope doubled so the integral over `D` rain hours is `D W(D)`.
const RAIN_WET: [(f64, f64); 3] = [(0.0, 0.35), (0.054, 0.76), (0.01, 0.41)];
/// Longest rain spell (hours) the wet values grow with: the NFDRS 24-hour period.
pub const RAIN_HOURS_CAP: f64 = 24.0;

/// Wet boundary moisture (fraction) for dead class `class` (0 = 1-h, 1 = 10-h, 2 = 100-h)
/// `hours` into a rain spell. While it rains each class relaxes toward this instead of
/// the EMC.
pub fn rain_boundary(class: usize, hours: f64) -> f64 {
    let (slope, intercept) = RAIN_WET[class];
    intercept + slope * hours.clamp(0.0, RAIN_HOURS_CAP)
}

/// Move a moisture `m` toward equilibrium `emc` for `dt` minutes with timelag `tau` minutes.
#[inline]
pub fn relax(m: f64, emc: f64, dt: f64, tau: f64) -> f64 {
    emc + (m - emc) * (-dt / tau).exp()
}

/// A daily temperature and humidity cycle: the coolest, most humid moment at 06:00 local
/// solar time, the warmest and driest at 15:00, with cosine segments between (rising for
/// 9 hours, falling for 15). Humidity moves opposite to temperature.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiurnalCycle {
    /// Daily minimum and maximum air temperature, °C.
    pub temp_min: f64,
    pub temp_max: f64,
    /// Daily minimum and maximum relative humidity, %.
    pub rh_min: f64,
    pub rh_max: f64,
}

impl DiurnalCycle {
    /// Fraction of the way from the daily minimum to the maximum temperature at `hour`.
    pub fn warmth(hour: f64) -> f64 {
        let h = hour.rem_euclid(24.0);
        let phase = if (6.0..15.0).contains(&h) {
            (h - 6.0) / 9.0
        } else {
            // Falling from 15:00 to 06:00 the next day.
            1.0 - (h - 15.0).rem_euclid(24.0) / 15.0
        };
        0.5 - 0.5 * (PI * phase).cos()
    }

    /// Air temperature (°C) and relative humidity (%) at local solar time `hour`.
    pub fn at(&self, hour: f64) -> (f64, f64) {
        let f = Self::warmth(hour);
        (
            self.temp_min + f * (self.temp_max - self.temp_min),
            self.rh_max - f * (self.rh_max - self.rh_min),
        )
    }
}

/// Where and when the simulation runs, for the sun's position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Clock {
    /// Latitude, degrees north.
    pub latitude: f64,
    /// Day of year (1-365) at simulation time 0.
    pub day_of_year: f64,
    /// Local solar time (hours, 0-24) at simulation time 0.
    pub start_hour: f64,
}

impl Default for Clock {
    fn default() -> Self {
        // Mid-July, early afternoon, at the latitude of central California.
        Self {
            latitude: 37.0,
            day_of_year: 196.0,
            start_hour: 13.0,
        }
    }
}

impl Clock {
    /// (day of year, local solar hour) at simulation time `t` minutes.
    pub fn at(&self, t: f64) -> (f64, f64) {
        let hours = self.start_hour + t / 60.0;
        (
            self.day_of_year + (hours / 24.0).floor(),
            hours.rem_euclid(24.0),
        )
    }

    /// Sun position at simulation time `t` minutes.
    pub fn sun(&self, t: f64) -> (f64, f64) {
        let (doy, hour) = self.at(t);
        sun_position(self.latitude, doy, hour)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simard_matches_published_values() {
        // Hand-evaluated from the Simard (1968) equations as printed in GTR INT-169.
        // 70 °F (21.11 °C), 5% RH: 0.03229 + 1.405365 - 0.2023 = 1.235355 %.
        assert!((emc_simard(21.111111, 5.0) - 0.01235355).abs() < 1e-7);
        // 80 °F, 30% RH: 2.22749 + 4.80321 - 1.1824 = 5.8483 %.
        assert!((emc_simard(26.666667, 30.0) - 0.058483).abs() < 1e-6);
        // 60 °F, 80% RH: 21.0606 + 35.616 - 1.68 - 38.65592 = 16.34068 %.
        assert!((emc_simard(15.555556, 80.0) - 0.1634068).abs() < 1e-6);
    }

    #[test]
    fn simard_increases_with_humidity() {
        let mut last = 0.0;
        for rh in 0..=100 {
            let e = emc_simard(25.0, rh as f64);
            assert!(e >= last - 1e-3, "rh {rh}: {e} < {last}");
            last = e;
        }
    }

    #[test]
    fn sun_is_south_at_noon_and_up_by_day() {
        let (cz, az) = sun_position(37.0, 172.0, 12.0);
        // Solar elevation at the June solstice at 37°N is 90 - 37 + 23.45 = 76.45°.
        assert!((cz.acos().to_degrees() - (37.0 - 23.45)).abs() < 0.1);
        assert!((az.to_degrees() - 180.0).abs() < 1e-6);
        let (_, morning) = sun_position(37.0, 172.0, 9.0);
        assert!(morning.to_degrees() < 180.0 && morning.to_degrees() > 45.0);
        assert!(sun_position(37.0, 172.0, 0.0).0 < 0.0);
    }

    #[test]
    fn south_slopes_dry_more_than_north_slopes() {
        let tan = (30.0f64).to_radians().tan();
        // A south-facing slope rises to the north (upslope azimuth 0). In mid-July the
        // sun is high enough that a 30° south slope gets about what flat ground gets, but
        // in October it gets clearly more.
        let summer = sun_position(37.0, 196.0, 13.0);
        let south = solar_exposure(summer, tan, 0.0, 0.0, 0.0);
        let north = solar_exposure(summer, tan, PI, 0.0, 0.0);
        let flat = solar_exposure(summer, 0.0, 0.0, 0.0, 0.0);
        assert!(south > north && flat > north, "{south} {flat} {north}");
        let october = sun_position(37.0, 288.0, 13.0);
        assert!(
            solar_exposure(october, tan, 0.0, 0.0, 0.0)
                > solar_exposure(october, 0.0, 0.0, 0.0, 0.0) + 0.2
        );
        let sun = summer;
        assert_eq!(solar_exposure(sun, 0.0, 0.0, 0.0, 1.0), 0.0);
        let (ts, hs) = fuel_level(25.0, 20.0, south);
        let (tn, hn) = fuel_level(25.0, 20.0, north);
        assert!(emc_simard(ts, hs) < emc_simard(tn, hn));
    }

    #[test]
    fn relax_is_exact_over_split_steps() {
        let one = relax(0.2, 0.05, 90.0, 600.0);
        let two = relax(relax(0.2, 0.05, 30.0, 600.0), 0.05, 60.0, 600.0);
        assert!((one - two).abs() < 1e-15);
        // One timelag closes 1 - 1/e of the gap.
        let m = relax(0.2, 0.0, 60.0, 60.0);
        assert!((m - 0.2 / std::f64::consts::E).abs() < 1e-12);
    }

    #[test]
    fn rain_boundary_reproduces_the_nfdrs_daily_terms() {
        // Integrating w(s) over a D-hour spell gives D W(D) from Cohen and Deeming (1985).
        let integral = |class: usize, d: f64| {
            let n = 10_000;
            let h = d / n as f64;
            (0..n)
                .map(|i| rain_boundary(class, (i as f64 + 0.5) * h) * h)
                .sum::<f64>()
        };
        for d in [1.0, 4.0, 8.0, 16.0] {
            // 100-h, BNDRYH: PPTDUR * (0.5 * PPTDUR + 41.0) (p. 5), percent.
            assert!((integral(2, d) - d * (0.5 * d + 41.0) / 100.0).abs() < 1e-9);
            // 10-h, BNDRY1/BNDRY2: PDUR * (2.7 * PDUR + 76.0) (p. 4), percent.
            assert!((integral(1, d) - d * (2.7 * d + 76.0) / 100.0).abs() < 1e-9);
            // 1-h: MC1 = 35.0 while raining (p. 4).
            assert!((integral(0, d) - 0.35 * d).abs() < 1e-9);
        }
        // Worked BNDRYH value: 6 h of rain in a day with EMCBAR = 10 %:
        // (18 * 10 + 6 * (3 + 41)) / 24 = 18.5 %.
        let bndryh = (18.0 * 0.10 + integral(2, 6.0)) / 24.0;
        assert!((bndryh - 0.185).abs() < 1e-9);
        assert_eq!(rain_boundary(2, 100.0), rain_boundary(2, RAIN_HOURS_CAP));
    }

    #[test]
    fn diurnal_cycle_hits_its_extremes() {
        let c = DiurnalCycle {
            temp_min: 10.0,
            temp_max: 30.0,
            rh_min: 15.0,
            rh_max: 60.0,
        };
        assert_eq!(c.at(6.0), (10.0, 60.0));
        assert_eq!(c.at(15.0), (30.0, 15.0));
        assert!((c.at(30.0).0 - 10.0).abs() < 1e-12);
        // Continuous at midnight.
        assert!((c.at(23.999999).0 - c.at(0.0).0).abs() < 1e-4);
    }
}
