//! Crown fire: Van Wagner (1977) initiation, Rothermel (1991) active crown spread and Scott &
//! Reinhardt (2001) crown fraction burned, ported from the USFS `behave` library (public
//! domain), `Crown::doCrownRunScottAndReinhardt`.
//!
//! Imperial units inside (ft, ft/min, BTU) to match the Rothermel math; canopy inputs are SI.

use crate::surface::{FT_PER_M, Fuelbed, Spread};

/// Mass-loss heat of canopy fuel, BTU/lb (behave's hard-coded low heat of combustion).
const CANOPY_HEAT: f64 = 8000.0;
/// Behave's unit conversions, kept verbatim for parity.
const KW_PER_M_TO_BTU_PER_FT_S: f64 = 0.2886719;
const M_PER_MIN_TO_FT_PER_MIN: f64 = 3.28084;
const KG_M3_TO_LB_FT3: f64 = 0.06242781786;
const LB_FT3_TO_KG_M3: f64 = 16.0185;
/// Crown fuel (fuel model 10) wind adjustment factor.
const CROWN_WAF: f64 = 0.4;
/// Rothermel (1991): active crown fire spread rate is 3.34 x fuel model 10's.
const CROWN_ROS_FACTOR: f64 = 3.34;
const FTPM_PER_MPH: f64 = 88.0;

/// Canopy fuel at a point (SI).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Canopy {
    /// Canopy cover, fraction 0-1.
    pub cover: f64,
    /// Stand height, m.
    pub height: f64,
    /// Canopy base height, m.
    pub base_height: f64,
    /// Canopy bulk density, kg/m³.
    pub bulk_density: f64,
    /// Foliar moisture content, fraction (1.0 = 100%).
    pub foliar_moisture: f64,
}

/// Fire type in Scott & Reinhardt's classification.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FireType {
    #[default]
    Surface = 0,
    /// Passive crown fire: individual trees or groups torch.
    Torching = 1,
    /// A surface fire that could not initiate a crown fire, but one arriving from elsewhere
    /// would keep spreading as an active crown fire.
    ConditionalCrown = 2,
    /// Active crown fire spreading through the canopy.
    Crowning = 3,
}

/// Head-fire crown behavior (imperial units).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CrownFire {
    pub fire_type: FireType,
    /// Active crown fire head rate of spread, ft/min (Rothermel 1991).
    pub crown_ros: f64,
    /// Crown fire length-to-width ratio and eccentricity (from 20-ft wind).
    pub crown_length_to_width: f64,
    pub crown_eccentricity: f64,
    /// Crown fire spreads with the wind (behave assumes zero slope for crown fuel).
    pub crown_heading: f64,
    /// Surface intensity needed to ignite the canopy (Van Wagner), BTU/ft/s.
    pub critical_intensity: f64,
    /// Surface spread rate at which torching starts (R'initiation), ft/min.
    pub r_initiation: f64,
    /// Surface spread rate at which the crown fraction burned reaches 1 (R'sa), ft/min.
    pub r_sa: f64,
    /// Whether the canopy can sustain active crown fire (crown ROS >= 3 / CBD).
    pub active: bool,
    /// Heat per unit area of surface and canopy fuel, BTU/ft².
    pub surface_hpa: f64,
    pub canopy_hpa: f64,
    /// Head-fire outputs.
    pub crown_fraction_burned: f64,
    pub final_ros: f64,
    pub final_intensity: f64,
    pub final_flame_length: f64,
}

/// Thomas (1963) flame length (ft) for crown fires from fireline intensity (BTU/ft/s).
#[inline]
pub fn thomas_flame_length(intensity: f64) -> f64 {
    if intensity <= 0.0 {
        0.0
    } else {
        0.2 * intensity.powf(2.0 / 3.0)
    }
}

impl CrownFire {
    /// Crown fire behavior for a head fire.
    ///
    /// * `surface_bed`, `surface` - the surface fuelbed and its spread ellipse
    /// * `crown_bed` - fuel model 10 under the same moisture
    /// * `waf` - surface wind adjustment factor
    /// * `wind_20ft` - 20-ft wind, ft/min; `wind_heading` - azimuth it blows toward
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        surface_bed: &Fuelbed,
        surface: &Spread,
        crown_bed: &Fuelbed,
        waf: f64,
        wind_20ft: f64,
        wind_heading: f64,
        tan_slope: f64,
        upslope: f64,
        canopy: &Canopy,
        wind_limit: bool,
    ) -> Self {
        let mut c = Self {
            crown_length_to_width: 1.0,
            crown_heading: wind_heading,
            ..Self::default()
        };
        let surface_ros = surface.ros_head;
        // No canopy, no crown fire. Fuels too wet to burn take the general path below, as
        // in behave: the surface or crown spread is then zero, and the fire type, crown
        // length-to-width ratio and flame length follow from that.
        if canopy.bulk_density <= 0.0 {
            c.final_ros = surface_ros;
            c.surface_hpa = surface_bed.reaction_intensity * surface_bed.residence_time;
            c.final_intensity = surface_ros * c.surface_hpa / 60.0;
            c.final_flame_length = surface.flame_length(surface_ros);
            return c;
        }
        let hpa_s = surface_bed.reaction_intensity * surface_bed.residence_time;
        let intensity_s = surface_ros * hpa_s / 60.0;
        c.surface_hpa = hpa_s;

        // Active crown fire spread: fuel model 10, WAF 0.4, no slope, upslope wind.
        let crown = crown_bed.spread(
            CROWN_WAF * wind_20ft,
            wind_heading,
            0.0,
            wind_heading,
            wind_limit,
        );
        c.crown_ros = CROWN_ROS_FACTOR * crown.ros_head;
        let wind_mph = wind_20ft / FTPM_PER_MPH;
        if wind_20ft > 1e-7 {
            c.crown_length_to_width = 1.0 + 0.125 * wind_mph;
        }
        let lw = c.crown_length_to_width;
        c.crown_eccentricity = if lw > 1.0 {
            (lw * lw - 1.0).sqrt() / lw
        } else {
            0.0
        };

        // Canopy fuel.
        let cbd_lb = canopy.bulk_density * KG_M3_TO_LB_FT3;
        let height_ft = canopy.height * FT_PER_M;
        let base_ft = canopy.base_height * FT_PER_M;
        c.canopy_hpa = cbd_lb * (height_ft - base_ft) * CANOPY_HEAT;
        let crown_hpa = hpa_s + c.canopy_hpa;
        let crown_intensity = c.crown_ros / 60.0 * crown_hpa;

        // Active crowning threshold R'active = 3 / CBD (m/min).
        let cbd_kg = cbd_lb * LB_FT3_TO_KG_M3;
        let r_active = M_PER_MIN_TO_FT_PER_MIN * 3.0 / cbd_kg;
        let active_ratio = c.crown_ros / r_active;

        // Van Wagner critical surface intensity for crown ignition.
        let fmc = (canopy.foliar_moisture * 100.0).max(30.0);
        let cbh = canopy.base_height.max(0.1);
        c.critical_intensity =
            (0.010 * cbh * (460.0 + 25.9 * fmc)).powf(1.5) * KW_PER_M_TO_BTU_PER_FT_S;
        let transition_ratio = intensity_s / c.critical_intensity;

        c.active = active_ratio >= 1.0;
        c.fire_type = match (transition_ratio >= 1.0, c.active) {
            (false, false) => FireType::Surface,
            (false, true) => FireType::ConditionalCrown,
            (true, false) => FireType::Torching,
            (true, true) => FireType::Crowning,
        };

        // O'active: 20-ft wind at which fuel model 10 reaches R'active.
        // R'sa: surface spread at O'active; R'initiation: surface spread at critical intensity.
        // When the crown fuel cannot burn (crown_ros == 0), O'active is infinite, so R'sa is
        // infinite (and cfb = 0) even with the wind limit on or zero surface WAF.
        c.r_sa = if c.crown_ros > 0.0 {
            let r10 = r_active / CROWN_ROS_FACTOR;
            let k = crown_bed.wind_c * crown_bed.relative_packing_ratio.powf(-crown_bed.wind_e);
            let a = (r10 / crown_bed.ros0 - 1.0) / k;
            let o_active = if a > 0.0 {
                a.powf(1.0 / crown_bed.wind_b) / CROWN_WAF
            } else {
                0.0
            };
            surface_bed
                .spread(waf * o_active, wind_heading, tan_slope, upslope, wind_limit)
                .ros_head
        } else {
            f64::INFINITY
        };
        c.r_initiation = 60.0 * c.critical_intensity / hpa_s;

        c.crown_fraction_burned = c.cfb(surface_ros);
        let (ros, intensity, flame) = match c.fire_type {
            FireType::Surface | FireType::ConditionalCrown => {
                (surface_ros, intensity_s, surface.flame_length(surface_ros))
            }
            FireType::Torching => {
                let ros = surface_ros + c.crown_fraction_burned * (c.crown_ros - surface_ros);
                let hpa = hpa_s + c.canopy_hpa * c.crown_fraction_burned;
                let i = hpa * ros / 60.0;
                (ros, i, thomas_flame_length(i))
            }
            FireType::Crowning => (
                c.crown_ros,
                crown_intensity,
                thomas_flame_length(crown_intensity),
            ),
        };
        c.final_ros = ros;
        c.final_intensity = intensity;
        c.final_flame_length = flame;
        c
    }

    /// Scott & Reinhardt crown fraction burned for a surface fire spreading at `surface_ros`.
    #[inline]
    pub fn cfb(&self, surface_ros: f64) -> f64 {
        let den = self.r_sa - self.r_initiation;
        if den > 1e-7 {
            ((surface_ros - self.r_initiation) / den).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}
