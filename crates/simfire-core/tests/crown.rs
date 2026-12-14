//! Crown fire in the engine: head fire rates equal behave's Scott & Reinhardt final rates,
//! backing fire stays on the surface, and crown fire can be switched off.

use std::sync::Arc;

use simfire_core::{CrownState, Landscape, Moisture, SimConfig, Simulation, Weather};

const FM2: u8 = 2;
const N: usize = 400;
const ROW: usize = 20;
const FT_TO_M: f64 = 0.3048;

/// Flat fuel model 2 under a 15 m canopy (cover 0.5, base 1 m, bulk density 0.1 kg/m³).
fn stand(base_height: f32) -> Arc<Landscape> {
    let n = N * 40;
    let land = Landscape::new(
        N,
        40,
        30.0,
        vec![FM2; n],
        vec![100.0; n],
        Some(vec![0.5; n]),
        Some(vec![15.0; n]),
    )
    .unwrap()
    .with_crown_fuels(vec![base_height; n], vec![0.1; n])
    .unwrap();
    Arc::new(land)
}

fn run(moisture: Moisture, crown_fire: bool, base_height: f32) -> Simulation {
    let w = Weather {
        wind_speed: 25.0 * 0.44704, // 25 mph
        wind_from: 270.0,
        moisture,
        ..Default::default()
    };
    let config = SimConfig {
        crown_fire,
        spotting: false,
        ..Default::default()
    };
    let mut sim = Simulation::new(stand(base_height), w, config);
    sim.ignite(20, ROW);
    sim.advance(1e6);
    sim
}

/// Head fire rate (m/min) measured between two cells downwind of the ignition.
fn head_rate(sim: &Simulation) -> f64 {
    let t = |x: usize| sim.arrival()[ROW * N + x];
    200.0 * 30.0 / (t(300) - t(100))
}

fn state(sim: &Simulation, x: usize) -> u8 {
    sim.crown_state()[ROW * N + x]
}

#[test]
fn active_crown_fire_runs_at_behaves_crown_rate() {
    // behave: fuel 2, very dry, 25 mph, flat -> crowning at 127.749529 ft/min.
    let sim = run(Moisture::VERY_DRY, true, 1.0);
    let want = 127.749529 * FT_TO_M;
    assert!(
        (head_rate(&sim) - want).abs() < 1e-3 * want,
        "{}",
        head_rate(&sim)
    );
    assert_eq!(state(&sim, 200), CrownState::Crowning as u8);
}

#[test]
fn torching_fire_runs_at_behaves_passive_rate() {
    // behave: fuel 2, dry, 25 mph, flat -> torching (CFB 0.791) at 71.358739 ft/min.
    let sim = run(Moisture::DRY, true, 1.0);
    let want = 71.358739 * FT_TO_M;
    assert!(
        (head_rate(&sim) - want).abs() < 1e-3 * want,
        "{}",
        head_rate(&sim)
    );
    assert_eq!(state(&sim, 200), CrownState::Torching as u8);
    // Van Wagner: a 1 m crown base at 100% foliar moisture ignites at 168 kW/m. The
    // backing fire (about 120 kW/m here) stays on the surface.
    let backing = ROW * N + 5;
    assert!(sim.fireline_intensity()[backing] < 168.0, "test premise");
    assert_eq!(state(&sim, 5), CrownState::Surface as u8, "backing fire");
}

#[test]
fn crown_fire_can_be_switched_off_and_needs_low_crowns() {
    let crown = run(Moisture::VERY_DRY, true, 1.0);
    let surface = run(Moisture::VERY_DRY, false, 1.0);
    assert!(head_rate(&crown) > 2.0 * head_rate(&surface));
    assert!(surface.crown_state().iter().all(|&s| s == 0));
    // Raise the canopy base to 12 m: the surface fire can no longer reach the crowns.
    let high = run(Moisture::VERY_DRY, true, 12.0);
    assert!((head_rate(&high) - head_rate(&surface)).abs() < 1e-9);
    assert!(high.crown_state().iter().all(|&s| s == 0));
}

#[test]
fn crown_flames_are_far_longer_than_surface_flames() {
    let crown = run(Moisture::VERY_DRY, true, 1.0);
    let surface = run(Moisture::VERY_DRY, false, 1.0);
    let i = ROW * N + 200;
    assert!(crown.flame_length()[i] > 5.0 * surface.flame_length()[i]);
    assert!(crown.fireline_intensity()[i] > 10_000.0, "kW/m");
}

#[test]
fn wet_crown_fuel_keeps_r_sa_infinite_and_avoids_nan() {
    use simfire_core::{Canopy, CrownFire, FuelCatalog, Fuelbed};
    let cat = FuelCatalog::standard();
    let m = Moisture::new(0.28, 0.29, 0.30, 1.20, 1.50);
    let bed = Fuelbed::new(cat.get(188).unwrap(), &m);
    let bed10 = Fuelbed::new(cat.get(10).unwrap(), &m);
    let canopy = Canopy {
        cover: 0.4,
        height: 10.0,
        base_height: 0.5,
        bulk_density: 0.30,
        foliar_moisture: 0.80,
    };
    let waf = bed.wind_adjustment_factor(canopy.cover, canopy.height / 0.3048);
    let s = bed.spread(waf * 40.0 * 88.0, 0.0, 0.4, 0.0, true);
    let c = CrownFire::new(
        &bed,
        &s,
        &bed10,
        waf,
        40.0 * 88.0,
        0.0,
        0.4,
        0.0,
        &canopy,
        true,
    );
    assert!(c.r_sa.is_infinite());
    assert_eq!(c.crown_fraction_burned, 0.0);
    assert_eq!(c.final_ros, s.ros_head);

    let s0 = bed.spread(0.0, 0.0, 0.4, 0.0, false);
    let c0 = CrownFire::new(
        &bed,
        &s0,
        &bed10,
        0.0,
        40.0 * 88.0,
        0.0,
        0.4,
        0.0,
        &canopy,
        false,
    );
    assert!(c0.r_sa.is_infinite());
    assert_eq!(c0.crown_fraction_burned, 0.0);
    assert!(c0.final_ros.is_finite());
}
