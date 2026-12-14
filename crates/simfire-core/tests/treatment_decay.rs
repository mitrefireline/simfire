//! Wet lines and retardant that wear off (`wetline_duration`, `retardant_duration`), and
//! `is_extinguished` under pending condition changes.
use std::sync::Arc;

use simfire_core::{Landscape, Moisture, SimConfig, Simulation, Treatment, Weather};

const GR2: u8 = 102;
const N: usize = 80;

fn flat(fuel: u8) -> Arc<Landscape> {
    Arc::new(
        Landscape::new(
            N,
            N,
            30.0,
            vec![fuel; N * N],
            vec![100.0; N * N],
            None,
            None,
        )
        .unwrap(),
    )
}

fn weather() -> Weather {
    Weather {
        wind_speed: 5.0,
        wind_from: 270.0,
        moisture: Moisture::DRY,
        ..Default::default()
    }
}

/// No spotting, and a wet line that stops spread completely while it lasts.
fn config(wetline_duration: f64) -> SimConfig {
    SimConfig {
        spotting: false,
        wetline_factor: 0.0,
        wetline_duration,
        ..Default::default()
    }
}

/// Full-height band of cells at columns 40..45.
fn band() -> Vec<(usize, usize)> {
    (40..45).flat_map(|x| (0..N).map(move |y| (x, y))).collect()
}

fn at(sim: &Simulation, x: usize, y: usize) -> f64 {
    sim.arrival()[y * N + x]
}

fn wetline_run(duration: f64, step: f64) -> Simulation {
    let mut sim = Simulation::new(flat(GR2), weather(), config(duration));
    sim.apply_treatment(&band(), Treatment::Wetline);
    sim.ignite(10, 40);
    let mut t = 0.0;
    while t < 2000.0 {
        sim.advance(step);
        t += step;
    }
    sim
}

#[test]
fn permanent_wetline_by_default_holds_forever() {
    assert!(SimConfig::default().wetline_duration.is_infinite());
    assert!(SimConfig::default().retardant_duration.is_infinite());
    let sim = wetline_run(f64::INFINITY, 1e6);
    assert!(at(&sim, 39, 40).is_finite());
    assert!((45..N).all(|x| at(&sim, x, 40).is_infinite()));
    assert!(sim.is_extinguished());
}

#[test]
fn wetline_holds_until_it_dries_then_fire_crosses() {
    let dries = 200.0; // the fire reaches the line at ~109 min
    let sim = wetline_run(dries, 1e6);
    assert!(
        at(&sim, 39, 40) < dries,
        "fire must reach the line while it is wet for this test to mean anything"
    );
    assert!(
        at(&sim, 45, 40) >= dries,
        "fire crossed before the line dried"
    );
    assert!(
        at(&sim, N - 1, 40).is_finite(),
        "fire never crossed after drying"
    );
}

#[test]
fn expiry_is_independent_of_step_size() {
    let a = wetline_run(200.0, 1e6);
    let b = wetline_run(200.0, 7.3);
    assert_eq!(a.arrival(), b.arrival());
}

#[test]
fn rewetting_restarts_the_duration() {
    let mut sim = Simulation::new(flat(GR2), weather(), config(150.0));
    sim.apply_treatment(&band(), Treatment::Wetline);
    sim.ignite(10, 40);
    sim.advance(140.0);
    sim.apply_treatment(&band(), Treatment::Wetline); // now wet until 290
    sim.advance(1e6);
    assert!(at(&sim, 39, 40) < 150.0);
    assert!(
        at(&sim, 45, 40) >= 290.0,
        "re-wetting did not extend the line"
    );
    assert!(at(&sim, N - 1, 40).is_finite());
}

#[test]
fn dozer_line_over_a_wetline_is_not_removed_by_the_expiry() {
    let mut sim = Simulation::new(flat(GR2), weather(), config(30.0));
    sim.apply_treatment(&band(), Treatment::Wetline);
    sim.apply_treatment(&band(), Treatment::DozerLine);
    sim.ignite(10, 40);
    sim.advance(1e6);
    assert!((45..N).all(|x| at(&sim, x, 40).is_infinite()));
}

#[test]
fn retardant_expires_like_a_wetline() {
    let cfg = SimConfig {
        spotting: false,
        retardant_factor: 0.0,
        retardant_duration: 200.0,
        ..Default::default()
    };
    let mut sim = Simulation::new(flat(GR2), weather(), cfg);
    sim.apply_treatment(&band(), Treatment::Retardant);
    sim.ignite(10, 40);
    sim.advance(1e6);
    assert!(at(&sim, 39, 40) < 200.0);
    assert!(at(&sim, 45, 40) >= 200.0);
    assert!(at(&sim, N - 1, 40).is_finite());
}

#[test]
fn not_extinguished_while_a_wetline_expiry_is_pending() {
    let mut sim = Simulation::new(flat(GR2), weather(), config(500.0));
    sim.apply_treatment(&band(), Treatment::Wetline);
    sim.ignite(10, 40);
    sim.advance(400.0);
    assert!(at(&sim, 39, 40).is_finite());
    assert!(
        !sim.is_extinguished(),
        "the line will dry and the fire can resume"
    );
    sim.advance(1e6);
    assert!(at(&sim, N - 1, 40).is_finite());
    assert!(sim.is_extinguished());
}

#[test]
fn not_extinguished_while_a_drying_weather_change_is_scheduled() {
    let mut sim = Simulation::new(flat(GR2), weather(), config(f64::INFINITY));
    sim.ignite(40, 40);
    sim.advance(2.0);
    let mut wet = weather();
    wet.moisture = Moisture::new(0.40, 0.40, 0.40, 3.0, 3.0); // above extinction
    sim.set_weather(wet);
    sim.schedule_weather(300.0, weather());
    sim.advance(100.0);
    assert!(!sim.is_extinguished(), "drier weather is scheduled");
    sim.advance(1e6);
    assert!(sim.is_extinguished());
}

#[test]
fn burned_out_fire_is_extinguished_despite_scheduled_weather() {
    let mut sim = Simulation::new(flat(GR2), weather(), config(f64::INFINITY));
    sim.ignite(40, 40);
    sim.schedule_weather(1e5, weather());
    sim.advance(5e4);
    assert_eq!(sim.burned_cells(), N * N);
    assert!(sim.is_extinguished(), "nothing left to burn");
}
