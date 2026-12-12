//! Ember spotting in the engine: reproducible, step-size invariant, downwind, and able to
//! jump barriers that surface spread cannot cross.

use std::sync::Arc;

use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::{Landscape, Moisture, SimConfig, Simulation, Weather};

const SH5: u8 = 145;
const WATER: u8 = 98;

fn windy(from: f64) -> Weather {
    Weather {
        wind_speed: 9.0,
        wind_from: from,
        moisture: Moisture::VERY_DRY,
        air_temperature: 32.0,
        ..Default::default()
    }
}

/// 200 x 80 chaparral with a 10-cell (300 m) river at x = 100..110.
fn river() -> Arc<Landscape> {
    let (w, h) = (200, 80);
    let mut f = vec![SH5; w * h];
    for y in 0..h {
        for x in 100..110 {
            f[y * w + x] = WATER;
        }
    }
    Arc::new(Landscape::new(w, h, 30.0, f, vec![100.0; w * h], None, None).unwrap())
}

fn run_river(spotting: bool, seed: u64) -> Simulation {
    let config = SimConfig {
        spotting,
        seed,
        ..Default::default()
    };
    let mut sim = Simulation::new(river(), windy(270.0), config);
    sim.ignite(40, 40);
    sim.advance(240.0);
    sim
}

fn burned_east_of_river(sim: &Simulation) -> usize {
    let w = sim.landscape().width();
    sim.arrival()
        .iter()
        .enumerate()
        .filter(|(i, t)| i % w >= 110 && t.is_finite())
        .count()
}

#[test]
fn embers_jump_a_river_that_spread_cannot_cross() {
    let off = run_river(false, 0);
    assert_eq!(burned_east_of_river(&off), 0, "300 m of water stops spread");
    assert_eq!(off.embers_launched(), 0);
    let on = run_river(true, 0);
    assert!(on.spot_fires() > 0, "launched {}", on.embers_launched());
    assert!(burned_east_of_river(&on) > 0);
}

#[test]
fn spotting_is_reproducible_and_depends_on_the_seed() {
    let a = run_river(true, 1);
    let b = run_river(true, 1);
    assert_eq!(a.arrival(), b.arrival());
    assert_eq!(a.spot_fires(), b.spot_fires());
    let c = run_river(true, 2);
    assert_ne!(a.arrival(), c.arrival());
}

#[test]
fn step_size_does_not_change_a_run_with_spotting() {
    let land = Arc::new(
        generate(&ProcgenParams {
            width: 160,
            height: 160,
            seed: 3,
            ..Default::default()
        })
        .expect("valid params"),
    );
    let mut a = Simulation::new(land.clone(), windy(250.0), SimConfig::default());
    let mut b = a.clone();
    a.ignite(40, 80);
    b.ignite(40, 80);
    a.advance(300.0);
    for _ in 0..300 {
        b.advance(1.0);
    }
    assert!(a.spot_fires() > 0, "test premise: some spotting");
    assert_eq!(a.arrival(), b.arrival());
    assert_eq!(a.embers_launched(), b.embers_launched());
}

#[test]
fn spot_fires_start_downwind() {
    let sim = run_river(true, 4);
    let w = sim.landscape().width();
    // Ignition at x = 40; every cell burned before the main front could reach it must be
    // a spot fire downwind (east). Cells west of the ignition burn only by backing spread.
    let west_far: usize = sim
        .arrival()
        .iter()
        .enumerate()
        .filter(|(i, t)| i % w < 20 && t.is_finite())
        .count();
    let east_far = burned_east_of_river(&sim);
    assert!(
        east_far > 0 && west_far == 0,
        "east {east_far} west {west_far}"
    );
}

#[test]
fn calm_air_launches_no_embers() {
    let mut w = windy(0.0);
    w.wind_speed = 0.0;
    let mut sim = Simulation::new(river(), w, SimConfig::default());
    sim.ignite(40, 40);
    sim.advance(240.0);
    assert!(sim.burned_cells() > 10);
    assert_eq!(sim.embers_launched(), 0);
}
