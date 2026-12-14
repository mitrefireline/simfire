//! Terrain-corrected spotting and torching-tree spotting in the engine: the ridge/valley
//! inputs derived from the grid, opt-in flags that leave default runs alone, and step-size
//! invariance with the flags on.

use std::sync::Arc;

use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::spotting::{SpotLocation, mountain_spot_distance, ridge_valley};
use simfire_core::{Landscape, Moisture, SimConfig, Simulation, Weather};

const SH5: u8 = 145;
const CS: f64 = 30.0;
const EAST: f64 = std::f64::consts::FRAC_PI_2;
const WEST: f64 = 3.0 * std::f64::consts::FRAC_PI_2;

/// Ridges running north-south: a cosine profile across x with a 2400 m wavelength and
/// 400 m of relief, crest at column 100, valleys at columns 60 and 140.
fn ridges() -> Landscape {
    let (w, h) = (240, 10);
    let crest = 100.5 * CS;
    let elevation: Vec<f32> = (0..w * h)
        .map(|i| {
            let x = ((i % w) as f64 + 0.5) * CS;
            (300.0 + 200.0 * (std::f64::consts::TAU * (x - crest) / 2400.0).cos()) as f32
        })
        .collect();
    Landscape::new(w, h, CS, vec![SH5; w * h], elevation, None, None).unwrap()
}

#[test]
fn ridge_valley_reads_position_relief_and_spacing_from_the_wind_profile() {
    let land = ridges();
    let at = |x: usize, downwind: f64| ridge_valley(&land, land.index(x, 5), downwind, 1500.0);

    let crest = at(100, EAST).unwrap();
    assert_eq!(crest.location, SpotLocation::RidgeTop);
    assert!((crest.elevation - 400.0).abs() < 1e-3, "{crest:?}");
    assert!((crest.distance - 1200.0).abs() < 1e-9, "{crest:?}");

    assert_eq!(at(60, EAST).unwrap().location, SpotLocation::ValleyBottom);
    // West of the crest the ground rises downwind of an east-blowing wind: windward.
    assert_eq!(
        at(80, EAST).unwrap().location,
        SpotLocation::MidslopeWindward
    );
    assert_eq!(
        at(120, EAST).unwrap().location,
        SpotLocation::MidslopeLeeward
    );
    // Reverse the wind and the slopes swap.
    assert_eq!(
        at(80, WEST).unwrap().location,
        SpotLocation::MidslopeLeeward
    );
    assert_eq!(
        at(120, WEST).unwrap().location,
        SpotLocation::MidslopeWindward
    );

    // A wind along the ridges sees no relief.
    assert_eq!(ridge_valley(&land, land.index(80, 5), 0.0, 1500.0), None);
    let flat = Landscape::new(5, 5, CS, vec![SH5; 25], vec![100.0; 25], None, None).unwrap();
    assert_eq!(ridge_valley(&flat, 12, EAST, 1500.0), None);
}

#[test]
fn windward_embers_carry_farther_than_leeward() {
    // behave's correction applied to the derived inputs: same flat distance, different
    // slope positions.
    let land = ridges();
    let d = |x: usize| {
        let rv = ridge_valley(&land, land.index(x, 5), EAST, 1500.0).unwrap();
        mountain_spot_distance(800.0, &rv)
    };
    assert!(d(80) > 800.0 && d(120) < 800.0, "{} {}", d(80), d(120));
}

fn windy() -> Weather {
    Weather {
        wind_speed: 9.0,
        wind_from: 250.0,
        moisture: Moisture::VERY_DRY,
        air_temperature: 32.0,
        ..Default::default()
    }
}

/// Procedural terrain and fuels with canopy bulk density capped at 0.05 kg/m³, so timber
/// torches (passive crown fire) instead of crowning.
fn procgen() -> Arc<Landscape> {
    let g = generate(&ProcgenParams {
        width: 160,
        height: 160,
        seed: 3,
        ..Default::default()
    })
    .expect("valid params");
    let land = Landscape::new(
        g.width(),
        g.height(),
        g.cell_size(),
        g.fuel().to_vec(),
        g.elevation().to_vec(),
        Some(g.canopy_cover().to_vec()),
        Some(g.canopy_height().to_vec()),
    )
    .unwrap()
    .with_crown_fuels(
        g.canopy_base_height().to_vec(),
        g.canopy_bulk_density()
            .iter()
            .map(|&d| d.min(0.05))
            .collect(),
    )
    .unwrap();
    Arc::new(land)
}

fn flags(spot_terrain: bool, torching_tree_spotting: bool) -> SimConfig {
    SimConfig {
        spot_terrain,
        torching_tree_spotting,
        ..Default::default()
    }
}

fn run(config: SimConfig) -> Simulation {
    let mut sim = Simulation::new(procgen(), windy(), config);
    sim.ignite(40, 80);
    sim.advance(300.0);
    sim
}

#[test]
fn new_spotting_options_are_off_by_default_and_change_runs_when_on() {
    let d = SimConfig::default();
    assert!(!d.spot_terrain && !d.torching_tree_spotting);
    let base = run(SimConfig::default());
    assert_eq!(base.arrival(), run(flags(false, false)).arrival());
    assert!(base.spot_fires() > 0, "test premise: some spotting");
    assert!(
        base.crown_state().contains(&1),
        "test premise: some torching"
    );
    for (terrain, torch) in [(true, false), (false, true), (true, true)] {
        let on = run(flags(terrain, torch));
        assert_ne!(
            on.arrival(),
            base.arrival(),
            "terrain {terrain} torch {torch}"
        );
    }
}

#[test]
fn step_size_does_not_change_a_run_with_terrain_and_torching_tree_spotting() {
    let mut a = Simulation::new(procgen(), windy(), flags(true, true));
    let mut b = a.clone();
    let mut c = a.clone();
    for s in [&mut a, &mut b, &mut c] {
        s.ignite(40, 80);
    }
    a.advance(300.0);
    for _ in 0..300 {
        b.advance(1.0);
    }
    for _ in 0..40 {
        c.advance(7.5);
    }
    assert!(a.spot_fires() > 0, "test premise: some spotting");
    assert_eq!(a.arrival(), b.arrival());
    assert_eq!(a.arrival(), c.arrival());
    assert_eq!(a.embers_launched(), b.embers_launched());
    assert_eq!(a.spot_fires(), c.spot_fires());
}
