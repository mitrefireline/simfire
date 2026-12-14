//! Input validation and bookkeeping edge cases: stale queue entries for burned cells, non-finite
//! or negative advance times, NaN weather schedule times, wind grids of the wrong size and bad
//! procedural-terrain parameters.
//! Work item N9.

use std::sync::Arc;

use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::{Landscape, LandscapeError, Moisture, SimConfig, SimError, Simulation, Weather};

const GR2: u8 = 102;

fn flat(w: usize, h: usize) -> Arc<Landscape> {
    Arc::new(Landscape::new(w, h, 30.0, vec![GR2; w * h], vec![100.0; w * h], None, None).unwrap())
}

fn weather() -> Weather {
    Weather {
        wind_speed: 2.0,
        wind_from: 270.0,
        moisture: Moisture::DRY,
        ..Default::default()
    }
}

fn config() -> SimConfig {
    SimConfig {
        spotting: false,
        ..Default::default()
    }
}

#[test]
fn burned_cell_with_a_queued_edge_event_does_not_block_extinguished() {
    // Two cells: igniting the second by hand while its edge event from the first is still
    // queued leaves a heap entry with a current stamp for a burned cell.
    let mut sim = Simulation::new(flat(2, 1), weather(), config());
    assert!(sim.ignite(0, 0));
    sim.advance(0.001);
    assert!(
        sim.arrival()[1].is_infinite(),
        "second cell burned too soon"
    );
    assert!(sim.ignite(1, 0));
    assert_eq!(sim.burned_cells(), 2);
    assert!(sim.is_extinguished());
}

#[test]
fn advance_rejects_non_finite_and_negative_steps() {
    let mut cfg = config();
    // With the moisture model on, advance(inf) used to loop forever.
    cfg.moisture_model = true;
    let mut sim = Simulation::new(flat(8, 8), weather(), cfg);
    sim.ignite(4, 4);
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -1.0] {
        assert!(
            matches!(sim.try_advance(bad), Err(SimError::InvalidTime { .. })),
            "{bad} accepted"
        );
    }
    assert_eq!(sim.time(), 0.0);
    sim.try_advance(30.0).unwrap();
    assert_eq!(sim.time(), 30.0);
    sim.try_advance(0.0).unwrap();
    assert_eq!(sim.time(), 30.0);
}

#[test]
#[should_panic(expected = "advance")]
fn advance_panics_on_infinite_step() {
    let mut sim = Simulation::new(flat(4, 4), weather(), config());
    sim.advance(f64::INFINITY);
}

#[test]
fn schedule_weather_rejects_nan_time() {
    let mut sim = Simulation::new(flat(40, 5), weather(), config());
    assert!(matches!(
        sim.try_schedule_weather(f64::NAN, weather()),
        Err(SimError::InvalidTime { .. })
    ));
    // A later change still applies: a NaN entry used to sort first and block it.
    let calm_wet = Weather {
        moisture: Moisture::new(0.4, 0.4, 0.4, 3.0, 3.0),
        ..weather()
    };
    sim.try_schedule_weather(10.0, calm_wet).unwrap();
    sim.ignite(0, 2);
    sim.advance(10.0);
    let burned = sim.burned_cells();
    sim.advance(600.0);
    assert_eq!(
        sim.burned_cells(),
        burned,
        "the wet weather change did not apply"
    );
}

#[test]
fn wind_grid_must_have_one_value_per_cell() {
    let land = flat(6, 4);
    let grid = |n: usize, m: usize| Weather {
        wind_grid: Some(Arc::new((vec![1.0; n], vec![0.0; m]))),
        ..weather()
    };
    assert!(grid(24, 24).validate(24).is_ok());
    assert_eq!(
        grid(24, 23).validate(24),
        Err(SimError::WindGridLength {
            expected: 24,
            speed: 24,
            direction: 23
        })
    );
    let mut sim = Simulation::new(land.clone(), weather(), config());
    assert!(sim.try_set_weather(grid(23, 24)).is_err());
    assert!(sim.try_schedule_weather(5.0, grid(25, 25)).is_err());
    assert!(sim.try_set_weather(grid(24, 24)).is_ok());
    let r = std::panic::catch_unwind(|| Simulation::new(land.clone(), grid(4, 4), config()));
    assert!(r.is_err(), "Simulation::new accepted a short wind grid");
}

#[test]
fn procgen_rejects_bad_parameters() {
    let ok = ProcgenParams {
        width: 16,
        height: 16,
        ..Default::default()
    };
    assert!(generate(&ok).is_ok());
    assert_eq!(
        generate(&ProcgenParams {
            width: 0,
            ..ok.clone()
        })
        .unwrap_err(),
        LandscapeError::Empty
    );
    for p in [
        ProcgenParams {
            cell_size: 0.0,
            ..ok.clone()
        },
        ProcgenParams {
            cell_size: f64::NAN,
            ..ok.clone()
        },
        ProcgenParams {
            feature_scale: 0.0,
            ..ok.clone()
        },
        ProcgenParams {
            feature_scale: f64::INFINITY,
            ..ok.clone()
        },
        ProcgenParams {
            relief: f64::NAN,
            ..ok.clone()
        },
        ProcgenParams {
            base_elevation: f64::NEG_INFINITY,
            ..ok.clone()
        },
    ] {
        assert!(
            matches!(generate(&p), Err(LandscapeError::InvalidParameter { .. })),
            "{p:?} accepted"
        );
    }
}
