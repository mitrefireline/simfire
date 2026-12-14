//! Terrain wind solver behavior that the WindNinja parity cases don't pin: flat terrain,
//! determinism, the coarse mesh, the null run, input validation and the engine hookup.

use std::sync::Arc;

use simfire_core::wind::{TerrainWind, WindConfig, WindError};
use simfire_core::{Landscape, SimConfig, Simulation, Weather};

const CS: f64 = 30.0;

fn hill(n: usize) -> Vec<f32> {
    let c = (n as f64 - 1.0) / 2.0;
    (0..n * n)
        .map(|k| {
            let (x, y) = (((k % n) as f64 - c) * CS, ((k / n) as f64 - c) * CS);
            (800.0 + 150.0 * (-(x * x + y * y) / (2.0 * 250.0f64.powi(2))).exp()) as f32
        })
        .collect()
}

fn angle_diff(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

#[test]
fn flat_terrain_keeps_the_input_wind() {
    let (w, h) = (24, 20);
    let solver = TerrainWind::new(&vec![500.0; w * h], w, h, CS, WindConfig::default()).unwrap();
    let f = solver.solve(7.0, 225.0).unwrap();
    // A uniform log profile is already mass-conserving: φ stays at rounding level.
    for (s, d) in f.speed.iter().zip(&f.direction) {
        // Linear interpolation of the log profile between layers: within 1%.
        assert!((s - 7.0).abs() < 0.07, "{s}");
        assert!(angle_diff(*d, 225.0) < 1e-3, "{d}");
    }
}

#[test]
fn solves_are_deterministic_and_independent_of_order() {
    let n = 40;
    let solver = TerrainWind::new(&hill(n), n, n, CS, WindConfig::default()).unwrap();
    let a = solver.solve(6.0, 250.0).unwrap();
    let _ = solver.solve(12.0, 10.0).unwrap();
    let b = solver.clone().solve(6.0, 250.0).unwrap();
    assert_eq!(a, b);
}

#[test]
fn coarse_mesh_covers_the_grid() {
    let n = 60;
    let config = WindConfig {
        mesh_resolution: Some(90.0),
        ..WindConfig::default()
    };
    let solver = TerrainWind::new(&hill(n), n, n, CS, config).unwrap();
    assert_eq!(solver.mesh_shape(), (20, 20, 20));
    let f = solver.solve(6.0, 270.0).unwrap();
    assert_eq!(f.speed.len(), n * n);
    let crest = f.speed[30 * n + 30];
    assert!(
        crest > 6.4,
        "crest speed-up lost on the coarse mesh: {crest}"
    );
    // A mesh finer than the cells is clamped to the cells.
    let fine = WindConfig {
        mesh_resolution: Some(10.0),
        ..WindConfig::default()
    };
    let solver = TerrainWind::new(&hill(n), n, n, CS, fine).unwrap();
    assert_eq!(solver.mesh_shape(), (n, n, 20));
}

#[test]
fn calm_input_gives_calm_output() {
    let n = 12;
    let solver = TerrainWind::new(&hill(n), n, n, CS, WindConfig::default()).unwrap();
    let f = solver.solve(0.0, 90.0).unwrap();
    assert!(f.speed.iter().all(|&s| s == 0.0));
    assert!(f.direction.iter().all(|&d| d == 90.0));
}

#[test]
fn directions_stay_below_360() {
    // A from-direction a hair below 360 (or below 0) rounds to 360.0 in f32; the field
    // reports it as 0, in [0, 360) as documented.
    let n = 12;
    let solver = TerrainWind::new(&vec![500.0; n * n], n, n, CS, WindConfig::default()).unwrap();
    for from in [-1e-9, 360.0 - 1e-9, 720.0, -360.0] {
        for speed in [0.0, 5.0] {
            let f = solver.solve(speed, from).unwrap();
            assert!(
                f.direction.iter().all(|d| (0.0..360.0).contains(d)),
                "from {from}, speed {speed}: {:?}",
                f.direction.iter().copied().fold(f32::MIN, f32::max)
            );
        }
    }
}

#[test]
fn rejects_bad_input() {
    let n = 12;
    let ok = WindConfig::default();
    assert!(matches!(
        TerrainWind::new(&hill(n), n, n + 1, CS, ok.clone()),
        Err(WindError::ShapeMismatch { .. })
    ));
    let mut nan = hill(n);
    nan[5] = f32::NAN;
    assert_eq!(
        TerrainWind::new(&nan, n, n, CS, ok.clone()).unwrap_err(),
        WindError::NonFiniteElevation { index: 5 }
    );
    // A nodata sentinel left in the DEM is refused, not meshed as a 10 km pit.
    let mut nodata = hill(n);
    nodata[7] = -9999.0;
    assert_eq!(
        TerrainWind::new(&nodata, n, n, CS, ok.clone()).unwrap_err(),
        WindError::ElevationOutOfRange {
            index: 7,
            value: -9999.0
        }
    );
    assert!(matches!(
        TerrainWind::new(&[0.0; 4], 2, 2, CS, ok.clone()),
        Err(WindError::TooSmall { .. })
    ));
    for config in [
        WindConfig {
            latitude: 91.0,
            ..ok.clone()
        },
        WindConfig {
            tolerance: 0.0,
            ..ok.clone()
        },
        WindConfig {
            vertical_growth: 1.0,
            ..ok.clone()
        },
        WindConfig {
            mesh_resolution: Some(f64::NAN),
            ..ok.clone()
        },
    ] {
        assert!(matches!(
            TerrainWind::new(&hill(n), n, n, CS, config),
            Err(WindError::InvalidParameter { .. })
        ));
    }
    let solver = TerrainWind::new(&hill(n), n, n, CS, ok).unwrap();
    assert!(solver.solve(-1.0, 0.0).is_err());
    assert!(solver.solve(1.0, f64::INFINITY).is_err());
    let capped = WindConfig {
        tolerance: 1e-30,
        max_iterations: 2,
        ..WindConfig::default()
    };
    let solver = TerrainWind::new(&hill(n), n, n, CS, capped).unwrap();
    assert!(matches!(
        solver.solve(5.0, 0.0),
        Err(WindError::NotConverged { iterations: 2, .. })
    ));
}

#[test]
fn terrain_wind_drives_the_engine_wind_grid() {
    let n = 48;
    let land = Arc::new(Landscape::new(n, n, CS, vec![102; n * n], hill(n), None, None).unwrap());
    let solver = TerrainWind::from_landscape(&land, WindConfig::default()).unwrap();
    let f = solver.solve(6.0, 270.0).unwrap();
    let uniform = Weather {
        wind_speed: 6.0,
        wind_from: 270.0,
        ..Default::default()
    };
    let terrain = Weather {
        wind_grid: Some(Arc::new((f.speed, f.direction))),
        ..uniform.clone()
    };
    terrain.validate(n * n).unwrap();
    let mut runs = Vec::new();
    for w in [uniform, terrain] {
        let mut sim = Simulation::new(land.clone(), w, SimConfig::default());
        sim.ignite(8, n / 2);
        sim.advance(30.0);
        runs.push(sim.arrival().to_vec());
    }
    // Slower than the input at the hill's upwind foot, where the fire starts.
    let burned = |a: &[f64]| a.iter().filter(|t| t.is_finite()).count();
    assert!(
        burned(&runs[1]) < burned(&runs[0]),
        "{} vs {}",
        burned(&runs[1]),
        burned(&runs[0])
    );
}
