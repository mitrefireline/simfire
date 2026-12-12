//! Rate-of-spread adjustment by fuel model (`SimConfig::ros_adjustment`, N27): 1.0
//! everywhere is the plain model bit for bit, a factor scales arrival times in that fuel by
//! its inverse, and other fuels are untouched.

use std::sync::Arc;

use simfire_core::{Landscape, Moisture, SimConfig, Simulation, Weather};

const GR2: u8 = 102;
const SH5: u8 = 145;

/// West half GR2, east half SH5.
fn split(w: usize, h: usize) -> Arc<Landscape> {
    let fuel = (0..w * h)
        .map(|i| if i % w < w / 2 { GR2 } else { SH5 })
        .collect();
    Arc::new(Landscape::new(w, h, 30.0, fuel, vec![100.0; w * h], None, None).unwrap())
}

fn weather() -> Weather {
    Weather {
        wind_speed: 3.0,
        wind_from: 0.0,
        moisture: Moisture::DRY,
        ..Default::default()
    }
}

fn run(config: SimConfig) -> Simulation {
    let mut sim = Simulation::new(split(81, 81), weather(), config);
    assert!(sim.ignite(20, 40));
    assert!(sim.ignite(60, 40));
    sim.advance(600.0);
    sim
}

fn spread_only() -> SimConfig {
    SimConfig {
        spotting: false,
        acceleration: 0.0,
        ..Default::default()
    }
}

#[test]
fn default_is_all_ones_and_bit_identical() {
    assert!(
        SimConfig::default()
            .ros_adjustment
            .iter()
            .all(|&f| f == 1.0)
    );
    // With spotting on, so ember draws (seeded) are covered too.
    let plain = run(SimConfig::default());
    let explicit = run(SimConfig {
        ros_adjustment: [1.0; 256],
        ..Default::default()
    });
    let bits = |s: &Simulation| s.arrival().iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&plain), bits(&explicit));
    assert_eq!(plain.rate_of_spread(), explicit.rate_of_spread());
}

#[test]
fn a_factor_scales_spread_in_its_fuel_only() {
    let base = run(spread_only());
    let mut adj = [1.0; 256];
    adj[GR2 as usize] = 2.0;
    let fast = run(SimConfig {
        ros_adjustment: adj,
        ..spread_only()
    });
    let w = 81;
    let (ros0, ros1) = (base.rate_of_spread(), fast.rate_of_spread());
    let (gr, sh) = (40 * w + 20, 40 * w + 60);
    assert!(
        (ros1[gr] / ros0[gr] - 2.0).abs() < 1e-5,
        "{} {}",
        ros0[gr],
        ros1[gr]
    );
    assert_eq!(ros1[sh], ros0[sh]);
    // Without acceleration, arrival in uniform fuel scales with 1/factor: a grass cell
    // 10 cells downwind (south) of its ignition is reached in half the time.
    let at = |s: &Simulation, x: usize, y: usize| s.arrival()[y * w + x];
    let ratio = at(&fast, 20, 50) / at(&base, 20, 50);
    assert!((ratio - 0.5).abs() < 0.01, "grass arrival ratio {ratio}");
    // The shrub fire, 20 cells from the boundary, hasn't met the grass fire by then.
    assert_eq!(at(&fast, 60, 50), at(&base, 60, 50));
    // And a slower factor burns less.
    adj[GR2 as usize] = 0.5;
    let slow = run(SimConfig {
        ros_adjustment: adj,
        ..spread_only()
    });
    let burned = |s: &Simulation| s.arrival().iter().filter(|a| a.is_finite()).count();
    assert!(burned(&slow) < burned(&base) && burned(&base) < burned(&fast));
}

#[test]
#[should_panic(expected = "ros_adjustment")]
fn a_zero_factor_is_refused() {
    let mut adj = [1.0; 256];
    adj[GR2 as usize] = 0.0;
    Simulation::new(
        split(9, 9),
        weather(),
        SimConfig {
            ros_adjustment: adj,
            ..Default::default()
        },
    );
}
