//! Spread after conditions change (frontier cells must not ignite early after a stall or a
//! speed-up) and long stencil edges through slow or zero-rate cells (a one-cell wet line,
//! retardant or zero-rate strip must slow or stop them as it would a short step). Work item N8.
use std::sync::Arc;

use simfire_core::{Landscape, Moisture, SimConfig, Simulation, Treatment, Weather};

const GR2: u8 = 102;
const GR5: u8 = 105;
const N: usize = 81;

fn land(fuel: impl Fn(usize, usize) -> u8) -> Arc<Landscape> {
    let fuel = (0..N * N).map(|i| fuel(i % N, i / N)).collect();
    Arc::new(Landscape::new(N, N, 30.0, fuel, vec![100.0; N * N], None, None).unwrap())
}

fn flat() -> Arc<Landscape> {
    land(|_, _| GR2)
}

fn weather(speed: f64, from: f64) -> Weather {
    Weather {
        wind_speed: speed,
        wind_from: from,
        moisture: Moisture::DRY,
        ..Default::default()
    }
}

fn wet() -> Weather {
    Weather {
        moisture: Moisture::new(0.40, 0.40, 0.40, 3.0, 3.0), // above extinction
        ..weather(3.0, 270.0)
    }
}

fn config() -> SimConfig {
    SimConfig {
        spotting: false,
        ..Default::default()
    }
}

fn at(sim: &Simulation, x: usize, y: usize) -> f64 {
    sim.arrival()[y * N + x]
}

/// Largest difference between two runs' arrival times (both must burn the same cells).
fn max_diff(a: &Simulation, b: &Simulation) -> f64 {
    a.arrival()
        .iter()
        .zip(b.arrival())
        .map(|(&x, &y)| {
            assert_eq!(x.is_finite(), y.is_finite(), "{x} vs {y}");
            if x.is_finite() { (x - y).abs() } else { 0.0 }
        })
        .fold(0.0, f64::max)
}

#[test]
fn repeating_the_current_weather_changes_nothing() {
    // W1, then W2 at T1, then W2 again at T2 must equal W1 then W2. The repeat forces every
    // pending edge to be re-timed at T2; before the fix, edges whose source was not the
    // cell's current best were credited with W2 progress back to when their source burned.
    let (w1, w2) = (weather(1.0, 270.0), weather(7.0, 200.0));
    let run = |repeat: bool| {
        let mut sim = Simulation::new(flat(), w1.clone(), config());
        sim.ignite(40, 40);
        sim.schedule_weather(40.0, w2.clone());
        if repeat {
            sim.schedule_weather(55.0, w2.clone());
            sim.schedule_weather(70.0, w2.clone());
        }
        sim.advance(100.0);
        sim
    };
    let (once, repeated) = (run(false), run(true));
    assert!(once.burned_cells() > 200, "{}", once.burned_cells());
    let d = max_diff(&once, &repeated);
    assert!(d < 1e-6, "repeating the weather moved arrivals by {d} min");
}

#[test]
fn a_wet_stall_delays_the_fire_by_exactly_its_length() {
    // Without acceleration, a spell of fuels above extinction freezes the fire: every later
    // arrival is shifted by the stall's length. Before the fix, frontier cells ignited early
    // (some at once) when the fuels dried.
    let cfg = SimConfig {
        acceleration: 0.0,
        ..config()
    };
    let (t1, stall) = (30.0, 90.0);
    let mut dry = Simulation::new(flat(), weather(3.0, 270.0), cfg.clone());
    let mut stalled = Simulation::new(flat(), weather(3.0, 270.0), cfg);
    for sim in [&mut dry, &mut stalled] {
        sim.ignite(30, 40);
    }
    stalled.schedule_weather(t1, wet());
    stalled.schedule_weather(t1 + stall, weather(3.0, 270.0));
    dry.advance(200.0);
    stalled.advance(200.0 + stall);
    assert!(dry.burned_cells() > 100, "{}", dry.burned_cells());
    let mut worst: f64 = 0.0;
    for (&a, &b) in dry.arrival().iter().zip(stalled.arrival()) {
        assert_eq!(a.is_finite(), b.is_finite(), "{a} vs {b}");
        if a.is_finite() {
            let want = if a <= t1 { a } else { a + stall };
            worst = worst.max((b - want).abs());
        }
    }
    assert!(worst < 1e-6, "arrivals off by up to {worst} min");
}

/// Burn a field with a one-cell-wide `line` of treated cells; wind blows toward it.
fn line_run(
    fuel: impl Fn(usize, usize) -> u8,
    moisture: Moisture,
    cfg: SimConfig,
    line: &[(usize, usize)],
    kind: Option<Treatment>,
    ignite: (usize, usize),
    wind_from: f64,
) -> Simulation {
    let w = Weather {
        moisture,
        ..weather(5.0, wind_from)
    };
    let mut sim = Simulation::new(land(fuel), w, cfg);
    if let Some(kind) = kind {
        sim.apply_treatment(line, kind);
    }
    assert!(sim.ignite(ignite.0, ignite.1));
    sim.advance(3000.0);
    sim
}

fn column() -> Vec<(usize, usize)> {
    (0..N).map(|y| (40, y)).collect()
}

#[test]
fn one_cell_wet_line_with_factor_zero_holds() {
    let cfg = SimConfig {
        wetline_factor: 0.0,
        ..config()
    };
    let sim = line_run(
        |_, _| GR2,
        Moisture::DRY,
        cfg,
        &column(),
        Some(Treatment::Wetline),
        (10, 40),
        270.0,
    );
    assert!(at(&sim, 39, 40).is_finite(), "fire never reached the line");
    let crossed = (0..N)
        .flat_map(|y| (40..N).map(move |x| (x, y)))
        .filter(|&(x, y)| at(&sim, x, y).is_finite())
        .count();
    assert_eq!(crossed, 0, "fire crossed a 1-cell wet line with factor 0");
}

#[test]
fn one_cell_retardant_line_with_factor_zero_holds() {
    let cfg = SimConfig {
        retardant_factor: 0.0,
        ..config()
    };
    let sim = line_run(
        |_, _| GR2,
        Moisture::DRY,
        cfg,
        &column(),
        Some(Treatment::Retardant),
        (10, 40),
        270.0,
    );
    assert!(at(&sim, 39, 40).is_finite());
    assert!((0..N).all(|y| (40..N).all(|x| at(&sim, x, y).is_infinite())));
}

#[test]
fn one_cell_diagonal_wet_line_with_factor_zero_holds() {
    // Cells on the main diagonal touch only at corners: fire must not squeeze between them.
    let cfg = SimConfig {
        wetline_factor: 0.0,
        ..config()
    };
    let line: Vec<_> = (0..N).map(|i| (i, i)).collect();
    // Wind from the northeast pushes the fire from above the diagonal (x > y) across it.
    let sim = line_run(
        |_, _| GR2,
        Moisture::DRY,
        cfg,
        &line,
        Some(Treatment::Wetline),
        (60, 20),
        45.0,
    );
    assert!(at(&sim, 41, 40).is_finite(), "fire never reached the line");
    let crossed = (0..N)
        .flat_map(|y| (0..y).map(move |x| (x, y)))
        .filter(|&(x, y)| at(&sim, x, y).is_finite())
        .count();
    assert_eq!(crossed, 0, "fire crossed a diagonal wet line");
}

#[test]
fn one_cell_line_of_fuel_too_wet_to_burn_holds() {
    // GR2 (extinction 15%) cannot burn at 20% dead moisture; GR5 (40%) can. The GR2 cells
    // are burnable fuel at rate 0, not a barrier, so knight moves used to jump them.
    let moisture = Moisture::new(0.20, 0.20, 0.20, 0.6, 0.9);
    let fuel = |x: usize, _| if x == 40 { GR2 } else { GR5 };
    let sim = line_run(fuel, moisture, config(), &[], None, (10, 40), 270.0);
    assert!(at(&sim, 39, 40).is_finite(), "GR5 did not burn");
    assert!((0..N).all(|y| (40..N).all(|x| at(&sim, x, y).is_infinite())));
}

#[test]
fn a_partial_wet_line_slows_knight_moves() {
    // With wetline_factor 0.25 the wet cell costs four times its untreated crossing time.
    // The fastest way past a 1-cell line is then straight through it, 3 extra cell
    // crossings; before the fix a knight move jumped it at the untreated rate and the
    // delay was under 2 crossings.
    let cfg = SimConfig {
        wetline_factor: 0.25,
        ..config()
    };
    let plain = line_run(
        |_, _| GR2,
        Moisture::DRY,
        cfg.clone(),
        &[],
        None,
        (10, 40),
        270.0,
    );
    let wet = line_run(
        |_, _| GR2,
        Moisture::DRY,
        cfg,
        &column(),
        Some(Treatment::Wetline),
        (10, 40),
        270.0,
    );
    let delay = at(&wet, 41, 40) - at(&plain, 41, 40);
    let crossing = at(&plain, 40, 40) - at(&plain, 39, 40);
    assert!(
        (delay / (3.0 * crossing) - 1.0).abs() < 0.02,
        "line delay {delay} vs 3 x cell time {crossing}"
    );
}
