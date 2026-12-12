//! Fire acceleration (Alexander 1985): arrival times follow the integral of
//! R(t) = R_eq (1 - e^(-a t)), stay step-size invariant through weather changes, and young
//! fires are too weak to breach lines that mature fires cross.

use std::sync::Arc;

use simfire_core::{Landscape, Moisture, SimConfig, Simulation, Treatment, Weather};

const GR2: u8 = 102;
const A: f64 = 0.115;

fn flat(w: usize, h: usize) -> Arc<Landscape> {
    let n = w * h;
    Arc::new(Landscape::new(w, h, 30.0, vec![GR2; n], vec![100.0; n], None, None).unwrap())
}

fn weather(wind: f64) -> Weather {
    Weather {
        wind_speed: wind,
        wind_from: 270.0,
        moisture: Moisture::VERY_DRY,
        ..Default::default()
    }
}

fn config(acceleration: f64) -> SimConfig {
    SimConfig {
        spotting: false,
        acceleration,
        ..Default::default()
    }
}

/// Fire age at which an accelerating fire has covered `t_eq` equilibrium minutes.
fn accelerated_age(t_eq: f64) -> f64 {
    let mut t = t_eq + 1.0 / A;
    for _ in 0..200 {
        let f = t - (1.0 - (-A * t).exp()) / A - t_eq;
        t -= f / (1.0 - (-A * t).exp());
    }
    t
}

#[test]
fn head_fire_arrival_follows_the_acceleration_integral() {
    let (w, h) = (200, 21);
    let run = |a: f64| {
        let mut sim = Simulation::new(flat(w, h), weather(5.0), config(a));
        sim.ignite(10, 10);
        sim.advance(1e6);
        sim
    };
    let (eq, acc) = (run(0.0), run(A));
    for x in [11, 12, 15, 25, 60, 150] {
        let i = 10 * w + x;
        let want = accelerated_age(eq.arrival()[i]);
        let got = acc.arrival()[i];
        assert!(
            (got - want).abs() < 1e-6 * want.max(1.0),
            "x={x}: {got} vs {want}"
        );
    }
    // After an hour the fire spreads at the equilibrium rate.
    let rate =
        |s: &Simulation| 90.0 * 30.0 / (s.arrival()[10 * w + 190] - s.arrival()[10 * w + 100]);
    assert!((rate(&acc) - rate(&eq)).abs() < 1e-6 * rate(&eq));
}

#[test]
fn step_size_invariant_through_a_weather_change() {
    let land = flat(120, 120);
    let mut a = Simulation::new(land, weather(4.0), config(A));
    a.schedule_weather(
        23.5,
        Weather {
            wind_speed: 9.0,
            wind_from: 200.0,
            moisture: Moisture::DRY,
            ..Default::default()
        },
    );
    let mut b = a.clone();
    a.ignite(60, 60);
    b.ignite(60, 60);
    a.advance(180.0);
    for _ in 0..720 {
        b.advance(0.25);
    }
    assert_eq!(a.arrival(), b.arrival());
}

#[test]
fn young_fires_cannot_breach_lines_that_mature_fires_cross() {
    let (w, h) = (120, 40);
    // Line at x = 60, as wide as 85% of the breach limit for a mature head fire there.
    let probe = {
        let mut sim = Simulation::new(flat(w, h), weather(8.0), config(0.0));
        sim.ignite(10, 20);
        sim.advance(1e6);
        sim.flame_length()[20 * w + 59] as f64
    };
    let crossed = |ignite_x: usize, a: f64, minutes: f64| {
        let cfg = SimConfig {
            handline_width: 0.85 * 1.5 * probe,
            ..config(a)
        };
        let mut sim = Simulation::new(flat(w, h), weather(8.0), cfg);
        let line: Vec<_> = (0..h).map(|y| (60, y)).collect();
        sim.apply_treatment(&line, Treatment::Handline);
        sim.ignite(ignite_x, 20);
        sim.advance(minutes);
        (0..h).any(|y| sim.arrival()[y * w + 61].is_finite())
    };
    // Lit 90 m upwind: without acceleration the head fire jumps the line within minutes.
    assert!(crossed(57, 0.0, 9.0));
    // With acceleration its flames stay below 85% of full length for ~10 minutes.
    assert!(
        !crossed(57, A, 9.0),
        "a 9-minute-old fire should not breach"
    );
    // A mature head fire breaches it.
    assert!(crossed(10, A, 1e6));
}
