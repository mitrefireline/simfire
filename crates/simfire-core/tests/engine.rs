use std::sync::Arc;

use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::{
    FuelCatalog, Fuelbed, Landscape, Moisture, SimConfig, Simulation, Treatment, Weather,
};

const GR2: u8 = 102;
const SH5: u8 = 145;

fn flat(w: usize, h: usize, fuel: u8) -> Arc<Landscape> {
    Arc::new(
        Landscape::new(
            w,
            h,
            30.0,
            vec![fuel; w * h],
            vec![100.0; w * h],
            None,
            None,
        )
        .unwrap(),
    )
}

fn weather(wind_mps: f64, from: f64) -> Weather {
    Weather {
        wind_speed: wind_mps,
        wind_from: from,
        moisture: Moisture::DRY,
        ..Default::default()
    }
}

/// Spread without ember spotting: these tests pin down the deterministic spread model.
fn spread_only() -> SimConfig {
    SimConfig {
        spotting: false,
        ..Default::default()
    }
}

fn arrival(sim: &Simulation, x: usize, y: usize) -> f64 {
    sim.arrival()[y * sim.landscape().width() + x]
}

fn ros0_m_per_min(fuel: u8) -> f64 {
    let fm = *FuelCatalog::standard().get(fuel).unwrap();
    Fuelbed::new(&fm, &Moisture::DRY).ros0 * 0.3048
}

#[test]
fn no_wind_flat_fire_is_nearly_circular() {
    let n = 201;
    let mut sim = Simulation::new(flat(n, n, SH5), weather(0.0, 0.0), spread_only());
    assert!(sim.ignite(100, 100));
    sim.advance(1e6);
    let ros = ros0_m_per_min(SH5);
    // Sample 24 directions at radius 90 cells; expect arrival = r / ros within a few %.
    let r = 90.0;
    let mut worst: f64 = 0.0;
    for k in 0..24 {
        let a = k as f64 * std::f64::consts::TAU / 24.0;
        let (x, y) = ((100.0 + r * a.cos()).round(), (100.0 + r * a.sin()).round());
        let d = ((x - 100.0).hypot(y - 100.0)) * 30.0;
        let t = arrival(&sim, x as usize, y as usize);
        worst = worst.max((t * ros / d - 1.0).abs());
    }
    assert!(worst < 0.04, "max relative arrival error {worst}");
}

#[test]
fn wind_driven_fire_matches_rothermel_head_and_back_rates() {
    let (w, h) = (400, 120);
    // Wind from the west pushes the fire east.
    let mut sim = Simulation::new(flat(w, h, GR2), weather(6.0, 270.0), spread_only());
    sim.ignite(100, 60);
    sim.advance(1e6);
    let fm = *FuelCatalog::standard().get(GR2).unwrap();
    let bed = Fuelbed::new(&fm, &Moisture::DRY);
    let waf = bed.wind_adjustment_factor(0.0, 0.0);
    let s = bed.spread(
        waf * 6.0 * 196.850_393_7,
        std::f64::consts::FRAC_PI_2,
        0.0,
        0.0,
        false,
    );
    let head = 250.0 * 30.0 / arrival(&sim, 350, 60);
    let back = 90.0 * 30.0 / arrival(&sim, 10, 60);
    let rel = |a: f64, b: f64| (a / b - 1.0).abs();
    assert!(
        rel(head, s.ros_head * 0.3048) < 0.03,
        "head {head} vs {}",
        s.ros_head * 0.3048
    );
    assert!(
        rel(back, s.backing_ros() * 0.3048) < 0.06,
        "back {back} vs {}",
        s.backing_ros() * 0.3048
    );
}

#[test]
fn step_size_does_not_change_the_result() {
    let land = Arc::new(
        generate(&ProcgenParams {
            width: 96,
            height: 96,
            seed: 7,
            ..Default::default()
        })
        .expect("valid params"),
    );
    let mut a = Simulation::new(land.clone(), weather(5.0, 225.0), spread_only());
    let mut b = a.clone();
    a.ignite(48, 48);
    b.ignite(48, 48);
    a.advance(600.0);
    for _ in 0..600 {
        b.advance(1.0);
    }
    assert_eq!(a.arrival(), b.arrival());
    assert!(a.burned_cells() > 100);
}

#[test]
fn straight_and_diagonal_dozer_lines_hold() {
    let n = 80;
    // Vertical line at x = 50 across the whole map, fire west of it with wind pushing east.
    let mut sim = Simulation::new(flat(n, n, GR2), weather(8.0, 270.0), spread_only());
    let line: Vec<_> = (0..n).map(|y| (50, y)).collect();
    sim.apply_treatment(&line, Treatment::DozerLine);
    sim.ignite(20, 40);
    sim.advance(1e6);
    for y in 0..n {
        for x in 51..n {
            assert!(
                arrival(&sim, x, y).is_infinite(),
                "fire crossed straight line at ({x},{y})"
            );
        }
    }
    // A one-cell-wide diagonal line must also hold (8-neighbor grids leak through these).
    let mut sim = Simulation::new(flat(n, n, GR2), weather(8.0, 225.0), spread_only());
    let diag: Vec<_> = (0..n).map(|i| (i, n - 1 - i)).collect();
    sim.apply_treatment(&diag, Treatment::DozerLine);
    sim.ignite(10, 10);
    sim.advance(1e6);
    for y in 0..n {
        for x in 0..n {
            if x + y > n - 1 {
                assert!(
                    arrival(&sim, x, y).is_infinite(),
                    "fire crossed diagonal line at ({x},{y})"
                );
            }
        }
    }
}

#[test]
fn line_built_ahead_of_a_running_fire_stops_it() {
    let n = 100;
    let mut sim = Simulation::new(flat(n, n, GR2), weather(5.0, 270.0), spread_only());
    sim.ignite(10, 50);
    sim.advance(20.0);
    let reached = (0..n)
        .filter(|&x| arrival(&sim, x, 50).is_finite())
        .max()
        .unwrap();
    assert!(reached < 70, "fire already past the line position");
    let line: Vec<_> = (0..n).map(|y| (75, y)).collect();
    sim.apply_treatment(&line, Treatment::DozerLine);
    sim.advance(1e6);
    assert!(arrival(&sim, 74, 50).is_finite());
    assert!((76..n).all(|x| arrival(&sim, x, 50).is_infinite()));
}

#[test]
fn wet_weather_pauses_spread_and_drying_resumes_it() {
    let n = 60;
    let mut sim = Simulation::new(flat(n, n, GR2), weather(3.0, 270.0), spread_only());
    sim.ignite(30, 30);
    sim.advance(5.0);
    let before = sim.burned_cells();
    let mut wet = weather(3.0, 270.0);
    wet.moisture = Moisture::new(0.40, 0.40, 0.40, 3.0, 3.0); // above extinction
    sim.schedule_weather(5.0, wet);
    sim.schedule_weather(65.0, weather(3.0, 270.0));
    sim.advance(60.0);
    assert_eq!(
        sim.burned_cells(),
        before,
        "fire spread while fuels were above extinction"
    );
    sim.advance(30.0);
    assert!(sim.burned_cells() > before);
}

#[test]
fn clones_are_deterministic_and_independent() {
    let land = Arc::new(
        generate(&ProcgenParams {
            width: 64,
            height: 64,
            seed: 3,
            ..Default::default()
        })
        .expect("valid params"),
    );
    let mut a = Simulation::new(land, weather(4.0, 200.0), spread_only());
    a.ignite(20, 20);
    a.advance(30.0);
    let mut b = a.clone();
    let mut c = a.clone();
    b.apply_treatment(&[(40, 40), (41, 40)], Treatment::DozerLine);
    a.advance(300.0);
    c.advance(300.0);
    b.advance(300.0);
    assert_eq!(a.arrival(), c.arrival());
    assert_eq!(b.treatment()[40 * 64 + 40], Treatment::DozerLine as u8);
    assert_eq!(a.treatment()[40 * 64 + 40], 0);
}

fn line_test(kind: Treatment, wind_mps: f64, moisture: Moisture) -> (bool, f32) {
    let n = 80;
    let w = Weather {
        wind_speed: wind_mps,
        wind_from: 270.0,
        moisture,
        ..Default::default()
    };
    let mut sim = Simulation::new(flat(n, n, GR2), w, spread_only());
    let line: Vec<_> = (0..n).map(|y| (50, y)).collect();
    sim.apply_treatment(&line, kind);
    sim.ignite(20, 40);
    sim.advance(1e6);
    let crossed = (0..n).any(|y| arrival(&sim, 60, y).is_finite());
    let flame = sim.flame_length()[40 * n + 49];
    (crossed, flame)
}

#[test]
fn intense_head_fire_breaches_handline_but_not_dozer_line() {
    let (crossed, flame) = line_test(Treatment::Handline, 8.0, Moisture::VERY_DRY);
    assert!(
        crossed,
        "a {flame:.1} m flame front should jump a 1 m hand line"
    );
    let (crossed, flame) = line_test(Treatment::DozerLine, 8.0, Moisture::VERY_DRY);
    assert!(flame * 1.5 < 4.0, "test premise: flame {flame} m");
    assert!(
        !crossed,
        "a {flame:.1} m flame front should not breach a 4 m dozer line"
    );
}

#[test]
fn calm_low_intensity_fire_is_held_by_a_handline() {
    let (crossed, flame) = line_test(Treatment::Handline, 0.0, Moisture::MODERATE);
    assert!(
        flame > 0.0 && flame * 1.5 < 1.0,
        "test premise: flame {flame} m"
    );
    assert!(!crossed);
}

#[test]
fn wind_driven_chaparral_fire_crosses_a_road_but_grass_fire_does_not() {
    let n = 80;
    let road_land = |fuel: u8| {
        let mut f = vec![fuel; n * n];
        for y in 0..n {
            f[y * n + 50] = 91; // one-cell road
        }
        Arc::new(Landscape::new(n, n, 30.0, f, vec![100.0; n * n], None, None).unwrap())
    };
    let run = |fuel: u8, from: f64| {
        let w = Weather {
            wind_speed: 9.0,
            wind_from: from,
            moisture: Moisture::VERY_DRY,
            ..Default::default()
        };
        let mut sim = Simulation::new(road_land(fuel), w, spread_only());
        sim.ignite(20, 40);
        sim.advance(1e6);
        (
            arrival(&sim, 60, 40).is_finite(),
            sim.flame_length()[40 * n + 49],
        )
    };
    let (crossed, flame) = run(SH5, 270.0);
    assert!(
        flame * 1.5 > 8.0,
        "test premise: chaparral head fire flame {flame} m"
    );
    assert!(
        crossed,
        "{flame:.1} m chaparral flames should breach an 8 m road"
    );
    let (crossed, flame) = run(GR2, 270.0);
    assert!(
        flame * 1.5 < 8.0,
        "test premise: grass head fire flame {flame} m"
    );
    assert!(
        !crossed,
        "{flame:.1} m grass flames should not breach an 8 m road"
    );
    // Backing fire (spreading against the wind) is too weak to cross even in chaparral.
    let (crossed, _) = run(SH5, 90.0);
    assert!(!crossed, "backing fire should not cross a road");
}
