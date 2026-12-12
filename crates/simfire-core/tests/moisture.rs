//! The dead fuel moisture model in the engine: it follows the daily cycle and the sun over
//! terrain, carries state across weather changes, and stays independent of step size.

use std::sync::Arc;

use simfire_core::{Clock, DiurnalCycle, Landscape, Moisture, SimConfig, Simulation, Weather};

const GR2: u8 = 102;
const TU5: u8 = 165;

const CYCLE: DiurnalCycle = DiurnalCycle {
    temp_min: 12.0,
    temp_max: 32.0,
    rh_min: 12.0,
    rh_max: 65.0,
};

fn flat(w: usize, h: usize, fuel: u8) -> Arc<Landscape> {
    let n = w * h;
    Arc::new(Landscape::new(w, h, 30.0, vec![fuel; n], vec![100.0; n], None, None).unwrap())
}

/// An east-west ridge along the middle row: one half faces north, the other south.
fn ridge(w: usize, h: usize) -> Arc<Landscape> {
    let mid = (h / 2) as f32;
    let elev = (0..w * h)
        .map(|i| 500.0 - 15.0 * ((i / w) as f32 - mid).abs())
        .collect();
    Arc::new(Landscape::new(w, h, 30.0, vec![GR2; w * h], elev, None, None).unwrap())
}

fn weather(wind: f64) -> Weather {
    Weather {
        wind_speed: wind,
        wind_from: 270.0,
        moisture: Moisture::DRY,
        diurnal: Some(CYCLE),
        ..Default::default()
    }
}

fn config(start_hour: f64, day_of_year: f64) -> SimConfig {
    SimConfig {
        spotting: false,
        moisture_model: true,
        clock: Clock {
            latitude: 37.0,
            day_of_year,
            start_hour,
        },
        ..Default::default()
    }
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

#[test]
fn fine_fuels_follow_the_daily_cycle() {
    // Start at 06:00 and step through a day, sampling the 1-h moisture every hour.
    let mut sim = Simulation::new(flat(20, 20, GR2), weather(0.0), config(6.0, 196.0));
    let mut series = vec![mean(&sim.dead_moisture(0))];
    for _ in 0..24 {
        sim.advance(60.0);
        series.push(mean(&sim.dead_moisture(0)));
    }
    let (lo, hi) = series.iter().enumerate().fold((0, 0), |(lo, hi), (h, &m)| {
        (
            if m < series[lo] { h } else { lo },
            if m > series[hi] { h } else { hi },
        )
    });
    // Driest in the afternoon, wettest around dawn.
    assert!(
        (8..=11).contains(&lo),
        "driest at hour {} ({series:?})",
        6 + lo
    );
    assert!(
        hi <= 1 || hi >= 22,
        "wettest at hour {} ({series:?})",
        6 + hi
    );
    assert!(series[hi] > 2.0 * series[lo], "{series:?}");
    // 10-h fuels move far less than 1-h fuels over the day.
    let ten = sim.dead_moisture(1);
    assert!((mean(&ten) - 0.07).abs() < 0.04);
}

#[test]
fn afternoon_fires_run_faster_than_night_fires() {
    let ros_at = |hour: f64| {
        let sim = Simulation::new(flat(20, 20, GR2), weather(4.0), config(hour, 196.0));
        // 1-h fuels start at their equilibrium for the hour.
        sim.rate_of_spread()[210]
    };
    let (day, night) = (ros_at(14.0), ros_at(3.0));
    assert!(day > 1.5 * night, "day {day} vs night {night}");
}

#[test]
fn south_slopes_dry_out_more_than_north_slopes() {
    // October, so the sun favors south slopes over flat ground too; run through midday.
    let land = ridge(10, 41);
    let mut sim = Simulation::new(land.clone(), weather(0.0), config(8.0, 288.0));
    sim.advance(6.0 * 60.0);
    let m = sim.dead_moisture(0);
    let (mut south, mut north) = (Vec::new(), Vec::new());
    for (i, (&tan, &up)) in land.tan_slope().iter().zip(land.upslope()).enumerate() {
        if tan > 0.4 {
            // A slope that rises to the north faces south.
            if up.cos() > 0.9 {
                south.push(m[i]);
            } else if up.cos() < -0.9 {
                north.push(m[i]);
            }
        }
    }
    assert!(!south.is_empty() && !north.is_empty());
    let (s, n) = (mean(&south), mean(&north));
    // At 12% RH every equilibrium is low, so compare relatively.
    assert!(s * 1.15 < n, "south {s} vs north {n}");
}

#[test]
fn canopy_shade_keeps_fuels_moister() {
    let (w, h) = (10, 10);
    let n = w * h;
    let shaded = Arc::new(
        Landscape::new(
            w,
            h,
            30.0,
            vec![TU5; n],
            vec![100.0; n],
            Some(vec![0.8; n]),
            Some(vec![15.0; n]),
        )
        .unwrap(),
    );
    let open = flat(w, h, TU5);
    let at_noon = |land| {
        let mut sim = Simulation::new(land, weather(0.0), config(9.0, 196.0));
        sim.advance(4.0 * 60.0);
        mean(&sim.dead_moisture(0))
    };
    let (s, o) = (at_noon(shaded), at_noon(open));
    assert!(s > o + 0.01, "shaded {s} vs open {o}");
}

#[test]
fn moisture_state_survives_weather_changes_and_step_size() {
    let land = ridge(120, 61);
    let run = |step: f64| {
        let mut sim = Simulation::new(land.clone(), weather(5.0), config(10.0, 220.0));
        sim.ignite(10, 30);
        let mut wet = weather(5.0);
        wet.wind_from = 250.0;
        wet.diurnal = None;
        wet.air_temperature = 15.0;
        wet.relative_humidity = 80.0;
        wet.moisture = Moisture::WET;
        sim.schedule_weather(250.0, wet);
        let mut t = 0.0;
        while t < 600.0 {
            sim.advance(step);
            t += step;
        }
        sim
    };
    let (big, small) = (run(600.0), run(7.0));
    assert_eq!(big.arrival(), small.arrival());
    assert_eq!(big.dead_moisture(0), small.dead_moisture(0));
    // The humid spell wets the fine fuels but the 10-h class keeps most of its dryness:
    // the weather's own (wet) dead moisture values do not reset the modeled state.
    let ten = mean(&big.dead_moisture(1));
    assert!(ten < 0.11, "10-h {ten}");
    assert!(mean(&big.dead_moisture(0)) > 0.12);
    assert!(big.burned_cells() > 100);
}

#[test]
fn model_off_matches_the_weather_values() {
    let mut cfg = config(14.0, 196.0);
    cfg.moisture_model = false;
    let sim = Simulation::new(flat(5, 5, GR2), weather(0.0), cfg);
    assert!(sim.dead_moisture(0).iter().all(|&m| m == 0.06));
    assert!(sim.dead_moisture(2).iter().all(|&m| m == 0.08));
}

// ---- rain (Cohen and Deeming 1985, NFDRS 1978 rain values) ---------------------------

/// Steady overcast weather: no sun, a fixed EMC, so only rain moves the fuels.
fn overcast(wind: f64, rain: f64) -> Weather {
    Weather {
        wind_speed: wind,
        wind_from: 270.0,
        moisture: Moisture::DRY,
        air_temperature: 25.0,
        relative_humidity: 20.0,
        cloud_cover: 1.0,
        precipitation: rain,
        ..Default::default()
    }
}

#[test]
fn rain_wets_fine_fuels_first_and_they_dry_back() {
    let mut sim = Simulation::new(flat(10, 10, GR2), overcast(0.0, 0.0), config(13.0, 196.0));
    sim.advance(60.0);
    let before = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    sim.set_weather(overcast(0.0, 2.0));
    sim.advance(60.0);
    let after_1h = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    let rise = [0, 1, 2].map(|k| after_1h[k] - before[k]);
    assert!(
        rise[0] > rise[1] && rise[1] > rise[2] && rise[2] > 0.0,
        "{rise:?}"
    );
    // 1-h fuels relax toward MC1 = 35 % (Cohen and Deeming 1985, p. 4) with a 1 h timelag.
    let one = 0.35 + (before[0] - 0.35) * (-1.0f64).exp();
    assert!((after_1h[0] - one).abs() < 1e-5, "{} vs {one}", after_1h[0]);
    // 10-h fuels follow w(s) = 76 % + 5.4 % / h * s, sampled at mid-hour (78.7 %).
    let ten = 0.787 + (before[1] - 0.787) * (-0.1f64).exp();
    assert!((after_1h[1] - ten).abs() < 1e-5, "{} vs {ten}", after_1h[1]);

    sim.advance(5.0 * 60.0);
    let wet = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    assert!(wet[0] > 0.34 && wet[1] > 0.4, "{wet:?}");
    // Rain stops: fuels dry back toward the EMC through their timelags.
    sim.set_weather(overcast(0.0, 0.0));
    sim.advance(6.0 * 60.0);
    let dry = [0, 1, 2].map(|k| mean(&sim.dead_moisture(k)) as f64);
    assert!(dry[0] < before[0] + 0.01, "1-h {} vs {}", dry[0], before[0]);
    assert!(dry[1] < wet[1] && dry[1] > before[1], "{dry:?}");
    assert!(dry[2] <= wet[2] + 1e-6 && dry[2] > before[2], "{dry:?}");
}

#[test]
fn rain_from_the_start_sets_fine_fuels_wet() {
    let sim = Simulation::new(flat(5, 5, GR2), overcast(0.0, 1.0), config(13.0, 196.0));
    assert!(sim.dead_moisture(0).iter().all(|&m| m == 0.35));
}

/// The dry-weather scenario behind the two tests below: 900 min on the ridge, the
/// afternoon turning humid at 300 min. `precipitation` is the rain rate on both weathers;
/// `rain_later` also schedules a rainy weather after the run ends.
fn dry_run(precipitation: f64, rain_later: bool) -> Simulation {
    let land = ridge(120, 61);
    let mut first = weather(5.0);
    first.precipitation = precipitation;
    let mut sim = Simulation::new(land, first, config(10.0, 220.0));
    sim.ignite(10, 30);
    let mut humid = weather(3.0);
    humid.diurnal = None;
    humid.relative_humidity = 70.0;
    humid.cloud_cover = 0.6;
    humid.precipitation = precipitation;
    sim.schedule_weather(300.0, humid);
    if rain_later {
        let mut rain = weather(3.0);
        rain.precipitation = 4.0;
        sim.schedule_weather(1000.0, rain);
    }
    sim.advance(900.0);
    sim
}

#[test]
fn no_rain_is_bit_identical_whichever_way_it_is_given() {
    // Same machine, same libm: leaving `precipitation` out, setting it to zero or minus
    // zero, and queueing rain for after the run must all give the very same bits.
    let base = {
        let land = ridge(120, 61);
        let mut sim = Simulation::new(land, weather(5.0), config(10.0, 220.0));
        sim.ignite(10, 30);
        let mut humid = weather(3.0);
        humid.diurnal = None;
        humid.relative_humidity = 70.0;
        humid.cloud_cover = 0.6;
        sim.schedule_weather(300.0, humid);
        sim.advance(900.0);
        sim
    };
    let bits = |sim: &Simulation| -> (Vec<u64>, Vec<Vec<u32>>) {
        let arrival = sim.arrival().iter().map(|t| t.to_bits()).collect();
        let dead = (0..3)
            .map(|k| sim.dead_moisture(k).iter().map(|m| m.to_bits()).collect())
            .collect();
        (arrival, dead)
    };
    let want = bits(&base);
    for (precipitation, rain_later) in [(0.0, false), (-0.0, false), (0.0, true)] {
        let got = bits(&dry_run(precipitation, rain_later));
        assert!(
            got == want,
            "precipitation {precipitation:?}, rain after the run {rain_later}"
        );
    }
}

/// Per-cell results of the dry-weather run: arrival times and the three dead fuel
/// moisture classes.
#[derive(Clone, Debug)]
struct DryFields {
    arrival: Vec<f64>,
    dead: [Vec<f32>; 3],
}

impl DryFields {
    fn of(sim: &Simulation) -> Self {
        DryFields {
            arrival: sim.arrival().to_vec(),
            dead: [0, 1, 2].map(|k| sim.dead_moisture(k)),
        }
    }
}

/// Generated reference for [`dry_weather_results_match_the_pin`]. Regenerate (only for an
/// intended change, and say in the commit what moved) with
/// `SIMFIRE_UPDATE_DRY_PIN=1 cargo test --release -p simfire-core --test moisture dry_weather`:
/// that run rewrites the file and then fails on purpose; rerun without the variable to
/// check. Update mode refuses to run when `CI` is set.
const DRY_PIN: &str = "tests/data/dry_weather_pin.bin";
const DRY_PIN_MAGIC: &[u8; 8] = b"SFDRYP01";
const DRY_W: usize = 120;
const DRY_H: usize = 61;
/// Largest per-cell arrival difference allowed, minutes.
const ARRIVAL_TOL: f64 = 0.01;
/// Largest per-cell dead fuel moisture difference allowed, fraction.
const MOISTURE_TOL: f64 = 1e-5;
/// No arrival may lie this close to the 900 min horizon, so burned/unburned is exact.
const HORIZON_MARGIN: f64 = 0.5;

/// Format: the magic, then `DRY_W * DRY_H` little-endian f32 arrivals (minutes, infinite
/// where unburned; f32 is within 3.1e-5 min at 900 min, well inside `ARRIVAL_TOL`), then
/// the 1-h, 10-h and 100-h moisture fields, each run-length coded as (u32 count, f32
/// value) pairs since moisture repeats along the ridge's rows.
fn encode_dry_pin(f: &DryFields) -> Vec<u8> {
    let mut out = DRY_PIN_MAGIC.to_vec();
    for &t in &f.arrival {
        out.extend((t as f32).to_le_bytes());
    }
    for block in &f.dead {
        let mut i = 0;
        while i < block.len() {
            let v = block[i];
            let mut n = 1;
            while i + n < block.len() && block[i + n].to_bits() == v.to_bits() {
                n += 1;
            }
            out.extend((n as u32).to_le_bytes());
            out.extend(v.to_le_bytes());
            i += n;
        }
    }
    out
}

fn decode_dry_pin(bytes: &[u8]) -> DryFields {
    assert!(
        bytes.len() >= DRY_PIN_MAGIC.len() && bytes[..DRY_PIN_MAGIC.len()] == DRY_PIN_MAGIC[..],
        "{DRY_PIN}: not a dry-weather pin ({} bytes)",
        bytes.len()
    );
    let (words, rest) = bytes[8..].as_chunks::<4>();
    assert!(rest.is_empty(), "{DRY_PIN}: not whole 4-byte words");
    let mut words = words.iter().copied();
    let arrival = (0..DRY_W * DRY_H)
        .map(|_| f32::from_le_bytes(words.next().expect("truncated pin")) as f64)
        .collect();
    let mut block = || {
        let mut v = Vec::with_capacity(DRY_W * DRY_H);
        while v.len() < DRY_W * DRY_H {
            let n = u32::from_le_bytes(words.next().expect("truncated pin")) as usize;
            let x = f32::from_le_bytes(words.next().expect("truncated pin"));
            assert!(
                n > 0 && n <= DRY_W * DRY_H - v.len(),
                "{DRY_PIN}: a run of {n} does not fit the {} cells left",
                DRY_W * DRY_H - v.len()
            );
            v.extend(std::iter::repeat_n(x, n));
        }
        v
    };
    let dead = [block(), block(), block()];
    assert!(words.next().is_none(), "{DRY_PIN}: trailing bytes");
    DryFields { arrival, dead }
}

/// Every way `got` misses the pin `want` (empty if it matches).
fn dry_pin_misses(got: &DryFields, want: &DryFields) -> Vec<String> {
    assert_eq!(
        got.arrival.len(),
        want.arrival.len(),
        "arrival field length"
    );
    for k in 0..3 {
        assert_eq!(
            got.dead[k].len(),
            want.dead[k].len(),
            "class {k} field length"
        );
    }
    let mut misses = Vec::new();
    let flipped: Vec<usize> = (0..want.arrival.len())
        .filter(|&i| got.arrival[i].is_finite() != want.arrival[i].is_finite())
        .collect();
    if !flipped.is_empty() {
        misses.push(format!(
            "{} cells changed burned/unburned, first {:?}",
            flipped.len(),
            &flipped[..flipped.len().min(5)]
        ));
    }
    let (mut worst, mut at) = (0.0f64, 0);
    for (i, (&g, &w)) in got.arrival.iter().zip(&want.arrival).enumerate() {
        if g.is_finite() && w.is_finite() && (g - w).abs() > worst {
            (worst, at) = ((g - w).abs(), i);
        }
    }
    if worst > ARRIVAL_TOL {
        misses.push(format!(
            "max |arrival diff| {worst:.6} min at cell {at} ({} vs pinned {}) > {ARRIVAL_TOL}",
            got.arrival[at], want.arrival[at]
        ));
    }
    for k in 0..3 {
        let (mut worst, mut at) = (0.0f64, 0);
        for (i, (&g, &w)) in got.dead[k].iter().zip(&want.dead[k]).enumerate() {
            let d = (g as f64 - w as f64).abs();
            if d > worst || d.is_nan() {
                (worst, at) = (d, i);
            }
        }
        if worst.is_nan() || worst > MOISTURE_TOL {
            misses.push(format!(
                "class {k}: max |moisture diff| {worst:e} at cell {at} > {MOISTURE_TOL:e}"
            ));
        }
    }
    misses
}

#[test]
fn dry_weather_results_match_the_pin() {
    // Guards dry-weather results against regressions across commits, cell by cell, on
    // every CI platform, so it compares with tolerances rather than bits: every cell's
    // burned/unburned state exactly, arrival within `ARRIVAL_TOL`, and each dead moisture
    // class within `MOISTURE_TOL`.
    //
    // Why tolerances: the engine calls the platform libm (`tan`, `acos` and others in the
    // solar and moisture math), and Apple's and glibc's differ in the last bit for some
    // inputs. Measured 2026-12-11 on this scenario, macOS arm64 vs Linux glibc 2.41 (arm64
    // and x86_64 agree bit for bit): the same 7,225 cells burn, 3,957 arrivals differ by at
    // most 3.1e-4 min, and 10-h moisture by at most 1e-8; 1-h and 100-h are identical. The
    // tolerances sit about 30x and 1,000x above that, and far below a real change:
    // backlog N8 moved 1,369 arrivals by +0.37 min on average and up to 5.9 min. What this
    // gives up against the old exact hash: per-cell changes smaller than the tolerances
    // (including that cross-platform last-bit noise) now pass. Burned/unburned compares
    // exactly because no arrival lies within `HORIZON_MARGIN` of the horizon (asserted;
    // the nearest is 0.74 min off), so libm noise cannot flip a cell.
    //
    // History: first pinned at c3d3e49 as an exact FNV hash of every bit, before
    // precipitation existed, to show rain left dry weather untouched; re-pinned for N8;
    // replaced by this per-cell pin (generated from the same results) when CI showed the
    // hash held on macOS only.
    let got = DryFields::of(&dry_run(0.0, false));
    assert_eq!(got.arrival.len(), DRY_W * DRY_H);
    for (i, &t) in got.arrival.iter().enumerate() {
        assert!(
            !(t.is_finite() && (t - 900.0).abs() <= HORIZON_MARGIN),
            "an arrival is within {HORIZON_MARGIN} min of the horizon (cell {i} at {t} min): \
             burned/unburned is no longer robust to libm noise; re-pin or move the horizon"
        );
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(DRY_PIN);
    if let Some(v) = std::env::var_os("SIMFIRE_UPDATE_DRY_PIN") {
        assert!(
            v == "1",
            "SIMFIRE_UPDATE_DRY_PIN must be exactly 1 to rewrite {DRY_PIN}"
        );
        assert!(
            std::env::var_os("CI").is_none(),
            "refusing to rewrite {DRY_PIN} with CI set"
        );
        let tmp = path.with_extension("bin.tmp");
        std::fs::write(&tmp, encode_dry_pin(&got)).unwrap();
        std::fs::rename(&tmp, &path).unwrap();
        panic!("{DRY_PIN} rewritten; rerun without SIMFIRE_UPDATE_DRY_PIN");
    }
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let want = decode_dry_pin(&bytes);
    let misses = dry_pin_misses(&got, &want);
    assert!(
        misses.is_empty(),
        "dry-weather results moved from {DRY_PIN}:\n  {}\nIf intended, regenerate (see \
         DRY_PIN) and say in the commit what moved and why.",
        misses.join("\n  ")
    );
}

#[test]
fn the_dry_pin_catches_small_and_rearranged_changes() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(DRY_PIN);
    let want = decode_dry_pin(&std::fs::read(path).unwrap());
    assert!(dry_pin_misses(&want, &want).is_empty());
    // The file round-trips through its own encoding.
    assert_eq!(
        encode_dry_pin(&want),
        encode_dry_pin(&decode_dry_pin(&encode_dry_pin(&want)))
    );
    // +-5 min on alternating cells: the row and grid means stay put, the cells do not.
    let mut jitter = want.clone();
    for (i, t) in jitter.arrival.iter_mut().enumerate() {
        *t += if i % 2 == 0 { 5.0 } else { -5.0 };
    }
    let m = dry_pin_misses(&jitter, &want);
    assert!(m.len() == 1 && m[0].contains("arrival"), "{m:?}");
    // Rows reversed: the same values, in the wrong places.
    let mut flipped = want.clone();
    let rows: Vec<Vec<f64>> = want
        .arrival
        .chunks(DRY_W)
        .rev()
        .map(<[f64]>::to_vec)
        .collect();
    flipped.arrival = rows.concat();
    assert!(!dry_pin_misses(&flipped, &want).is_empty());
    // Just inside and just outside the tolerances.
    let mut near = want.clone();
    near.arrival
        .iter_mut()
        .for_each(|t| *t += 0.9 * ARRIVAL_TOL);
    near.dead[1]
        .iter_mut()
        .for_each(|m| *m += 0.9 * MOISTURE_TOL as f32);
    assert!(dry_pin_misses(&near, &want).is_empty());
    near.dead[1][0] += 0.2 * MOISTURE_TOL as f32;
    assert_eq!(dry_pin_misses(&near, &want).len(), 1);
    // One burned cell just outside the arrival tolerance.
    let burned = want.arrival.iter().position(|t| t.is_finite()).unwrap();
    let mut late = want.clone();
    late.arrival[burned] += 1.1 * ARRIVAL_TOL;
    let m = dry_pin_misses(&late, &want);
    assert!(m.len() == 1 && m[0].contains("arrival"), "{m:?}");
    // One cell flipped each way between burned and unburned.
    let unburned = want.arrival.iter().position(|t| !t.is_finite()).unwrap();
    let mut flip = want.clone();
    flip.arrival[burned] = f64::INFINITY;
    flip.arrival[unburned] = 600.0;
    let m = dry_pin_misses(&flip, &want);
    assert!(
        m.len() == 1 && m[0].starts_with("2 cells changed burned/unburned"),
        "{m:?}"
    );
}

#[test]
fn the_dry_pin_decoder_rejects_bad_files() {
    let message = |bytes: Vec<u8>| -> String {
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode_dry_pin(&bytes)))
            .unwrap_err();
        err.downcast_ref::<String>().cloned().unwrap_or_default()
    };
    assert!(message(Vec::new()).contains("not a dry-weather pin"));
    assert!(message(b"SFDRY".to_vec()).contains("not a dry-weather pin"));
    // A run longer than the grid is refused before anything is allocated for it.
    let mut huge = DRY_PIN_MAGIC.to_vec();
    huge.extend(vec![0u8; 4 * DRY_W * DRY_H]);
    huge.extend(u32::MAX.to_le_bytes());
    huge.extend(0.1f32.to_le_bytes());
    assert!(message(huge).contains("does not fit"));
}

#[test]
fn rain_schedule_is_independent_of_step_size() {
    let land = ridge(120, 61);
    let run = |step: f64| {
        let mut sim = Simulation::new(land.clone(), weather(5.0), config(10.0, 220.0));
        sim.ignite(10, 30);
        let mut rain = weather(5.0);
        rain.precipitation = 1.5;
        sim.schedule_weather(130.0, rain.clone());
        rain.precipitation = 4.0;
        sim.schedule_weather(200.0, rain);
        sim.schedule_weather(310.0, weather(5.0));
        let mut t = 0.0;
        while t < 900.0 {
            sim.advance(step);
            t += step;
        }
        sim
    };
    let (big, small) = (run(900.0), run(7.0));
    assert_eq!(big.arrival(), small.arrival());
    for k in 0..3 {
        assert_eq!(big.dead_moisture(k), small.dead_moisture(k));
    }
    assert!(big.burned_cells() > 100);
}

#[test]
fn sustained_rain_stops_a_fire_that_resumes_after_drying() {
    let land = flat(200, 40, GR2);
    let mut sim = Simulation::new(land.clone(), overcast(4.0, 0.0), config(13.0, 196.0));
    sim.ignite(5, 20);
    sim.advance(30.0);
    let at_rain = sim.burned_cells();
    assert!(at_rain > 10, "{at_rain}");
    // Without rain the fire keeps running.
    let mut dry = sim.clone();
    dry.advance(6.0 * 60.0);
    // Six hours of rain.
    sim.set_weather(overcast(4.0, 2.0));
    sim.advance(60.0);
    let after_1h = sim.burned_cells();
    sim.advance(5.0 * 60.0);
    let after_6h = sim.burned_cells();
    assert!(
        dry.burned_cells() > 3 * at_rain,
        "{} vs {at_rain}",
        dry.burned_cells()
    );
    assert_eq!(after_6h, after_1h, "the fire kept spreading in the rain");
    assert!(after_6h < dry.burned_cells() / 2);
    // Rain stops; once the fine fuels dry the fire runs again.
    sim.set_weather(overcast(4.0, 0.0));
    sim.advance(6.0 * 60.0);
    assert!(
        sim.burned_cells() > 2 * after_6h,
        "{} vs {after_6h}",
        sim.burned_cells()
    );
}

/// A ridge sim with a changing, partly rainy schedule, as a replay builds one.
fn spinup_sim(spotting: bool, seed: u64) -> Simulation {
    let mut cfg = config(5.0, 200.0);
    cfg.spotting = spotting;
    cfg.seed = seed;
    let mut sim = Simulation::new(ridge(48, 48), weather(3.0), cfg);
    for h in 1..80 {
        let mut w = weather(2.0 + (h % 7) as f64);
        w.diurnal = None;
        w.air_temperature = 15.0 + (h % 24) as f64;
        w.relative_humidity = 70.0 - (h % 24) as f64 * 2.0;
        w.cloud_cover = if h % 11 == 0 { 0.8 } else { 0.1 };
        w.precipitation = if (30..36).contains(&h) { 1.5 } else { 0.0 };
        sim.schedule_weather(h as f64 * 60.0 + 7.0, w);
    }
    sim
}

#[test]
fn a_saved_spin_up_resumes_exactly() {
    // Spin up in uneven steps, stopping inside the rain and away from any update.
    let spin = 60.0 * 33.0 + 25.0;
    let mut a = spinup_sim(false, 0);
    a.advance(100.0);
    a.advance(spin - 100.0);
    let state = a.moisture_state().expect("moisture model on");
    assert!(state.rain_start.is_some(), "the state should be mid-rain");
    assert_eq!(state.time, spin);
    // A fresh sim with other fire options picks it up and matches from there.
    let mut b = spinup_sim(true, 9);
    b.try_resume_moisture(state.clone()).unwrap();
    assert_eq!(b.moisture_state().unwrap(), state);
    assert_eq!(b.rate_of_spread(), a.rate_of_spread());
    let mut a2 = spinup_sim(true, 9);
    a2.advance(spin);
    // Dry out after the rain, then burn.
    for s in [&mut a2, &mut b] {
        s.advance(60.0 * 20.0);
        assert!(s.ignite(24, 24));
        s.advance(60.0 * 30.0);
    }
    assert!(a2.burned_cells() > 50);
    assert_eq!(a2.arrival(), b.arrival());
    assert_eq!(a2.moisture_state(), b.moisture_state());
    // Once a fire is burning (or with the model off) there is nothing to resume into.
    let mut later = state.clone();
    later.time = a2.time() + 1.0;
    later.updated = later.time;
    later.next_update = later.time + 60.0;
    assert!(a2.try_resume_moisture(later).is_err());
    let mut off = Simulation::new(ridge(48, 48), weather(3.0), SimConfig::default());
    assert!(off.moisture_state().is_none());
    assert!(off.try_resume_moisture(state.clone()).is_err());
    let mut short = state.clone();
    short.dead.pop();
    assert!(spinup_sim(false, 0).try_resume_moisture(short).is_err());
    let mut stale = state;
    stale.next_update = stale.time;
    assert!(spinup_sim(false, 0).try_resume_moisture(stale).is_err());
}
