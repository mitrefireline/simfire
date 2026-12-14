//! Compares the Rust surface fire model with the USFS behave library (BehavePlus engine)
//! over 12,720 combinations of fuel model, moisture, wind, slope, direction and canopy with
//! Rothermel's wind limit off (the BehavePlus default), and 19,080 with it on
//! (`SimConfig::wind_limit`, which the engine passes straight to `Fuelbed::spread`).
//! Reference data: tests/data/behave_reference.csv, produced by tools/behave_oracle.

use simfire_core::{FuelCatalog, Fuelbed, Moisture};

const SCENARIOS: [Moisture; 4] = [
    Moisture::VERY_DRY,
    Moisture::DRY,
    Moisture::MODERATE,
    Moisture::WET,
];

/// `b` is printed with 6 decimals in the CSV, so allow that rounding plus relative error.
fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= 1e-6 + rel * a.abs().max(b.abs())
}

#[test]
fn matches_behave_reference() {
    let catalog = FuelCatalog::standard();
    let csv = include_str!("data/behave_reference.csv");
    let (mut checked, mut limit_on, mut limited) = (0, 0, 0);
    let mut failures = Vec::new();
    let mut max_heading_err = 0.0f64;
    for line in csv.lines().skip(1) {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let [
            fm,
            mi,
            wind,
            slope,
            dir,
            cc,
            ch,
            ros,
            heading,
            lw,
            flame,
            limit,
            exceeded,
        ] = v[..]
        else {
            panic!("expected 13 columns: {line}")
        };
        let wind_limit = limit == 1.0;
        let model = catalog.get(fm as u8).expect("standard model");
        let bed = Fuelbed::new(model, &SCENARIOS[mi as usize]);
        let waf = bed.wind_adjustment_factor(cc, ch);
        let s = bed.spread(
            waf * wind * 88.0,
            dir.to_radians(),
            slope / 100.0,
            0.0,
            wind_limit,
        );
        let mut ok = close(s.ros_head, ros, 1e-6) && close(s.flame_length(s.ros_head), flame, 1e-5);
        if wind_limit {
            limit_on += 1;
            // The cap binds exactly when behave says so: effective wind above 0.9 x I_R.
            let cap = 0.9 * s.reaction_intensity;
            let binds = exceeded == 1.0;
            limited += binds as usize;
            ok &= if binds {
                close(s.effective_wind, cap, 1e-9)
            } else {
                s.effective_wind <= cap * (1.0 + 1e-9)
            };
        }
        if ros > 1e-6 {
            ok &= close(s.length_to_width, lw, 1e-6);
            let dh = (s.heading.to_degrees() - heading).rem_euclid(360.0);
            let dh = dh.min(360.0 - dh);
            // behave snaps a head-fire azimuth within 0.5 deg of 0 to exactly 0, so a 0 in
            // the reference for a cross-slope wind allows that much. Analytical zeros
            // (calm or aligned with upslope/downslope) and all other cases must match to 1e-3.
            if heading == 0.0 && wind > 0.0 && dir != 0.0 && dir != 180.0 {
                ok &= dh < 0.5 + 1e-9;
            } else {
                max_heading_err = max_heading_err.max(dh);
                ok &= dh < 1e-3;
            }
        }
        if !ok {
            failures.push(format!(
                "{line}\n   got ros={:.6} heading={:.4} lw={:.6} flame={:.6}",
                s.ros_head,
                s.heading.to_degrees(),
                s.length_to_width,
                s.flame_length(s.ros_head)
            ));
        }
        checked += 1;
    }
    println!("max heading error away from behave's snap: {max_heading_err:.2e} deg");
    assert_eq!(checked, 12_720 + 19_080);
    assert_eq!(limit_on, 19_080);
    // The limit-on cases must exercise the cap, not just pass through it.
    assert_eq!(limited, 2_763, "cases where behave applied the wind limit");
    assert!(
        failures.is_empty(),
        "{} of {checked} mismatches, first:\n{}",
        failures.len(),
        failures[..failures.len().min(8)].join("\n")
    );
}
