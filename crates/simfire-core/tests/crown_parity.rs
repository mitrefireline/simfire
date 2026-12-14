//! Compares the crown fire model with USFS behave's Scott & Reinhardt crown run over 3,360
//! combinations of fuel, moisture, wind, slope, direction and canopy. Two of the five moisture
//! scenarios are wet: one past fuel model 10's extinction moisture (the crown fuel can't burn
//! while some surface fuels still do), one past every model's.
//! Reference data: tests/data/crown_reference.csv, from tools/behave_oracle/crown_oracle.cpp.

use simfire_core::{Canopy, CrownFire, FuelCatalog, Fuelbed, Moisture};

const SCENARIOS: [Moisture; 5] = [
    Moisture::VERY_DRY,
    Moisture::DRY,
    Moisture::WET,
    Moisture::new(0.28, 0.29, 0.30, 1.20, 1.50),
    Moisture::new(0.40, 0.41, 0.42, 2.00, 2.00),
];
const FT_PER_M: f64 = 1.0 / 0.3048;

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= 1e-5 + rel * a.abs().max(b.abs())
}

#[test]
fn matches_behave_crown_reference() {
    let catalog = FuelCatalog::standard();
    let csv = include_str!("data/crown_reference.csv");
    let mut checked = 0;
    let mut failures = Vec::new();
    for line in csv.lines().skip(1) {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let [
            fm,
            mi,
            wind,
            slope,
            dir,
            cover,
            height,
            cbh,
            cbd,
            fmc,
            fire_type,
            crown_ros,
            cfb,
            final_ros,
            final_flame,
            crown_lw,
        ] = v[..]
        else {
            panic!()
        };
        let m = &SCENARIOS[mi as usize];
        let bed = Fuelbed::new(catalog.get(fm as u8).unwrap(), m);
        let bed10 = Fuelbed::new(catalog.get(10).unwrap(), m);
        let waf = bed.wind_adjustment_factor(cover, height * FT_PER_M);
        let heading = dir.to_radians();
        let surface = bed.spread(waf * wind * 88.0, heading, slope / 100.0, 0.0, false);
        let canopy = Canopy {
            cover,
            height,
            base_height: cbh,
            bulk_density: cbd,
            foliar_moisture: fmc / 100.0,
        };
        let c = CrownFire::new(
            &bed,
            &surface,
            &bed10,
            waf,
            wind * 88.0,
            heading,
            slope / 100.0,
            0.0,
            &canopy,
            false,
        );
        let ok = c.fire_type as u8 as f64 == fire_type
            && close(c.crown_ros, crown_ros, 1e-6)
            && close(c.crown_fraction_burned, cfb, 1e-5)
            && close(c.final_ros, final_ros, 1e-6)
            && close(c.final_flame_length, final_flame, 1e-5)
            && close(c.crown_length_to_width, crown_lw, 1e-9);
        if !ok {
            failures.push(format!(
                "{line}\n   got type={} crown_ros={:.6} cfb={:.6} ros={:.6} flame={:.6} lw={:.6}",
                c.fire_type as u8,
                c.crown_ros,
                c.crown_fraction_burned,
                c.final_ros,
                c.final_flame_length,
                c.crown_length_to_width
            ));
        }
        checked += 1;
    }
    assert_eq!(checked, 3_360);
    assert!(
        failures.is_empty(),
        "{} of {checked} mismatches, first:\n{}",
        failures.len(),
        failures[..failures.len().min(8)].join("\n")
    );
}
