//! Spotting distances (surface fire, torching trees and active crown fire, over flat and
//! ridge/valley terrain) and firebrand ignition probability against USFS behave
//! (`tests/data/spot_reference.csv` and `tests/data/spot_terrain_reference.csv`, generated
//! by `tools/behave_oracle/spot_oracle.cpp`).

use simfire_core::spotting::{
    RidgeValley, SpotLocation, TreeSpecies, active_crown_max_spot_distance,
    firebrand_ignition_probability, mountain_spot_distance, surface_fire_max_spot_distance,
    torching_trees_max_spot_distance,
};

#[test]
fn matches_behave() {
    let csv = include_str!("data/spot_reference.csv");
    let mut n = 0;
    for line in csv.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let v: Vec<f64> = f[1..].iter().map(|x| x.parse().unwrap()).collect();
        let got = match f[0] {
            "spot" => surface_fire_max_spot_distance(v[0], v[1], v[2]),
            "crown" => active_crown_max_spot_distance(v[0], v[2], v[1]),
            "ignite" => firebrand_ignition_probability(v[0], v[1], v[2]),
            k => panic!("unknown kind {k}"),
        };
        let want = v[3];
        assert!(
            (got - want).abs() <= 1e-5 + 1e-6 * want.abs(),
            "{line}: got {got}"
        );
        n += 1;
    }
    assert_eq!(n, 360);
}

/// Flat and mountainous-terrain (ridge/valley) spotting distances from surface fires,
/// active crown fires and torching trees against behave
/// (`tests/data/spot_terrain_reference.csv`, from `spot_oracle terrain`).
#[test]
fn terrain_and_torching_trees_match_behave() {
    let csv = include_str!("data/spot_terrain_reference.csv");
    // (kind, cases, max abs error m, max rel error where the reference exceeds 1 m)
    let mut stats: Vec<(&str, usize, f64, f64)> = vec![
        ("surface", 0, 0.0, 0.0),
        ("crown", 0, 0.0, 0.0),
        ("torch", 0, 0.0, 0.0),
    ];
    let mut moved = 0;
    for line in csv.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        let v: Vec<f64> = f[1..].iter().map(|x| x.parse().unwrap()).collect();
        let terrain = RidgeValley {
            location: SpotLocation::from_u8(v[0] as u8).unwrap(),
            distance: v[1],
            elevation: v[2],
        };
        let p = &v[3..9];
        let flat = match f[0] {
            "surface" => surface_fire_max_spot_distance(p[0], p[1], p[2]),
            "crown" => active_crown_max_spot_distance(p[0], p[2], p[1]),
            "torch" => torching_trees_max_spot_distance(
                TreeSpecies::from_u8(p[0] as u8).unwrap(),
                p[1],
                p[2],
                p[3] as u32,
                p[4],
                p[5],
            ),
            k => panic!("unknown kind {k}"),
        };
        let mountain = mountain_spot_distance(flat, &terrain);
        let s = stats.iter_mut().find(|s| s.0 == f[0]).unwrap();
        for (got, want) in [(flat, v[9]), (mountain, v[10])] {
            let err = (got - want).abs();
            assert!(err <= 1e-5 + 1e-6 * want.abs(), "{line}: got {got}");
            s.2 = s.2.max(err);
            if want.abs() > 1.0 {
                s.3 = s.3.max(err / want.abs());
            }
        }
        if (v[10] - v[9]).abs() > 1.0 {
            moved += 1;
        }
        s.1 += 1;
    }
    for (kind, n, abs, rel) in &stats {
        eprintln!("{kind}: {n} cases, max abs error {abs:.2e} m, max rel error {rel:.2e}");
    }
    let counts: Vec<usize> = stats.iter().map(|s| s.1).collect();
    assert_eq!(counts, [1800, 192, 3024]);
    // The grid must exercise the correction, not just flat terrain.
    assert!(moved > 1000, "terrain changed only {moved} distances");
}
