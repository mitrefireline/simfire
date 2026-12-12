//! Terrain wind solver timing: `cargo run --release --example wind_bench`
//!
//! Procedural 30 m terrain (600 m relief), mesh on the cells (20 layers), WindNinja's
//! stopping rule. Assembly happens once per landscape; each solve is one wind.
//! `WIND_MESH=120 cargo run --release --example wind_bench 512` solves on a 120 m mesh
//! instead and interpolates back to the 30 m cells.
use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::wind::{TerrainWind, WindConfig};
use std::time::Instant;

fn main() {
    let sizes: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("sizes as integers"))
        .collect();
    let sizes = if sizes.is_empty() {
        vec![128, 256, 512]
    } else {
        sizes
    };
    for n in sizes {
        let land = generate(&ProcgenParams {
            width: n,
            height: n,
            seed: 1,
            ..Default::default()
        })
        .expect("valid params");
        let t0 = Instant::now();
        let config = WindConfig {
            mesh_resolution: std::env::var("WIND_MESH")
                .ok()
                .map(|m| m.parse().expect("meters")),
            ..WindConfig::default()
        };
        let solver = TerrainWind::from_landscape(&land, config).expect("mesh");
        let t_build = t0.elapsed();
        let (nx, ny, nz) = solver.mesh_shape();
        let mut line = format!(
            "{n:>4}² ({} nodes): mesh + assembly {:>7.0} ms |",
            nx * ny * nz,
            t_build.as_secs_f64() * 1e3
        );
        for (speed, from) in [(5.0, 250.0), (10.0, 0.0)] {
            let t1 = Instant::now();
            let f = solver.solve(speed, from).expect("solve");
            let s = &f.speed;
            let (lo, hi) = s
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
            line += &format!(
                " solve {speed} m/s from {from}: {:>7.0} ms, {} its, {lo:.1}-{hi:.1} m/s |",
                t1.elapsed().as_secs_f64() * 1e3,
                f.iterations
            );
        }
        println!("{line}");
    }
}
