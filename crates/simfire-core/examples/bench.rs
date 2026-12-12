//! Throughput benchmark: `cargo run --release --example bench`
use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::{Moisture, SimConfig, Simulation, Weather};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    for n in [128usize, 256, 512, 1024, 2048] {
        let t0 = Instant::now();
        let land = Arc::new(
            generate(&ProcgenParams {
                width: n,
                height: n,
                seed: 1,
                ..Default::default()
            })
            .expect("valid params"),
        );
        let t_gen = t0.elapsed();
        let t1 = Instant::now();
        let w = Weather {
            wind_speed: 5.0,
            wind_from: 250.0,
            moisture: Moisture::VERY_DRY,
            ..Default::default()
        };
        let mut sim = Simulation::new(land, w, SimConfig::default());
        let t_init = t1.elapsed();
        sim.ignite(n / 3, n / 2);
        let t2 = Instant::now();
        let steps = 720; // 12 h at 1-minute steps
        for _ in 0..steps {
            sim.advance(1.0);
        }
        let t_run = t2.elapsed();
        let t3 = Instant::now();
        let _ = sim.burn_state();
        let t_state = t3.elapsed();
        println!(
            "{n:>4}²: generate {:>7.1} ms | init {:>6.1} ms | 12 h in 1-min steps {:>7.1} ms ({:>6.3} ms/step) | burned {:>8} cells ({:.1} M cells/s) | burn_state {:.2} ms",
            t_gen.as_secs_f64() * 1e3,
            t_init.as_secs_f64() * 1e3,
            t_run.as_secs_f64() * 1e3,
            t_run.as_secs_f64() * 1e3 / steps as f64,
            sim.burned_cells(),
            sim.burned_cells() as f64 / t_run.as_secs_f64() / 1e6,
            t_state.as_secs_f64() * 1e3
        );
    }
}
