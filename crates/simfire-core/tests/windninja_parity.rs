//! Parity of the terrain wind solver (`simfire_core::wind`) with WindNinja.
//!
//! References in `tests/data/windninja/` come from WindNinja's own CLI
//! (`tools/windninja_oracle/`): an idealized hill (strong and light wind), a ridge with a
//! saddle, and two real 30 m LANDFIRE DEM crops (Post Fire near Gorman, CA, and the slopes
//! above Lake Chelan, WA). Each case runs the mass-conserving solver with domain-average
//! initialization, grass roughness and the mesh on the DEM cells, so both solvers see the
//! same mesh and equations. Two `*_mesh120` cases use a 120 m mesh on the 30 m DEM, the
//! path replay takes by default (see the coarse-mesh tests below).
//!
//! Tolerances. The port follows WindNinja's algorithm step by step (mesh, one-point
//! quadrature, boundary conditions, SSOR-preconditioned CG from zero with its 0.1 relative
//! residual stopping rule, stress smoothing, output interpolation), so differences come
//! only from floating-point summation order, WindNinja's float32 output and the 4-decimal
//! reference files. With a loose stopping rule, a different summation order could stop CG
//! one iteration earlier or later, which would move the field visibly; the test would show
//! that as a large error, not hide it. The bounds below are a few times the observed errors
//! (printed with `cargo test --test windninja_parity -- --nocapture`), well below what
//! matters for fire spread (a 20-ft wind error of 0.05 m/s is about 0.1 mph).

use simfire_core::wind::{TerrainWind, WindConfig};

struct Case {
    name: &'static str,
    nx: usize,
    ny: usize,
    cell_size: f64,
    latitude: f64,
    speed: f64,
    from: f64,
    height: f64,
    elevation: Vec<f32>,
    /// WindNinja's mesh spacing and output grid (mesh_nx, mesh_ny), when coarser than the
    /// DEM; `u` and `v` are then on that grid.
    mesh: Option<(f64, usize, usize)>,
    u: Vec<f64>,
    v: Vec<f64>,
}

fn load(name: &'static str) -> Case {
    let path = format!(
        "{}/tests/data/windninja/{name}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines().filter(|l| !l.starts_with('#')).peekable();
    let mut header = std::collections::BTreeMap::new();
    while let Some((k, v)) = lines.peek().and_then(|l| l.split_once(' ')) {
        header.insert(k.to_string(), v.parse::<f64>().unwrap());
        lines.next();
    }
    let nx = header["nx"] as usize;
    let ny = header["ny"] as usize;
    let mesh = header
        .get("mesh_resolution")
        .map(|&res| (res, header["mesh_nx"] as usize, header["mesh_ny"] as usize));
    let mut grid = |label: &str, nx: usize, ny: usize| -> Vec<f64> {
        assert_eq!(
            lines.next(),
            Some(label),
            "{name}: expected section {label}"
        );
        let mut out = Vec::with_capacity(nx * ny);
        for _ in 0..ny {
            out.extend(
                lines
                    .next()
                    .unwrap()
                    .split(' ')
                    .map(|x| x.parse::<f64>().unwrap()),
            );
        }
        assert_eq!(out.len(), nx * ny);
        out
    };
    let elevation = grid("elevation", nx, ny)
        .into_iter()
        .map(|e| e as f32)
        .collect();
    let (wx, wy) = mesh.map_or((nx, ny), |(_, mx, my)| (mx, my));
    let u = grid("u", wx, wy);
    let v = grid("v", wx, wy);
    Case {
        name,
        nx,
        ny,
        cell_size: header["cell_size"],
        latitude: header["latitude"],
        speed: header["speed"],
        from: header["from"],
        height: header["height"],
        elevation,
        mesh,
        u,
        v,
    }
}

/// The reference (u, v) at every DEM cell (row 0 north). On a coarse mesh, WindNinja's
/// output is interpolated bilinearly between its mesh cell centers, clamped at the edges:
/// the scheme `simfire_core::wind` uses to return a coarse solve on the DEM cells, so the
/// comparison measures the solves on the mesh, not two resampling schemes.
fn reference_on_cells(c: &Case) -> (Vec<f64>, Vec<f64>) {
    let Some((res, mx, my)) = c.mesh else {
        return (c.u.clone(), c.v.clone());
    };
    let bracket = |pos: f64, n: usize| {
        let p = pos.clamp(0.0, (n - 1) as f64);
        let i = (p.floor() as usize).min(n - 2);
        (i, p - i as f64)
    };
    let ratio = c.cell_size / res;
    // Mesh row i counted from the south is file row my - 1 - i.
    let at = |f: &[f64], i: usize, j: usize| f[(my - 1 - i) * mx + j];
    let mut u = Vec::with_capacity(c.nx * c.ny);
    let mut v = Vec::with_capacity(c.nx * c.ny);
    for r in 0..c.ny {
        let (i0, ty) = bracket(((c.ny - 1 - r) as f64 + 0.5) * ratio - 0.5, my);
        for col in 0..c.nx {
            let (j0, tx) = bracket((col as f64 + 0.5) * ratio - 0.5, mx);
            let interp = |f: &[f64]| {
                let a = at(f, i0, j0) * (1.0 - tx) + at(f, i0, j0 + 1) * tx;
                let b = at(f, i0 + 1, j0) * (1.0 - tx) + at(f, i0 + 1, j0 + 1) * tx;
                a * (1.0 - ty) + b * ty
            };
            u.push(interp(&c.u));
            v.push(interp(&c.v));
        }
    }
    (u, v)
}

fn quantile(mut xs: Vec<f64>, q: f64) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[((xs.len() - 1) as f64 * q).round() as usize]
}

/// Absolute angle difference in degrees, in [0, 180].
fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    d.min(360.0 - d)
}

struct Errors {
    speed_median: f64,
    speed_p95: f64,
    speed_max: f64,
    dir_median: f64,
    dir_p95: f64,
    dir_max: f64,
    iterations: usize,
}

fn compare(name: &'static str) -> Errors {
    let c = load(name);
    compare_on(&c, &c.elevation, c.name)
}

/// Errors of the solver run on `elevation` (the case's DEM, or a resampling of it) against
/// the case's WindNinja output.
fn compare_on(c: &Case, elevation: &[f32], label: &str) -> Errors {
    let name = c.name;
    let config = WindConfig {
        latitude: c.latitude,
        input_height: c.height,
        output_height: c.height,
        mesh_resolution: c.mesh.map(|(res, _, _)| res),
        ..WindConfig::default()
    };
    let solver = TerrainWind::new(elevation, c.nx, c.ny, c.cell_size, config).unwrap();
    if let Some((_, mx, my)) = c.mesh {
        assert_eq!(solver.mesh_shape().0, mx, "{name}: mesh columns");
        assert_eq!(solver.mesh_shape().1, my, "{name}: mesh rows");
    }
    let field = solver.solve(c.speed, c.from).unwrap();
    let (u, v) = reference_on_cells(c);
    let mut ds = Vec::new();
    let mut dd = Vec::new();
    for i in 0..c.nx * c.ny {
        let ref_speed = u[i].hypot(v[i]);
        let ref_from = (-(u[i].atan2(-v[i]))).to_degrees().rem_euclid(360.0);
        ds.push((field.speed[i] as f64 - ref_speed).abs());
        dd.push(angle_diff(field.direction[i] as f64, ref_from));
    }
    let e = Errors {
        speed_median: quantile(ds.clone(), 0.5),
        speed_p95: quantile(ds.clone(), 0.95),
        speed_max: quantile(ds, 1.0),
        dir_median: quantile(dd.clone(), 0.5),
        dir_p95: quantile(dd.clone(), 0.95),
        dir_max: quantile(dd, 1.0),
        iterations: field.iterations,
    };
    println!(
        "{:20} speed |err| median {:.4} p95 {:.4} max {:.4} m/s; direction |err| median {:.3} \
         p95 {:.3} max {:.3} deg; {} CG iterations",
        label,
        e.speed_median,
        e.speed_p95,
        e.speed_max,
        e.dir_median,
        e.dir_p95,
        e.dir_max,
        e.iterations
    );
    e
}

fn check(name: &'static str) {
    check_errors(name, &compare(name));
}

/// The parity bounds (module docs) every case on the same terrain must meet.
fn check_errors(name: &str, e: &Errors) {
    assert!(
        e.speed_p95 <= 0.02,
        "{name}: speed p95 error {}",
        e.speed_p95
    );
    assert!(
        e.speed_max <= 0.05,
        "{name}: speed max error {}",
        e.speed_max
    );
    assert!(
        e.dir_p95 <= 0.1,
        "{name}: direction p95 error {}",
        e.dir_p95
    );
    assert!(
        e.dir_max <= 0.5,
        "{name}: direction max error {}",
        e.dir_max
    );
}

#[test]
fn gaussian_hill() {
    check("gaussian_hill");
}

#[test]
fn gaussian_hill_light_wind() {
    check("gaussian_hill_light");
}

#[test]
fn ridge_with_saddle() {
    check("ridge");
}

#[test]
fn post_fire_terrain() {
    check("post_2024");
}

#[test]
fn chelan_hills_terrain() {
    check("chelan_hills");
}

// Coarse mesh: replay's default `--wind-mesh 120` on 30 m cells solves on a 120 m mesh and
// interpolates back to every cell. WindNinja coarsens the DEM by sampling it at each mesh
// node (nearest cell, `Mesh::buildStandardMesh` with `resample_Grid_in_place(.., order0)`);
// `simfire_core::wind` averages each block instead, a deliberate difference (a point sample
// aliases ridges and gullies narrower than the mesh). The solves on the mesh and the
// interpolation back are held to the fine-mesh bounds on terrain both coarsen alike; the
// effect of the block mean on real terrain is bounded separately.

/// The DEM resampled as WindNinja coarsens it: each mesh block takes the elevation of the
/// cell WindNinja samples, the one holding the block's center (rounding down), so the
/// block mean equals WindNinja's sample.
fn point_sampled(c: &Case) -> Vec<f32> {
    let (res, mx, my) = c.mesh.expect("a coarse-mesh case");
    let k = (res / c.cell_size).round() as usize;
    assert!(
        c.nx == mx * k && c.ny == my * k,
        "{}: DEM must tile the mesh",
        c.name
    );
    let mut out = c.elevation.clone();
    for r in 0..c.ny {
        let south = c.ny - 1 - r;
        let sample_row = c.ny - 1 - ((south / k) * k + k / 2);
        for col in 0..c.nx {
            out[r * c.nx + col] = c.elevation[sample_row * c.nx + (col / k) * k + k / 2];
        }
    }
    out
}

/// A Gaussian hill made of 4 x 4 constant blocks (`make_cases.py` `blocky`): the block
/// mean and WindNinja's sample agree, so this checks the coarse mesh, its solve and the
/// interpolation back to the cells at the fine-mesh bounds.
#[test]
fn coarse_mesh_on_block_terrain() {
    check("gaussian_hill_mesh120");
}

/// Real terrain (the Post Fire crop) on the 120 m mesh. Given WindNinja's point-sampled
/// terrain the solver meets the fine-mesh bounds (observed max 0.0014 m/s), so the whole
/// difference on the real DEM is the coarsening. With the block mean it was speed |err|
/// median 0.105, p95 0.375, max 0.705 m/s and direction p95 2.1, max 6.6 deg (8 m/s wind);
/// the bounds are about 1.6 times those, to flag a change in how the terrain is coarsened
/// or interpolated rather than to claim parity.
#[test]
fn coarse_mesh_on_real_terrain() {
    let c = load("post_2024_mesh120");
    let sampled = compare_on(&c, &point_sampled(&c), "post_2024_mesh120 (point-sampled)");
    check_errors("post_2024_mesh120 (point-sampled)", &sampled);
    let e = compare_on(&c, &c.elevation, "post_2024_mesh120 (block mean)");
    assert!(e.speed_p95 <= 0.6, "speed p95 error {}", e.speed_p95);
    assert!(e.speed_max <= 1.2, "speed max error {}", e.speed_max);
    assert!(e.dir_p95 <= 3.5, "direction p95 error {}", e.dir_p95);
    assert!(e.dir_max <= 10.0, "direction max error {}", e.dir_max);
}

/// How far WindNinja's loose stopping rule (0.1) leaves the field from a converged solve.
/// Informational: `cargo test --release --test windninja_parity -- --ignored --nocapture`.
#[test]
#[ignore]
fn stopping_rule_effect() {
    for name in ["gaussian_hill", "ridge", "post_2024", "chelan_hills"] {
        let c = load(name);
        let solve = |tolerance: f64| {
            let config = WindConfig {
                latitude: c.latitude,
                tolerance,
                ..WindConfig::default()
            };
            TerrainWind::new(&c.elevation, c.nx, c.ny, c.cell_size, config)
                .unwrap()
                .solve(c.speed, c.from)
                .unwrap()
        };
        let (a, b) = (solve(0.1), solve(1e-8));
        let ds: Vec<f64> = a
            .speed
            .iter()
            .zip(&b.speed)
            .map(|(x, y)| (x - y).abs() as f64)
            .collect();
        let dd: Vec<f64> = (a.direction.iter().zip(&b.direction))
            .map(|(x, y)| angle_diff(*x as f64, *y as f64))
            .collect();
        println!(
            "{name}: tolerance 0.1 vs 1e-8 ({} vs {} iterations): speed |diff| median {:.3} p95 \
             {:.3} max {:.3} m/s; direction median {:.2} p95 {:.2} max {:.2} deg",
            a.iterations,
            b.iterations,
            quantile(ds.clone(), 0.5),
            quantile(ds.clone(), 0.95),
            quantile(ds, 1.0),
            quantile(dd.clone(), 0.5),
            quantile(dd.clone(), 0.95),
            quantile(dd, 1.0)
        );
    }
}
