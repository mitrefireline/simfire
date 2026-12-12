//! Seeded procedural landscapes: fractal terrain with fuels arranged by elevation,
//! aspect and patch noise, plus canopy for timber and a non-burnable road.

use crate::landscape::{Landscape, LandscapeError};
use crate::rng::hash;

/// Deterministic 2-D gradient (Perlin-style) noise.
#[derive(Debug, Clone, Copy)]
pub struct Noise {
    seed: u64,
}

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self { seed: hash(seed) }
    }

    #[inline]
    fn gradient(&self, ix: i64, iy: i64) -> (f64, f64) {
        let h = hash(self.seed ^ hash((ix as u64).wrapping_mul(0x632B_E59B_D9B4_E019) ^ iy as u64));
        let angle = (h >> 11) as f64 * (std::f64::consts::TAU / (1u64 << 53) as f64);
        (angle.cos(), angle.sin())
    }

    /// Gradient noise in roughly [-1, 1].
    pub fn sample(&self, x: f64, y: f64) -> f64 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (ix, iy) = (x0 as i64, y0 as i64);
        let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let dot = |gx: i64, gy: i64, dx: f64, dy: f64| {
            let (a, b) = self.gradient(gx, gy);
            a * dx + b * dy
        };
        let (u, v) = (fade(fx), fade(fy));
        let n00 = dot(ix, iy, fx, fy);
        let n10 = dot(ix + 1, iy, fx - 1.0, fy);
        let n01 = dot(ix, iy + 1, fx, fy - 1.0);
        let n11 = dot(ix + 1, iy + 1, fx - 1.0, fy - 1.0);
        let nx0 = n00 + u * (n10 - n00);
        let nx1 = n01 + u * (n11 - n01);
        (nx0 + v * (nx1 - nx0)) * std::f64::consts::SQRT_2
    }

    /// Fractal Brownian motion: `octaves` layers, each at double frequency and `gain` amplitude.
    pub fn fbm(&self, x: f64, y: f64, octaves: u32, gain: f64) -> f64 {
        let (mut sum, mut amp, mut freq, mut norm) = (0.0, 1.0, 1.0, 0.0);
        for o in 0..octaves {
            let shift = o as f64 * 17.13;
            sum += amp * self.sample(x * freq + shift, y * freq - shift);
            norm += amp;
            amp *= gain;
            freq *= 2.0;
        }
        sum / norm
    }
}

/// Parameters for [`generate`].
#[derive(Debug, Clone)]
pub struct ProcgenParams {
    pub width: usize,
    pub height: usize,
    /// Cell size (m).
    pub cell_size: f64,
    pub seed: u64,
    /// Elevation range (m) from valley floor to highest ridge.
    pub relief: f64,
    pub base_elevation: f64,
    /// Horizontal scale of major terrain features (m).
    pub feature_scale: f64,
    /// Draw a winding non-burnable road across the map.
    pub road: bool,
}

impl Default for ProcgenParams {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            cell_size: 30.0,
            seed: 0,
            relief: 600.0,
            base_elevation: 500.0,
            feature_scale: 4000.0,
            road: true,
        }
    }
}

// Fuel model numbers used by the generator (Scott & Burgan 40 + non-burnable).
const GR2: u8 = 102; // low load dry climate grass
const GS2: u8 = 122; // moderate load dry climate grass-shrub
const SH5: u8 = 145; // high load dry climate shrub (chaparral)
const SH7: u8 = 147; // very high load dry climate shrub
const TU5: u8 = 165; // very high load dry climate timber-shrub
const TL3: u8 = 183; // moderate load conifer litter
const TL8: u8 = 188; // long-needle litter
const NB_ROCK: u8 = 99; // bare ground
const NB_URBAN: u8 = 91; // urban / road

/// Generate a landscape. Fails if the grid is empty, `cell_size` or `feature_scale` is not
/// positive and finite, or `relief` or `base_elevation` is not finite.
pub fn generate(p: &ProcgenParams) -> Result<Landscape, LandscapeError> {
    let (w, h) = (p.width, p.height);
    if w == 0 || h == 0 {
        return Err(LandscapeError::Empty);
    }
    for (name, value, positive) in [
        ("cell_size", p.cell_size, true),
        ("feature_scale", p.feature_scale, true),
        ("relief", p.relief, false),
        ("base_elevation", p.base_elevation, false),
    ] {
        if !value.is_finite() || (positive && value <= 0.0) {
            return Err(LandscapeError::InvalidParameter { name, value });
        }
    }
    let terrain = Noise::new(p.seed);
    let ridges = Noise::new(p.seed.wrapping_add(1));
    let patches = Noise::new(p.seed.wrapping_add(2));
    let fine = Noise::new(p.seed.wrapping_add(3));
    let scale = p.cell_size / p.feature_scale;

    // Terrain: smooth hills plus sharpened ridgelines.
    let mut elev = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 * scale, y as f64 * scale);
            let hills = terrain.fbm(fx, fy, 5, 0.5) * 0.5 + 0.5;
            let ridge = 1.0 - ridges.fbm(fx * 0.7, fy * 0.7, 4, 0.5).abs();
            let e = (0.65 * hills + 0.35 * ridge * ridge).clamp(0.0, 1.0);
            elev[y * w + x] = (p.base_elevation + p.relief * e) as f32;
        }
    }
    let (emin, emax) = elev
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &e| (a.min(e), b.max(e)));
    let span = (emax - emin).max(1.0);

    // Provisional landscape to get slope and aspect for fuel placement.
    let mut land = Landscape::new(w, h, p.cell_size, vec![GR2; w * h], elev, None, None)?;
    let mut fuel = vec![GR2; w * h];
    let mut cover = vec![0f32; w * h];
    let mut height_m = vec![0f32; w * h];
    let mut base_m = vec![0f32; w * h];
    let mut density = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let rel = ((land.elevation[i] - emin) / span) as f64;
            let slope = land.tan_slope[i] as f64;
            // North-facing slopes are cooler and moister: favour timber there.
            let north = -(land.upslope[i].cos() as f64); // upslope pointing south => faces north
            let n = patches.fbm(x as f64 * scale * 3.0, y as f64 * scale * 3.0, 3, 0.6);
            let jitter = fine.fbm(x as f64 * scale * 12.0, y as f64 * scale * 12.0, 2, 0.5) * 0.08;
            let score = rel + 0.18 * north * slope.min(1.0) + 0.25 * n + jitter;
            let f = if slope > 1.1 && rel > 0.75 {
                NB_ROCK
            } else if score < 0.25 {
                GR2
            } else if score < 0.38 {
                GS2
            } else if score < 0.58 {
                SH5
            } else if score < 0.68 {
                SH7
            } else if score < 0.80 {
                TU5
            } else if n > 0.1 {
                TL8
            } else {
                TL3
            };
            fuel[i] = f;
            if matches!(f, TU5 | TL3 | TL8) {
                cover[i] = (0.45 + 0.3 * (n * 0.5 + 0.5)) as f32;
                height_m[i] = (14.0 + 12.0 * rel) as f32;
                // Timber-understory has ladder fuels (low crowns); litter stands are open.
                let ladder = if f == TU5 { 1.5 } else { 4.0 };
                base_m[i] = (ladder + 2.5 * (jitter / 0.08 * 0.5 + 0.5)) as f32;
                density[i] = (0.08 + 0.10 * (n * 0.5 + 0.5)) as f32;
            }
        }
    }

    if p.road && w > 4 && h > 4 {
        // A gently winding east-west road, 1 cell wide, through the lower third.
        let road_noise = Noise::new(p.seed.wrapping_add(4));
        let mut prev_y: Option<usize> = None;
        for x in 0..w {
            let t = road_noise.fbm(x as f64 * scale * 0.8, 0.5, 3, 0.5);
            let y = ((0.68 + 0.18 * t) * h as f64).clamp(1.0, (h - 2) as f64) as usize;
            // Connect vertically so the road has no diagonal gaps.
            let from = prev_y.unwrap_or(y);
            for yy in from.min(y)..=from.max(y) {
                fuel[yy * w + x] = NB_URBAN;
                cover[yy * w + x] = 0.0;
                density[yy * w + x] = 0.0;
            }
            prev_y = Some(y);
        }
    }

    land.fuel = fuel;
    land.canopy_cover = cover;
    land.canopy_height = height_m;
    land.canopy_base_height = base_m;
    land.canopy_bulk_density = density;
    Ok(land)
}
