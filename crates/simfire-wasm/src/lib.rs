//! SimFire for the browser: a small C-ABI over `simfire-core` plus a raster renderer.
//!
//! Build with `tools/build_web.sh` (target `wasm32-unknown-unknown`). JavaScript owns the
//! handles returned here and must free each exactly once. Pointer arguments must point
//! into this module's memory (allocate with [`alloc`]) and be valid for the stated length.
//! The colors match `python/simfire/viz.py`.
#![allow(clippy::missing_safety_doc)]

use std::sync::Arc;

use simfire_core::procgen::{ProcgenParams, generate};
use simfire_core::{
    Clock, DiurnalCycle, FuelCatalog, Landscape, Moisture, SimConfig, Simulation, Treatment,
    Weather,
};

// ---- version --------------------------------------------------------------------------

/// Version of this C ABI. Bump it whenever an export's signature or meaning changes, and
/// `ABI_VERSION` in `web/engine.js` with it: the page refuses a `simfire.wasm` built for
/// another version (a stale build) instead of failing on every frame.
pub const ABI_VERSION: u32 = 3;

#[unsafe(no_mangle)]
pub extern "C" fn sim_abi_version() -> u32 {
    ABI_VERSION
}

// ---- memory ---------------------------------------------------------------------------

/// Words of 8 bytes backing an allocation of `len` bytes.
fn words(len: usize) -> usize {
    len.max(1).div_ceil(8)
}

/// Allocate `len` bytes, 8-byte aligned so JS can view them as `Float64Array` (backed by
/// `u64` words rather than relying on the allocator's alignment of a byte buffer). Free
/// with [`dealloc`] and the same `len`.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u64>::with_capacity(words(len));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p.cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe { drop(Vec::from_raw_parts(ptr.cast::<u64>(), 0, words(len))) };
    }
}

/// The object behind a handle argument, or `return $null` (or plain `return`) from the
/// calling function when the handle is null. A dangling or wrong-typed handle is still the caller's error.
macro_rules! handle {
    ($p:expr) => {
        match unsafe { $p.as_ref() } {
            Some(v) => v,
            None => return,
        }
    };
    ($p:expr, $null:expr) => {
        match unsafe { $p.as_ref() } {
            Some(v) => v,
            None => return $null,
        }
    };
}

/// As [`handle!`], for a handle the call mutates.
macro_rules! handle_mut {
    ($p:expr) => {
        match unsafe { $p.as_mut() } {
            Some(v) => v,
            None => return,
        }
    };
    ($p:expr, $null:expr) => {
        match unsafe { $p.as_mut() } {
            Some(v) => v,
            None => return $null,
        }
    };
}

unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

// ---- landscapes -----------------------------------------------------------------------

/// A shared landscape handle.
pub struct Land(Arc<Landscape>);

/// A procedural landscape, or null if `relief` is not finite. `seed` is 32 bits here
/// (JS numbers) and 64 bits in Python: the same value below 2^32 gives the same landscape.
#[unsafe(no_mangle)]
pub extern "C" fn landscape_procedural(
    width: u32,
    height: u32,
    seed: u32,
    relief: f64,
) -> *mut Land {
    let p = ProcgenParams {
        width: width.max(8) as usize,
        height: height.max(8) as usize,
        seed: seed as u64,
        relief,
        ..Default::default()
    };
    match generate(&p) {
        Ok(l) => Box::into_raw(Box::new(Land(Arc::new(l)))),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Build a landscape from row-major layers; the float layers may be null (zeros).
/// Returns null if the layers are invalid.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn landscape_new(
    width: u32,
    height: u32,
    cell_size: f64,
    fuel: *const u8,
    elevation: *const f32,
    canopy_cover: *const f32,
    canopy_height: *const f32,
    canopy_base_height: *const f32,
    canopy_bulk_density: *const f32,
) -> *mut Land {
    let Some(n) = (width as usize).checked_mul(height as usize) else {
        return std::ptr::null_mut();
    };
    if n > isize::MAX as usize / std::mem::size_of::<f32>() {
        return std::ptr::null_mut();
    }
    let layer = |p: *const f32| unsafe {
        let s = slice(p, n);
        if s.is_empty() {
            vec![0.0; n]
        } else {
            s.to_vec()
        }
    };
    let fuel = unsafe { slice(fuel, n) }.to_vec();
    let land = Landscape::new(
        width as usize,
        height as usize,
        cell_size,
        fuel,
        layer(elevation),
        Some(layer(canopy_cover)),
        Some(layer(canopy_height)),
    )
    .and_then(|l| l.with_crown_fuels(layer(canopy_base_height), layer(canopy_bulk_density)));
    match land {
        Ok(l) => Box::into_raw(Box::new(Land(Arc::new(l)))),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn landscape_free(land: *mut Land) {
    if !land.is_null() {
        unsafe { drop(Box::from_raw(land)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn landscape_width(land: *const Land) -> u32 {
    handle!(land, 0).0.width() as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn landscape_height(land: *const Land) -> u32 {
    handle!(land, 0).0.height() as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn landscape_cell_size(land: *const Land) -> f64 {
    handle!(land, f64::NAN).0.cell_size()
}

/// Pointer to the row-major elevation layer (m, width × height `f32`s), owned by the
/// landscape and valid until it is freed. Copy it out before any call that may grow memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn landscape_elevation(land: *const Land) -> *const f32 {
    handle!(land, std::ptr::null()).0.elevation().as_ptr()
}

/// Writes the fuel model's "CODE: name" as UTF-8 into `out` (up to `cap` bytes); returns
/// the length written.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fuel_label(number: u32, out: *mut u8, cap: usize) -> usize {
    if out.is_null() {
        return 0;
    }
    let label = match u8::try_from(number)
        .ok()
        .and_then(|n| FuelCatalog::standard().get(n).copied())
    {
        Some(fm) => format!("{}: {}", fm.code, fm.name),
        None => format!("fuel {number}"),
    };
    let n = label.len().min(cap);
    unsafe { std::ptr::copy_nonoverlapping(label.as_ptr(), out, n) };
    n
}

// ---- simulations ----------------------------------------------------------------------

/// Number of f64 values in a weather record; see [`make_weather`].
pub const WEATHER_LEN: usize = 17;

/// `config` options: spotting, crown fire, moisture model are 0/1; the clock places the
/// sun for the moisture model. `seed` is 32 bits (Python's is 64); a seed below 2^32 gives
/// the same run in both.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn sim_new(
    land: *const Land,
    weather: *const f64,
    spotting: u32,
    crown_fire: u32,
    seed: u32,
    acceleration: f64,
    moisture_model: u32,
    latitude: f64,
    day_of_year: f64,
    start_hour: f64,
) -> *mut Simulation {
    let land = handle!(land, std::ptr::null_mut()).0.clone();
    let weather = unsafe { make_weather(weather) };
    let config = SimConfig {
        spotting: spotting != 0,
        crown_fire: crown_fire != 0,
        seed: seed as u64,
        acceleration: acceleration.max(0.0),
        moisture_model: moisture_model != 0,
        clock: Clock {
            latitude,
            day_of_year,
            start_hour,
        },
        ..Default::default()
    };
    Box::into_raw(Box::new(Simulation::new(land, weather, config)))
}

/// A weather record is [`WEATHER_LEN`] f64 values: wind speed m/s, wind from degrees,
/// 5 moisture fractions (1-h, 10-h, 100-h dead, live herb, live woody), air temperature
/// °C, foliar moisture fraction, relative humidity %, cloud cover fraction, then a daily
/// cycle flag (0/1) and its temp min, temp max (°C), RH min, RH max (%), then the rain
/// rate (mm/h; negative or NaN is no rain).
unsafe fn make_weather(w: *const f64) -> Weather {
    let w = unsafe { slice(w, WEATHER_LEN) };
    if w.len() != WEATHER_LEN {
        return Weather::default();
    }
    Weather {
        wind_speed: w[0].max(0.0),
        wind_from: w[1],
        moisture: Moisture::new(w[2], w[3], w[4], w[5], w[6]),
        air_temperature: w[7],
        foliar_moisture: w[8],
        relative_humidity: w[9].clamp(0.0, 100.0),
        cloud_cover: w[10].clamp(0.0, 1.0),
        diurnal: (w[11] != 0.0).then_some(DiurnalCycle {
            temp_min: w[12],
            temp_max: w[13],
            rh_min: w[14].clamp(0.0, 100.0),
            rh_max: w[15].clamp(0.0, 100.0),
        }),
        precipitation: w[16].max(0.0),
        wind_grid: None,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_free(sim: *mut Simulation) {
    if !sim.is_null() {
        unsafe { drop(Box::from_raw(sim)) };
    }
}

/// An independent copy (for what-if branches).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_clone(sim: *const Simulation) -> *mut Simulation {
    Box::into_raw(Box::new(handle!(sim, std::ptr::null_mut()).clone()))
}

/// Change the weather now; `weather` is a record as for [`sim_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_weather(sim: *mut Simulation, weather: *const f64) {
    let sim = handle_mut!(sim);
    sim.set_weather(unsafe { make_weather(weather) });
}

/// Change the weather at absolute simulation time `at` (minutes); `weather` is a record as
/// for [`sim_new`]. Changes apply in time order as the simulation advances past them.
/// Returns 1, or 0 (and schedules nothing) if `at` is NaN.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_schedule_weather(
    sim: *mut Simulation,
    at: f64,
    weather: *const f64,
) -> u32 {
    let sim = handle_mut!(sim, 0);
    let w = unsafe { make_weather(weather) };
    sim.try_schedule_weather(at, w).is_ok() as u32
}

/// Values in a moisture clock record: time, last update, next update and rain start
/// (minutes; rain start NaN when it isn't raining). See [`simfire_core::MoistureState`].
pub const MOISTURE_CLOCK_LEN: usize = 4;

/// Write the moisture model's clock (a [`MOISTURE_CLOCK_LEN`] record) to `clock` and, if
/// `dead` is not null, the 1-h, 10-h and 100-h moisture of each cell (`3 * cells` f32,
/// row-major by cell) to `dead`. Returns 1, or 0 (writing nothing) with the moisture
/// model off or if `cells` is not the grid's cell count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_moisture_state(
    sim: *const Simulation,
    clock: *mut f64,
    dead: *mut f32,
    cells: usize,
) -> u32 {
    let sim = handle!(sim, 0);
    let Some(s) = sim.moisture_state() else {
        return 0;
    };
    if cells != s.dead.len() || clock.is_null() {
        return 0;
    }
    let c = [
        s.time,
        s.updated,
        s.next_update,
        s.rain_start.unwrap_or(f64::NAN),
    ];
    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), clock, MOISTURE_CLOCK_LEN) };
    if !dead.is_null() {
        let out = unsafe { std::slice::from_raw_parts_mut(dead, 3 * cells) };
        for (o, d) in out.as_chunks_mut::<3>().0.iter_mut().zip(&s.dead) {
            *o = *d;
        }
    }
    1
}

/// Jump a simulation that hasn't started burning to a saved moisture state (a clock
/// record as [`sim_moisture_state`] writes and `3 * cells` f32): see
/// [`Simulation::try_resume_moisture`]. Returns 1, or 0 (changing nothing) if it is
/// rejected.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_resume_moisture(
    sim: *mut Simulation,
    clock: *const f64,
    dead: *const f32,
    cells: usize,
) -> u32 {
    let sim = handle_mut!(sim, 0);
    // Check the count against the grid before reading `dead` with it.
    if cells != sim.landscape().len() {
        return 0;
    }
    let Some(values) = cells.checked_mul(3) else {
        return 0;
    };
    let c = unsafe { slice(clock, MOISTURE_CLOCK_LEN) };
    let d = unsafe { slice(dead, values) };
    if c.len() != MOISTURE_CLOCK_LEN || d.len() != values {
        return 0;
    }
    let (chunks, _) = d.as_chunks::<3>();
    let state = simfire_core::MoistureState {
        time: c[0],
        updated: c[1],
        next_update: c[2],
        rain_start: (!c[3].is_nan()).then_some(c[3]),
        dead: chunks.to_vec(),
    };
    sim.try_resume_moisture(state).is_ok() as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_ignite(sim: *mut Simulation, x: u32, y: u32) -> u32 {
    handle_mut!(sim, 0).ignite(x as usize, y as usize) as u32
}

/// Advance by `minutes`. Returns 1, or 0 (and does nothing) unless `minutes` is finite
/// and not negative, as Python's `advance` raises.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_advance(sim: *mut Simulation, minutes: f64) -> u32 {
    handle_mut!(sim, 0).try_advance(minutes).is_ok() as u32
}

/// Treat `n` cells given as (x, y) u32 pairs. `kind`: 1 handline, 2 wetline,
/// 3 retardant, 4 dozer line.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_apply_treatment(
    sim: *mut Simulation,
    xy: *const u32,
    n: usize,
    kind: u32,
) {
    let Some(kind) = u8::try_from(kind).ok().and_then(Treatment::from_u8) else {
        return;
    };
    let sim = handle_mut!(sim);
    let Some(values) = n.checked_mul(2) else {
        return;
    };
    let (pairs, _) = unsafe { slice(xy, values) }.as_chunks::<2>();
    let cells: Vec<(usize, usize)> = pairs
        .iter()
        .map(|&[x, y]| (x as usize, y as usize))
        .collect();
    sim.apply_treatment(&cells, kind);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_time(sim: *const Simulation) -> f64 {
    handle!(sim, f64::NAN).time()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_burned_area_ha(sim: *const Simulation) -> f64 {
    handle!(sim, f64::NAN).burned_area_m2() / 1e4
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_spot_fires(sim: *const Simulation) -> u32 {
    handle!(sim, 0).spot_fires() as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_is_extinguished(sim: *const Simulation) -> u32 {
    handle!(sim, 0).is_extinguished() as u32
}

/// Arrival time (minutes, +inf if unburned) of every cell, row-major, as f64 (Python's
/// `arrival` is float32). The pointer is valid until the next call that changes the
/// simulation or grows memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_arrival(sim: *const Simulation) -> *const f64 {
    handle!(sim, std::ptr::null()).arrival().as_ptr()
}

/// Count of burned cells that torched (`state` 1) or crowned (`state` 2).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_crown_cells(sim: *const Simulation, state: u32) -> u32 {
    handle!(sim, 0)
        .crown_state()
        .iter()
        .filter(|&&s| s as u32 == state)
        .count() as u32
}

/// Number of f64 values [`sim_cell_info`] writes.
const CELL_INFO_LEN: usize = 11;

/// Writes 11 values describing cell (x, y) into `out`: fuel model, elevation m, slope
/// degrees, canopy cover, canopy base height m, arrival min (inf if unburned), flame
/// length m, fireline intensity kW/m, crown state, treatment, 1-h dead fuel moisture.
/// Outside the grid all 11 are NaN.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_cell_info(sim: *const Simulation, x: u32, y: u32, out: *mut f64) {
    if out.is_null() {
        return;
    }
    let sim = handle!(sim);
    let land = sim.landscape();
    if x as usize >= land.width() || y as usize >= land.height() {
        unsafe { std::slice::from_raw_parts_mut(out, CELL_INFO_LEN).fill(f64::NAN) };
        return;
    }
    let i = land.index(x as usize, y as usize);
    let v: [f64; CELL_INFO_LEN] = [
        land.fuel()[i] as f64,
        land.elevation()[i] as f64,
        (land.tan_slope()[i] as f64).atan().to_degrees(),
        land.canopy_cover()[i] as f64,
        land.canopy_base_height()[i] as f64,
        sim.arrival()[i],
        sim.flame_length()[i] as f64,
        sim.fireline_intensity()[i] as f64,
        sim.crown_state()[i] as f64,
        sim.treatment()[i] as f64,
        sim.dead_moisture_at(i, 0),
    ];
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), out, CELL_INFO_LEN) };
}

// ---- rendering ------------------------------------------------------------------------

/// Cached landscape colors and hillshade, plus an RGBA frame buffer.
pub struct Renderer {
    width: usize,
    base: Vec<[f32; 3]>,
    shade: Vec<f32>,
    frame: Vec<u8>,
}

const FIRE_RAMP: [[f32; 3]; 5] = [
    [255.0, 250.0, 200.0],
    [255.0, 214.0, 90.0],
    [255.0, 140.0, 30.0],
    [220.0, 60.0, 20.0],
    [120.0, 24.0, 12.0],
];
const CHAR: [f32; 3] = [44.0, 38.0, 36.0];
const EMBER_GLOW: [f32; 3] = [150.0, 40.0, 15.0];

fn treatment_color(t: u8) -> Option<[u8; 3]> {
    Some(match t {
        1 => [255, 236, 160],
        2 => [70, 160, 255],
        3 => [220, 40, 120],
        4 => [255, 255, 255],
        _ => return None,
    })
}

/// Fuel model -> color, as `viz.fuel_palette()`.
fn fuel_palette() -> [[f32; 3]; 256] {
    const FAMILIES: [(u8, u8, [f32; 3]); 10] = [
        (1, 3, [201.0, 196.0, 120.0]),
        (4, 7, [128.0, 136.0, 76.0]),
        (8, 10, [64.0, 104.0, 66.0]),
        (11, 13, [139.0, 112.0, 80.0]),
        (101, 109, [206.0, 198.0, 118.0]),
        (121, 124, [176.0, 172.0, 98.0]),
        (141, 149, [122.0, 132.0, 72.0]),
        (161, 165, [84.0, 118.0, 72.0]),
        (181, 189, [58.0, 98.0, 62.0]),
        (201, 204, [136.0, 104.0, 74.0]),
    ];
    let mut lut = [[70.0; 3]; 256];
    for (lo, hi, color) in FAMILIES {
        let n = (hi - lo + 1) as f32;
        for code in lo..=hi {
            let k = (code - lo) as f32;
            let shade = 1.08 - 0.16 * (k / (n - 1.0).max(1.0));
            lut[code as usize] = color.map(|c| (c * shade).clamp(0.0, 255.0).floor());
        }
    }
    for (code, color) in [
        (0, [70.0, 70.0, 70.0]),
        (91, [96.0, 96.0, 102.0]),
        (92, [236.0, 240.0, 246.0]),
        (93, [196.0, 186.0, 128.0]),
        (98, [66.0, 108.0, 168.0]),
        (99, [168.0, 158.0, 146.0]),
    ] {
        lut[code] = color;
    }
    lut
}

/// Lambertian hillshade in [0, 1] (light from the northwest), as `viz.hillshade()`.
fn hillshade(land: &Landscape) -> Vec<f32> {
    let (w, h, c) = (land.width(), land.height(), land.cell_size());
    let z = |x: usize, y: usize| land.elevation()[y * w + x] as f64 * 1.5;
    // np.gradient: central differences inside, one-sided at the edges.
    let grad = |a: f64, b: f64, span: usize| (b - a) / (span as f64 * c);
    let (az, alt) = ((360.0f64 - 315.0 + 90.0).to_radians(), 40f64.to_radians());
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let gx = if x1 > x0 {
                grad(z(x0, y), z(x1, y), x1 - x0)
            } else {
                0.0
            };
            let gy = if y1 > y0 {
                grad(z(x, y0), z(x, y1), y1 - y0)
            } else {
                0.0
            };
            let slope = gx.hypot(gy).atan();
            let aspect = (-gx).atan2(gy);
            let s = alt.sin() * slope.cos() + alt.cos() * slope.sin() * (az - aspect).cos();
            out[y * w + x] = s.clamp(0.0, 1.0) as f32;
        }
    }
    out
}

/// Fuel colors lit by the hillshade: the default base layer.
fn fuel_base(land: &Landscape, shade: &[f32]) -> Vec<[f32; 3]> {
    let lut = fuel_palette();
    land.fuel()
        .iter()
        .zip(shade)
        .map(|(&f, &s)| lut[f as usize].map(|c| (c * (0.45 + 0.75 * s)).clamp(0.0, 255.0)))
        .collect()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn renderer_new(land: *const Land) -> *mut Renderer {
    let land = &handle!(land, std::ptr::null_mut()).0;
    let shade = hillshade(land);
    let base = fuel_base(land, &shade);
    Box::into_raw(Box::new(Renderer {
        width: land.width(),
        base,
        shade,
        frame: vec![255; land.len() * 4],
    }))
}

/// Viridis, sampled at 5 stops (perceptually uniform, colorblind-safe).
const RAMP: [[f32; 3]; 5] = [
    [68.0, 1.0, 84.0],
    [59.0, 82.0, 139.0],
    [33.0, 145.0, 140.0],
    [94.0, 201.0, 98.0],
    [253.0, 231.0, 37.0],
];

fn ramp(t: f32) -> [f32; 3] {
    let x = t.clamp(0.0, 1.0) * (RAMP.len() - 1) as f32;
    let lo = (x.floor() as usize).min(RAMP.len() - 2);
    let f = x - lo as f32;
    [0, 1, 2].map(|c| RAMP[lo][c] * (1.0 - f) + RAMP[lo + 1][c] * f)
}

/// Base layers for [`renderer_set_layer`]; any other value (0) is fuel and terrain.
const LAYER_ELEVATION: u32 = 1;
const LAYER_SLOPE: u32 = 2;
const LAYER_CANOPY: u32 = 3;
const LAYER_SPREAD: u32 = 4;
const LAYER_MOISTURE: u32 = 5;

/// Recolor the base layer under the fire. Returns the layer's value range as written to
/// `range` (min, max, in the layer's units: m, degrees, fraction, m/min, %), for a legend.
/// Spread rate and moisture change with weather and time: call again to refresh them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn renderer_set_layer(
    r: *mut Renderer,
    sim: *const Simulation,
    layer: u32,
    range: *mut f64,
) {
    let (r, sim) = (handle_mut!(r), handle!(sim));
    let land = sim.landscape();
    let nonburnable = |i: usize| !matches!(land.fuel()[i], 1..=90 | 100..=255);
    let (values, lo, hi, log): (Vec<f32>, f32, f32, bool) = match layer {
        LAYER_ELEVATION => {
            let z = land.elevation();
            let lo = z.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            (z.to_vec(), lo, hi.max(lo + 1.0), false)
        }
        LAYER_SLOPE => (
            land.tan_slope()
                .iter()
                .map(|t| t.atan().to_degrees())
                .collect(),
            0.0,
            45.0,
            false,
        ),
        LAYER_CANOPY => (land.canopy_cover().to_vec(), 0.0, 1.0, false),
        LAYER_SPREAD => {
            let ros = sim.rate_of_spread();
            let hi = ros.iter().copied().fold(1.0f32, f32::max);
            (ros, 0.0, hi, true)
        }
        LAYER_MOISTURE => {
            // Fit the ramp to the current spread (at least 2 points of moisture), so slope
            // and shade differences stay visible on a uniformly dry afternoon.
            let m: Vec<f32> = sim.dead_moisture(0).iter().map(|m| m * 100.0).collect();
            let burnable = |i: &usize| !nonburnable(*i);
            let lo = (0..m.len())
                .filter(burnable)
                .map(|i| m[i])
                .fold(f32::INFINITY, f32::min);
            let hi = (0..m.len())
                .filter(burnable)
                .map(|i| m[i])
                .fold(0.0f32, f32::max);
            let lo = if lo.is_finite() { lo } else { 0.0 };
            (m, lo, hi.max(lo + 2.0), false)
        }
        _ => {
            r.base = fuel_base(land, &r.shade);
            if !range.is_null() {
                unsafe { std::ptr::copy_nonoverlapping([0.0, 0.0].as_ptr(), range, 2) };
            }
            return;
        }
    };
    let norm = |v: f32| {
        if log {
            (1.0 + v.max(0.0)).ln() / (1.0 + hi).ln()
        } else {
            (v - lo) / (hi - lo)
        }
    };
    r.base = values
        .iter()
        .zip(&r.shade)
        .enumerate()
        .map(|(i, (&v, &s))| {
            let light = 0.6 + 0.5 * s;
            if nonburnable(i) && layer != LAYER_ELEVATION && layer != LAYER_SLOPE {
                [90.0 * light, 90.0 * light, 95.0 * light]
            } else {
                ramp(norm(v)).map(|c| (c * light).clamp(0.0, 255.0))
            }
        })
        .collect();
    if !range.is_null() {
        unsafe { std::ptr::copy_nonoverlapping([lo as f64, hi as f64].as_ptr(), range, 2) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn renderer_free(r: *mut Renderer) {
    if !r.is_null() {
        unsafe { drop(Box::from_raw(r)) };
    }
}

/// Draw the simulation into the renderer's RGBA frame and return a pointer to it
/// (`4 * width * height` bytes, valid until the next call or `renderer_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn renderer_draw(
    r: *mut Renderer,
    sim: *const Simulation,
    ember_minutes: f64,
    contour_minutes: f64,
) -> *const u8 {
    let (r, sim) = (
        handle_mut!(r, std::ptr::null()),
        handle!(sim, std::ptr::null()),
    );
    paint(
        r,
        sim,
        &sim.burn_state(),
        sim.time(),
        ember_minutes,
        contour_minutes,
    )
}

/// Draw the simulation as it was at time `at` (minutes; NaN or later than now means now)
/// from its arrival times, without changing it: the viewer's time scrubber. Cells that
/// ignited after `at` show unburned. The renderer can't see how long each cell flamed, so
/// a cell that has burned out by now shows flaming at `at` if it ignited less than
/// `ember_minutes` before. Treatments show as they are now. Returns the frame pointer, as
/// [`renderer_draw`] does.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn renderer_draw_at(
    r: *mut Renderer,
    sim: *const Simulation,
    at: f64,
    ember_minutes: f64,
    contour_minutes: f64,
) -> *const u8 {
    let (r, sim) = (
        handle_mut!(r, std::ptr::null()),
        handle!(sim, std::ptr::null()),
    );
    let now = sim.time();
    let live = sim.burn_state();
    if at.is_nan() || at >= now {
        return paint(r, sim, &live, now, ember_minutes, contour_minutes);
    }
    let state: Vec<u8> = sim
        .arrival()
        .iter()
        .zip(&live)
        .map(|(&t, &s)| {
            if t > at {
                0
            } else if s == 1 || at - t < ember_minutes {
                1
            } else {
                2
            }
        })
        .collect();
    paint(r, sim, &state, at, ember_minutes, contour_minutes)
}

/// Paint per-cell burn `state` (0 unburned, 1 burning, 2 burned) as of time `now`.
fn paint(
    r: &mut Renderer,
    sim: &Simulation,
    state: &[u8],
    now: f64,
    ember_minutes: f64,
    contour_minutes: f64,
) -> *const u8 {
    debug_assert_eq!(r.width, sim.landscape().width());
    let (arrival, crown, treat) = (sim.arrival(), sim.crown_state(), sim.treatment());
    for i in 0..r.base.len() {
        let mut px = r.base[i];
        let age = now - arrival[i];
        match state[i] {
            2 => {
                let darken = match crown[i] {
                    2 => 0.45,
                    1 => 0.7,
                    _ => 1.0,
                };
                let ch = CHAR.map(|c| c * (0.55 + 0.6 * r.shade[i]) * darken);
                px = ch;
                if age < ember_minutes * 4.0 {
                    let k = (1.0 - (age / (ember_minutes * 4.0)).clamp(0.0, 1.0)) as f32;
                    for c in 0..3 {
                        px[c] = (ch[c] + k * k * EMBER_GLOW[c]).min(255.0);
                    }
                }
            }
            1 => {
                let k = (age / ember_minutes).clamp(0.0, 1.0) as f32;
                let idx = k * (FIRE_RAMP.len() - 1) as f32;
                let lo = (idx.floor() as usize).min(FIRE_RAMP.len() - 1);
                let hi = (lo + 1).min(FIRE_RAMP.len() - 1);
                let t = idx - lo as f32;
                for c in 0..3 {
                    px[c] = FIRE_RAMP[lo][c] * (1.0 - t) + FIRE_RAMP[hi][c] * t;
                }
            }
            _ => {}
        }
        if contour_minutes > 0.0
            && state[i] == 2
            && is_contour(arrival, i, r.width, contour_minutes)
        {
            px = [255.0, 245.0, 225.0];
        }
        let rgb = treatment_color(treat[i]).unwrap_or(px.map(|c| c as u8));
        r.frame[4 * i..4 * i + 3].copy_from_slice(&rgb);
    }
    r.frame.as_ptr()
}

/// True where cell `i` burned in a later `every`-minute band than its east or south
/// neighbor: the cells along arrival-time contours.
fn is_contour(arrival: &[f64], i: usize, width: usize, every: f64) -> bool {
    let band = |t: f64| (t / every).floor();
    let b = band(arrival[i]);
    let x = i % width;
    let east = (x + 1 < width).then(|| arrival[i + 1]);
    let south = arrival.get(i + width).copied();
    [east, south]
        .into_iter()
        .flatten()
        .any(|t| t.is_finite() && band(t) != b)
}

/// Tint for cells that burn in the baseline but not in the drawn run (saved by actions).
const SAVED: [f32; 3] = [60.0, 220.0, 140.0];
/// Tint for cells that burn in the drawn run but not in the baseline.
const EXTRA: [f32; 3] = [235.0, 60.0, 200.0];

/// Overlay the difference between `sim` and a `base` run at the same time on the frame
/// last drawn by [`renderer_draw`]. Writes [saved cells, extra cells] into `counts` and
/// returns the frame pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn renderer_compare(
    r: *mut Renderer,
    sim: *const Simulation,
    base: *const Simulation,
    counts: *mut u32,
) -> *const u8 {
    let (r, sim, base) = (
        handle_mut!(r, std::ptr::null()),
        handle!(sim, std::ptr::null()),
        handle!(base, std::ptr::null()),
    );
    let (a, b) = (sim.arrival(), base.arrival());
    let (mut saved, mut extra) = (0u32, 0u32);
    for i in 0..r.base.len() {
        let tint = match (a[i].is_finite(), b[i].is_finite()) {
            (false, true) => {
                saved += 1;
                SAVED
            }
            (true, false) => {
                extra += 1;
                EXTRA
            }
            _ => continue,
        };
        let px = &mut r.frame[4 * i..4 * i + 3];
        for c in 0..3 {
            px[c] = (0.35 * px[c] as f32 + 0.65 * tint[c]) as u8;
        }
    }
    if !counts.is_null() {
        unsafe { std::ptr::copy_nonoverlapping([saved, extra].as_ptr(), counts, 2) };
    }
    r.frame.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_handles_and_bad_counts_are_refused() {
        use std::ptr::{null, null_mut};
        unsafe {
            assert_eq!(landscape_width(null()), 0);
            assert!(landscape_cell_size(null()).is_nan());
            assert!(landscape_elevation(null()).is_null());
            let w = [0.0f64; WEATHER_LEN];
            assert!(sim_new(null(), w.as_ptr(), 0, 0, 0, 0.0, 0, 37.0, 196.0, 13.0).is_null());
            assert!(sim_clone(null()).is_null());
            assert_eq!(sim_ignite(null_mut(), 0, 0), 0);
            assert_eq!(sim_advance(null_mut(), 1.0), 0);
            assert!(sim_time(null()).is_nan());
            assert!(sim_arrival(null()).is_null());
            sim_set_weather(null_mut(), w.as_ptr());
            sim_apply_treatment(null_mut(), null(), 0, 1);
            assert!(renderer_new(null()).is_null());
            assert!(renderer_draw(null_mut(), null(), 0.0, 0.0).is_null());
            // A width x height that overflows usize (on wasm32) is refused, not wrapped.
            if usize::BITS == 32 {
                let big = landscape_new(
                    u32::MAX,
                    2,
                    30.0,
                    null(),
                    null(),
                    null(),
                    null(),
                    null(),
                    null(),
                );
                assert!(big.is_null());
            }
            let land = landscape_procedural(16, 16, 1, 100.0);
            let mut weather = w;
            weather[2..7].copy_from_slice(&[0.06, 0.07, 0.08, 0.6, 0.9]);
            let sim = sim_new(land, weather.as_ptr(), 0, 0, 0, 0.0, 1, 37.0, 196.0, 13.0);
            // A cell count that doesn't match the grid is refused before `dead` is read
            // (here a null pointer that a count of usize::MAX / 2 would overflow 3 * cells on).
            let clock = [0.0, 0.0, 60.0, f64::NAN];
            assert_eq!(
                sim_resume_moisture(sim, clock.as_ptr(), null(), usize::MAX / 2),
                0
            );
            assert_eq!(sim_resume_moisture(sim, clock.as_ptr(), null(), 255), 0);
            // A treatment count whose 2 * n overflows is ignored.
            sim_apply_treatment(sim, null(), usize::MAX, 1);
            let mut info = [0.0; 11];
            sim_cell_info(null(), 0, 0, info.as_mut_ptr());
            sim_cell_info(sim, 0, 0, null_mut());
            dealloc(null_mut(), 0);
            assert_eq!(fuel_label(1, null_mut(), 16), 0);
            sim_free(sim);
            landscape_free(land);
        }
    }

    #[test]
    fn c_api_round_trip() {
        unsafe {
            let land = landscape_procedural(64, 48, 1, 600.0);
            assert_eq!((landscape_width(land), landscape_height(land)), (64, 48));
            let w: [f64; WEATHER_LEN] = [
                5.0, 270.0, 0.06, 0.07, 0.08, 0.6, 0.9, 25.0, 1.0, 20.0, 0.0, 1.0, 12.0, 32.0,
                12.0, 60.0, 0.0,
            ];
            let sim = sim_new(land, w.as_ptr(), 1, 1, 0, 0.115, 1, 37.0, 196.0, 13.0);
            let r = renderer_new(land);
            // Find a burnable cell near the middle and burn for an hour.
            let lit = (20..44).any(|x| sim_ignite(sim, x, 24) == 1);
            assert!(lit);
            sim_advance(sim, 60.0);
            assert!(sim_burned_area_ha(sim) > 0.0);
            let branch = sim_clone(sim);
            let line: Vec<u32> = (0..48).flat_map(|y| [50, y]).collect();
            sim_apply_treatment(branch, line.as_ptr(), 48, 4);
            let mut info = [0.0; 11];
            sim_cell_info(branch, 50, 10, info.as_mut_ptr());
            assert_eq!(info[9], 4.0);
            // Modeled 1-h moisture at 14:00 with a 12% afternoon low is a few percent.
            assert!(info[10] > 0.01 && info[10] < 0.08, "{}", info[10]);
            // A scheduled change applies once the simulation passes its time.
            let mut calm = w;
            calm[0] = 0.0;
            let t = sim_time(branch);
            sim_schedule_weather(branch, t + 30.0, calm.as_ptr());
            let arrival = std::slice::from_raw_parts(sim_arrival(branch), 64 * 48);
            let burned = arrival.iter().filter(|&&a| a <= t).count() as f64;
            let cell = landscape_cell_size(land);
            assert!((burned * cell * cell / 1e4 - sim_burned_area_ha(branch)).abs() < 1e-6);
            assert!(arrival.iter().any(|a| a.is_infinite()));
            sim_set_weather(branch, w.as_ptr());
            // As of now the scrubber's frame is the live one; as of ignition it differs.
            let n = 64 * 48 * 4;
            let now = sim_time(sim);
            let at_now =
                std::slice::from_raw_parts(renderer_draw_at(r, sim, now, 45.0, 60.0), n).to_vec();
            let early =
                std::slice::from_raw_parts(renderer_draw_at(r, sim, 0.0, 45.0, 60.0), n).to_vec();
            let frame = std::slice::from_raw_parts(renderer_draw(r, sim, 45.0, 60.0), n);
            assert_eq!(at_now, frame);
            assert_ne!(early, frame);
            let mut range = [0.0; 2];
            for layer in 0..=5 {
                renderer_set_layer(r, sim, layer, range.as_mut_ptr());
                assert!(range[1] >= range[0]);
            }
            renderer_set_layer(r, sim, LAYER_ELEVATION, range.as_mut_ptr());
            assert!(range[1] > range[0]);
            assert!(frame.chunks(4).all(|p| p[3] == 255));
            // The branch with a dozer line ahead of the fire, compared with the plain run.
            sim_advance(sim, 600.0);
            sim_advance(branch, 600.0);
            renderer_draw(r, branch, 45.0, 0.0);
            let mut counts = [0u32; 2];
            renderer_compare(r, branch, sim, counts.as_mut_ptr());
            // (Lines can reroute embers, so a few extra cells are possible in general.)
            assert!(
                counts[0] > counts[1],
                "the line should save cells: {counts:?}"
            );
            let mut buf = [0u8; 64];
            let n = fuel_label(102, buf.as_mut_ptr(), buf.len());
            assert!(std::str::from_utf8(&buf[..n]).unwrap().starts_with("GR2"));
            renderer_free(r);
            sim_free(branch);
            sim_free(sim);
            landscape_free(land);
        }
    }

    #[test]
    fn moisture_state_round_trips() {
        unsafe {
            let land = landscape_procedural(16, 16, 1, 600.0);
            let cells = 16 * 16;
            let mut w: [f64; WEATHER_LEN] = [
                5.0, 270.0, 0.06, 0.07, 0.08, 0.6, 0.9, 25.0, 1.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
            ];
            let mut clock = [0.0; MOISTURE_CLOCK_LEN];
            let mut dead = vec![0f32; 3 * cells];
            let off = sim_new(land, w.as_ptr(), 0, 1, 0, 0.115, 0, 37.0, 196.0, 13.0);
            assert_eq!(
                sim_moisture_state(off, clock.as_mut_ptr(), dead.as_mut_ptr(), cells),
                0
            );
            let new = || sim_new(land, w.as_ptr(), 0, 1, 0, 0.115, 1, 37.0, 196.0, 13.0);
            let (a, b) = (new(), new());
            w[9] = 60.0;
            w[16] = 2.0; // rain from minute 300
            for s in [a, b] {
                assert_eq!(sim_schedule_weather(s, 300.0, w.as_ptr()), 1);
            }
            assert_eq!(sim_advance(a, 600.0), 1);
            assert_eq!(
                sim_moisture_state(a, clock.as_mut_ptr(), dead.as_mut_ptr(), cells - 1),
                0
            );
            assert_eq!(
                sim_moisture_state(a, clock.as_mut_ptr(), dead.as_mut_ptr(), cells),
                1
            );
            assert_eq!(clock[0], 600.0);
            assert_eq!(clock[3], 300.0);
            assert_eq!(
                sim_resume_moisture(b, clock.as_ptr(), dead.as_ptr(), cells - 1),
                0
            );
            assert_eq!(
                sim_resume_moisture(b, clock.as_ptr(), dead.as_ptr(), cells),
                1
            );
            assert_eq!(sim_time(b), 600.0);
            let (sa, sb) = ((*a).moisture_state(), (*b).moisture_state());
            assert_eq!(sa, sb);
            assert_eq!((*a).rate_of_spread(), (*b).rate_of_spread());
            for s in [off, a, b] {
                sim_free(s);
            }
            landscape_free(land);
        }
    }

    #[test]
    fn abi_version_is_exported() {
        assert_eq!(sim_abi_version(), ABI_VERSION);
    }

    #[test]
    fn alloc_is_8_byte_aligned() {
        for len in [0, 1, 3, 7, 8, 9, 88, 1001] {
            let p = alloc(len);
            assert_eq!(p as usize % 8, 0, "len {len}");
            unsafe { dealloc(p, len) };
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        unsafe {
            assert!(landscape_procedural(16, 16, 1, f64::NAN).is_null());
            let land = landscape_procedural(16, 16, 1, 600.0);
            let w: [f64; WEATHER_LEN] = [
                5.0, 270.0, 0.06, 0.07, 0.08, 0.6, 0.9, 25.0, 1.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
            ];
            let sim = sim_new(land, w.as_ptr(), 0, 1, 0, 0.115, 1, 37.0, 196.0, 13.0);
            for bad in [f64::INFINITY, f64::NAN, -1.0] {
                assert_eq!(sim_advance(sim, bad), 0, "{bad}");
            }
            assert_eq!(sim_time(sim), 0.0);
            assert_eq!(sim_advance(sim, 5.0), 1);
            assert_eq!(sim_schedule_weather(sim, f64::NAN, w.as_ptr()), 0);
            assert_eq!(sim_schedule_weather(sim, 10.0, w.as_ptr()), 1);
            // Out of range: every value is NaN, so stale hover data cannot show.
            let mut info = [0.0; CELL_INFO_LEN];
            sim_cell_info(sim, 16, 0, info.as_mut_ptr());
            assert!(info.iter().all(|v| v.is_nan()));
            sim_cell_info(sim, 3, 3, info.as_mut_ptr());
            assert!(info.iter().all(|v| !v.is_nan()));
            sim_free(sim);
            landscape_free(land);
        }
    }
}
