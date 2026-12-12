// Thin wrapper over the simfire-wasm C ABI (crates/simfire-wasm/src/lib.rs).
// Every handle returned here must be freed exactly once.

export const MOISTURE = {
  "very dry": [0.03, 0.04, 0.05, 0.3, 0.6],
  dry: [0.06, 0.07, 0.08, 0.6, 0.9],
  moderate: [0.09, 0.1, 0.11, 0.9, 1.2],
  wet: [0.12, 0.13, 0.14, 1.2, 1.5],
};

export const TREATMENT = { handline: 1, wetline: 2, retardant: 3, dozer: 4 };

/** The C ABI this file speaks: `ABI_VERSION` in crates/simfire-wasm/src/lib.rs. */
export const ABI_VERSION = 3;

/**
 * A hex digest of some bytes (ArrayBuffer or view), for cache keys: SHA-256 where the page
 * has Web Crypto (https, localhost), else two FNV-1a 32-bit hashes with different seeds.
 */
export async function digest(data) {
  const bytes = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (globalThis.crypto?.subtle) {
    const h = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return [...h].map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  let a = 0x811c9dc5;
  let b = 0x01000193 ^ bytes.length;
  for (let i = 0; i < bytes.length; i++) {
    a = Math.imul(a ^ bytes[i], 0x01000193);
    b = Math.imul(b ^ bytes[i], 0x01000193) ^ (b >>> 13);
  }
  return `fnv-${(a >>> 0).toString(16)}-${(b >>> 0).toString(16)}-${bytes.length}`;
}

export async function loadEngine(url = "simfire.wasm") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status} (run tools/build_web.sh)`);
  const wasm = await response.arrayBuffer();
  const build = await digest(wasm); // keys caches of engine results (see app.js)
  const { instance } = await WebAssembly.instantiate(wasm, {});
  // A build from before the version export, or from another version, calls the engine
  // with the wrong arguments or expects other results: refuse it with the fix.
  const version = instance.exports.sim_abi_version?.() ?? "none";
  if (version !== ABI_VERSION) {
    throw new Error(
      `web/simfire.wasm is out of date: run tools/build_web.sh (its ABI is ${version}, this page needs ${ABI_VERSION})`,
    );
  }
  return new Engine(instance.exports, build);
}

export class Engine {
  constructor(exports, build = "") {
    this.x = exports;
    this.build = build;
  }

  // Views must be recreated after any call that may grow memory.
  bytes() {
    return new Uint8Array(this.x.memory.buffer);
  }

  /** Copy a typed array into wasm memory; returns [ptr, byteLength]. */
  copyIn(array) {
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    const ptr = this.x.alloc(bytes.length);
    this.bytes().set(bytes, ptr);
    return [ptr, bytes.length];
  }

  withBuffer(array, fn) {
    const [ptr, len] = this.copyIn(array);
    try {
      return fn(ptr);
    } finally {
      this.x.dealloc(ptr, len);
    }
  }

  proceduralLandscape(width, height, seed, relief = 600) {
    const handle = this.x.landscape_procedural(width, height, seed, relief);
    if (!handle) throw new Error(`invalid procedural landscape parameters (relief ${relief})`);
    return new Landscape(this, handle);
  }

  /** Build a landscape from a `simfire export-web` bundle (meta JSON + ArrayBuffer). */
  bundleLandscape(meta, buffer) {
    const n = meta.width * meta.height;
    const fuelBytes = Math.ceil(n / 4) * 4;
    const fuel = new Uint8Array(buffer, 0, n);
    const layer = (k) => new Float32Array(buffer, fuelBytes + k * n * 4, n);
    const ptrs = [fuel, ...[0, 1, 2, 3, 4].map(layer)].map((a) => this.copyIn(a));
    try {
      const handle = this.x.landscape_new(
        meta.width,
        meta.height,
        meta.cell_size,
        ...ptrs.map(([p]) => p),
      );
      if (!handle) throw new Error(`${meta.name}: invalid landscape layers`);
      return new Landscape(this, handle);
    } finally {
      for (const [p, len] of ptrs) this.x.dealloc(p, len);
    }
  }

  fuelLabel(number) {
    const cap = 96;
    const ptr = this.x.alloc(cap);
    try {
      const len = this.x.fuel_label(number, ptr, cap);
      return new TextDecoder().decode(this.bytes().slice(ptr, ptr + len));
    } finally {
      this.x.dealloc(ptr, cap);
    }
  }
}

export class Landscape {
  constructor(engine, handle) {
    this.engine = engine;
    this.handle = handle;
    const x = engine.x;
    this.width = x.landscape_width(handle);
    this.height = x.landscape_height(handle);
    this.cellSize = x.landscape_cell_size(handle);
  }

  /** Elevation in meters, row-major (a copy). */
  elevation() {
    const x = this.engine.x;
    const ptr = x.landscape_elevation(this.handle);
    return new Float32Array(x.memory.buffer, ptr, this.width * this.height).slice();
  }

  free() {
    this.engine.x.landscape_free(this.handle);
    this.handle = 0;
  }
}

/**
 * Weather: { windMph (or windMs, 20-ft wind), windFrom, moisture: [5], airTemp °C, foliar
 * fraction, rh %, cloud fraction, diurnal: null | { tMin, tMax, rhMin, rhMax }, rain mm/h }.
 * Packed as the f64 record the C ABI expects (make_weather in crates/simfire-wasm).
 */
function weatherRecord(w) {
  const d = w.diurnal;
  return new Float64Array([
    w.windMs ?? w.windMph * 0.44704,
    w.windFrom,
    ...w.moisture,
    w.airTemp,
    w.foliar,
    w.rh ?? 20,
    w.cloud ?? 0,
    d ? 1 : 0,
    d?.tMin ?? 0,
    d?.tMax ?? 0,
    d?.rhMin ?? 0,
    d?.rhMax ?? 0,
    w.rain ?? 0,
  ]);
}

export class Simulation {
  /**
   * Options: spotting, crownFire, acceleration, seed, and the fuel moisture model with
   * the clock that places the sun (latitude °N, dayOfYear, startHour local solar time).
   */
  constructor(
    engine,
    landscape,
    weather,
    {
      spotting = true,
      crownFire = true,
      acceleration = true,
      seed = 0,
      moistureModel = false,
      latitude = 37,
      dayOfYear = 196,
      startHour = 13,
    } = {},
  ) {
    this.engine = engine;
    this.landscape = landscape;
    this.handle = engine.withBuffer(weatherRecord(weather), (wp) =>
      engine.x.sim_new(
        landscape.handle,
        wp,
        spotting ? 1 : 0,
        crownFire ? 1 : 0,
        seed >>> 0,
        acceleration ? 0.115 : 0,
        moistureModel ? 1 : 0,
        latitude,
        dayOfYear,
        startHour,
      ),
    );
  }

  static fromHandle(engine, landscape, handle) {
    const s = Object.create(Simulation.prototype);
    Object.assign(s, { engine, landscape, handle });
    return s;
  }

  clone() {
    return Simulation.fromHandle(this.engine, this.landscape, this.engine.x.sim_clone(this.handle));
  }

  free() {
    this.engine.x.sim_free(this.handle);
    this.handle = 0;
  }

  setWeather(w) {
    const e = this.engine;
    e.withBuffer(weatherRecord(w), (wp) => e.x.sim_set_weather(this.handle, wp));
  }

  /** Change the weather at absolute simulation time `at` (minutes). */
  scheduleWeather(at, w) {
    const e = this.engine;
    const ok = e.withBuffer(weatherRecord(w), (wp) => e.x.sim_schedule_weather(this.handle, at, wp));
    if (!ok) throw new Error(`invalid weather change time ${at}`);
  }

  /**
   * Arrival time (minutes, Infinity if unburned) of every cell, row-major. A view into
   * wasm memory: use it before calling into the engine again.
   */
  arrival() {
    const x = this.engine.x;
    const n = this.landscape.width * this.landscape.height;
    return new Float64Array(x.memory.buffer, x.sim_arrival(this.handle), n);
  }

  /**
   * The fuel moisture model's state now, or null with the model off:
   * { time, updated, nextUpdate, rainStart (null if dry), dead: Float32Array of 3 values
   * per cell (1-h, 10-h, 100-h), row-major }. Resume it with resumeMoisture.
   */
  moistureState() {
    const e = this.engine;
    const cells = this.landscape.width * this.landscape.height;
    const clockBytes = 4 * 8;
    const deadBytes = 3 * cells * 4;
    const cp = e.x.alloc(clockBytes);
    const dp = e.x.alloc(deadBytes);
    try {
      if (!e.x.sim_moisture_state(this.handle, cp, dp, cells)) return null;
      const [time, updated, nextUpdate, rain] = new Float64Array(e.x.memory.buffer, cp, 4);
      const dead = new Float32Array(e.x.memory.buffer, dp, 3 * cells).slice();
      return { time, updated, nextUpdate, rainStart: Number.isNaN(rain) ? null : rain, dead };
    } finally {
      e.x.dealloc(cp, clockBytes);
      e.x.dealloc(dp, deadBytes);
    }
  }

  /**
   * Jump a simulation that hasn't started burning to a saved moisture state (as
   * moistureState returns, or a replay bundle's spinup section): weather scheduled up to
   * its time takes effect. Throws if the engine rejects it.
   */
  resumeMoisture({ time, updated, nextUpdate, rainStart, dead }) {
    const e = this.engine;
    const cells = this.landscape.width * this.landscape.height;
    if (dead.length !== 3 * cells) throw new Error(`moisture state has ${dead.length / 3} cells, the grid ${cells}`);
    const clock = new Float64Array([time, updated, nextUpdate, rainStart ?? NaN]);
    const ok = e.withBuffer(clock, (cp) => e.withBuffer(dead, (dp) => e.x.sim_resume_moisture(this.handle, cp, dp, cells)));
    if (!ok) throw new Error("the engine rejected the saved fuel moisture state");
  }

  ignite(x, y) {
    return this.engine.x.sim_ignite(this.handle, x, y) === 1;
  }

  advance(minutes) {
    if (!this.engine.x.sim_advance(this.handle, minutes)) {
      throw new Error(`advance needs a finite, non-negative step, got ${minutes}`);
    }
  }

  treat(cells, kind) {
    if (!cells.length) return;
    const xy = new Uint32Array(cells.length * 2);
    cells.forEach(([x, y], i) => {
      xy[2 * i] = x;
      xy[2 * i + 1] = y;
    });
    this.engine.withBuffer(xy, (p) =>
      this.engine.x.sim_apply_treatment(this.handle, p, cells.length, TREATMENT[kind]),
    );
  }

  get time() {
    return this.engine.x.sim_time(this.handle);
  }

  stats() {
    const x = this.engine.x;
    const h = this.handle;
    return {
      time: x.sim_time(h),
      areaHa: x.sim_burned_area_ha(h),
      spotFires: x.sim_spot_fires(h),
      torching: x.sim_crown_cells(h, 1),
      crowning: x.sim_crown_cells(h, 2),
      out: x.sim_is_extinguished(h) === 1,
    };
  }

  cellInfo(cx, cy) {
    const e = this.engine;
    const ptr = e.x.alloc(88);
    try {
      e.x.sim_cell_info(this.handle, cx, cy, ptr);
      const v = new Float64Array(e.x.memory.buffer, ptr, 11);
      const [fuel, elevation, slope, cover, cbh, arrival, flame, intensity, crown, treatment, m1] = v;
      return { fuel, elevation, slope, cover, cbh, arrival, flame, intensity, crown, treatment, m1 };
    } finally {
      e.x.dealloc(ptr, 88);
    }
  }
}

export class Renderer {
  constructor(engine, landscape) {
    this.engine = engine;
    this.landscape = landscape;
    this.handle = engine.x.renderer_new(landscape.handle);
    this.image = new ImageData(landscape.width, landscape.height);
  }

  /**
   * Choose the base layer: 0 fuel, 1 elevation, 2 slope, 3 canopy cover, 4 spread rate,
   * 5 1-h dead fuel moisture. Returns the [min, max] of its color ramp (0, 0 for fuel).
   * Spread rate and moisture change over time: call again to refresh.
   */
  setLayer(sim, layer) {
    const x = this.engine.x;
    const ptr = x.alloc(16);
    try {
      x.renderer_set_layer(this.handle, sim.handle, layer, ptr);
      return [...new Float64Array(x.memory.buffer, ptr, 2)];
    } finally {
      x.dealloc(ptr, 16);
    }
  }

  /**
   * Draw `sim`. With a `baseline` run at the same time, also tint the cells that burn in
   * only one of them; `this.diff` then holds { saved, extra } cell counts. With `at`
   * (minutes), draw the run as of that time: a past view from arrival times that
   * leaves the run alone (see renderer_draw_at).
   */
  draw(sim, emberMinutes = 45, baseline = null, contourMinutes = 0, at = null) {
    const x = this.engine.x;
    let ptr =
      at === null
        ? x.renderer_draw(this.handle, sim.handle, emberMinutes, contourMinutes)
        : x.renderer_draw_at(this.handle, sim.handle, at, emberMinutes, contourMinutes);
    this.diff = null;
    if (baseline) {
      const counts = x.alloc(8);
      try {
        ptr = x.renderer_compare(this.handle, sim.handle, baseline.handle, counts);
        const [saved, extra] = new Uint32Array(x.memory.buffer, counts, 2);
        this.diff = { saved, extra };
      } finally {
        x.dealloc(counts, 8);
      }
    }
    const n = this.landscape.width * this.landscape.height * 4;
    this.image.data.set(new Uint8ClampedArray(x.memory.buffer, ptr, n));
    return this.image;
  }

  free() {
    this.engine.x.renderer_free(this.handle);
    this.handle = 0;
  }
}
