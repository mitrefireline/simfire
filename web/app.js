// SimFire browser viewer: the Rust engine (WebAssembly) on a pan/zoom canvas.
import { digest, loadEngine, MOISTURE, Renderer, Simulation, TREATMENT } from "./engine.js";
import { Terrain3D } from "./terrain3d.js";

const $ = (id) => document.getElementById(id);
const canvas = $("map");
const ctx = canvas.getContext("2d");
const offscreen = document.createElement("canvas");
const offctx = offscreen.getContext("2d");

const PROCEDURAL = [
  { key: "proc:0", label: "Procedural hills (seed 0)", seed: 0, size: 384 },
  { key: "proc:7", label: "Procedural hills (seed 7)", seed: 7, size: 384 },
  { key: "proc:21", label: "Procedural mountains (seed 21)", seed: 21, size: 448, relief: 1100 },
];
const LINE_COLORS = {
  dozer: "#ffffff",
  handline: "#ffeca0",
  wetline: "#46a0ff",
  retardant: "#dc2878",
};
const CROWN = ["surface", "torching", "crowning"];
const TREATMENTS = ["none", "hand line", "wet line", "retardant", "dozer line"];

const state = {
  engine: null,
  land: null,
  meta: null,
  renderer: null,
  sim: null,
  snapshot: null,
  // The snapshot run without the actions taken since, kept at the same time and weather.
  baseline: null,
  playing: false,
  tool: "ignite",
  view: { scale: 1, ox: 0, oy: 0 },
  viewTouched: false, // the user panned or zoomed since the last fit
  stroke: null, // cells of the line being drawn
  pan: null,
  hover: null,
  dirty: true,
  // View-only changes (pan, zoom, resize, a stroke in progress) recompose the cached
  // raster instead of re-rendering it through the engine.
  viewDirty: true,
  weatherDirty: false,
  weatherAppliedAt: 0,
  fuelLabels: new Map(),
  startHour: null, // local solar time at t=0 when the fuel moisture model is on
  layerTime: -Infinity, // sim time the base layer was last refreshed
  view3d: false,
  terrain: null, // Terrain3D, created on first use
  replay: null, // historical replay data of the scenario (see loadReplay)
  gen: 0, // bumped on every reset, to cancel a fuel spin-up still running
  timeOffset: 0, // sim minutes before ignition (the replay spin-up), hidden from clocks
  ready: null, // resolves once the current reset has a sim (a replay spins up first)
  spinSim: null, // the replay's fuel spin-up in progress: drawn as the bare landscape
  spinFrames: 0, // frames drawn from it (checked by tools/web_smoke.py)
  // Where the replay's conditioned fuels came from: "bundle" (precomputed at export),
  // "cache" (IndexedDB, from an earlier spin-up in this browser), "memory" (this page) or
  // "spin-up" (just computed). Checked by tools/web_smoke.py.
  spinupSource: null,
  spinupMs: 0, // time from reset to the ignited replay
  // The run since reset, for its shareable link: the controls at reset and every action
  // since, with its sim time (see "run links" below).
  runStart: null,
  log: [],
  logAtSnapshot: 0,
  rebuilding: false, // the gen of a shared run being rebuilt, else false (see setRebuilding)
  lockedInputs: null, // [element, was disabled] while rebuilding
  scrubT: null, // time the map shows when scrubbed back (null: live)
  shownBurned: 0, // burned cells in the last frame drawn
  north: null, // true north, radians clockwise from screen up (null: no georeference)
  compass3dKey: "", // what the 3D compass shows (redrawn when it changes)
  compass3dAngle: 0, // its north, radians clockwise from screen up
};

// ---- controls ---------------------------------------------------------------------------

// Daily cycle used when "Daily cycle" is on: the sliders give the afternoon high and
// humidity low; nights are this much cooler and more humid.
const NIGHT_COOLING_C = 16;
const NIGHT_RH_RISE = 40;

function weather() {
  const temp = +$("temp").value;
  const rh = +$("rh").value;
  return {
    windMph: +$("wind").value,
    windFrom: +$("dir").value,
    moisture: MOISTURE[$("moisture").value],
    airTemp: temp,
    foliar: +$("foliar").value / 100,
    rh,
    diurnal: $("diurnal").checked
      ? { tMin: temp - NIGHT_COOLING_C, tMax: temp, rhMin: rh, rhMax: Math.min(95, rh + NIGHT_RH_RISE) }
      : null,
  };
}

function syncOutputs() {
  $("wind-out").value = `${$("wind").value} mph`;
  $("dir-out").value = `${$("dir").value}°`;
  $("temp-out").value = `${$("temp").value} °C`;
  $("rh-out").value = `${$("rh").value}%`;
  const cycle = $("diurnal").checked;
  $("temp-label").textContent = cycle ? "Afternoon high" : "Air temperature";
  $("rh-label").textContent = cycle ? "Afternoon humidity" : "Humidity";
  $("foliar-out").value = `${$("foliar").value}%`;
  drawCompass();
}

for (let h = 0; h < 24; h++) $("start-hour").add(new Option(`${String(h).padStart(2, "0")}:00`, h));
$("start-hour").value = 13;

const WEATHER_IDS = ["wind", "dir", "moisture", "temp", "rh", "diurnal", "foliar"];
for (const id of WEATHER_IDS) {
  $(id).addEventListener("input", () => {
    syncOutputs();
    state.weatherDirty = true;
  });
}

function setPlaying(on) {
  if (on) setLive();
  state.playing = on;
  $("play").textContent = on ? "Pause" : "Play";
}

$("play").onclick = () => setPlaying(!state.playing);
/**
 * Advance the run, and the baseline with it. In replay mode, stop at each observed
 * perimeter's time on the way to score it.
 */
function advance(minutes) {
  if (!state.sim) return;
  setLive();
  const r = replayActive() ? state.replay : null;
  let left = minutes;
  while (left > 1e-9) {
    const i = r ? nextPerimeter(r) : -1;
    const due = i >= 0 && r.times[i] - state.sim.time <= left;
    const step = due ? Math.max(0, r.times[i] - state.sim.time) : left;
    state.sim.advance(step);
    state.baseline?.advance(step);
    left -= step;
    if (due) scorePerimeter(i);
  }
  state.dirty = true;
}

function setWeather(w) {
  state.sim.setWeather(w);
  state.baseline?.setWeather(w);
  refreshLayer();
}

/** Apply the weather controls now, and log the change for the run link. */
function applyControlsWeather() {
  setWeather(weather());
  logAction(["w", state.sim.time, ...WEATHER_IDS.map(controlValue)]);
}

// Base layers: name and units for the legend; layers 4 and 5 change over time.
const LAYERS = [
  null,
  ["Elevation", (v) => `${v.toFixed(0)} m`],
  ["Slope", (v) => `${v.toFixed(0)}°`],
  ["Canopy cover", (v) => `${(v * 100).toFixed(0)}%`],
  ["Spread rate (log)", (v) => `${v.toFixed(v < 10 ? 1 : 0)} m/min`],
  ["1-h fuel moisture", (v) => `${v.toFixed(0)}%`],
];
const DYNAMIC_LAYER_MINUTES = 30;

function refreshLayer() {
  const sim = state.sim ?? state.spinSim;
  if (!sim || !state.renderer) return;
  const layer = +$("layer").value;
  const [lo, hi] = state.renderer.setLayer(sim, layer);
  state.layerTime = sim.time;
  $("ramp").hidden = !LAYERS[layer];
  if (LAYERS[layer]) {
    const [title, fmt] = LAYERS[layer];
    $("ramp-title").textContent = title;
    $("ramp-lo").textContent = fmt(lo);
    $("ramp-hi").textContent = fmt(hi);
  }
  state.dirty = true;
}
$("layer").onchange = refreshLayer;
$("contours").onchange = () => (state.dirty = true);

$("step").onclick = () => advance(60);
$("reset").onclick = () => resetSimulation();
$("snapshot").onclick = () => {
  if (!state.sim) return;
  state.snapshot?.free();
  state.snapshot = state.sim.clone();
  state.baseline?.free();
  state.baseline = state.sim.clone();
  state.logAtSnapshot = state.log.length;
  $("restore").disabled = false;
  $("compare").disabled = false;
  state.dirty = true;
};
$("restore").onclick = () => {
  if (!state.snapshot) return;
  state.sim.free();
  state.sim = state.snapshot.clone();
  state.baseline?.free();
  state.baseline = state.snapshot.clone();
  state.log.length = state.logAtSnapshot;
  setLive();
  if (state.replay) {
    // Forget scores from after the snapshot, and any run to a perimeter.
    state.replay.target = null;
    $("busy").hidden = true;
    for (const i of [...state.replay.scores.keys()]) {
      if (state.replay.times[i] > state.sim.time + 1e-6) state.replay.scores.delete(i);
    }
  }
  if (!replayActive()) state.weatherDirty = true; // the moment under the current controls
  refreshLayer();
};
$("compare").onchange = () => (state.dirty = true);

function selectTool(tool) {
  if (state.view3d && tool !== "ignite") return; // lines are drawn in 2D
  state.tool = tool;
  for (const b of document.querySelectorAll(".tools button")) {
    b.classList.toggle("active", b.dataset.tool === tool);
  }
}
for (const b of document.querySelectorAll(".tools button")) {
  b.onclick = () => selectTool(b.dataset.tool);
}

// ---- about -----------------------------------------------------------------------------
// Credits, data sources and limitations: static HTML in index.html (#about).

for (const id of ["about-open", "about-footer"]) {
  $(id).addEventListener("click", () => $("about").showModal());
}

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select") || $("about").open) return;
  const tools = ["ignite", "dozer", "handline", "wetline", "retardant"];
  if (e.key === " ") {
    e.preventDefault();
    if (!rebuildingNotice()) setPlaying(!state.playing);
  } else if (e.key >= "1" && e.key <= "5") selectTool(tools[+e.key - 1]);
  else if (e.key === "r") $("reset").click();
  else if (e.key === "s") $("snapshot").click();
  else if (e.key === "b") $("restore").click();
  else if (e.key === "t") $("view3d").click();
  else if ((e.key === "0" || e.key === "Home") && state.view3d) $("reset-view").click();
  else if (e.key === "n" && replayActive()) $("replay-next").click();
  else if (e.key === "c" && !$("compare").disabled) {
    $("compare").checked = !$("compare").checked;
    state.dirty = true;
  }
});

// ---- compass ----------------------------------------------------------------------------

const compass = $("compass");
function drawCompass() {
  const c = compass.getContext("2d");
  const { width: w, height: h } = compass;
  const r = w / 2 - 14;
  c.clearRect(0, 0, w, h);
  c.save();
  c.translate(w / 2, h / 2);
  c.strokeStyle = "#3a3e44";
  c.lineWidth = 1.5;
  c.beginPath();
  c.arc(0, 0, r, 0, 2 * Math.PI);
  c.stroke();
  c.fillStyle = "#8f8c86";
  c.font = "11px system-ui";
  c.textAlign = "center";
  c.textBaseline = "middle";
  ["N", "E", "S", "W"].forEach((t, i) => {
    const a = (i * Math.PI) / 2;
    c.fillText(t, Math.sin(a) * (r + 9), -Math.cos(a) * (r + 9));
  });
  // Arrow from the upwind edge through the center, pointing downwind.
  const from = (+$("dir").value * Math.PI) / 180;
  const k = Math.min(1, +$("wind").value / 30);
  const [ux, uy] = [Math.sin(from), -Math.cos(from)];
  c.strokeStyle = c.fillStyle = "#ff8c1e";
  c.lineWidth = 2 + 2 * k;
  c.beginPath();
  c.moveTo(ux * r * 0.85, uy * r * 0.85);
  c.lineTo(-ux * r * 0.6, -uy * r * 0.6);
  c.stroke();
  const [tx, ty] = [-ux * r * 0.85, -uy * r * 0.85];
  c.beginPath();
  c.moveTo(tx, ty);
  c.lineTo(tx + ux * 12 - uy * 7, ty + uy * 12 + ux * 7);
  c.lineTo(tx + ux * 12 + uy * 7, ty + uy * 12 - ux * 7);
  c.fill();
  c.restore();
}

function compassPick(e) {
  if (replayActive() || rebuildingNotice()) return;
  const rect = compass.getBoundingClientRect();
  const x = e.clientX - rect.left - rect.width / 2;
  const y = e.clientY - rect.top - rect.height / 2;
  const deg = Math.round(((Math.atan2(x, -y) * 180) / Math.PI + 360) % 360);
  $("dir").value = deg;
  $("dir").dispatchEvent(new Event("input"));
}
compass.addEventListener("pointerdown", (e) => {
  compass.setPointerCapture(e.pointerId);
  compassPick(e);
});
compass.addEventListener("pointermove", (e) => {
  if (compass.hasPointerCapture(e.pointerId)) compassPick(e);
});

// ---- scenarios --------------------------------------------------------------------------

// Bundle sources: local exports (`simfire export-web`, untracked) and the checked-in gallery
// (`tools/build_gallery.py`), whose files are gzip-compressed. Keys are `<source>:<name>`.
const SOURCES = {
  bundle: { dir: "scenarios", gz: false },
  gallery: { dir: "gallery", gz: true },
};

/** The source and bundle name of a scenario key, or null for a procedural one. */
function bundleOf(key) {
  const i = key.indexOf(":");
  const source = Object.hasOwn(SOURCES, key.slice(0, i)) ? SOURCES[key.slice(0, i)] : null;
  return source ? { ...source, name: key.slice(i + 1) } : null;
}

async function listBundles(dir) {
  try {
    const r = await fetch(`${dir}/index.json`);
    return r.ok ? await r.json() : [];
  } catch {
    return []; // none here
  }
}

async function scenarioOptions() {
  const select = $("scenario");
  const group = (label) => select.appendChild(Object.assign(document.createElement("optgroup"), { label }));
  const [gallery, local] = await Promise.all([listBundles("gallery"), listBundles("scenarios")]);
  if (local.length) {
    const g = group("Exported (web/scenarios)");
    for (const s of local) {
      const text = `${s.name} (${s.width}×${s.height})${s.replay ? ", historical replay" : ""}`;
      g.appendChild(new Option(text, `bundle:${s.name}`));
    }
  }
  if (gallery.length) {
    const g = group("Gallery");
    for (const s of gallery) {
      const o = new Option(`${s.label} (${s.width}×${s.height})`, `gallery:${s.name}`);
      o.title = s.about ?? "";
      g.appendChild(o);
    }
  }
  const g = group("Procedural");
  for (const p of PROCEDURAL) g.appendChild(new Option(p.label, p.key));
  select.onchange = () => {
    // Keep the address shareable without a hashchange: #<export name>, #gallery:<name>
    // (a gallery bundle may share a local export's name) or #proc:<seed>.
    const key = select.value;
    history.replaceState(null, "", `#${key.startsWith("bundle:") ? encodeURIComponent(key.slice(7)) : key}`);
    openScenario(key);
  };
}

// A gallery file is at most 600² cells; anything inflating past this is not one.
const MAX_GALLERY_FILE_BYTES = 64 * 1024 * 1024;

/**
 * The bytes of a bundle file. Gallery files are `<file>.gz`: a server that sends them with
 * `Content-Encoding: gzip` hands over plain bytes, one that doesn't (python -m http.server)
 * the gzip stream, which is inflated here (gzip magic 1f 8b).
 */
async function bundleBytes(source, file) {
  const url = `${source.dir}/${encodeURIComponent(file)}${source.gz ? ".gz" : ""}`;
  const bytes = new Uint8Array(await (await fetchOk(url)).arrayBuffer());
  if (!source.gz || bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes.buffer;
  if (typeof DecompressionStream === "undefined") {
    throw new Error("this browser can't open gallery bundles (no DecompressionStream); export the scenario instead");
  }
  return (await inflateCapped(bytes, MAX_GALLERY_FILE_BYTES, "gzip")).buffer;
}

function openScenario(key) {
  return loadScenario(key).then(
    () => ($("error").hidden = true),
    (err) => showError(`Failed to load scenario: ${err.message}`),
  );
}

/**
 * The scenario option a URL fragment names, or null: a bundle name (a local export first,
 * then the gallery), a key (`gallery:<name>`, `proc:<seed>`).
 */
function scenarioForHash(name) {
  const options = [...$("scenario").options].map((o) => o.value);
  return [`bundle:${name}`, `gallery:${name}`, name].find((k) => options.includes(k)) ?? null;
}

/**
 * Open what the URL fragment names: `#run=...` (a shared run) or a scenario. Returns
 * false if it names neither. Read at start and on every hashchange.
 */
async function openHash() {
  const hash = location.hash.slice(1);
  if (hash.startsWith("run=")) {
    try {
      await applyRun(await decodeRun(hash.slice(4)));
    } catch (err) {
      setPlaying(false);
      showError(`Could not open the shared run: ${err.message}`);
      // Opened at start: nothing is loaded yet, so load the selected scenario to stay usable.
      if (!state.land) {
        await loadScenario($("scenario").value).catch((e) => showError(`Failed to load scenario: ${e.message}`));
      }
    }
    return true;
  }
  const key = hash && scenarioForHash(decodeURIComponent(hash));
  if (!key) return false;
  $("scenario").value = key;
  await openScenario(key);
  return true;
}
window.addEventListener("hashchange", () => openHash());

/** Fetch that rejects on an HTTP error instead of handing a 404 page to the parser. */
async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
}

async function loadScenario(key) {
  setPlaying(false);
  // A newer call (the user picked another scenario while this one was fetching) bumps gen;
  // this call then drops what it built instead of mixing two scenarios.
  const gen = ++state.gen;
  for (const k of ["sim", "snapshot", "baseline", "renderer", "land"]) {
    state[k]?.free();
    state[k] = null;
  }
  state.replay = null;
  state.spinSim = null; // the spin-up loop frees it when it sees the new gen
  state.hover = null;
  $("busy").hidden = true;
  $("restore").disabled = true;
  const engine = state.engine;
  let meta;
  let land;
  let replay = null;
  const source = bundleOf(key);
  if (source) {
    // Names come from index.json and the URL hash: bundleBytes encodes them so a name
    // can't change the path.
    const text = new TextDecoder().decode(await bundleBytes(source, `${source.name}.json`));
    const m = JSON.parse(text);
    const buffer = await bundleBytes(source, `${source.name}.bin`);
    if (gen !== state.gen) return;
    meta = m;
    land = engine.bundleLandscape(meta, buffer);
    if (meta.replay) {
      try {
        replay = await fetchReplay(meta, source);
        // Without a precomputed spin-up, the one the viewer runs is cached under a key
        // of everything it depends on: the bundle and the engine build.
        if (!replay.spinState) replay.cacheKey = await spinupCacheKey(meta, text, buffer);
      } catch (err) {
        flash(`Replay data not loaded: ${err.message}`);
      }
      if (gen !== state.gen) {
        land.free();
        return;
      }
    }
  } else {
    const p = PROCEDURAL.find((s) => s.key === key);
    meta = { name: p.label, corners: null, ignition: null };
    land = engine.proceduralLandscape(p.size, p.size, p.seed, p.relief ?? 600);
  }
  state.meta = meta;
  state.land = land;
  state.replay = replay;
  state.renderer = new Renderer(engine, state.land);
  offscreen.width = state.land.width;
  offscreen.height = state.land.height;
  state.north = trueNorth(meta, state.land);
  $("geojson").disabled = !meta.corners;
  $("replay-panel").hidden = !state.replay;
  if (state.replay) describeReplay();
  weatherCredit(meta.replay);
  // Gallery bundles say where they are and which data they use.
  $("scenario-about").textContent = meta.about ?? "";
  $("scenario-about").hidden = !meta.about;
  resetSimulation();
  fitView();
}

/** Latitude of a georeferenced scenario's center, else central California. */
function scenarioLatitude() {
  const c = state.meta?.corners;
  return c ? c.reduce((sum, p) => sum + p[1], 0) / c.length : 37;
}

function resetSimulation() {
  if (!state.land || !state.renderer) return; // a scenario is still loading
  state.gen++;
  $("busy").hidden = true; // any spin-up, run to a perimeter or rebuild is cancelled
  state.spinSim = null;
  setRebuilding(false);
  state.runStart = Object.fromEntries(RUN_CONTROLS.map((id) => [id, controlValue(id)]));
  state.log = [];
  state.logAtSnapshot = 0;
  setLive();
  state.sim?.free();
  state.sim = null;
  state.snapshot?.free();
  state.snapshot = null;
  state.baseline?.free();
  state.baseline = null;
  $("restore").disabled = true;
  $("compare").disabled = true;
  const replay = replayActive();
  for (const id of WEATHER_CONTROLS) $(id).disabled = replay;
  $("legend-replay").hidden = !replay;
  $("stat-date-wrap").hidden = !replay;
  $("stat-time-label").textContent = replay ? "since ignition" : "elapsed";
  if (replay) {
    state.ready = startReplay().catch((err) => showError(`Replay failed: ${err.message}`));
    return;
  }
  state.ready = Promise.resolve();
  state.timeOffset = 0;
  state.sim = new Simulation(state.engine, state.land, weather(), {
    spotting: $("spotting").checked,
    crownFire: $("crown").checked,
    acceleration: $("accel").checked,
    seed: +$("seed").value,
    moistureModel: $("moisture-model").checked,
    latitude: scenarioLatitude(),
    dayOfYear: +$("month").value,
    startHour: +$("start-hour").value,
  });
  state.startHour = $("moisture-model").checked ? +$("start-hour").value : null;
  const ig = state.meta.ignition;
  if (ig) state.sim.ignite(ig[0], ig[1]);
  refreshLayer();
  setPlaying(false);
  state.dirty = true;
}

// ---- view -------------------------------------------------------------------------------

function resize() {
  const dpr = window.devicePixelRatio || 1;
  const { clientWidth: w, clientHeight: h } = canvas;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  state.viewDirty = true;
}
// Refit whenever the canvas changes size until the user pans or zooms. The canvas starts at
// the HTML default of 300x150, so a scenario that loads before the first layout would
// otherwise stay fitted to that (a tiny map on a cold load).
new ResizeObserver(() => {
  resize();
  if (state.land && !state.viewTouched) fitView();
}).observe(canvas);

function fitView() {
  const { width: cw, height: ch } = canvas;
  const { width: w, height: h } = state.land;
  const scale = Math.min(cw / w, ch / h) * 0.96;
  state.view = { scale, ox: (cw - w * scale) / 2, oy: (ch - h * scale) / 2 };
  state.viewTouched = false;
  state.viewDirty = true;
}

function toCell(e) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const { scale, ox, oy } = state.view;
  return [
    ((e.clientX - rect.left) * dpr - ox) / scale,
    ((e.clientY - rect.top) * dpr - oy) / scale,
  ];
}

function clampCell([x, y]) {
  return [
    Math.min(state.land.width - 1, Math.max(0, x)),
    Math.min(state.land.height - 1, Math.max(0, y)),
  ];
}

function inside([x, y]) {
  return x >= 0 && y >= 0 && x < state.land.width && y < state.land.height;
}

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const [px, py] = [(e.clientX - rect.left) * dpr, (e.clientY - rect.top) * dpr];
  const v = state.view;
  state.viewTouched = true;
  // Normalize line/page deltas to pixels; trackpad pinch arrives as ctrl+wheel with
  // small deltas, so it gets a steeper rate.
  const dy = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? canvas.clientHeight : 1);
  const k = Math.exp(-dy * (e.ctrlKey ? 0.01 : 0.003));
  const scale = Math.min(64, Math.max(0.2, v.scale * k));
  v.ox = px - ((px - v.ox) * scale) / v.scale;
  v.oy = py - ((py - v.oy) * scale) / v.scale;
  v.scale = scale;
  state.viewDirty = true;
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  if (e.button === 2 || e.button === 1 || e.shiftKey) {
    state.pan = { x: e.clientX, y: e.clientY, ox: state.view.ox, oy: state.view.oy };
    return;
  }
  if (rebuildingNotice()) return;
  const cell = toCell(e).map(Math.floor);
  if (state.tool !== "ignite") {
    // Lines may start just off the map; clamp so the stroke still begins at the edge.
    state.stroke = [clampCell(cell)];
    return;
  }
  if (inside(cell)) igniteAt(cell);
});

function igniteAt(cell) {
  if (!state.sim) return;
  setLive();
  if (state.sim.ignite(cell[0], cell[1])) {
    logAction(["i", state.sim.time, cell[0], cell[1]]);
    state.dirty = true;
  } else flash(`Can't ignite here: ${fuelLabel(state.sim.cellInfo(...cell).fuel)}`);
}

/** Treat the cells along a drawn polyline (grid points) with `tool`, and log it. */
function applyLine(points, tool) {
  points = points.map(clampCell); // drawn strokes are clamped already, links validated
  setLive();
  state.sim.treat(rasterize(points, tool === "retardant" ? 1 : 0), tool);
  logAction(["l", state.sim.time, tool, ...deltas(points)]);
  state.dirty = true;
}

canvas.addEventListener("pointermove", (e) => {
  if (state.pan) {
    const dpr = window.devicePixelRatio || 1;
    state.view.ox = state.pan.ox + (e.clientX - state.pan.x) * dpr;
    state.view.oy = state.pan.oy + (e.clientY - state.pan.y) * dpr;
    state.viewTouched = true;
    state.viewDirty = true;
    return;
  }
  const cell = toCell(e).map(Math.floor);
  if (state.stroke) {
    const last = state.stroke.at(-1);
    const c = clampCell(cell);
    if (c[0] !== last[0] || c[1] !== last[1]) state.stroke.push(c);
    state.viewDirty = true;
  }
  state.hover = inside(cell) ? cell : null;
  updateHover();
});

canvas.addEventListener("pointerleave", () => {
  state.hover = null;
  updateHover();
});

canvas.addEventListener("pointerup", () => {
  state.pan = null;
  if (!state.stroke) return;
  if (!state.sim) {
    state.stroke = null;
    return;
  }
  applyLine(state.stroke, state.tool);
  state.stroke = null;
});

/** Cells along a polyline (Bresenham), optionally thickened by `radius` cells. */
function rasterize(points, radius) {
  const seen = new Set();
  const out = [];
  const add = (x, y) => {
    for (let dy = -radius; dy <= radius; dy++) {
      for (let dx = -radius; dx <= radius; dx++) {
        const [cx, cy] = [x + dx, y + dy];
        if (!inside([cx, cy])) continue;
        const k = cy * state.land.width + cx;
        if (!seen.has(k)) {
          seen.add(k);
          out.push([cx, cy]);
        }
      }
    }
  };
  // Integer cells on the grid, so the walk below reaches each end point: a fractional or
  // non-numeric point would otherwise step past it forever.
  const cell = (p) => clampCell(p.map((v) => (Number.isFinite(v) ? Math.trunc(v) : 0)));
  let [x0, y0] = cell(points[0]);
  add(x0, y0);
  for (const point of points.slice(1)) {
    const [x1, y1] = cell(point);
    const [dx, dy] = [Math.abs(x1 - x0), -Math.abs(y1 - y0)];
    const [sx, sy] = [x0 < x1 ? 1 : -1, y0 < y1 ? 1 : -1];
    let err = dx + dy;
    // Each pass moves at least one axis a cell closer: max(|dx|, |dy|) passes reach the end.
    for (let left = Math.max(dx, -dy) + 1; left > 0 && (x0 !== x1 || y0 !== y1); left--) {
      const e2 = 2 * err;
      const stepX = e2 >= dy;
      const stepY = e2 <= dx;
      if (stepX) {
        err += dy;
        x0 += sx;
      }
      // Split diagonal steps in two so lines are 4-connected: fire can't slip through.
      if (stepX && stepY) add(x0, y0);
      if (stepY) {
        err += dx;
        y0 += sy;
      }
      add(x0, y0);
    }
  }
  return out;
}

// ---- 3D view (web/terrain3d.js) ---------------------------------------------------------

const HINT_2D = $("tools-hint").textContent;
const HINT_3D = "Drag to orbit, right-drag or shift-drag to pan, scroll to zoom. Click to ignite; lines are drawn in 2D (t).";

function set3D(on) {
  if (on && !state.terrain) {
    try {
      state.terrain = new Terrain3D($("map3d"), {
        onClick: (cell) => rebuildingNotice() || igniteAt(cell),
        onHover: (cell) => {
          state.hover = cell;
          updateHover();
        },
      });
      state.terrain.setExaggeration(+$("exag").value);
    } catch (err) {
      $("view3d").checked = false;
      flash(`3D unavailable: ${err.message}`);
      return;
    }
  }
  state.view3d = on;
  if (on) selectTool("ignite");
  for (const b of document.querySelectorAll(".tools button")) b.disabled = on && b.dataset.tool !== "ignite";
  $("map3d").hidden = !on;
  $("exag-row").hidden = !on;
  $("info3d").hidden = !on;
  state.compass3dKey = "";
  $("tools-hint").textContent = on ? HINT_3D : HINT_2D;
  state.hover = null;
  updateHover();
  updateMapInfo();
  state.dirty = true; // upload the current frame, or recompose the 2D view
}
$("reset-view").onclick = () => {
  state.terrain?.resetCamera();
  $("reset-view").blur();
};

/**
 * Turn the 3D compass with the camera: true north (from the bundle's corners, as the 2D
 * arrow) or grid north on a landscape without a georeference.
 */
function updateCompass3d() {
  const grid = state.north === null;
  const angle = state.terrain.gridNorth() + (grid ? 0 : state.north);
  const key = `${angle}|${grid}`;
  if (key === state.compass3dKey) return;
  state.compass3dKey = key;
  state.compass3dAngle = angle; // checked by tools/web_smoke.py
  $("compass3d-arrow").style.transform = `rotate(${angle}rad)`;
  $("compass3d-label").textContent = grid ? "grid N" : "N";
  $("compass3d").title = grid ? "Grid north: this landscape has no georeference" : "True north";
}

$("view3d").onchange = () => {
  set3D($("view3d").checked);
  $("view3d").blur(); // keep the keyboard shortcuts live
};
$("exag").oninput = () => {
  $("exag-out").value = `${(+$("exag").value).toFixed(1)}×`;
  state.terrain?.setExaggeration(+$("exag").value);
};

// ---- hover readout ----------------------------------------------------------------------

function fuelLabel(n) {
  if (!state.fuelLabels.has(n)) state.fuelLabels.set(n, state.engine.fuelLabel(n));
  return state.fuelLabels.get(n);
}

function clock(minutes) {
  const m = Math.floor(minutes);
  return `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}`;
}

function lonLat(x, y) {
  const c = state.meta.corners;
  if (!c) return null;
  const [u, v] = [(x + 0.5) / state.land.width, (y + 0.5) / state.land.height];
  const lerp = (a, b, t) => a + (b - a) * t;
  const top = [lerp(c[0][0], c[1][0], u), lerp(c[0][1], c[1][1], u)];
  const bottom = [lerp(c[3][0], c[2][0], u), lerp(c[3][1], c[2][1], u)];
  return [lerp(top[0], bottom[0], v), lerp(top[1], bottom[1], v)];
}

function updateHover() {
  const el = $("hover");
  if (!state.hover || !state.sim) {
    el.hidden = true;
    return;
  }
  const [x, y] = state.hover;
  const c = state.sim.cellInfo(x, y);
  const rows = [
    ["Fuel", fuelLabel(c.fuel)],
    ["Elevation", `${c.elevation.toFixed(0)} m`],
    ["Slope", `${c.slope.toFixed(0)}°`],
  ];
  if (c.cover > 0) rows.push(["Canopy", `${(c.cover * 100).toFixed(0)}%, base ${c.cbh.toFixed(1)} m`]);
  if (Number.isFinite(c.arrival)) {
    rows.push(
      ["Burned at", clock(c.arrival - state.timeOffset)],
      ["Flame length", `${c.flame.toFixed(1)} m`],
      ["Intensity", `${(c.intensity / 1000).toFixed(1)} MW/m`],
      ["Fire type", CROWN[c.crown]],
    );
  }
  if (c.treatment > 0) rows.push(["Treatment", TREATMENTS[c.treatment]]);
  const p = replayActive() ? currentPerimeter() : -1;
  if (p >= 0) {
    const inside = state.replay.masks[p][y * state.land.width + x] === 1;
    rows.push(["Observed", inside ? "inside the perimeter" : "outside the perimeter"]);
  }
  if (state.startHour !== null && (c.fuel < 91 || c.fuel > 99)) rows.push(["1-h moisture", `${(c.m1 * 100).toFixed(1)}%`]);
  const ll = lonLat(x, y);
  rows.push(["Cell", ll ? `${ll[1].toFixed(4)}, ${ll[0].toFixed(4)}` : `${x}, ${y}`]);
  const dl = document.createElement("dl");
  for (const [k, v] of rows) {
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = k;
    dd.textContent = v;
    dl.append(dt, dd);
  }
  el.replaceChildren(dl);
  el.hidden = false;
}

let flashTimer = 0;
function flash(text) {
  const el = $("hover");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(updateHover, 1500);
}

// ---- historical replay ------------------------------------------------------------------
//
// A scenario exported with `simfire export-web --replay` carries a `replay` block (see
// python/simfire/replay.py, web_block): the observed perimeters (rings in cell coordinates
// plus rasterized masks in <name>.replay.bin), the hourly weather schedule, the ignition
// cell and time, the clock and moisture settings of `simfire replay`, and (format 2) the
// dead fuel moisture at ignition in <name>.spinup.bin. Replay mode starts from those fuels
// (or conditions them on the weather before ignition itself, see startReplay), ignites,
// and scores the simulated burned area against each perimeter when the simulation reaches
// its time.

const WEATHER_CONTROLS = ["wind", "dir", "moisture", "temp", "rh", "diurnal", "foliar", "moisture-model", "start-hour", "month"];
const OBSERVED_RGB = [40, 220, 255];
const MISS_RGB = [47, 127, 208];
const FALSE_RGB = [192, 112, 255];
const JUMP_CHUNK_MINUTES = 120; // per frame, when running to a perimeter
const SPINUP_CHUNK_MINUTES = 360; // per frame, while conditioning fuels

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** "Jun 16 18:53" (UTC). */
function utc(ms) {
  const d = new Date(ms);
  const two = (v) => String(v).padStart(2, "0");
  return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()} ${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`;
}

function replayActive() {
  return !!state.replay && $("replay-mode").checked;
}

// simfire-replay/2 adds the fuel moisture at ignition (`spinup`), so no spin-up runs here.
const REPLAY_FORMATS = ["simfire-replay/1", "simfire-replay/2"];

async function fetchReplay(meta, source) {
  const block = meta.replay;
  if (!REPLAY_FORMATS.includes(block.format)) throw new Error(`unknown format ${block.format}`);
  const masks = await bundleBytes(source, block.masks.file);
  const replay = loadReplay(block, masks, meta.width, meta.height);
  const spin = block.spinup;
  if (spin?.file) {
    const cells = meta.width * meta.height;
    if (spin.cells !== cells) throw new Error(`${spin.file} doesn't match the grid`);
    if (Math.abs(spin.time - replay.ignMin) > 1e-6) throw new Error(`${spin.file} isn't at ignition`);
    const dead = decodeSpinup(spin, await bundleBytes(source, spin.file), cells);
    replay.spinState = {
      time: spin.time,
      updated: spin.updated,
      nextUpdate: spin.next_update,
      rainStart: spin.rain_start,
      dead,
    };
    replay.spinFrom = "bundle";
  }
  return replay;
}

/**
 * The dead fuel moisture at ignition, 3 float32 per cell (1-h, 10-h, 100-h), from a
 * `spinup.bin` in either encoding (simfire.replay.encode_spinup): "float32-le", or
 * "float32-palette" (the gallery's): `palette` distinct triples stored one class at a time
 * as differenced uint32 bit patterns in 4 byte planes, then each cell's index in 4 byte
 * planes. Both decode bit for bit.
 */
function decodeSpinup(spin, buffer, cells) {
  const bytes = new Uint8Array(buffer);
  const dead = new Float32Array(3 * cells);
  if (spin.encoding === "float32-le") {
    if (bytes.length !== 12 * cells) throw new Error(`${spin.file} doesn't match the grid`);
    const view = new DataView(buffer);
    for (let k = 0; k < dead.length; k++) dead[k] = view.getFloat32(4 * k, true);
    return dead;
  }
  if (spin.encoding !== "float32-palette") throw new Error(`${spin.file}: unknown encoding ${spin.encoding}`);
  const n = spin.palette;
  if (!(n > 0) || bytes.length !== 12 * n + 4 * cells) {
    throw new Error(`${spin.file} doesn't match the grid`);
  }
  // Value i of `len` uint32 values stored as 4 byte planes from offset `at`.
  const u32 = (at, len, i) =>
    (bytes[at + i] |
      (bytes[at + len + i] << 8) |
      (bytes[at + 2 * len + i] << 16) |
      (bytes[at + 3 * len + i] << 24)) >>>
    0;
  // The palette's bit patterns, class-major; a Float32Array over the same buffer reads
  // them as floats (both views use the platform's byte order).
  const bits = new Uint32Array(3 * n);
  const palette = new Float32Array(bits.buffer);
  for (let c = 0; c < 3; c++) {
    let v = 0;
    for (let i = 0; i < n; i++) bits[c * n + i] = v = (v + u32(4 * n * c, n, i)) >>> 0;
  }
  for (let k = 0; k < cells; k++) {
    const j = u32(12 * n, cells, k);
    if (j >= n) throw new Error(`${spin.file}: index outside the palette`);
    for (let c = 0; c < 3; c++) dead[3 * k + c] = palette[c * n + j];
  }
  return dead;
}

// ---- spin-up cache (IndexedDB) ----------------------------------------------------------
//
// A bundle without a precomputed spin-up (simfire-replay/1) conditions its fuels here,
// once per bundle per browser: the result (the moisture state only; it doesn't depend on
// the fire options) is stored under the bundle's name, with a key of everything it
// depends on, replacing the bundle's older entry.

const SPINUP_DB = "simfire-viewer";
const SPINUP_STORE = "spinup";
// Bump when the JS that turns a bundle into engine weather (replayWeather, the spin-up
// sim's options) changes, so cached states from the old code are not reused.
const SPINUP_CACHE_VERSION = 1;

async function spinupCacheKey(meta, text, buffer) {
  const [json, bin] = await Promise.all([digest(new TextEncoder().encode(text)), digest(buffer)]);
  return `v${SPINUP_CACHE_VERSION}|${meta.name}|${meta.replay.config.spinup_hours}h|${json}|${bin}|${state.engine.build}`;
}

function spinupDb() {
  return new Promise((resolve, reject) => {
    if (!globalThis.indexedDB) return reject(new Error("no IndexedDB"));
    const req = indexedDB.open(SPINUP_DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(SPINUP_STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

/** The cached moisture state for `key`, or null (missing, stale or no IndexedDB). */
async function loadCachedSpinup(name, key) {
  try {
    const db = await spinupDb();
    const rec = await new Promise((resolve, reject) => {
      const req = db.transaction(SPINUP_STORE).objectStore(SPINUP_STORE).get(name);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return rec?.key === key && rec.state?.dead instanceof Float32Array ? rec.state : null;
  } catch (err) {
    console.warn(`spin-up cache not read: ${err?.message ?? err}`);
    return null;
  }
}

/** Store a spin-up under the bundle's name, replacing an older one. */
async function saveCachedSpinup(name, key, spin) {
  try {
    const db = await spinupDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(SPINUP_STORE, "readwrite");
      tx.objectStore(SPINUP_STORE).put({ key, state: spin }, name);
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch (err) {
    console.warn(`spin-up cache not written: ${err?.message ?? err}`);
  }
}

/** Unpack the perimeter masks (one bit per cell, LSB first) and build outline paths. */
function loadReplay(block, buffer, width, height) {
  const n = width * height;
  const stride = block.masks.bytes_per_perimeter;
  if (stride < Math.ceil(n / 8) || buffer.byteLength < stride * block.perimeters.length) {
    throw new Error("perimeter masks don't match the grid");
  }
  const bytes = new Uint8Array(buffer);
  const masks = block.perimeters.map((_, i) => {
    const m = new Uint8Array(n);
    const base = i * stride;
    for (let k = 0; k < n; k++) m[k] = (bytes[base + (k >> 3)] >> (k & 7)) & 1;
    return m;
  });
  const paths = block.perimeters.map((p) => {
    const path = new Path2D();
    for (const ring of p.rings) {
      ring.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
      path.closePath();
    }
    return path;
  });
  const reference = new Map(block.reference.map((o) => [Date.parse(o.time), o]));
  return {
    block,
    masks,
    paths,
    edges: [],
    times: block.perimeters.map((p) => p.minutes),
    reference: block.perimeters.map((p) => reference.get(Date.parse(p.time)) ?? null),
    start: Date.parse(block.sim_start),
    ignMin: block.ignition_minutes,
    scores: new Map(), // perimeter index -> { dice, simHa, obsHa }
    live: null, // overlap with the current perimeter, now
    // Moisture state at ignition (see Simulation.moistureState): from the bundle, the
    // IndexedDB cache, or the first spin-up in this page. Independent of the fire options.
    spinState: null,
    spinFrom: null, // where spinState came from (see state.spinupSource)
    cacheKey: null, // IndexedDB key of a spin-up computed here (see spinupCacheKey)
    target: null, // sim minutes to run to (a perimeter's time)
    pendingTarget: null,
    wxRow: -1,
    tableKey: "",
  };
}

/**
 * Show the About dialog's weather credit for the loaded scenario: its replay's weather model
 * ("era5" or "hrrr"; bundles from before the model was recorded are ERA5), or every model's
 * credit when the scenario has no replay or names a model the dialog has no credit for.
 */
function weatherCredit(block) {
  const model = block ? (block.weather?.source?.model ?? block.config?.weather_model ?? "era5") : "all";
  const spans = [...document.querySelectorAll("[data-weather-credit]")];
  const shown = spans.some((el) => el.dataset.weatherCredit === model) ? model : "all";
  for (const el of spans) el.hidden = el.dataset.weatherCredit !== shown;
}

function describeReplay() {
  const { block } = state.replay;
  const f = block.fire;
  const [ix, iy] = block.ignition_cell;
  const where = (() => {
    if (block.config.start === "perimeter") return "by burning the first mapped perimeter";
    if (!f.origin_cell) return "at the reported origin";
    const d = Math.hypot(ix - f.origin_cell[0], iy - f.origin_cell[1]) * state.land.cellSize;
    if (d < 1) return "at the reported origin";
    // ReplayConfig.ignition (simfire.replay.ignition_cell); bundles from before the rule
    // was recorded used "nearest".
    // ignition_cell's region rule: regions below its minimum size don't count, and with no
    // perimeter mapped within a day (or none of it burnable) it is the nearest rule.
    const rules = new Map([
      ["nearest", "the nearest burnable cell that can spread"],
      [
        "region",
        "the region rule's cell: the nearest burnable cell that can spread, unless more of " +
          "the first mapped perimeter lies in another burnable region big enough to spread, " +
          "in which case the cell of that perimeter in that region nearest the origin (the " +
          "nearest rule alone when no perimeter was mapped within a day or none of it is burnable)",
      ],
    ]);
    const rule = rules.get(block.config.ignition ?? "nearest") ?? "the bundle's ignition cell";
    return `${(d / 1000).toFixed(1)} km from the reported origin (○), at ${rule} (●)`;
  })();
  const wx = block.weather.source?.provider ?? "hourly weather";
  $("replay-info").textContent =
    `${f.name} fire${f.state ? `, ${f.state.replace("US-", "")}` : ""}: ignites ${utc(Date.parse(block.ignition_time))} UTC ` +
    `${where}. Weather: ${wx}, hourly; dead fuels are conditioned on the ` +
    `${block.config.spinup_hours} h before. No suppression is modeled.`;
}

function replayWeather(row) {
  const [, windMs, windFrom, airTemp, rh, cloud] = row;
  // Rain (column 6) was added to simfire-replay/1 after it first shipped.
  const rain = row[6] ?? 0;
  return { windMs, windFrom, moisture: state.replay.block.moisture, airTemp, foliar: 1, rh, cloud, diurnal: null, rain };
}

/**
 * Start the replay: build the simulation for the current fire options, bring it to
 * ignition with the conditioned fuels (from the bundle, the cache, or a spin-up run here
 * once), then ignite. Fuel conditioning before ignition doesn't depend on the fire
 * options (spotting, crown fire, acceleration, seed: see try_resume_moisture in
 * crates/simfire-core/src/engine.rs), so one state serves them all.
 */
async function startReplay() {
  const r = state.replay;
  const gen = state.gen;
  const t0 = performance.now();
  const rows = r.block.weather.rows;
  const c = r.block.clock;
  const build = () => {
    const sim = new Simulation(state.engine, state.land, replayWeather(rows[0]), {
      spotting: $("spotting").checked,
      crownFire: $("crown").checked,
      acceleration: $("accel").checked,
      seed: +$("seed").value,
      moistureModel: true,
      latitude: c.latitude,
      dayOfYear: c.day_of_year,
      startHour: c.start_hour,
    });
    for (const row of rows.slice(1)) sim.scheduleWeather(row[0], replayWeather(row));
    return sim;
  };
  state.spinFrames = 0;
  if (!r.spinState && r.cacheKey) {
    const cached = await loadCachedSpinup(state.meta.name, r.cacheKey);
    if (gen !== state.gen) return;
    if (cached) Object.assign(r, { spinState: cached, spinFrom: "cache" });
  }
  let sim = build();
  if (r.spinState) {
    try {
      sim.resumeMoisture(r.spinState);
      state.spinupSource = r.spinFrom;
      r.spinFrom = "memory"; // the next reset in this page reuses it
    } catch (err) {
      sim.free();
      // A state from the bundle is an error; a cached one the engine refuses is stale:
      // forget it and condition the fuels again (the new state replaces the entry).
      if (r.spinFrom !== "cache") throw err;
      console.warn(`cached spin-up refused (${err.message}); conditioning fuels again`);
      r.spinState = null;
      r.spinFrom = null;
      sim = build();
    }
  }
  if (!r.spinState) {
    const busy = $("busy");
    busy.hidden = false;
    // Show the landscape (and the origin markers) while the fuels condition.
    state.spinSim = sim;
    refreshLayer();
    while (sim.time < r.ignMin - 1e-6) {
      busy.textContent = `Conditioning fuels on the weather before ignition: ${Math.round(sim.time / 60)} of ${Math.round(r.ignMin / 60)} h`;
      await new Promise((resolve) => setTimeout(resolve, 0));
      if (gen !== state.gen) {
        if (state.spinSim === sim) state.spinSim = null;
        sim.free();
        return;
      }
      sim.advance(Math.min(SPINUP_CHUNK_MINUTES, r.ignMin - sim.time));
    }
    busy.hidden = true;
    state.spinSim = null;
    r.spinState = sim.moistureState();
    r.spinFrom = "memory";
    state.spinupSource = "spin-up";
    if (r.cacheKey) saveCachedSpinup(state.meta.name, r.cacheKey, r.spinState);
  }
  state.spinupMs = performance.now() - t0;
  state.sim = sim;
  if (r.block.config.start === "perimeter") {
    const m = r.masks[0];
    for (let k = 0; k < m.length; k++) {
      if (m[k]) state.sim.ignite(k % state.land.width, Math.floor(k / state.land.width));
    }
  } else {
    state.sim.ignite(...r.block.ignition_cell);
  }
  state.startHour = r.block.clock.start_hour;
  state.timeOffset = r.ignMin;
  r.scores.clear();
  r.wxRow = -1;
  r.target = r.pendingTarget;
  r.pendingTarget = null;
  refreshLayer();
  setPlaying(false);
  state.dirty = true;
}

/** Index of the next perimeter to score: after ignition, not yet scored, not passed. */
function nextPerimeter(r) {
  const t = state.sim.time;
  return r.times.findIndex((m, i) => m > r.ignMin && m >= t - 1e-6 && !r.scores.has(i));
}

/** The most recent perimeter at or before the time shown, or -1. */
function currentPerimeter() {
  const r = state.replay;
  const t = viewTime() + 1e-6;
  let cur = -1;
  r.times.forEach((m, i) => {
    if (m <= t) cur = i;
  });
  return cur;
}

/** Overlap of the simulated burned area (arrival <= t) with perimeter `i`'s mask. */
function overlap(i, t = state.sim.time) {
  const m = state.replay.masks[i];
  const arrival = state.sim.arrival();
  let hit = 0;
  let ns = 0;
  let no = 0;
  for (let k = 0; k < m.length; k++) {
    const s = arrival[k] <= t;
    ns += s;
    no += m[k];
    hit += s & m[k];
  }
  const cellHa = state.land.cellSize ** 2 / 1e4;
  return { dice: ns + no ? (2 * hit) / (ns + no) : 1, simHa: ns * cellHa, obsHa: no * cellHa };
}

function scorePerimeter(i) {
  state.replay.scores.set(i, overlap(i));
}

function jumpToPerimeter(i) {
  const r = state.replay;
  if (!state.sim || i < 0 || rebuildingNotice()) return;
  if (r.times[i] <= r.ignMin) {
    flash("That perimeter was mapped before ignition");
    return;
  }
  setPlaying(false);
  if (r.times[i] < state.sim.time - 1e-6) {
    r.pendingTarget = r.times[i]; // rewind: restart from ignition and run forward
    resetSimulation();
  } else {
    r.target = r.times[i];
  }
}

$("replay-mode").onchange = () => {
  $("replay-mode").blur();
  resetSimulation();
};
$("replay-restart").onclick = () => resetSimulation();
$("replay-errors").onchange = () => (state.dirty = true);
$("replay-next").onclick = () => {
  const r = state.replay;
  if (!state.sim) return;
  const t = Math.max(state.sim.time, r.ignMin) + 1e-6;
  const i = r.times.findIndex((m) => m > t);
  if (i < 0) flash("No later perimeter");
  else jumpToPerimeter(i);
};
$("replay-table").addEventListener("click", (e) => {
  const tr = e.target.closest("tbody tr");
  if (tr) jumpToPerimeter(+tr.dataset.index);
});

/** Cells on the edge of perimeter `i`'s mask (for the 3D view, which has no vectors). */
function perimeterEdges(i) {
  const r = state.replay;
  if (!r.edges[i]) {
    const { width: w, height: h } = state.land;
    const m = r.masks[i];
    const e = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const k = y * w + x;
        if (!m[k]) continue;
        e[k] = x === 0 || y === 0 || x === w - 1 || y === h - 1 || !m[k - 1] || !m[k + 1] || !m[k - w] || !m[k + w];
      }
    }
    r.edges[i] = e;
  }
  return r.edges[i];
}

/** Shade misses and false alarms against the current perimeter into the frame. */
function overlayReplay(image) {
  const r = state.replay;
  const i = currentPerimeter();
  const t = viewTime();
  r.live = i >= 0 && t > r.ignMin ? { index: i, ...overlap(i, t) } : null;
  if (i < 0) return;
  const d = image.data;
  const m = r.masks[i];
  const tint = (k, rgb, a) => {
    for (let c = 0; c < 3; c++) d[4 * k + c] = (1 - a) * d[4 * k + c] + a * rgb[c];
  };
  if ($("replay-errors").checked && t > r.ignMin) {
    const arrival = state.sim.arrival();
    for (let k = 0; k < m.length; k++) {
      const s = arrival[k] <= t;
      if (m[k] && !s) tint(k, MISS_RGB, 0.45);
      else if (s && !m[k]) tint(k, FALSE_RGB, 0.5);
    }
  }
  if (state.view3d) {
    const e = perimeterEdges(i);
    for (let k = 0; k < e.length; k++) if (e[k]) tint(k, OBSERVED_RGB, 1);
  }
}

/** The current perimeter's outline and the origin markers, over the 2D map. */
function drawReplayVectors(scale) {
  const r = state.replay;
  const dpr = window.devicePixelRatio || 1;
  const i = state.sim ? currentPerimeter() : -1;
  ctx.lineJoin = "round";
  if (i >= 0) {
    ctx.strokeStyle = "#28dcff";
    ctx.lineWidth = (1.75 * dpr) / scale;
    ctx.stroke(r.paths[i]);
  }
  const marker = ([x, y], fill) => {
    ctx.beginPath();
    ctx.arc(x + 0.5, y + 0.5, (4 * dpr) / scale, 0, 2 * Math.PI);
    ctx.lineWidth = (1.5 * dpr) / scale;
    ctx.strokeStyle = "#ffffff";
    if (fill) {
      ctx.fillStyle = "#ff8c1e";
      ctx.fill();
    }
    ctx.stroke();
  };
  const f = r.block.fire;
  if (r.block.config.start !== "perimeter") {
    if (f.origin_cell) marker(f.origin_cell, false);
    marker(r.block.ignition_cell, true);
  }
}

function updateReplayStats() {
  const r = state.replay;
  const t = viewTime();
  $("stat-date").textContent = `${utc(r.start + t * 60000)} UTC`;
  // Show the hour's weather on the (disabled) controls.
  const rows = r.block.weather.rows;
  let w = 0;
  while (w + 1 < rows.length && rows[w + 1][0] <= t + 1e-6) w++;
  if (w !== r.wxRow) {
    r.wxRow = w;
    const [, windMs, from, temp, rh] = rows[w];
    $("wind").value = Math.round(windMs / 0.44704);
    $("dir").value = Math.round(from) % 360;
    $("temp").value = temp;
    $("rh").value = rh;
    $("diurnal").checked = false;
    $("moisture").value = r.block.config.moisture.replace("-", " ");
    syncOutputs();
    $("wind-out").value = `${(windMs / 0.44704).toFixed(0)} mph`;
    $("temp-out").value = `${temp.toFixed(0)} °C`;
    $("rh-out").value = `${rh.toFixed(0)}%`;
  }
  const cur = currentPerimeter();
  const key = `${cur}|${[...r.scores.keys()].join()}`;
  if (key !== r.tableKey) {
    r.tableKey = key;
    const cellHa = state.land.cellSize ** 2 / 1e4;
    const tbody = $("replay-table").tBodies[0];
    tbody.replaceChildren(
      ...r.block.perimeters.map((p, i) => {
        const tr = document.createElement("tr");
        tr.dataset.index = i;
        tr.className = i === cur ? "current" : r.times[i] > t + 1e-6 ? "pending" : "";
        const s = r.scores.get(i);
        const ref = r.reference[i];
        const hours = (r.times[i] - r.ignMin) / 60;
        const cells = [
          utc(Date.parse(p.time)),
          hours > 0 ? hours.toFixed(1) : "–",
          Math.round(p.cells * cellHa).toLocaleString(),
          s ? Math.round(s.simHa).toLocaleString() : "",
          s ? s.dice.toFixed(3) : "",
          ref ? ref.dice.toFixed(3) : "",
        ];
        for (const [j, v] of cells.entries()) {
          const td = document.createElement("td");
          td.textContent = v;
          if (j === 4) td.className = "dice";
          tr.append(td);
        }
        tr.title = `${p.map_method ?? "perimeter"}; click to run (or rewind) to it`;
        return tr;
      }),
    );
  }
  const live = r.live;
  $("replay-live").textContent = live
    ? `${state.scrubT === null ? "Now" : "Then"} vs the ${utc(Date.parse(r.block.perimeters[live.index].time))} perimeter: ` +
      `simulated ${Math.round(live.simHa).toLocaleString()} ha, observed ${Math.round(live.obsHa).toLocaleString()} ha, Dice ${live.dice.toFixed(3)}`
    : "No perimeter mapped yet.";
}

// ---- time scrubber ----------------------------------------------------------------------
//
// A view, not a rewind: the map shows the run as of an earlier time from its arrival times
// (renderer_draw_at), and the run itself stays where it is. Snapshot/Restore is the rewind.

const SCRUB_STEPS = +$("scrub").max;

/** The time the map shows: the scrubber's, or now. */
function viewTime() {
  return state.scrubT ?? state.sim.time;
}

function setLive() {
  if (state.scrubT !== null) state.dirty = true;
  state.scrubT = null;
  $("scrub").value = SCRUB_STEPS;
}

$("scrub").addEventListener("input", () => {
  const v = +$("scrub").value;
  if (!state.sim || v >= SCRUB_STEPS) {
    setLive();
    return;
  }
  setPlaying(false);
  const t0 = state.timeOffset; // ignition, in replay mode
  state.scrubT = t0 + (Math.max(t0, state.sim.time) - t0) * (v / SCRUB_STEPS);
  state.dirty = true;
});

/** Burned cells (arrival at or before `t`). */
function countBurned(t) {
  const arrival = state.sim.arrival();
  let n = 0;
  for (let k = 0; k < arrival.length; k++) n += arrival[k] <= t;
  return n;
}

// ---- run links --------------------------------------------------------------------------
//
// "Copy link" puts the run in the URL fragment as #run=<payload>. The payload is the JSON
// { v: 1, s: scenario key, c: controls at reset, a: actions, t: sim time now }, deflated
// (CompressionStream "deflate-raw", prefix "z") or not (prefix "j"), in base64url. Actions
// are arrays led by a kind and the sim time (minutes) it happened at:
//   ["i", t, x, y]                         ignition at cell (x, y)
//   ["l", t, tool, x0, y0, dx1, dy1, ...]  a line through these grid points (deltas after
//                                          the first), rasterized as when it was drawn
//   ["w", t, ...weather controls]          weather change (WEATHER_IDS order)
// Opening one resets the scenario with those controls, then advances to each action's time
// and repeats it. The engine is exact for any step size (crates/simfire-core engine.rs),
// so the rebuilt run matches the original.

const RUN_FORMAT = 1;
const RUN_CONTROLS = [...WEATHER_IDS, "spotting", "crown", "accel", "moisture-model", "start-hour", "month", "seed", "replay-mode"];
const REBUILD_CHUNK_MINUTES = 120; // per yield to the page while rebuilding
// A link is untrusted input: decodeRun rejects anything past these limits, and applyRun
// checks its cells against the grid once the scenario is loaded.
const MAX_LINK_CHARS = 256 * 1024; // the encoded payload
const MAX_RUN_BYTES = 1024 * 1024; // its JSON, after inflating
const MAX_RUN_ACTIONS = 5000;
const MAX_LINE_POINTS = 50000; // over all lines
const MAX_RUN_MINUTES = 60 * 24 * 60; // 60 days: the longest replays, spin-up included
const MAX_GRID_CELLS = 1 << 16; // cells per side, before the grid is known

function controlValue(id) {
  const el = $(id);
  if (el.type === "checkbox") return el.checked ? 1 : 0;
  return el.value !== "" && Number.isFinite(+el.value) ? +el.value : el.value;
}

function setControl(id, v) {
  const el = $(id);
  if (!el) throw new Error(`unknown control ${id}`);
  if (el.type === "checkbox") el.checked = !!v;
  else el.value = v;
}

function logAction(entry) {
  state.log.push(entry);
}

/** [x0, y0, x1 - x0, y1 - y0, ...] */
function deltas(points) {
  return points.flatMap(([x, y], i) => (i ? [x - points[i - 1][0], y - points[i - 1][1]] : [x, y]));
}

function undeltas(flat) {
  const points = [];
  for (let k = 0; k + 1 < flat.length; k += 2) {
    const [px, py] = points.at(-1) ?? [0, 0];
    points.push([px + flat[k], py + flat[k + 1]]);
  }
  return points;
}

async function pipeBytes(bytes, stream) {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
}

/** Inflate deflate-raw `bytes`, refusing output past `limit` bytes (a decompression bomb). */
async function inflateCapped(bytes, limit, format = "deflate-raw") {
  const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream(format)).getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > limit) {
      await reader.cancel();
      throw new Error(`the ${format === "gzip" ? "file" : "link"} inflates past ${limit.toLocaleString()} bytes`);
    }
    chunks.push(value);
  }
  const out = new Uint8Array(size);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

function toBase64Url(bytes) {
  let bin = "";
  for (let k = 0; k < bytes.length; k += 0x8000) bin += String.fromCharCode(...bytes.subarray(k, k + 0x8000));
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text) {
  const bin = atob(text.replace(/-/g, "+").replace(/_/g, "/"));
  return Uint8Array.from(bin, (c) => c.charCodeAt(0));
}

async function encodeRun() {
  const run = { v: RUN_FORMAT, s: $("scenario").value, c: state.runStart, a: state.log, t: state.sim.time };
  const json = new TextEncoder().encode(JSON.stringify(run));
  if (typeof CompressionStream === "function") {
    return `z${toBase64Url(await pipeBytes(json, new CompressionStream("deflate-raw")))}`;
  }
  return `j${toBase64Url(json)}`;
}

async function decodeRun(payload) {
  if (payload.length > MAX_LINK_CHARS) {
    throw new Error(`the link is over ${MAX_LINK_CHARS.toLocaleString()} characters`);
  }
  let bytes = fromBase64Url(payload.slice(1));
  if (payload[0] === "z") {
    if (typeof DecompressionStream !== "function") throw new Error("this browser can't inflate the link");
    bytes = await inflateCapped(bytes, MAX_RUN_BYTES);
  } else if (payload[0] !== "j") {
    throw new Error("unknown link encoding");
  }
  return validateRun(JSON.parse(new TextDecoder().decode(bytes)));
}

/** Whether `v` is a value control `id` can take (one of its options, a slider in range, ...). */
function controlOk(id, v) {
  const el = $(id);
  if (el.type === "checkbox") return v === 0 || v === 1 || v === true || v === false;
  if (el.tagName === "SELECT") {
    return (typeof v === "string" || typeof v === "number") && [...el.options].some((o) => o.value === String(v));
  }
  if (typeof v !== "number" || !Number.isFinite(v)) return false;
  if (el.type === "range") return v >= +el.min && v <= +el.max;
  return Number.isInteger(v) && v >= 0 && v <= 0xffffffff; // the seed (a u32 in the engine)
}

/**
 * Check a decoded run before anything acts on it: known controls with valid values, known
 * actions and tools, finite nondecreasing times within run.t, integer cells. Throws
 * "invalid link: ..." naming the first problem.
 */
function validateRun(run) {
  const fail = (why) => {
    throw new Error(`invalid link: ${why}`);
  };
  const isObject = (o) => o !== null && typeof o === "object" && !Array.isArray(o);
  if (!isObject(run)) fail("not a run");
  if (run.v !== RUN_FORMAT) throw new Error(`link format ${run.v}, this page reads ${RUN_FORMAT}`);
  if (typeof run.s !== "string" || run.s.length > 256) fail("no scenario");
  if (!isObject(run.c)) fail("no controls");
  for (const [id, v] of Object.entries(run.c)) {
    if (!RUN_CONTROLS.includes(id)) fail(`unknown control ${JSON.stringify(id.slice(0, 40))}`);
    if (!controlOk(id, v)) fail(`bad value for ${id}`);
  }
  const time = (t) => typeof t === "number" && Number.isFinite(t) && t >= 0;
  if (!time(run.t) || run.t > MAX_RUN_MINUTES) fail(`run time must be 0 to ${MAX_RUN_MINUTES} minutes`);
  if (!Array.isArray(run.a)) fail("no actions");
  if (run.a.length > MAX_RUN_ACTIONS) fail(`over ${MAX_RUN_ACTIONS} actions`);
  const onGrid = (v) => Number.isInteger(v) && v >= 0 && v < MAX_GRID_CELLS;
  let last = 0;
  let points = 0;
  run.a.forEach((a, k) => {
    const at = `action ${k + 1}`;
    if (!Array.isArray(a)) fail(`${at} is not a list`);
    if (!time(a[1]) || a[1] < last || a[1] > run.t) fail(`${at} has a bad time`);
    last = a[1];
    if (a[0] === "i") {
      if (a.length !== 4 || !onGrid(a[2]) || !onGrid(a[3])) fail(`${at}: bad ignition cell`);
    } else if (a[0] === "l") {
      if (typeof a[2] !== "string" || !Object.hasOwn(TREATMENT, a[2])) fail(`${at}: unknown tool`);
      const flat = a.slice(3);
      if (flat.length < 2 || flat.length % 2 || !flat.every(Number.isInteger)) fail(`${at}: bad line points`);
      points += flat.length / 2;
      if (points > MAX_LINE_POINTS) fail(`over ${MAX_LINE_POINTS} line points`);
      if (!undeltas(flat).every(([x, y]) => onGrid(x) && onGrid(y))) fail(`${at}: the line leaves the grid`);
    } else if (a[0] === "w") {
      if (a.length !== 2 + WEATHER_IDS.length || !WEATHER_IDS.every((id, j) => controlOk(id, a[2 + j]))) {
        fail(`${at}: bad weather`);
      }
    } else {
      fail(`${at}: unknown kind ${JSON.stringify(String(a[0]).slice(0, 20))}`);
    }
  });
  return run;
}

/** Throw unless every cell the run's actions touch is inside the loaded grid. */
function checkRunCells(run) {
  for (const [k, a] of run.a.entries()) {
    const cells = a[0] === "i" ? [[a[2], a[3]]] : a[0] === "l" ? undeltas(a.slice(3)) : [];
    if (!cells.every(inside)) {
      throw new Error(`invalid link: action ${k + 1} is outside the ${state.land.width}×${state.land.height} grid`);
    }
  }
}

/**
 * Start (`gen`: the reset being rebuilt) or end (false) rebuilding a shared run. While it
 * rebuilds, the inputs that would change the run are disabled; Reset and the scenario
 * picker stay live and cancel it.
 */
function setRebuilding(gen) {
  if (gen !== false && !state.lockedInputs) {
    const inputs = [...LOCKED_IDS, ...WEATHER_CONTROLS].map($);
    inputs.push(...document.querySelectorAll(".tools button"));
    state.lockedInputs = inputs.map((el) => [el, el.disabled]);
    for (const el of inputs) el.disabled = true;
  } else if (gen === false && state.lockedInputs) {
    for (const [el, was] of state.lockedInputs) el.disabled = was;
    state.lockedInputs = null;
  }
  state.rebuilding = gen;
}
const LOCKED_IDS = ["play", "step", "snapshot", "restore", "scrub", "spotting", "crown", "accel", "seed", "replay-mode", "replay-next"];

/** True (after saying so) if a shared run is rebuilding, so input must not change it. */
function rebuildingNotice() {
  if (state.rebuilding) flash("Rebuilding the shared run: wait, or press Reset to stop");
  return state.rebuilding !== false;
}

/** Reset to the run's scenario and controls, then replay its actions at their times. */
async function applyRun(run) {
  if (!scenarioForHash(run.s)) throw new Error(`scenario ${run.s.replace(/^(bundle|gallery):/, "")} is not available here`);
  setPlaying(false);
  for (const [id, v] of Object.entries(run.c)) setControl(id, v);
  syncOutputs();
  $("scenario").value = run.s;
  await loadScenario(run.s);
  $("error").hidden = true;
  const gen = state.gen;
  await state.ready;
  if (gen !== state.gen) return; // superseded
  if (!state.sim) throw new Error("the scenario did not start");
  checkRunCells(run);
  const busy = $("busy");
  setRebuilding(gen);
  state.weatherDirty = false;
  try {
    for (const a of [...run.a, ["end", run.t]]) {
      while (a[1] - state.sim.time > 1e-9) {
        busy.hidden = false;
        busy.textContent = `Rebuilding the shared run: ${clock(state.sim.time - state.timeOffset)} of ${clock(run.t - state.timeOffset)}`;
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (gen !== state.gen) return;
        advance(Math.min(REBUILD_CHUNK_MINUTES, a[1] - state.sim.time));
      }
      if (a[0] === "i") igniteAt([a[2], a[3]]);
      else if (a[0] === "l") applyLine(undeltas(a.slice(3)), a[2]);
      else if (a[0] === "w") {
        WEATHER_IDS.forEach((id, k) => setControl(id, a[2 + k]));
        syncOutputs();
        applyControlsWeather();
      } else if (a[0] !== "end") throw new Error(`unknown action ${a[0]}`);
    }
  } finally {
    if (state.rebuilding === gen) setRebuilding(false); // else a reset or newer link took over
    if (gen === state.gen) {
      busy.hidden = true;
      state.weatherDirty = false;
      state.dirty = true;
    }
  }
}

$("copy-link").onclick = async () => {
  if (!state.sim || state.rebuilding) return;
  const url = `${location.href.split("#")[0]}#run=${await encodeRun()}`;
  history.replaceState(null, "", url); // no hashchange: this page already shows the run
  try {
    await navigator.clipboard.writeText(url);
    flash(`Link copied (${url.length.toLocaleString()} characters)`);
  } catch {
    flash("Link is in the address bar (the clipboard is unavailable)");
  }
};

// ---- scale bar and north arrow ----------------------------------------------------------

/**
 * True north on the grid of a georeferenced scenario, in radians clockwise from screen up,
 * from the bundle's corner coordinates (NW, NE, SE, SW lon/lat); null without them.
 */
function trueNorth(meta, land) {
  const c = meta.corners;
  if (!c) return null;
  const k = Math.cos((scenarioLatitude() * Math.PI) / 180);
  // Lon (scaled to ground distance) and lat change per cell along x and along y.
  const ex = ((c[1][0] - c[0][0] + c[2][0] - c[3][0]) / 2 / land.width) * k;
  const nx = (c[1][1] - c[0][1] + c[2][1] - c[3][1]) / 2 / land.width;
  const ey = ((c[3][0] - c[0][0] + c[2][0] - c[1][0]) / 2 / land.height) * k;
  const ny = (c[3][1] - c[0][1] + c[2][1] - c[1][1]) / 2 / land.height;
  // The grid step (gx, gy) that goes due north: [ex ey; nx ny] (gx, gy) = (0, 1).
  const det = ex * ny - ey * nx;
  const [gx, gy] = [-ey / det, ex / det];
  return Math.atan2(gx, -gy);
}

let mapInfoKey = "";
function updateMapInfo() {
  const info = $("mapinfo");
  info.hidden = state.view3d || !state.land;
  if (info.hidden) return;
  const dpr = window.devicePixelRatio || 1;
  const metersPerPx = (state.land.cellSize * dpr) / state.view.scale;
  // The longest 1, 2 or 5 × 10^k m that fits in 120 CSS px.
  const max = 120 * metersPerPx;
  const p = 10 ** Math.floor(Math.log10(max));
  const meters = [5, 2, 1].map((m) => m * p).find((m) => m <= max);
  const px = meters / metersPerPx;
  const key = `${meters}|${px.toFixed(1)}|${state.north}`;
  if (key === mapInfoKey) return;
  mapInfoKey = key;
  $("scalebar-bar").style.width = `${px.toFixed(1)}px`;
  $("scalebar-label").textContent = meters >= 1000 ? `${meters / 1000} km` : `${meters} m`;
  const grid = state.north === null;
  $("north-arrow").style.transform = `rotate(${grid ? 0 : state.north}rad)`;
  $("north-label").textContent = grid ? "grid N" : "N";
  $("north").title = grid
    ? "Grid north: this landscape has no georeference"
    : `True north (${((state.north * 180) / Math.PI).toFixed(1)}° from grid north)`;
}

// ---- perimeter GeoJSON ------------------------------------------------------------------

/** Grid vertex (x, y) (cell corners) to [lon, lat]. */
function vertexLonLat(x, y) {
  // Bilinear between the four corner coordinates: an approximation of the projected grid,
  // well under a cell off for a scenario a few tens of kilometers across.
  const c = state.meta.corners;
  const [u, v] = [x / state.land.width, y / state.land.height];
  const lerp = (a, b, t) => a + (b - a) * t;
  const top = [lerp(c[0][0], c[1][0], u), lerp(c[0][1], c[1][1], u)];
  const bottom = [lerp(c[3][0], c[2][0], u), lerp(c[3][1], c[2][1], u)];
  return [lerp(top[0], bottom[0], v), lerp(top[1], bottom[1], v)].map((d) => Math.round(d * 1e7) / 1e7);
}

/**
 * Outlines of the cells set in `mask` (w × h) as closed rings of grid vertices, each
 * clockwise on screen around burned ground (so counterclockwise in lon/lat), holes the
 * other way. Where two burned cells touch only at a corner, the rings are kept apart.
 */
function traceRings(mask, w, h) {
  const W = w + 1;
  const out = new Map(); // vertex -> vertices it has an edge to
  const edge = (x0, y0, x1, y1) => {
    const k = y0 * W + x0;
    if (!out.has(k)) out.set(k, []);
    out.get(k).push(y1 * W + x1);
  };
  const b = (x, y) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x] === 1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!b(x, y)) continue;
      if (!b(x, y - 1)) edge(x, y, x + 1, y);
      if (!b(x + 1, y)) edge(x + 1, y, x + 1, y + 1);
      if (!b(x, y + 1)) edge(x + 1, y + 1, x, y + 1);
      if (!b(x - 1, y)) edge(x, y + 1, x, y);
    }
  }
  const xy = (k) => [k % W, Math.floor(k / W)];
  const rings = [];
  for (const start of out.keys()) {
    while (out.get(start)?.length) {
      const ring = [xy(start)];
      let cur = start;
      let dir = null;
      do {
        const next = out.get(cur);
        const [cx, cy] = xy(cur);
        // At a corner shared by two diagonal cells, turn right: keep to the current cell.
        let j = 0;
        if (dir && next.length > 1) {
          const right = next.findIndex((n) => {
            const [nx, ny] = xy(n);
            return nx - cx === -dir[1] && ny - cy === dir[0];
          });
          if (right >= 0) j = right;
        }
        const n = next.splice(j, 1)[0];
        if (!next.length) out.delete(cur);
        const [nx, ny] = xy(n);
        const d = [nx - cx, ny - cy];
        // Drop the middle vertex of straight runs.
        if (dir && d[0] === dir[0] && d[1] === dir[1]) ring.pop();
        ring.push([nx, ny]);
        dir = d;
        cur = n;
      } while (cur !== start);
      rings.push(ring);
    }
  }
  return rings;
}

function ringArea(ring) {
  let a = 0;
  for (let i = 0; i + 1 < ring.length; i++) a += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1];
  return a / 2;
}

function pointInRing([px, py], ring) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** The burned area at the time shown, as a GeoJSON Feature (MultiPolygon in lon/lat). */
function perimeterGeoJSON() {
  const { width: w, height: h, cellSize } = state.land;
  const t = viewTime();
  const arrival = state.sim.arrival();
  const mask = new Uint8Array(w * h);
  let cells = 0;
  for (let k = 0; k < mask.length; k++) cells += mask[k] = arrival[k] <= t ? 1 : 0;
  const rings = traceRings(mask, w, h);
  // Outer rings have positive area on screen; each hole goes to the smallest outer ring
  // around the unburned cell on its first edge's left.
  const outers = rings.filter((r) => ringArea(r) > 0).map((ring) => ({ ring, area: ringArea(ring), holes: [] }));
  for (const hole of rings.filter((r) => ringArea(r) < 0)) {
    const [[x0, y0], [x1, y1]] = hole;
    const [dx, dy] = [Math.sign(x1 - x0), Math.sign(y1 - y0)];
    const p = [x0 + dx * 0.5 + dy * 0.5, y0 + dy * 0.5 - dx * 0.5];
    const owner = outers.filter((o) => pointInRing(p, o.ring)).sort((a, b) => a.area - b.area)[0];
    owner?.holes.push(hole);
  }
  const geo = (ring) => ring.map(([x, y]) => vertexLonLat(x, y));
  const properties = {
    scenario: state.meta.name,
    minutes: Math.round((t - state.timeOffset) * 100) / 100,
    area_ha: Math.round(((cells * cellSize ** 2) / 1e4) * 100) / 100,
    cells,
    note: "Burned cells outlined on the grid; vertices placed by bilinear interpolation of the scenario's corner coordinates",
  };
  if (replayActive()) properties.time_utc = new Date(state.replay.start + t * 60000).toISOString();
  return {
    type: "Feature",
    properties,
    geometry: { type: "MultiPolygon", coordinates: outers.map((o) => [geo(o.ring), ...o.holes.map(geo)]) },
  };
}

$("geojson").onclick = () => {
  if (!state.sim || !state.meta?.corners) return;
  const feature = perimeterGeoJSON();
  const blob = new Blob([JSON.stringify({ type: "FeatureCollection", features: [feature] })], {
    type: "application/geo+json",
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${state.meta.name.replace(/[^\w.-]+/g, "_")}-${Math.round(feature.properties.minutes)}min.geojson`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

// ---- render loop ------------------------------------------------------------------------

function render() {
  const layer = +$("layer").value;
  if ((layer === 4 || layer === 5) && Math.abs(state.sim.time - state.layerTime) >= DYNAMIC_LAYER_MINUTES) {
    refreshLayer();
  }
  // A past view (the scrubber) has no baseline at that time to compare with.
  const at = state.scrubT;
  const baseline = $("compare").checked && at === null ? state.baseline : null;
  const image = state.renderer.draw(state.sim, 45, baseline, +$("contours").value, at);
  state.shownBurned = countBurned(viewTime());
  if (replayActive()) overlayReplay(image);
  offctx.putImageData(image, 0, 0);
  if (state.view3d) state.terrain.update(state.land, image);
  else compose();
  updateStats();
}

/** Draw the cached raster and any overlay at the current pan/zoom. Cheap. */
function compose() {
  const { scale, ox, oy } = state.view;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#0b0c0d";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.imageSmoothingEnabled = scale < 1;
  ctx.setTransform(scale, 0, 0, scale, ox, oy);
  ctx.drawImage(offscreen, 0, 0);
  if (state.stroke) {
    ctx.strokeStyle = LINE_COLORS[state.tool];
    ctx.lineWidth = state.tool === "retardant" ? 3 : 1;
    ctx.globalAlpha = 0.8;
    ctx.beginPath();
    state.stroke.forEach(([x, y], i) => ctx[i ? "lineTo" : "moveTo"](x + 0.5, y + 0.5));
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  if (replayActive()) drawReplayVectors(scale);
  updateMapInfo();
}

function updateStats() {
  const s = state.sim.stats();
  const since = (t) => clock(Math.max(0, t - state.timeOffset));
  const label = replayActive() ? "since ignition" : "elapsed";
  const past = state.scrubT !== null;
  $("stat-time").textContent = since(past ? state.scrubT : s.time);
  $("stat-time-label").textContent = past ? `${label}, of ${since(s.time)} (past view)` : label;
  $("scrub-out").value = past ? since(state.scrubT) : "now";
  if (replayActive()) updateReplayStats();
  $("stat-clock-wrap").hidden = state.startHour === null;
  if (state.startHour !== null) {
    const m = Math.floor(state.startHour * 60 + s.time) % 1440;
    $("stat-clock").textContent = `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
  }
  const areaHa = past ? (state.shownBurned * state.land.cellSize ** 2) / 1e4 : s.areaHa;
  $("stat-area").textContent = Math.round(areaHa).toLocaleString();
  $("stat-spots").textContent = s.spotFires.toLocaleString();
  $("stat-crown").textContent = `${(((s.crowning + s.torching) * state.land.cellSize ** 2) / 1e4).toFixed(0)} ha`;
  $("stat-out").hidden = !(s.out && s.areaHa > 0);
  const diff = state.renderer.diff;
  $("stat-compare").hidden = !diff;
  $("legend-compare").hidden = !diff;
  if (diff) {
    const ha = (cells) => Math.round((cells * state.land.cellSize ** 2) / 1e4).toLocaleString();
    $("stat-saved").textContent = ha(diff.saved);
    $("stat-extra").textContent = ha(diff.extra);
  }
  if (state.hover) updateHover();
}

let last = performance.now();
function frame(now) {
  // Schedule the next frame first: one exception must not stop the viewer for good.
  requestAnimationFrame(frame);
  try {
    step(now);
  } catch (err) {
    setPlaying(false);
    showError(`Error: ${err.message}`);
    console.error(err);
  }
}

function showError(text) {
  $("error").textContent = text;
  $("error").hidden = false;
}

function step(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.sim && state.renderer) {
    // Recomputing spread for every cell takes ~100+ ms on big scenarios: rate-limit it
    // while a slider is being dragged.
    // The replay's schedule rules, and a rebuild applies the run's own weather changes.
    if (replayActive() || state.rebuilding) state.weatherDirty = false;
    if (state.weatherDirty && now - state.weatherAppliedAt > 250) {
      applyControlsWeather();
      state.weatherDirty = false;
      state.weatherAppliedAt = now;
    }
    const r = replayActive() ? state.replay : null;
    if (r?.target != null) {
      const left = r.target - state.sim.time;
      if (left > 1e-6) advance(Math.min(left, JUMP_CHUNK_MINUTES));
      else r.target = null;
      $("busy").hidden = r.target == null;
      if (r.target != null) $("busy").textContent = `Running to ${utc(r.start + r.target * 60000)} UTC…`;
    } else if (state.playing) advance(dt * +$("speed").value);
    if (state.dirty) render();
    else if (state.viewDirty && !state.view3d) compose();
    if (state.view3d) {
      state.terrain.frame();
      updateCompass3d();
    }
    state.dirty = state.viewDirty = false;
  } else if (state.spinSim && state.renderer) {
    // A replay spinning up: the bare landscape, drawn once (and on layer changes).
    if (state.dirty) {
      const image = state.renderer.draw(state.spinSim, 45);
      offctx.putImageData(image, 0, 0);
      if (state.view3d) state.terrain.update(state.land, image);
      state.spinFrames++;
    }
    if (!state.view3d && (state.dirty || state.viewDirty)) compose();
    if (state.view3d) {
      state.terrain.frame();
      updateCompass3d();
    }
    state.dirty = state.viewDirty = false;
  }
}

// ---- start ------------------------------------------------------------------------------

// Exposed for the browser console and automated checks.
window.simfire = state;

async function main() {
  syncOutputs();
  requestAnimationFrame(frame); // before the first load, so a failed load can be recovered from
  try {
    state.engine = await loadEngine("simfire.wasm");
    await scenarioOptions();
  } catch (err) {
    showError(`Failed to start: ${err.message}`);
    throw err;
  }
  if (!(await openHash())) await openScenario($("scenario").value);
}

main();
