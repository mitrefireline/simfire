// 3D terrain view: the viewer's live RGBA frame draped over an elevation mesh (WebGL2,
// no dependencies). World units are meters: x east, y up, z south; cell (col, row) sits at
// (col * cellSize, elevation, row * cellSize), so north is "away" from the default camera.

const MAX_MESH_SIDE = 400; // vertices per side; larger grids are downsampled (texture is not)
const FOV = (45 * Math.PI) / 180;
const LIGHT = normalize([-1, 1.4, -1]); // from the northwest, as the 2D hillshade
const CLICK_SLOP_PX = 4;

const VERT = `#version 300 es
in vec2 a_xz;
in float a_h;
in vec2 a_grad;
uniform mat4 u_mvp;
uniform float u_exag;
uniform float u_cell;
uniform vec2 u_size;
out vec2 v_uv;
out vec3 v_n;
void main() {
  v_uv = (a_xz / u_cell + 0.5) / u_size; // vertices sit at cell centers
  v_n = vec3(-a_grad.x * u_exag, 1.0, -a_grad.y * u_exag);
  gl_Position = u_mvp * vec4(a_xz.x, a_h * u_exag, a_xz.y, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec3 v_n;
uniform sampler2D u_tex;
uniform vec3 u_light;
out vec4 color;
void main() {
  vec3 c = texture(u_tex, v_uv).rgb;
  float l = max(dot(normalize(v_n), u_light), 0.0);
  // The 2D frame already carries a hillshade; light gently on top so relief reads in
  // perspective without crushing the fire colors.
  color = vec4(c * (0.6 + 0.5 * l), 1.0);
}`;

function normalize(v) {
  const n = Math.hypot(...v) || 1;
  return v.map((c) => c / n);
}
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Column-major perspective × lookAt. */
function viewProjection(eye, target, aspect, near, far) {
  const f = normalize(sub(target, eye));
  const s = normalize(cross(f, [0, 1, 0]));
  const u = cross(s, f);
  const view = [
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1,
  ];
  const t = 1 / Math.tan(FOV / 2);
  const nf = 1 / (near - far);
  const proj = [t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += proj[k * 4 + r] * view[c * 4 + k];
      out[c * 4 + r] = sum;
    }
  }
  return out;
}

function compile(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
  return sh;
}

export class Terrain3D {
  /**
   * `canvas` is the 3D canvas; `onClick(cell)` and `onHover(cell | null)` receive
   * picked cells as [col, row].
   */
  constructor(canvas, { onClick, onHover } = {}) {
    const gl = canvas.getContext("webgl2", { antialias: true });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.canvas = canvas;
    this.gl = gl;
    this.onClick = onClick ?? (() => {});
    this.onHover = onHover ?? (() => {});
    this.exaggeration = 1.5;
    this.land = null;
    this.needsDraw = true;

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.loc = Object.fromEntries(
      ["u_mvp", "u_exag", "u_cell", "u_size", "u_tex", "u_light"].map((n) => [n, gl.getUniformLocation(prog, n)]),
    );
    this.vao = gl.createVertexArray();
    this.vbo = gl.createBuffer();
    this.ibo = gl.createBuffer();
    this.tex = null;
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    const attr = (name, size, offset) => {
      const l = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(l);
      gl.vertexAttribPointer(l, size, gl.FLOAT, false, 20, offset);
    };
    attr("a_xz", 2, 0);
    attr("a_h", 1, 8);
    attr("a_grad", 2, 12);
    gl.bindVertexArray(null);

    this.#bindInput();
  }

  setExaggeration(k) {
    this.exaggeration = k;
    this.needsDraw = true;
  }

  /** Show `land`'s terrain (rebuilt only when the landscape changes) draped with `image`. */
  update(land, image) {
    if (land !== this.land) this.#setLandscape(land);
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, image.width, image.height, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    this.needsDraw = true;
  }

  /** Redraw if anything changed since the last call. */
  frame() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(this.canvas.clientWidth * dpr);
    const h = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.needsDraw = true;
    }
    if (this.needsDraw && this.land) this.#draw();
    this.needsDraw = false;
  }

  /** The starting camera: the whole landscape from the south (grid north up). */
  homeCamera() {
    const { W, D, hMax } = this;
    return { target: [W / 2, (hMax * this.exaggeration) / 2, D / 2], yaw: 0, pitch: 0.75, dist: 1.25 * Math.max(W, D) };
  }

  /** Back to the starting camera. */
  resetCamera() {
    this.cam = this.homeCamera();
    this.needsDraw = true;
  }

  /**
   * Where grid north points on screen, in radians clockwise from up: the camera looks
   * along (-sin yaw, -cos yaw) in (x east, z south), so grid north (0, -1) is `yaw`
   * clockwise from the view direction.
   */
  gridNorth() {
    return this.cam?.yaw ?? 0;
  }

  #setLandscape(land) {
    const gl = this.gl;
    this.land = land;
    const { width: w, height: h, cellSize: cs } = land;
    const elev = land.elevation();
    let lo = Infinity;
    let hi = -Infinity;
    for (const e of elev) {
      lo = Math.min(lo, e);
      hi = Math.max(hi, e);
    }
    // Heights relative to the lowest cell, so the mesh sits on y = 0.
    const H = elev.map((e) => e - lo);
    Object.assign(this, { heights: H, gw: w, gh: h, cs, W: (w - 1) * cs, D: (h - 1) * cs, hMax: hi - lo });

    const step = Math.max(1, Math.ceil(Math.max(w, h) / MAX_MESH_SIDE));
    const cols = [];
    for (let x = 0; x < w; x += step) cols.push(x);
    if (cols.at(-1) !== w - 1) cols.push(w - 1);
    const rows = [];
    for (let y = 0; y < h; y += step) rows.push(y);
    if (rows.at(-1) !== h - 1) rows.push(h - 1);
    const verts = new Float32Array(cols.length * rows.length * 5);
    let i = 0;
    for (const y of rows) {
      const y0 = Math.max(0, y - step);
      const y1 = Math.min(h - 1, y + step);
      for (const x of cols) {
        const x0 = Math.max(0, x - step);
        const x1 = Math.min(w - 1, x + step);
        verts[i++] = x * cs;
        verts[i++] = y * cs;
        verts[i++] = H[y * w + x];
        verts[i++] = (H[y * w + x1] - H[y * w + x0]) / ((x1 - x0) * cs || 1);
        verts[i++] = (H[y1 * w + x] - H[y0 * w + x]) / ((y1 - y0) * cs || 1);
      }
    }
    const nc = cols.length;
    const idx = new Uint32Array((nc - 1) * (rows.length - 1) * 6);
    i = 0;
    for (let r = 0; r < rows.length - 1; r++) {
      for (let c = 0; c < nc - 1; c++) {
        const a = r * nc + c;
        const b = a + nc;
        idx.set([a, b, a + 1, a + 1, b, b + 1], i);
        i += 6;
      }
    }
    this.count = idx.length;
    gl.bindVertexArray(this.vao);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    // Immutable storage: a new landscape gets a new texture.
    if (this.tex) gl.deleteTexture(this.tex);
    this.tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texStorage2D(gl.TEXTURE_2D, Math.floor(Math.log2(Math.max(w, h))) + 1, gl.RGBA8, w, h);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.resetCamera();
  }

  #eye() {
    const { target, yaw, pitch, dist } = this.cam;
    return [
      target[0] + dist * Math.sin(yaw) * Math.cos(pitch),
      target[1] + dist * Math.sin(pitch),
      target[2] + dist * Math.cos(yaw) * Math.cos(pitch),
    ];
  }

  #draw() {
    const gl = this.gl;
    const { width, height } = this.canvas;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0.043, 0.047, 0.051, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog);
    const span = Math.hypot(this.W, this.D, this.hMax * this.exaggeration);
    const dist = this.cam.dist;
    const mvp = viewProjection(this.#eye(), this.cam.target, width / height, dist * 0.01, dist + 2 * span);
    this.mvp = mvp; // kept for checks: project a cell to the screen and pick it back
    gl.uniformMatrix4fv(this.loc.u_mvp, false, mvp);
    gl.uniform1f(this.loc.u_exag, this.exaggeration);
    gl.uniform1f(this.loc.u_cell, this.cs);
    gl.uniform2f(this.loc.u_size, this.gw, this.gh);
    gl.uniform3fv(this.loc.u_light, LIGHT);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(this.loc.u_tex, 0);
    gl.bindVertexArray(this.vao);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
  }

  /** Terrain height (m, exaggerated) at world (x, z), bilinear over cell centers. */
  #height(x, z) {
    const fx = x / this.cs;
    const fz = z / this.cs;
    const x0 = Math.floor(fx);
    const z0 = Math.floor(fz);
    const { gw: w, gh: h, heights: H } = this;
    const at = (cx, cz) => H[Math.min(h - 1, Math.max(0, cz)) * w + Math.min(w - 1, Math.max(0, cx))];
    const tx = fx - x0;
    const tz = fz - z0;
    const top = at(x0, z0) * (1 - tx) + at(x0 + 1, z0) * tx;
    const bot = at(x0, z0 + 1) * (1 - tx) + at(x0 + 1, z0 + 1) * tx;
    return (top * (1 - tz) + bot * tz) * this.exaggeration;
  }

  /** The cell under client point (px, py), by marching the view ray over the heightfield. */
  pick(px, py) {
    if (!this.land) return null;
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((px - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((py - rect.top) / rect.height) * 2;
    const eye = this.#eye();
    const f = normalize(sub(this.cam.target, eye));
    const s = normalize(cross(f, [0, 1, 0]));
    const u = cross(s, f);
    const t = Math.tan(FOV / 2);
    const a = rect.width / rect.height;
    const dir = normalize([0, 1, 2].map((k) => f[k] + nx * t * a * s[k] + ny * t * u[k]));
    // Clip the ray to the terrain's bounding box, then march in half-cell steps.
    let t0 = 0;
    let t1 = Infinity;
    const lo = [-this.cs / 2, 0, -this.cs / 2];
    const hi = [this.W + this.cs / 2, this.hMax * this.exaggeration + 1, this.D + this.cs / 2];
    for (let k = 0; k < 3; k++) {
      if (Math.abs(dir[k]) < 1e-12) {
        if (eye[k] < lo[k] || eye[k] > hi[k]) return null;
        continue;
      }
      let ta = (lo[k] - eye[k]) / dir[k];
      let tb = (hi[k] - eye[k]) / dir[k];
      if (ta > tb) [ta, tb] = [tb, ta];
      t0 = Math.max(t0, ta);
      t1 = Math.min(t1, tb);
    }
    if (t0 > t1) return null;
    const above = (tt) => eye[1] + dir[1] * tt - this.#height(eye[0] + dir[0] * tt, eye[2] + dir[2] * tt);
    const dt = this.cs / 2;
    let prev = t0;
    for (let tt = t0; tt <= t1 + dt; tt += dt) {
      const tc = Math.min(tt, t1);
      if (above(tc) <= 0) {
        let [a0, b0] = [prev, tc];
        for (let k = 0; k < 20; k++) {
          const m = (a0 + b0) / 2;
          if (above(m) > 0) a0 = m;
          else b0 = m;
        }
        const col = Math.round((eye[0] + dir[0] * b0) / this.cs);
        const row = Math.round((eye[2] + dir[2] * b0) / this.cs);
        if (col < 0 || row < 0 || col >= this.gw || row >= this.gh) return null;
        return [col, row];
      }
      prev = tc;
    }
    return null;
  }

  #bindInput() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("pointerdown", (e) => {
      if (!this.land) return;
      c.setPointerCapture(e.pointerId);
      const pan = e.button === 2 || e.button === 1 || e.shiftKey;
      drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, pan, moved: false };
    });
    c.addEventListener("pointermove", (e) => {
      if (!drag) {
        this.onHover(this.pick(e.clientX, e.clientY));
        return;
      }
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > CLICK_SLOP_PX) drag.moved = true;
      if (!drag.moved) return;
      const cam = this.cam;
      if (drag.pan) {
        // Grab the ground: move the target against the drag, along the screen's right
        // (cos yaw, -sin yaw) and forward (-sin yaw, -cos yaw) directions on the ground.
        const k = (2 * cam.dist * Math.tan(FOV / 2)) / c.clientHeight;
        const [sy, cy] = [Math.sin(cam.yaw), Math.cos(cam.yaw)];
        cam.target[0] -= k * (dx * cy + dy * sy);
        cam.target[2] += k * (dx * sy - dy * cy);
        cam.target[0] = Math.min(this.W, Math.max(0, cam.target[0]));
        cam.target[2] = Math.min(this.D, Math.max(0, cam.target[2]));
      } else {
        cam.yaw -= dx * 0.006;
        cam.pitch = Math.min(1.53, Math.max(0.08, cam.pitch + dy * 0.006));
      }
      this.needsDraw = true;
    });
    c.addEventListener("pointerup", (e) => {
      if (drag && !drag.moved && !drag.pan && e.button === 0) {
        const cell = this.pick(e.clientX, e.clientY);
        if (cell) this.onClick(cell);
      }
      drag = null;
    });
    c.addEventListener("pointerleave", () => this.onHover(null));
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (!this.land) return;
      const dy = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? c.clientHeight : 1);
      const k = Math.exp(dy * (e.ctrlKey ? 0.01 : 0.002));
      const size = Math.max(this.W, this.D);
      this.cam.dist = Math.min(4 * size, Math.max(20 * this.cs, this.cam.dist * k));
      this.needsDraw = true;
    });
  }
}
