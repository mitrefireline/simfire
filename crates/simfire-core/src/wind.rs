//! Terrain-aware wind: a mass-conserving wind solver ported from WindNinja.
//!
//! Ported from WindNinja's conservation-of-mass solver (USFS RMRS Missoula Fire Sciences
//! Laboratory, <https://github.com/firelab/windninja>, commit
//! `121ca014f713a5001cc5bcba53f15ac1ae78cc88`; public domain under 17 U.S.C. 105, outside
//! contributions BSD-3-Clause). Files read: `ninja.cpp` (`simulate_wind`, `discretize`,
//! `setBoundaryConditions`, `solve`, `computeUVWField`, `interp_uvw`), `mesh.cpp`,
//! `element.cpp`, `preconditioner.cpp`, `initialize.cpp`, `domainAverageInitialization.cpp`
//! and `windProfile.cpp`. Only the domain-average initialization in a neutral atmosphere is
//! ported: no diurnal slope flows, no stability, no weather-station or weather-model
//! initialization, no momentum (OpenFOAM) solver.
//!
//! The method (Forthofer et al. 2014, Int. J. Wildland Fire 23:969-981):
//!
//! 1. A terrain-following mesh of hexahedra: one node column per DEM cell center, a fixed
//!    number of layers growing geometrically from the ground to a flat top a little above
//!    the highest terrain.
//! 2. An initial wind `u0`: the domain-average wind at the input height above ground
//!    everywhere, extended up and down each column by a neutral log profile.
//! 3. The mass-conserving field closest to `u0` (least squares, equal horizontal and
//!    vertical weights): `u = u0 + ½∇φ` with `∇·(½∇φ) = -∇·u0`, `φ = 0` on the sides and
//!    top (flow-through) and no correction to the normal flux at the ground. Trilinear finite
//!    elements with one-point quadrature give one sparse symmetric system, solved by
//!    conjugate gradients with a symmetric Gauss-Seidel preconditioner to WindNinja's
//!    stopping rule (residual 2-norm below 0.1 of the right-hand side's).
//! 4. Nodal gradients by inverse-distance "stress smoothing" from element centers, then the
//!    wind at the output height above each cell, by the log profile in the first layer or
//!    linear interpolation above it.
//!
//! The matrix depends only on the terrain and mesh, so a [`TerrainWind`] assembles it once
//! and [`TerrainWind::solve`] handles any number of winds. Everything runs in a fixed
//! order: results are deterministic and do not depend on the thread count.
//!
//! Units are SI: meters, m/s, and meteorological directions in degrees (the direction the
//! wind blows from, clockwise from grid north). Grids follow [`crate::Landscape`]: row 0 is
//! the northern edge. Directions are relative to grid north; a grid rotated from true north
//! needs its directions corrected by the caller.

use std::fmt;

use crate::Landscape;

/// 20 ft in meters: the fire-behavior reference height for open wind.
pub const HEIGHT_20FT: f64 = 6.096;

/// von Kármán constant.
const KARMAN: f64 = 0.4;
/// Twice Earth's angular velocity (1/s), for the Coriolis parameter.
const TWO_OMEGA: f64 = 1.4544e-4;
/// WindNinja's Monin-Obukhov length for a neutral atmosphere (m).
const NEUTRAL_OBUKHOV_LENGTH: f64 = 9999.0;
/// Horizontal and vertical weights of the variational adjustment (WindNinja's `alphaH` and,
/// with stability off, `alphaV`): `R = 1 / (2 α²)`.
const ALPHA: f64 = 1.0;
const R: f64 = 1.0 / (2.0 * ALPHA * ALPHA);

/// Elevations (m) the solver accepts: from below the Dead Sea shore to above Everest. A
/// value outside is almost always a nodata sentinel, which would put a cliff in the mesh.
pub const ELEVATION_RANGE: std::ops::RangeInclusive<f32> = -1000.0..=10000.0;

/// Surface roughness of the dominant vegetation (WindNinja's `vegetation` choice).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Roughness {
    /// Roughness length z0 (m).
    pub length: f64,
    /// Height of the roughness elements (m); input and output heights are above it.
    pub height: f64,
    /// Zero-plane displacement (m).
    pub displacement: f64,
}

impl Roughness {
    /// WindNinja's "grass": z0 = 0.01 m. Gives the open 20-ft wind that fire behavior
    /// models take, with no canopy sheltering (the engine applies its own wind adjustment).
    pub const GRASS: Self = Self {
        length: 0.01,
        height: 0.0,
        displacement: 0.0,
    };
    /// WindNinja's "brush": z0 = 0.43 m, 2.3 m tall, displacement 1.8 m.
    pub const BRUSH: Self = Self {
        length: 0.43,
        height: 2.3,
        displacement: 1.8,
    };
    /// WindNinja's "trees": z0 = 1 m, 15.4 m tall, displacement 12 m.
    pub const TREES: Self = Self {
        length: 1.0,
        height: 15.4,
        displacement: 12.0,
    };
}

/// Options for [`TerrainWind`]. The defaults are WindNinja's (for a mesh at the DEM's
/// resolution) with grass roughness and 20-ft input and output heights.
#[derive(Debug, Clone, PartialEq)]
pub struct WindConfig {
    /// Height of the input (domain-average) wind above the vegetation (m).
    pub input_height: f64,
    /// Height of the output wind above the vegetation (m).
    pub output_height: f64,
    pub roughness: Roughness,
    /// Latitude (degrees), for the Coriolis parameter that sets the boundary-layer height.
    pub latitude: f64,
    /// Horizontal mesh spacing (m). `None` uses the grid's cell size. A coarser mesh
    /// averages the elevation over blocks and interpolates the wind back to every cell.
    pub mesh_resolution: Option<f64>,
    /// Node layers in each column (WindNinja: 20).
    pub layers: usize,
    /// Growth ratio of successive layer thicknesses (WindNinja: 1.3).
    pub vertical_growth: f64,
    /// Ratio of the horizontal spacing to the first layer's thickness at the highest
    /// terrain (WindNinja: 400); with `layers` and `vertical_growth` it sets the domain top.
    pub max_aspect_ratio: f64,
    /// Conjugate-gradient stopping rule: residual 2-norm relative to the right-hand side's
    /// (WindNinja: 0.1).
    pub tolerance: f64,
    /// Iteration cap (WindNinja: 100,000).
    pub max_iterations: usize,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            input_height: HEIGHT_20FT,
            output_height: HEIGHT_20FT,
            roughness: Roughness::GRASS,
            latitude: 37.0,
            mesh_resolution: None,
            layers: 20,
            vertical_growth: 1.3,
            max_aspect_ratio: 400.0,
            tolerance: 0.1,
            max_iterations: 100_000,
        }
    }
}

/// Invalid input to the wind solver, or a solve that failed.
#[derive(Debug, Clone, PartialEq)]
pub enum WindError {
    /// A grid smaller than 3 x 3 mesh nodes, or layers fewer than 3.
    TooSmall { nx: usize, ny: usize, nz: usize },
    /// Elevation length doesn't match width x height.
    ShapeMismatch { expected: usize, got: usize },
    /// A non-finite elevation.
    NonFiniteElevation { index: usize },
    /// An elevation outside [`ELEVATION_RANGE`], usually a nodata sentinel (-9999, 32767)
    /// left in the DEM.
    ElevationOutOfRange { index: usize, value: f32 },
    /// A configuration value out of range.
    InvalidParameter { name: &'static str, value: f64 },
    /// The conjugate-gradient solve did not reach the tolerance.
    NotConverged { iterations: usize, residual: f64 },
    /// A mesh element turned inside out (its Jacobian is not positive).
    DegenerateElement { element: usize },
}

impl fmt::Display for WindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooSmall { nx, ny, nz } => {
                write!(
                    f,
                    "wind mesh {nx}x{ny}x{nz} is too small (need at least 3 each)"
                )
            }
            Self::ShapeMismatch { expected, got } => {
                write!(f, "elevation has {got} cells, expected {expected}")
            }
            Self::NonFiniteElevation { index } => {
                write!(f, "elevation at cell {index} is not finite")
            }
            Self::ElevationOutOfRange { index, value } => write!(
                f,
                "elevation {value} m at cell {index} is outside {:?} m (a nodata value?)",
                ELEVATION_RANGE
            ),
            Self::InvalidParameter { name, value } => write!(f, "invalid {name}: {value}"),
            Self::NotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "wind solve did not converge: relative residual {residual} after {iterations} iterations"
            ),
            Self::DegenerateElement { element } => {
                write!(f, "wind mesh element {element} has a non-positive Jacobian")
            }
        }
    }
}

impl std::error::Error for WindError {}

/// The 20-ft (output-height) wind on the input grid.
#[derive(Debug, Clone, PartialEq)]
pub struct WindField {
    /// Horizontal wind speed (m/s), row-major, row 0 north.
    pub speed: Vec<f32>,
    /// Direction the wind blows from, degrees clockwise from grid north, in [0, 360).
    pub direction: Vec<f32>,
    /// Conjugate-gradient iterations taken.
    pub iterations: usize,
    /// Final relative residual.
    pub residual: f64,
}

/// Neighbor offsets (dk, di, dj) of a node's row in the upper triangle of the stiffness
/// matrix, in WindNinja's storage order: the diagonal first, then increasing column.
const UPPER: [(isize, isize, isize); 14] = [
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
];

/// Local node `l` of an element sits at (dk, di, dj) from its node 0 (WindNinja's ordering:
/// counterclockwise from the south-west corner, bottom face then top).
const LOCAL: [(usize, usize, usize); 8] = [
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, 1),
    (0, 1, 0),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, 1),
    (1, 1, 0),
];

/// Signs of the reference coordinates (u along x, v along y, w along z) at each local node.
const SU: [f64; 8] = [-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0];
const SV: [f64; 8] = [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0];
const SW: [f64; 8] = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];

/// A terrain-following mesh with its assembled stiffness matrix, ready to solve for any
/// domain-average wind.
#[derive(Debug, Clone)]
pub struct TerrainWind {
    config: WindConfig,
    /// Input grid (output of [`Self::solve`]).
    width: usize,
    height: usize,
    cell_size: f64,
    /// Mesh nodes per row, rows, layers; horizontal spacing.
    nx: usize,
    ny: usize,
    nz: usize,
    res: f64,
    /// Ground elevation per mesh column, south row first.
    ground: Vec<f64>,
    /// Node elevations (m), index `k * nx * ny + i * nx + j`, row `i` = 0 south.
    z: Vec<f64>,
    /// Upper-triangle stiffness rows, one per node, in [`UPPER`] order. Boundary (Dirichlet)
    /// rows are the identity, and entries coupling to boundary nodes are zero.
    stiffness: Vec<[f64; 14]>,
    /// Sum of the stress-smoothing weights at each node.
    smoothing_weight: Vec<f64>,
    /// Nodes not on a flow-through boundary (their φ is solved for).
    free: Vec<bool>,
}

impl TerrainWind {
    /// Mesh and assemble the solver for `landscape`'s elevation.
    pub fn from_landscape(landscape: &Landscape, config: WindConfig) -> Result<Self, WindError> {
        Self::new(
            landscape.elevation(),
            landscape.width(),
            landscape.height(),
            landscape.cell_size(),
            config,
        )
    }

    /// Mesh and assemble the solver for an elevation grid (m, row-major, row 0 north).
    pub fn new(
        elevation: &[f32],
        width: usize,
        height: usize,
        cell_size: f64,
        config: WindConfig,
    ) -> Result<Self, WindError> {
        check_config(&config, cell_size)?;
        if elevation.len() != width * height {
            return Err(WindError::ShapeMismatch {
                expected: width * height,
                got: elevation.len(),
            });
        }
        if let Some(index) = elevation.iter().position(|e| !e.is_finite()) {
            return Err(WindError::NonFiniteElevation { index });
        }
        if let Some(index) = elevation.iter().position(|e| !ELEVATION_RANGE.contains(e)) {
            return Err(WindError::ElevationOutOfRange {
                index,
                value: elevation[index],
            });
        }
        let res = config.mesh_resolution.unwrap_or(cell_size).max(cell_size);
        let (nx, ny, ground) = if res > cell_size {
            coarsen(elevation, width, height, cell_size, res)
        } else {
            let mut g = vec![0.0; width * height];
            for r in 0..height {
                let i = height - 1 - r;
                for c in 0..width {
                    g[i * width + c] = elevation[r * width + c] as f64;
                }
            }
            (width, height, g)
        };
        let nz = config.layers;
        if nx < 3 || ny < 3 || nz < 3 {
            return Err(WindError::TooSmall { nx, ny, nz });
        }

        // Domain top: WindNinja's Mesh::compute_domain_height.
        let rough_h = config.roughness.height;
        let g = config.vertical_growth;
        let first = res / config.max_aspect_ratio;
        let mut top = first * (g.powf(nz as f64) - 1.0) / (g - 1.0);
        top = top.max(3.0 * (config.output_height + rough_h));
        top = top.max(3.0 * (config.input_height + rough_h));
        // The peak of the full-resolution DEM, as WindNinja takes it before it resamples
        // the DEM to the mesh (Mesh::compute_domain_height, then buildStandardMesh). On a
        // coarse mesh the block means sit below it.
        let peak = elevation
            .iter()
            .map(|&e| e as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        top += peak;

        // Layer heights: Mesh::get_z.
        let layer = nx * ny;
        let mut z = vec![0.0; layer * nz];
        let base = g.powi(1 - nz as i32);
        for k in 0..nz {
            let frac = if k == 0 {
                0.0
            } else {
                (g.powi(k as i32 - nz as i32 + 1) - base) / (1.0 - base)
            };
            for (n, &e) in ground.iter().enumerate() {
                z[k * layer + n] = if k == 0 { e } else { (top - e) * frac + e };
            }
        }

        let mut tw = Self {
            config,
            width,
            height,
            cell_size,
            nx,
            ny,
            nz,
            res,
            ground,
            z,
            stiffness: Vec::new(),
            smoothing_weight: Vec::new(),
            free: Vec::new(),
        };
        tw.assemble()?;
        Ok(tw)
    }

    /// Mesh nodes (columns, rows, layers).
    pub fn mesh_shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Horizontal mesh spacing (m).
    pub fn mesh_resolution(&self) -> f64 {
        self.res
    }

    pub fn config(&self) -> &WindConfig {
        &self.config
    }

    #[inline]
    fn node(&self, k: usize, i: usize, j: usize) -> usize {
        (k * self.ny + i) * self.nx + j
    }

    fn is_boundary(&self, k: usize, i: usize, j: usize) -> bool {
        j == 0 || j == self.nx - 1 || i == 0 || i == self.ny - 1 || k == self.nz - 1
    }

    fn elements(&self) -> usize {
        (self.nx - 1) * (self.ny - 1) * (self.nz - 1)
    }

    /// Element `e`'s (k, i, j) of its node 0.
    #[inline]
    fn element_origin(&self, e: usize) -> (usize, usize, usize) {
        let per_layer = (self.nx - 1) * (self.ny - 1);
        let k = e / per_layer;
        let rest = e - k * per_layer;
        let i = rest / (self.nx - 1);
        (k, i, rest - i * (self.nx - 1))
    }

    /// Global node numbers of element `e`'s eight local nodes.
    #[inline]
    fn element_nodes(&self, e: usize) -> [usize; 8] {
        let (k, i, j) = self.element_origin(e);
        LOCAL.map(|(dk, di, dj)| self.node(k + dk, i + di, j + dj))
    }

    /// Shape-function gradients (d/dx, d/dy, d/dz per local node), the Jacobian determinant
    /// and the physical position at element `e`'s center (its one quadrature point).
    fn element_geometry(&self, e: usize) -> Result<Geometry, WindError> {
        let nodes = self.element_nodes(e);
        let (_, i0, j0) = self.element_origin(e);
        let mut jac = [[0.0f64; 3]; 3];
        let mut center = [0.0f64; 3];
        for (l, &n) in nodes.iter().enumerate() {
            let (_, di, dj) = LOCAL[l];
            let x = ((j0 + dj) as f64 + 0.5) * self.res;
            let y = ((i0 + di) as f64 + 0.5) * self.res;
            let pos = [x, y, self.z[n]];
            let d = [0.125 * SU[l], 0.125 * SV[l], 0.125 * SW[l]];
            for a in 0..3 {
                center[a] += 0.125 * pos[a];
                for b in 0..3 {
                    jac[a][b] += d[b] * pos[a];
                }
            }
        }
        let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
            - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
            + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
        if det.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(WindError::DegenerateElement { element: e });
        }
        let inv = [
            [
                (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det,
                (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det,
                (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det,
            ],
            [
                (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det,
                (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det,
                (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det,
            ],
            [
                (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det,
                (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det,
                (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det,
            ],
        ];
        let mut grad = [[0.0f64; 8]; 3];
        for l in 0..8 {
            let d = [0.125 * SU[l], 0.125 * SV[l], 0.125 * SW[l]];
            for a in 0..3 {
                grad[a][l] = inv[0][a] * d[0] + inv[1][a] * d[1] + inv[2][a] * d[2];
            }
        }
        Ok(Geometry {
            nodes,
            grad,
            det,
            center,
        })
    }

    /// Assemble the stiffness matrix (ninja::discretize), apply the flow-through boundary
    /// conditions (ninja::setBoundaryConditions) and the stress-smoothing weights.
    fn assemble(&mut self) -> Result<(), WindError> {
        let n_nodes = self.z.len();
        let mut stiff = vec![[0.0f64; 14]; n_nodes];
        let mut weight = vec![0.0f64; n_nodes];
        // Stencil slot of local node b in local node a's upper row (None if b's column
        // comes before a's).
        let slot: [[Option<usize>; 8]; 8] = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                let (ka, ia, ja) = LOCAL[a];
                let (kb, ib, jb) = LOCAL[b];
                let d = (
                    kb as isize - ka as isize,
                    ib as isize - ia as isize,
                    jb as isize - ja as isize,
                );
                UPPER.iter().position(|&o| o == d)
            })
        });
        for e in 0..self.elements() {
            let geo = self.element_geometry(e)?;
            // One-point quadrature: weight 8, so S = 8 det (∇N R ∇N).
            let w = 8.0 * geo.det;
            for (a, (&na, slots)) in geo.nodes.iter().zip(&slot).enumerate() {
                for (b, &sl) in slots.iter().enumerate() {
                    let Some(sl) = sl else { continue };
                    let s = w
                        * R
                        * (geo.grad[0][a] * geo.grad[0][b]
                            + geo.grad[1][a] * geo.grad[1][b]
                            + geo.grad[2][a] * geo.grad[2][b]);
                    stiff[na][sl] += s;
                }
                let (_, nrow, ncol) = self.position(na);
                let dx = ((ncol as f64) + 0.5) * self.res - geo.center[0];
                let dy = ((nrow as f64) + 0.5) * self.res - geo.center[1];
                let dz = self.z[na] - geo.center[2];
                weight[na] += 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
            }
        }
        // Flow-through (Dirichlet, φ = 0) on the sides and top: identity rows, zero columns.
        let mut free = vec![false; n_nodes];
        for k in 0..self.nz {
            for i in 0..self.ny {
                for j in 0..self.nx {
                    let n = self.node(k, i, j);
                    if self.is_boundary(k, i, j) {
                        stiff[n] = [0.0; 14];
                        stiff[n][0] = 1.0;
                        continue;
                    }
                    free[n] = true;
                    for (s, &(dk, di, dj)) in UPPER.iter().enumerate().skip(1) {
                        let (kk, ii, jj) = (k as isize + dk, i as isize + di, j as isize + dj);
                        // Interior nodes have all 26 neighbors in range.
                        if self.is_boundary(kk as usize, ii as usize, jj as usize) {
                            stiff[n][s] = 0.0;
                        }
                    }
                }
            }
        }
        self.stiffness = stiff;
        self.smoothing_weight = weight;
        self.free = free;
        Ok(())
    }

    #[inline]
    fn position(&self, n: usize) -> (usize, usize, usize) {
        let layer = self.nx * self.ny;
        let k = n / layer;
        let rest = n - k * layer;
        (k, rest / self.nx, rest % self.nx)
    }

    /// Linear index offset of each upper stencil slot.
    fn offsets(&self) -> [usize; 14] {
        let (nx, layer) = (self.nx as isize, (self.nx * self.ny) as isize);
        UPPER.map(|(dk, di, dj)| (dk * layer + di * nx + dj) as usize)
    }

    /// y = A x with the symmetric matrix stored as upper rows. Each y[n] gathers its row's
    /// upper entries, then the entries of lower rows that point at n, in a fixed order, so
    /// the result does not depend on threading.
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let off = self.offsets();
        let layer = self.nx * self.ny;
        let row_of = |n: usize| -> f64 {
            if !self.free[n] {
                return x[n];
            }
            let row = &self.stiffness[n];
            let mut acc = row[0] * x[n];
            for s in 1..14 {
                acc += row[s] * x[n + off[s]];
            }
            // Lower rows: slots 1-4 stay in the layer; 5-13 come from the layer below.
            let last = if n >= layer { 14 } else { 5 };
            for (s, &o) in off.iter().enumerate().take(last).skip(1) {
                let m = n - o;
                acc += self.stiffness[m][s] * x[m];
            }
            acc
        };
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            y.par_chunks_mut(4096).enumerate().for_each(|(c, chunk)| {
                for (t, v) in chunk.iter_mut().enumerate() {
                    *v = row_of(c * 4096 + t);
                }
            });
        }
        #[cfg(not(feature = "parallel"))]
        for (n, v) in y.iter_mut().enumerate() {
            *v = row_of(n);
        }
    }

    /// Symmetric Gauss-Seidel preconditioner (WindNinja's SSOR with ω = 1): solve
    /// (D + L) D⁻¹ (D + U) z = r. Sequential, in node order.
    fn precondition(&self, r: &[f64], z: &mut [f64], scratch: &mut [f64]) {
        let off = self.offsets();
        scratch.copy_from_slice(r);
        // Forward: (I + L D⁻¹) y = r, with L D⁻¹ applied as rows of its transpose.
        for n in 0..scratch.len() {
            if !self.free[n] {
                continue;
            }
            let yn = scratch[n];
            let row = &self.stiffness[n];
            let inv_d = 1.0 / row[0];
            for s in 1..14 {
                scratch[n + off[s]] -= yn * (row[s] * inv_d);
            }
        }
        // Backward: (D + U) z = y.
        for n in (0..scratch.len()).rev() {
            let row = &self.stiffness[n];
            let mut v = scratch[n];
            if self.free[n] {
                for s in 1..14 {
                    v -= row[s] * z[n + off[s]];
                }
            }
            z[n] = v / row[0];
        }
    }

    /// Preconditioned conjugate gradients from x = 0 (ninja::solve).
    fn conjugate_gradient(&self, b: &[f64], x: &mut [f64]) -> Result<(usize, f64), WindError> {
        let n = b.len();
        x.iter_mut().for_each(|v| *v = 0.0);
        let mut r = b.to_vec();
        let mut z = vec![0.0; n];
        let mut p = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut scratch = vec![0.0; n];
        let mut normb = norm(b);
        if normb == 0.0 {
            normb = 1.0;
        }
        let tol = self.config.tolerance;
        let mut resid = norm(&r) / normb;
        if resid <= tol {
            return Ok((0, resid));
        }
        let mut rho_old = 0.0;
        for it in 1..=self.config.max_iterations {
            self.precondition(&r, &mut z, &mut scratch);
            let rho = dot(&z, &r);
            if it == 1 {
                p.copy_from_slice(&z);
            } else {
                let beta = rho / rho_old;
                for (pi, zi) in p.iter_mut().zip(&z) {
                    *pi = zi + beta * *pi;
                }
            }
            self.matvec(&p, &mut q);
            let alpha = rho / dot(&p, &q);
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * q[i];
            }
            resid = norm(&r) / normb;
            if resid <= tol {
                return Ok((it, resid));
            }
            rho_old = rho;
        }
        Err(WindError::NotConverged {
            iterations: self.config.max_iterations,
            residual: resid,
        })
    }

    /// The wind at the output height for a domain-average wind of `speed` (m/s) at the
    /// input height, blowing from `wind_from` (degrees clockwise from grid north).
    pub fn solve(&self, speed: f64, wind_from: f64) -> Result<WindField, WindError> {
        if !(speed.is_finite() && speed >= 0.0) {
            return Err(WindError::InvalidParameter {
                name: "speed",
                value: speed,
            });
        }
        if !wind_from.is_finite() {
            return Err(WindError::InvalidParameter {
                name: "wind_from",
                value: wind_from,
            });
        }
        let cells = self.width * self.height;
        if speed == 0.0 {
            return Ok(WindField {
                speed: vec![0.0; cells],
                direction: vec![direction_f32(wind_from); cells],
                iterations: 0,
                residual: 0.0,
            });
        }
        let profile = Profile::new(&self.config, speed);
        let (u_in, v_in) = from_to_uv(speed, wind_from);
        // Initial field: the log profile above each column's ground, w0 = 0.
        let n_nodes = self.z.len();
        let layer = self.nx * self.ny;
        let mut u0 = vec![0.0; n_nodes];
        let mut v0 = vec![0.0; n_nodes];
        for k in 0..self.nz {
            for c in 0..layer {
                let n = k * layer + c;
                let f = profile.factor(self.z[n] - self.ground[c]);
                u0[n] = u_in * f;
                v0[n] = v_in * f;
            }
        }
        // Right-hand side: ∫ N ∇·u0 (one-point quadrature), zero on Dirichlet rows.
        let mut b = vec![0.0; n_nodes];
        for e in 0..self.elements() {
            let geo = self.element_geometry(e)?;
            let mut h = 0.0;
            for l in 0..8 {
                let n = geo.nodes[l];
                h += geo.grad[0][l] * u0[n] + geo.grad[1][l] * v0[n];
            }
            // QE = WT N H det with WT = 8, N = 1/8 at the center.
            let q = h * geo.det;
            for &n in &geo.nodes {
                b[n] += q;
            }
        }
        for k in 0..self.nz {
            for i in 0..self.ny {
                for j in 0..self.nx {
                    if self.is_boundary(k, i, j) {
                        b[self.node(k, i, j)] = 0.0;
                    }
                }
            }
        }
        let mut phi = vec![0.0; n_nodes];
        let (iterations, residual) = self.conjugate_gradient(&b, &mut phi)?;

        // Horizontal nodal gradients of φ by stress smoothing (w is not output).
        let mut gx = vec![0.0; n_nodes];
        let mut gy = vec![0.0; n_nodes];
        for e in 0..self.elements() {
            let geo = self.element_geometry(e)?;
            let mut d = [0.0; 2];
            for l in 0..8 {
                let p = phi[geo.nodes[l]];
                d[0] += geo.grad[0][l] * p;
                d[1] += geo.grad[1][l] * p;
            }
            for &n in &geo.nodes {
                let (_, row, col) = self.position(n);
                let dx = ((col as f64) + 0.5) * self.res - geo.center[0];
                let dy = ((row as f64) + 0.5) * self.res - geo.center[1];
                let dz = self.z[n] - geo.center[2];
                let w = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
                gx[n] += w * d[0];
                gy[n] += w * d[1];
            }
        }
        // u = u0 + R dφ/dx, v = v0 + R dφ/dy at every node.
        let mut u = u0;
        let mut v = v0;
        for n in 0..n_nodes {
            let wsum = self.smoothing_weight[n];
            u[n] += R * gx[n] / wsum;
            v[n] += R * gy[n] / wsum;
        }

        // Interpolate to the output height in each column (ninja::interp_uvw).
        let target = self.config.output_height + self.config.roughness.height;
        let mut mu = vec![0.0f64; layer];
        let mut mv = vec![0.0f64; layer];
        for c in 0..layer {
            let z0 = self.z[c];
            let mut k = 1;
            let (mut h1, mut h2) = (0.0, 0.0);
            while h2 < target {
                if k >= self.nz {
                    break;
                }
                h2 = self.z[k * layer + c] - z0;
                h1 = self.z[(k - 1) * layer + c] - z0;
                k += 1;
            }
            k -= 1;
            let (n1, n0) = (k * layer + c, (k - 1) * layer + c);
            if k <= 1 {
                // Log profile through the first layer node.
                let f = profile.first_layer_factor(h2, target);
                mu[c] = u[n1] * f;
                mv[c] = v[n1] * f;
            } else {
                let t = (target - h1) / (h2 - h1);
                mu[c] = u[n0] + (u[n1] - u[n0]) * t;
                mv[c] = v[n0] + (v[n1] - v[n0]) * t;
            }
        }

        // Back to the input grid (row 0 north).
        let mut speed_out = vec![0.0f32; cells];
        let mut dir_out = vec![0.0f32; cells];
        if self.nx == self.width && self.ny == self.height {
            for r in 0..self.height {
                let i = self.height - 1 - r;
                for c in 0..self.width {
                    let (s, d) = uv_to_speed_from(mu[i * self.nx + c], mv[i * self.nx + c]);
                    speed_out[r * self.width + c] = s as f32;
                    dir_out[r * self.width + c] = direction_f32(d);
                }
            }
        } else {
            // Bilinear in u and v between coarse node centers, clamped at the edges.
            let ratio = self.cell_size / self.res;
            for r in 0..self.height {
                // Distance from the southern edge of the grid, in mesh spacings.
                let ys = ((self.height - 1 - r) as f64 + 0.5) * ratio - 0.5;
                let (i0, ty) = bracket(ys, self.ny);
                for c in 0..self.width {
                    let xs = (c as f64 + 0.5) * ratio - 0.5;
                    let (j0, tx) = bracket(xs, self.nx);
                    let at = |f: &[f64]| {
                        let a = f[i0 * self.nx + j0] * (1.0 - tx) + f[i0 * self.nx + j0 + 1] * tx;
                        let b = f[(i0 + 1) * self.nx + j0] * (1.0 - tx)
                            + f[(i0 + 1) * self.nx + j0 + 1] * tx;
                        a * (1.0 - ty) + b * ty
                    };
                    let (s, d) = uv_to_speed_from(at(&mu), at(&mv));
                    speed_out[r * self.width + c] = s as f32;
                    dir_out[r * self.width + c] = direction_f32(d);
                }
            }
        }
        Ok(WindField {
            speed: speed_out,
            direction: dir_out,
            iterations,
            residual,
        })
    }
}

struct Geometry {
    nodes: [usize; 8],
    grad: [[f64; 8]; 3],
    det: f64,
    center: [f64; 3],
}

/// Index of the lower bracketing node and the fraction toward the next, clamped so a
/// position outside the node range takes the edge value.
fn bracket(pos: f64, n: usize) -> (usize, f64) {
    let p = pos.clamp(0.0, (n - 1) as f64);
    let i = (p.floor() as usize).min(n - 2);
    (i, p - i as f64)
}

fn check_config(c: &WindConfig, cell_size: f64) -> Result<(), WindError> {
    let bad = |name: &'static str, value: f64| Err(WindError::InvalidParameter { name, value });
    if !(cell_size.is_finite() && cell_size > 0.0) {
        return bad("cell_size", cell_size);
    }
    if !(c.input_height.is_finite() && c.input_height > 0.0) {
        return bad("input_height", c.input_height);
    }
    if !(c.output_height.is_finite() && c.output_height > 0.0) {
        return bad("output_height", c.output_height);
    }
    let rough = c.roughness;
    if !(rough.length.is_finite() && rough.length > 0.0) {
        return bad("roughness length", rough.length);
    }
    if !(rough.height.is_finite() && rough.height >= 0.0) {
        return bad("roughness height", rough.height);
    }
    if !(rough.displacement.is_finite()
        && rough.displacement >= 0.0
        && rough.displacement <= c.input_height + rough.height - rough.length)
    {
        return bad("roughness displacement", rough.displacement);
    }
    if !(c.latitude.is_finite() && c.latitude.abs() <= 90.0) {
        return bad("latitude", c.latitude);
    }
    if let Some(m) = c.mesh_resolution
        && !(m.is_finite() && m > 0.0)
    {
        return bad("mesh_resolution", m);
    }
    if !(c.vertical_growth.is_finite() && c.vertical_growth > 1.0) {
        return bad("vertical_growth", c.vertical_growth);
    }
    if !(c.max_aspect_ratio.is_finite() && c.max_aspect_ratio > 0.0) {
        return bad("max_aspect_ratio", c.max_aspect_ratio);
    }
    if !(c.tolerance.is_finite() && c.tolerance > 0.0) {
        return bad("tolerance", c.tolerance);
    }
    if c.max_iterations == 0 {
        return bad("max_iterations", 0.0);
    }
    Ok(())
}

/// Average the elevation over blocks of `res` meters: mesh columns at the centers of
/// `floor(extent / res)` blocks, anchored at the south-west corner as in WindNinja. Each
/// block averages the cells whose centers fall in it (the last block takes any remainder).
fn coarsen(
    elevation: &[f32],
    width: usize,
    height: usize,
    cell: f64,
    res: f64,
) -> (usize, usize, Vec<f64>) {
    let nx = ((width as f64 * cell / res) as usize).max(1);
    let ny = ((height as f64 * cell / res) as usize).max(1);
    let mut sum = vec![0.0f64; nx * ny];
    let mut count = vec![0u32; nx * ny];
    for r in 0..height {
        let ys = (height - 1 - r) as f64 + 0.5; // cells from the south edge
        let i = ((ys * cell / res) as usize).min(ny - 1);
        for c in 0..width {
            let j = (((c as f64 + 0.5) * cell / res) as usize).min(nx - 1);
            sum[i * nx + j] += elevation[r * width + c] as f64;
            count[i * nx + j] += 1;
        }
    }
    let ground = sum
        .iter()
        .zip(&count)
        .map(|(s, &n)| s / n.max(1) as f64)
        .collect();
    (nx, ny, ground)
}

/// (u, v) components (m/s, eastward and northward) of a wind blowing from `from` degrees.
fn from_to_uv(speed: f64, from: f64) -> (f64, f64) {
    let rad = from.to_radians();
    (-speed * rad.sin(), -speed * rad.cos())
}

/// A direction in degrees as f32 in [0, 360). Rounding to f32 can carry an angle just
/// below 360 (or `rem_euclid` of a tiny negative angle) up to exactly 360.0, which is 0.
fn direction_f32(degrees: f64) -> f32 {
    let d = degrees.rem_euclid(360.0) as f32;
    if d >= 360.0 { 0.0 } else { d }
}

/// (speed, from-direction in degrees in [0, 360)) of a horizontal wind (u, v).
fn uv_to_speed_from(u: f64, v: f64) -> (f64, f64) {
    let speed = u.hypot(v);
    if u == 0.0 && v == 0.0 {
        return (0.0, 0.0);
    }
    let mut a = -(u.atan2(-v));
    if a < 0.0 {
        a += std::f64::consts::TAU;
    }
    let d = a.to_degrees();
    (speed, if d >= 360.0 { d - 360.0 } else { d })
}

/// WindNinja's neutral Monin-Obukhov profile (windProfile::getWindSpeed with
/// `monin_obukov_similarity`), as a factor on the input wind.
struct Profile {
    rough: Roughness,
    input_height: f64,
    abl_height: f64,
}

impl Profile {
    fn new(c: &WindConfig, speed: f64) -> Self {
        let rough = c.roughness;
        // Neutral boundary-layer height 0.2 u*/f (initializeBoundaryLayer).
        let mut f = (TWO_OMEGA * c.latitude.to_radians().sin()).abs();
        if f == 0.0 {
            f = 1e-8;
        }
        let u_star = speed * KARMAN
            / ((c.input_height + rough.height - rough.displacement) / rough.length).ln();
        Self {
            rough,
            input_height: c.input_height,
            abl_height: 0.2 * u_star / f,
        }
    }

    /// Profile wind at `agl` meters above the ground for unit input wind at
    /// `input_height` above the vegetation.
    fn factor(&self, agl: f64) -> f64 {
        profile_speed(1.0, agl, self.input_height, self.rough, self.abl_height)
    }

    /// Factor from the wind at the first mesh layer (`h2` above ground) to `target` above
    /// ground (the output height plus the roughness height), as in ninja::interp_uvw.
    fn first_layer_factor(&self, h2: f64, target: f64) -> f64 {
        profile_speed(
            1.0,
            target,
            h2 - self.rough.height,
            self.rough,
            self.abl_height,
        )
    }
}

fn profile_speed(input: f64, agl: f64, input_height: f64, rough: Roughness, abl: f64) -> f64 {
    if agl == 0.0 {
        return 0.0;
    }
    let z0 = rough.length;
    let zin = input_height + rough.height - rough.displacement;
    if zin < 3.0 * z0 {
        return input * (agl / (zin + rough.displacement));
    }
    if agl < rough.displacement + 7.0 * z0 {
        let at7 = monin_obukhov(7.0 * z0, input, zin, z0);
        return at7 * (agl / (7.0 * z0 + rough.displacement));
    }
    if agl < rough.displacement + abl {
        return monin_obukhov(agl - rough.displacement, input, zin, z0);
    }
    if abl <= 0.0 {
        0.0
    } else {
        monin_obukhov(abl, input, zin, z0)
    }
}

fn monin_obukhov(z: f64, u1: f64, z1: f64, z0: f64) -> f64 {
    let z = if z / z0 < 1.0 { z0 } else { z };
    let l = NEUTRAL_OBUKHOV_LENGTH;
    // Stable-branch stability function of Van Ulden and Holtslag (1985), which WindNinja
    // also applies to its "neutral" L = 9999 m.
    let psi = |zl: f64| -17.0 * (1.0 - (-0.29 * zl).exp());
    u1 * ((z / z0).ln() - psi(z / l)) / ((z1 / z0).ln() - psi(z1 / l))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
