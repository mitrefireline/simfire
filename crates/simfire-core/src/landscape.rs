//! Gridded landscape: fuels, terrain and canopy on a square-cell projected grid.
//!
//! Rows run north to south (row 0 is the northern edge), columns west to east, matching
//! GeoTIFF/raster conventions. Cells must be square and in meters: reproject geographic
//! data to an equal-area or UTM grid first (LANDFIRE's native Albers grid works as-is).

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum LandscapeError {
    ShapeMismatch {
        layer: &'static str,
        expected: usize,
        got: usize,
    },
    InvalidCellSize(f64),
    Empty,
    /// A generator parameter out of range (see [`crate::procgen::generate`]).
    InvalidParameter {
        name: &'static str,
        value: f64,
    },
}

impl fmt::Display for LandscapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch {
                layer,
                expected,
                got,
            } => {
                write!(f, "layer '{layer}' has {got} cells, expected {expected}")
            }
            Self::InvalidCellSize(c) => write!(f, "cell size must be positive and finite, got {c}"),
            Self::Empty => write!(f, "landscape must have at least one cell"),
            Self::InvalidParameter { name, value } => write!(f, "invalid {name}: {value}"),
        }
    }
}

impl std::error::Error for LandscapeError {}

#[derive(Debug, Clone)]
pub struct Landscape {
    width: usize,
    height: usize,
    cell_size: f64,
    /// Fire behavior fuel model number per cell (see [`crate::FuelCatalog`]).
    pub(crate) fuel: Vec<u8>,
    /// Elevation (m).
    pub(crate) elevation: Vec<f32>,
    /// Canopy cover (fraction 0-1).
    pub(crate) canopy_cover: Vec<f32>,
    /// Canopy height (m).
    pub(crate) canopy_height: Vec<f32>,
    /// Canopy base height (m); with bulk density, enables crown fire.
    pub(crate) canopy_base_height: Vec<f32>,
    /// Canopy bulk density (kg/m³); 0 where there is no crown fuel.
    pub(crate) canopy_bulk_density: Vec<f32>,
    /// Derived: tangent of slope (rise/run).
    pub(crate) tan_slope: Vec<f32>,
    /// Derived: azimuth of steepest ascent, radians clockwise from north.
    pub(crate) upslope: Vec<f32>,
}

impl Landscape {
    /// Build a landscape from row-major layers of `width * height` cells.
    /// Canopy layers default to zero (no canopy) when `None`.
    pub fn new(
        width: usize,
        height: usize,
        cell_size: f64,
        fuel: Vec<u8>,
        elevation: Vec<f32>,
        canopy_cover: Option<Vec<f32>>,
        canopy_height: Option<Vec<f32>>,
    ) -> Result<Self, LandscapeError> {
        let n = width * height;
        if n == 0 {
            return Err(LandscapeError::Empty);
        }
        if !(cell_size.is_finite() && cell_size > 0.0) {
            return Err(LandscapeError::InvalidCellSize(cell_size));
        }
        let check = |layer: &'static str, len: usize| {
            if len == n {
                Ok(())
            } else {
                Err(LandscapeError::ShapeMismatch {
                    layer,
                    expected: n,
                    got: len,
                })
            }
        };
        check("fuel", fuel.len())?;
        check("elevation", elevation.len())?;
        let canopy_cover = canopy_cover.unwrap_or_else(|| vec![0.0; n]);
        let canopy_height = canopy_height.unwrap_or_else(|| vec![0.0; n]);
        check("canopy_cover", canopy_cover.len())?;
        check("canopy_height", canopy_height.len())?;
        let mut land = Self {
            width,
            height,
            cell_size,
            fuel,
            elevation,
            canopy_cover,
            canopy_height,
            canopy_base_height: vec![0.0; n],
            canopy_bulk_density: vec![0.0; n],
            tan_slope: vec![0.0; n],
            upslope: vec![0.0; n],
        };
        land.compute_terrain();
        Ok(land)
    }

    /// Add crown fuel layers: canopy base height (m) and canopy bulk density (kg/m³).
    /// Without them (the default) the landscape cannot carry crown fire.
    pub fn with_crown_fuels(
        mut self,
        base_height: Vec<f32>,
        bulk_density: Vec<f32>,
    ) -> Result<Self, LandscapeError> {
        let n = self.len();
        for (layer, len) in [
            ("canopy_base_height", base_height.len()),
            ("canopy_bulk_density", bulk_density.len()),
        ] {
            if len != n {
                return Err(LandscapeError::ShapeMismatch {
                    layer,
                    expected: n,
                    got: len,
                });
            }
        }
        self.canopy_base_height = base_height;
        self.canopy_bulk_density = bulk_density;
        Ok(self)
    }

    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        self.height
    }
    pub fn cell_size(&self) -> f64 {
        self.cell_size
    }
    pub fn len(&self) -> usize {
        self.width * self.height
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn fuel(&self) -> &[u8] {
        &self.fuel
    }
    pub fn elevation(&self) -> &[f32] {
        &self.elevation
    }
    pub fn canopy_cover(&self) -> &[f32] {
        &self.canopy_cover
    }
    pub fn canopy_height(&self) -> &[f32] {
        &self.canopy_height
    }
    pub fn canopy_base_height(&self) -> &[f32] {
        &self.canopy_base_height
    }
    pub fn canopy_bulk_density(&self) -> &[f32] {
        &self.canopy_bulk_density
    }
    pub fn tan_slope(&self) -> &[f32] {
        &self.tan_slope
    }
    pub fn upslope(&self) -> &[f32] {
        &self.upslope
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    /// Slope and aspect with Horn's (1981) 3x3 method, clamping at the edges.
    fn compute_terrain(&mut self) {
        let (w, h, c) = (
            self.width as isize,
            self.height as isize,
            self.cell_size as f32,
        );
        let z = |x: isize, y: isize| {
            self.elevation[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize]
        };
        for y in 0..h {
            for x in 0..w {
                let (a, b, cc) = (z(x - 1, y - 1), z(x, y - 1), z(x + 1, y - 1));
                let (d, f) = (z(x - 1, y), z(x + 1, y));
                let (g, hh, i) = (z(x - 1, y + 1), z(x, y + 1), z(x + 1, y + 1));
                let dz_east = ((cc + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * c);
                // Rows increase southward, so north is -y.
                let dz_north = ((a + 2.0 * b + cc) - (g + 2.0 * hh + i)) / (8.0 * c);
                let k = (y * w + x) as usize;
                self.tan_slope[k] = dz_east.hypot(dz_north);
                self.upslope[k] = dz_east.atan2(dz_north).rem_euclid(std::f32::consts::TAU);
            }
        }
    }
}
