"""Scenarios: a landscape plus where it is on Earth and where it came from.

A saved scenario is a directory with ``landscape.tif`` (bands: fuel, elevation m,
canopy cover fraction, canopy height m, canopy base height m, canopy bulk density kg/m³) and
``scenario.json`` (name, CRS, provenance). Bundles from before crown fire have only the first
four bands and load without crown fuels.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simfire._core import Landscape, Simulation

BANDS = (
    "fuel",
    "elevation",
    "canopy_cover",
    "canopy_height",
    "canopy_base_height",
    "canopy_bulk_density",
)

#: Map LANDFIRE band-name fragments to scenario layers, with unit scaling to SI.
_LANDFIRE_LAYERS = {
    "FBFM40": ("fuel", 1.0),
    "FBFM13": ("fuel", 1.0),
    "Elev": ("elevation", 1.0),  # m
    "_CC": ("canopy_cover", 0.01),  # percent -> fraction
    "_CH": ("canopy_height", 0.1),  # m * 10 -> m
    "_CBH": ("canopy_base_height", 0.1),  # m * 10 -> m
    "_CBD": ("canopy_bulk_density", 0.01),  # kg/m^3 * 100 -> kg/m^3
}


#: Largest grid convergence (angle between grid north and true north, anywhere on the grid)
#: a georeferenced scenario may have. The engine reads wind directions and computes aspect
#: in the grid frame, while weather sources report wind from true north. Wind is rotated
#: into the grid frame (:meth:`Scenario.grid_rotation`, applied by
#: :func:`simfire.data.weather.apply` in replays and by ``simfire run --wind-from``), so the
#: bound no longer protects wind. It remains for what is not rotated: the dead fuel moisture
#: model measures aspect from grid north, so a slope's solar heating is computed for an
#: aspect off by the convergence, and wind is rotated by the grid centre's value, so it is
#: off by the convergence's spread across the grid elsewhere. Both are small below 5°. LFPS
#: output (Albers centred on the request) is within about 0.2°; CONUS-wide EPSG:5070 is
#: 10-15° off in the West and is refused.
MAX_GRID_CONVERGENCE_DEG = 5.0


def _require_rasterio():
    try:
        import rasterio
    except ImportError as e:  # pragma: no cover
        raise ImportError("geospatial features need: pip install 'simfire[data]'") from e
    return rasterio


@dataclass
class Scenario:
    landscape: Landscape
    name: str = "scenario"
    #: Coordinate reference system as WKT, or None for synthetic landscapes.
    crs: str | None = None
    #: Affine (rasterio) transform (a, b, c, d, e, f) of the cell grid, or None:
    #: x = a*col + b*row + c, y = d*col + e*row + f. Not GDAL geotransform order.
    transform: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    #: Extra layers from the source data that the engine doesn't use (not saved).
    extra_layers: dict[str, np.ndarray] = field(default_factory=dict)

    # ---- construction -----------------------------------------------------------------

    @classmethod
    def procedural(cls, width: int = 256, height: int = 256, *, seed: int = 0, **kw) -> Scenario:
        land = Landscape.procedural(width, height, seed=seed, **kw)
        return cls(
            land, name=f"procedural-{seed}", metadata={"source": "procedural", "seed": seed, **kw}
        )

    @classmethod
    def from_landfire(
        cls,
        bbox: Sequence[float],
        *,
        name: str | None = None,
        email: str | None = None,
        layers: Sequence[str] | None = None,
        cache_dir: str | Path | None = None,
        progress=None,
    ) -> Scenario:
        """Download (or load from cache) LANDFIRE data for (west, south, east, north)."""
        from simfire.data import landfire

        tif = landfire.fetch(
            bbox,
            email=email,
            layers=tuple(layers) if layers else landfire.DEFAULT_LAYERS,
            cache_dir=cache_dir,
            progress=progress,
        )
        scn = cls.from_geotiff(tif, name=name or "landfire")
        scn.metadata.update({"source": "landfire", "bbox": list(bbox)})
        return scn

    @classmethod
    def from_geotiff(cls, path: str | Path, *, name: str | None = None) -> Scenario:
        """Load a LANDFIRE LFPS GeoTIFF (bands identified by their descriptions)."""
        rasterio = _require_rasterio()
        with rasterio.open(path) as ds:
            if abs(abs(ds.res[0]) - abs(ds.res[1])) > 1e-6 or not ds.crs or not ds.crs.is_projected:
                raise ValueError(
                    f"{path}: need a projected CRS with square cells, got {ds.crs} res={ds.res}. "
                    "Reproject first to an equal-area projection centred on the data (e.g. "
                    "gdalwarp -t_srs '+proj=aea +lat_1=.. +lat_2=.. +lat_0=.. +lon_0=<centre> "
                    "+datum=NAD83' -tr 30 30); CONUS-wide EPSG:5070 rotates grid north several "
                    "degrees from true north in the West (see MAX_GRID_CONVERGENCE_DEG)."
                )
            if ds.crs.linear_units_factor[1] != 1.0:
                raise ValueError(
                    f"{path}: grid units are {ds.crs.linear_units_factor[0]!r}, need meters. "
                    "Reproject to a CRS in meters first."
                )
            layers: dict[str, np.ndarray] = {}
            for i, desc in enumerate(ds.descriptions, start=1):
                for frag, (layer, scale) in _LANDFIRE_LAYERS.items():
                    if desc and frag in desc:
                        band = ds.read(i, masked=True).astype(np.float32)
                        layers[layer] = (band * scale).filled(np.nan)
                        break
            if "fuel" not in layers or "elevation" not in layers:
                raise ValueError(
                    f"{path}: need fuel model and elevation bands, found {ds.descriptions}"
                )
            fuel_raw = layers.pop("fuel")
            fuel = np.where(np.isfinite(fuel_raw), fuel_raw, 0).clip(0, 255).astype(np.uint8)
            elev = layers.pop("elevation")
            elev = np.where(np.isfinite(elev), elev, np.nanmean(elev)).astype(np.float32)
            canopy = [
                np.nan_to_num(layers.pop(k, np.zeros_like(elev))).clip(min=0).astype(np.float32)
                for k in BANDS[2:]
            ]
            land = Landscape(fuel, elev, float(abs(ds.res[0])), *canopy)
            scn = cls(
                land,
                name=name or Path(path).stem,
                crs=ds.crs.to_wkt(),
                transform=tuple(ds.transform)[:6],
                metadata={"source": str(path), "bands": list(ds.descriptions)},
                extra_layers={k: np.nan_to_num(v) for k, v in layers.items()},
            )
        scn.check_grid_convergence(str(path))
        return scn

    # ---- persistence ------------------------------------------------------------------

    def save(self, directory: str | Path) -> Path:
        rasterio = _require_rasterio()
        from rasterio.transform import Affine

        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        land = self.landscape
        stack = np.stack([land.fuel.astype(np.float32), *(getattr(land, b) for b in BANDS[1:])])
        transform = (
            Affine(*self.transform)
            if self.transform
            else Affine(land.cell_size, 0, 0, 0, -land.cell_size, 0)
        )
        profile = {
            "driver": "GTiff",
            "dtype": "float32",
            "count": len(BANDS),
            "height": land.height,
            "width": land.width,
            "transform": transform,
            "compress": "deflate",
            "tiled": True,
        }
        if self.crs:
            profile["crs"] = self.crs
        with rasterio.open(d / "landscape.tif", "w", **profile) as ds:
            ds.write(stack)
            ds.descriptions = BANDS
        meta = {
            "format": "simfire-scenario/2",
            "name": self.name,
            "crs": self.crs,
            "transform": list(self.transform) if self.transform else None,
            "cell_size": land.cell_size,
            "shape": list(land.shape),
            "metadata": self.metadata,
        }
        (d / "scenario.json").write_text(json.dumps(meta, indent=2))
        return d

    @classmethod
    def load(cls, directory: str | Path) -> Scenario:
        rasterio = _require_rasterio()
        d = Path(directory)
        meta = json.loads((d / "scenario.json").read_text())
        with rasterio.open(d / "landscape.tif") as ds:
            fuel, *rest = ds.read()  # 4 bands (format 1) or 6 (format 2)
        land = Landscape(
            fuel.astype(np.uint8),
            rest[0].astype(np.float32),
            float(meta["cell_size"]),
            *(band.astype(np.float32) for band in rest[1:]),
        )
        t = meta.get("transform")
        scn = cls(
            land, meta["name"], meta.get("crs"), tuple(t) if t else None, meta.get("metadata", {})
        )
        scn.check_grid_convergence(str(d))
        return scn

    def export_web(
        self,
        directory: str | Path,
        *,
        ignition: tuple[int, int] | None = None,
        replay: dict[str, Any] | None = None,
    ) -> Path:
        """Write the scenario for the browser viewer (``web/``) and list it in ``index.json``.

        Writes ``<name>.bin`` (fuel as uint8 padded to 4 bytes, then elevation, canopy cover,
        canopy height, canopy base height and canopy bulk density as little-endian float32)
        and ``<name>.json`` (shape, cell size, corner coordinates, suggested ignition).

        ``replay`` is an optional block describing a historical fire on this grid (observed
        perimeters, weather schedule, ignition); see :func:`simfire.replay.export_web`, which
        writes it. Viewers that don't know it ignore it.
        """
        from simfire.data.fires import slug

        # The name becomes file names here and a URL in the viewer, and callers (replay's
        # mask file) name files after it too, so refuse rather than silently rename.
        name = self.name
        if slug(name) != name:
            raise ValueError(
                f"scenario name {name!r} is not path-safe; use {slug(name)!r} "
                "(simfire.data.fires.slug)"
            )
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        land = self.landscape
        h, w = land.shape
        fuel = np.zeros(-(-h * w // 4) * 4, np.uint8)
        fuel[: h * w] = land.fuel.ravel()
        layers = [getattr(land, b).astype("<f4").ravel() for b in BANDS[1:]]
        (d / f"{name}.bin").write_bytes(fuel.tobytes() + b"".join(a.tobytes() for a in layers))
        corners = None
        if self.crs and self.transform:
            # Outer corners NW, NE, SE, SW as (lon, lat).
            corners = [
                self.cell_to_lonlat(x - 0.5, y - 0.5) for x, y in ((0, 0), (w, 0), (w, h), (0, h))
            ]
        meta = {
            "format": "simfire-web/1",
            "name": name,
            "width": w,
            "height": h,
            "cell_size": land.cell_size,
            "corners": corners,
            "ignition": list(ignition) if ignition else None,
        }
        if replay is not None:
            meta["replay"] = replay
        # Perimeter rings make a replay block long: keep that file compact.
        text = json.dumps(meta, separators=(",", ":")) if replay else json.dumps(meta, indent=2)
        (d / f"{name}.json").write_text(text)
        index_path = d / "index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else []
        index = [e for e in index if e.get("name") != name] + [
            {"name": name, "width": w, "height": h} | ({"replay": True} if replay else {})
        ]
        index_path.write_text(json.dumps(index, indent=2))
        return d / f"{name}.json"

    # ---- georeferencing ---------------------------------------------------------------

    def _transformer(self, inverse: bool):
        if not (self.crs and self.transform):
            raise ValueError("scenario has no georeferencing")
        from pyproj import Transformer

        src, dst = ("EPSG:4326", self.crs) if not inverse else (self.crs, "EPSG:4326")
        return Transformer.from_crs(src, dst, always_xy=True)

    def lonlat_to_cell(self, lon: float, lat: float) -> tuple[int, int]:
        """(x=column, y=row) of the cell containing a WGS84 point."""
        px, py = self._transformer(False).transform(lon, lat)
        a, b, c, d, e, f = self.transform  # type: ignore[misc]
        det = a * e - b * d
        col = (e * (px - c) - b * (py - f)) / det
        row = (-d * (px - c) + a * (py - f)) / det
        return int(np.floor(col)), int(np.floor(row))

    def lonlat_to_grid(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        """Fractional (column, row) grid coordinates of WGS84 points (arrays): cell (x, y)
        spans [x, x + 1) × [y, y + 1), so :meth:`lonlat_to_cell` is their floor."""
        px, py = self._transformer(False).transform(np.asarray(lon, float), np.asarray(lat, float))
        a, b, c, d, e, f = self.transform  # type: ignore[misc]
        det = a * e - b * d
        col = (e * (px - c) - b * (py - f)) / det
        row = (-d * (px - c) + a * (py - f)) / det
        return np.asarray(col, float), np.asarray(row, float)

    def cell_to_lonlat(self, x: float, y: float) -> tuple[float, float]:
        """WGS84 (lon, lat) of the center of cell (x, y)."""
        a, b, c, d, e, f = self.transform  # type: ignore[misc]
        px = a * (x + 0.5) + b * (y + 0.5) + c
        py = d * (x + 0.5) + e * (y + 0.5) + f
        lon, lat = self._transformer(True).transform(px, py)
        return float(lon), float(lat)

    def grid_convergence(self) -> float:
        """Largest angle, in degrees, between grid north and true north at the grid's corners
        and centre (positive: true north lies clockwise of grid north). 0 without
        georeferencing. Convergence varies smoothly, so the corners bound it on the grid."""
        if not (self.crs and self.transform):
            return 0.0
        h, w = self.landscape.shape
        angles = self._convergence_at([(0, 0), (w, 0), (w, h), (0, h), (w / 2, h / 2)])
        return max(angles, key=abs)

    def grid_rotation(self) -> float:
        """Degrees to add to a bearing measured from true north (such as a weather source's
        wind direction) to measure it from grid north, the engine's frame: the convergence
        at the grid's centre (positive: true north lies clockwise of grid north). 0 without
        georeferencing. :meth:`grid_wind_from` applies it."""
        if not (self.crs and self.transform):
            return 0.0
        h, w = self.landscape.shape
        return self._convergence_at([(w / 2, h / 2)])[0]

    def grid_wind_from(self, true_from: float) -> float:
        """A wind direction (degrees the wind blows from, clockwise from true north) in the
        engine's grid frame, in [0, 360)."""
        return (true_from + self.grid_rotation()) % 360.0

    def _convergence_at(self, points: Sequence[tuple[float, float]]) -> list[float]:
        """Clockwise angle from grid north to true north, degrees, at grid points (col, row)
        given at cell corners (``(0, 0)`` is the grid's top-left corner)."""
        fwd, inv = self._transformer(True), self._transformer(False)
        a, b, c, d, e, f = self.transform  # type: ignore[misc]
        det = a * e - b * d
        out = []
        for col, row in points:
            x, y = a * col + b * row + c, d * col + e * row + f
            lon, lat = fwd.transform(x, y)
            x2, y2 = inv.transform(lon, lat + 1e-3)  # a step towards true north
            dcol = (e * (x2 - x) - b * (y2 - y)) / det
            drow = (-d * (x2 - x) + a * (y2 - y)) / det
            out.append(float(np.degrees(np.arctan2(dcol, -drow))))
        return out

    def check_grid_convergence(self, where: str = "scenario") -> None:
        """Raise if grid north is more than :data:`MAX_GRID_CONVERGENCE_DEG` from true north
        anywhere on the grid (slope aspects would be off by that much; see the constant)."""
        angle = self.grid_convergence()
        if abs(angle) > MAX_GRID_CONVERGENCE_DEG:
            raise ValueError(
                f"{where}: grid north is {angle:+.2f} degrees from true north (limit "
                f"{MAX_GRID_CONVERGENCE_DEG:g}), so slope aspects in the moisture model would "
                "be off by that much. Reproject to an equal-area projection centred on the "
                "data, e.g. "
                "gdalwarp -t_srs '+proj=aea +lat_1=.. +lat_2=.. +lat_0=.. +lon_0=<centre> "
                "+datum=NAD83' -tr 30 30 (LANDFIRE LFPS output already is)."
            )

    def bounds_lonlat(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) of the grid's corners in WGS84."""
        h, w = self.landscape.shape
        corners = [self.cell_to_lonlat(x - 0.5, y - 0.5) for x in (0, w) for y in (0, h)]
        lons, lats = zip(*corners, strict=True)
        return min(lons), min(lats), max(lons), max(lats)

    # ---- simulation -------------------------------------------------------------------

    def simulation(self, **kwargs) -> Simulation:
        """Create a :class:`Simulation` on this scenario's landscape.

        For georeferenced scenarios the latitude used by the fuel moisture model defaults to
        the scenario's center.
        """
        if "latitude" not in kwargs and self.crs and self.transform:
            _, south, _, north = self.bounds_lonlat()
            kwargs["latitude"] = (south + north) / 2
        return Simulation(self.landscape, **kwargs)

    def terrain_wind(self, **kwargs):
        """Terrain-aware wind for this landscape: a :class:`simfire.wind.DownscaledWind`.

        Call it with a 20-ft wind speed (m/s) and a direction relative to grid north
        (:meth:`grid_wind_from` turns a true-north one) to get a ``wind_grid`` for
        :meth:`simulation`, ``set_weather`` or ``schedule_weather``. The latitude defaults
        to the scenario's center (37° for synthetic landscapes); ``mesh_resolution``
        defaults to :data:`simfire.wind.DEFAULT_MESH_RESOLUTION`.
        """
        from simfire.wind import DownscaledWind

        if "latitude" not in kwargs:
            kwargs["latitude"] = 37.0
            if self.crs and self.transform:
                _, south, _, north = self.bounds_lonlat()
                kwargs["latitude"] = (south + north) / 2
        return DownscaledWind(self.landscape, **kwargs)
