"""GIS outputs: GeoTIFF rasters and GeoJSON perimeters of a simulated fire.

:func:`write_outputs` writes what FlamMap, FARSITE and ELMFIRE users expect back from a run:
one GeoTIFF per fire behavior layer on the scenario's own grid (CRS and transform copied from
the scenario, unburned cells set to nodata) and the burned area as GeoJSON perimeters in WGS84
(RFC 7946) at a chosen interval and at the end of the run.

Perimeters come from the arrival-time raster: a cell that has burned stays burned, so the
area burned by time ``t`` is every cell whose arrival time is at most ``t``. The perimeters
of a run can therefore be written after it ends, without stepping it again.

Procedural scenarios have no CRS. Their rasters are still written, on a local grid in meters
(origin at the north-west corner, ``y`` negative to the south, as :meth:`Scenario.save`
does) and without a CRS; GeoJSON needs WGS84, so their perimeters are not written and the
manifest says why.

Needs the ``data`` extra (rasterio, pyproj).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simfire._core import Simulation
from simfire.scenario import Scenario, _require_rasterio

#: Nodata value of the float rasters.
FLOAT_NODATA = -9999.0
#: Nodata value of ``crown_state.tif`` (0 means a surface fire there, so it can't be nodata).
CROWN_NODATA = 255

#: Coordinates in the GeoJSON are rounded to this many decimals (about 1 cm in latitude).
LONLAT_DECIMALS = 7


@dataclass(frozen=True)
class Layer:
    """One raster output: a simulation attribute written to ``<name>.tif``."""

    name: str
    attr: str
    dtype: str
    nodata: float
    units: str
    description: str


#: The layers :func:`write_outputs` writes, in order. Each comes from the
#: :class:`~simfire.Simulation` attribute ``attr``; see ``crates/simfire-py/src/lib.rs`` for
#: what the engine stores. Every layer is nodata where the cell has not burned.
LAYERS: tuple[Layer, ...] = (
    Layer(
        "arrival_time",
        "arrival",
        "float32",
        FLOAT_NODATA,
        "min",
        "fire arrival time, minutes after the simulation started",
    ),
    Layer("flame_length", "flame_length", "float32", FLOAT_NODATA, "m", "flame length at ignition"),
    Layer(
        "fireline_intensity",
        "fireline_intensity",
        "float32",
        FLOAT_NODATA,
        "kW/m",
        "fireline intensity at ignition",
    ),
    Layer(
        "spread_rate",
        "rate_of_spread",
        "float32",
        FLOAT_NODATA,
        "m/min",
        "head fire rate of spread under the conditions at the end of the run (FlamMap-style "
        "potential, including torching and crowning; not the rate when the cell ignited)",
    ),
    Layer(
        "crown_state",
        "crown_state",
        "uint8",
        CROWN_NODATA,
        "class",
        "crown fire activity: 0 surface fire, 1 torching, 2 crowning",
    ),
    Layer(
        "burn_state",
        "burn_state",
        "uint8",
        0,
        "class",
        "burn state at the end of the run: 1 burning, 2 burned out (0, unburned, is nodata)",
    ),
)


def _transform(scenario: Scenario):
    from rasterio.transform import Affine

    if scenario.transform:
        return Affine(*scenario.transform)
    cs = scenario.landscape.cell_size
    return Affine(cs, 0, 0, 0, -cs, 0)


def write_raster(
    path: str | Path,
    data: np.ndarray,
    scenario: Scenario,
    *,
    nodata: float | None,
    units: str = "",
    description: str = "",
) -> Path:
    """Write one band on the scenario's grid. ``data`` must already hold ``nodata`` where
    there is no value (None: every cell has one). Without a scenario CRS the file has a
    local grid and no CRS."""
    rasterio = _require_rasterio()
    h, w = scenario.landscape.shape
    if data.shape != (h, w):
        raise ValueError(f"raster shape {data.shape} does not match the scenario {(h, w)}")
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "dtype": data.dtype.name,
        "count": 1,
        "height": h,
        "width": w,
        "transform": _transform(scenario),
        "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    if scenario.crs:
        profile["crs"] = scenario.crs
    path = Path(path)
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(data, 1)
        ds.set_band_description(1, description)
        ds.update_tags(1, units=units)
        ds.update_tags(software="simfire")
    return path


def layer_array(sim: Simulation, layer: Layer, burned: np.ndarray | None = None) -> np.ndarray:
    """A layer as it is written: the simulation's values, ``layer.nodata`` where unburned."""
    if burned is None:
        burned = sim.burn_state > 0
    values = np.asarray(getattr(sim, layer.attr))
    return np.where(burned, values, layer.nodata).astype(layer.dtype)


# ---- perimeters ---------------------------------------------------------------------------


def mask_geometry(mask: np.ndarray, scenario: Scenario) -> dict[str, Any] | None:
    """The cells of ``mask`` as a GeoJSON MultiPolygon in WGS84 (lon, lat), unburned islands
    as holes, or None if the mask is empty. Cell edges are followed exactly in the
    scenario's CRS and then reprojected vertex by vertex."""
    if not (scenario.crs and scenario.transform):
        raise ValueError("perimeters need a georeferenced scenario (CRS and transform)")
    _require_rasterio()
    from rasterio.features import shapes
    from rasterio.warp import transform_geom

    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    if not mask.any():
        return None
    polygons = [
        geom["coordinates"]
        for geom, value in shapes(mask, mask=mask.astype(bool), transform=_transform(scenario))
        if value == 1
    ]
    projected = {"type": "MultiPolygon", "coordinates": polygons}
    geom = transform_geom(scenario.crs, "EPSG:4326", projected)
    return {
        "type": "MultiPolygon",
        "coordinates": [
            [
                [[round(x, LONLAT_DECIMALS), round(y, LONLAT_DECIMALS)] for x, y in ring]
                for ring in polygon
            ]
            for polygon in geom["coordinates"]
        ],
    }


def perimeter_times(end: float, interval: float | None, start: float = 0.0) -> list[float]:
    """Perimeter times: every ``interval`` minutes after ``start`` before ``end``, then
    ``end`` itself."""
    times: list[float] = []
    if interval is not None:
        if not interval > 0:
            raise ValueError(f"perimeter interval must be positive, got {interval}")
        k = 1
        while start + k * interval < end - 1e-9:
            times.append(start + k * interval)
            k += 1
    return [*times, float(end)]


def arrival_perimeters(
    arrival: np.ndarray,
    scenario: Scenario,
    times: Iterable[float],
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A GeoJSON FeatureCollection with one feature per time: the cells whose arrival time
    is at most that time (``inf`` or nan never arrives). Each feature carries ``time_min``,
    ``time_h``, ``cells`` and ``area_ha`` (cells times the cell area) plus ``properties``.
    Times with nothing burned yet are left out."""
    cell_ha = scenario.landscape.cell_size**2 / 1e4
    finite = np.where(np.isfinite(arrival), arrival, np.inf)
    features = []
    for t in times:
        mask = finite <= t
        geom = mask_geometry(mask, scenario)
        if geom is None:
            continue
        cells = int(mask.sum())
        props = {
            "time_min": round(float(t), 3),
            "time_h": round(float(t) / 60, 4),
            "cells": cells,
            "area_ha": round(cells * cell_ha, 4),
            **(properties or {}),
        }
        features.append({"type": "Feature", "properties": props, "geometry": geom})
    return {"type": "FeatureCollection", "features": features}


def write_geojson(path: str | Path, collection: dict[str, Any]) -> Path:
    path = Path(path)
    path.write_text(json.dumps(collection, separators=(",", ":")))
    return path


# ---- one run ------------------------------------------------------------------------------


def write_outputs(
    sim: Simulation,
    scenario: Scenario,
    out_dir: str | Path,
    *,
    perimeter_interval: float | None = None,
    layers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Write a simulation's GIS outputs into ``out_dir`` and return the manifest, which is
    also saved as ``out_dir/outputs.json``.

    - ``<layer>.tif`` for each of :data:`LAYERS` (or the names in ``layers``), on the
      scenario's grid and CRS, nodata where the cell has not burned.
    - ``perimeters.geojson``: burned area in WGS84 every ``perimeter_interval`` minutes
      (if given) and at the simulation's current time. Only for georeferenced scenarios.

    ``sim`` must run on ``scenario``'s landscape (the grid shapes are checked).
    """
    if sim.landscape.shape != scenario.landscape.shape:
        raise ValueError(
            f"simulation grid {sim.landscape.shape} is not the scenario's "
            f"{scenario.landscape.shape}"
        )
    chosen = LAYERS
    if layers is not None:
        known = {layer.name: layer for layer in LAYERS}
        if unknown := set(layers) - set(known):
            raise ValueError(f"unknown layers {sorted(unknown)}; choose from {sorted(known)}")
        chosen = tuple(known[name] for name in layers)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    burned = sim.burn_state > 0
    manifest: dict[str, Any] = {
        "format": "simfire-outputs/1",
        "scenario": scenario.name,
        "time_min": float(sim.time),
        "burned_cells": int(burned.sum()),
        "burned_area_ha": float(sim.burned_area_ha),
        "georeferenced": bool(scenario.crs and scenario.transform),
        "rasters": {},
    }
    for layer in chosen:
        path = write_raster(
            out / f"{layer.name}.tif",
            layer_array(sim, layer, burned),
            scenario,
            nodata=layer.nodata,
            units=layer.units,
            description=layer.description,
        )
        manifest["rasters"][layer.name] = {
            "file": path.name,
            "units": layer.units,
            "nodata": layer.nodata,
            "description": layer.description,
        }
    if manifest["georeferenced"]:
        times = perimeter_times(sim.time, perimeter_interval)
        arrival = np.where(burned, sim.arrival, np.inf)
        path = write_geojson(
            out / "perimeters.geojson", arrival_perimeters(arrival, scenario, times)
        )
        manifest["perimeters"] = {"file": path.name, "times_min": times}
    else:
        manifest["perimeters"] = None
        manifest["notes"] = [
            "no CRS (procedural scenario): rasters are on a local grid in meters with no CRS, "
            "and GeoJSON perimeters (WGS84) are not written"
        ]
    (out / "outputs.json").write_text(json.dumps(manifest, indent=2))
    return manifest
