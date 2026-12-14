"""Observed fire perimeters from NIFC's WFIGS (Wildland Fire Interagency Geospatial Services).

WFIGS publishes interagency incident perimeters on public ArcGIS REST endpoints that need
no key or account:

* ``WFIGS_Daily_Perimeters_Public``: perimeter snapshots through an incident's life. Each
  has a ``poly_PolygonDateTime`` (when the perimeter was mapped, UTC) and a
  ``poly_DateCurrent`` (when the record was last edited). Coverage is mostly 2023 onward.
* ``WFIGS_Interagency_Perimeters``: one final perimeter per incident, 2021 onward. Used
  when an incident has no daily perimeters.

Both carry the incident's IRWIN ID, discovery time and point of origin. A fire is cached
as one JSON file (:class:`FireRecord`) under ``<cache>/fires/``.

Records are edited in place, and an edit does not always update ``poly_PolygonDateTime``:
some "Auto-generated" perimeters grow through several edits under their first timestamp.
A geometry whose area differs by more than 5% from the first one under its timestamp is
therefore dated by its edit time instead (see :func:`_record`). Areas are recomputed from
the geometry because ``poly_GISAcres`` can be stale.

WFIGS data are U.S. government works offered "as is"; NIFC asks that it be credited as the
source. Perimeter times are when a perimeter was mapped (often an IR flight at night),
not when the fire reached it, and mapped perimeters include unburned islands.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simfire.data import atomic_write, cache_root, http_client

ARCGIS = "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services"
DAILY = f"{ARCGIS}/WFIGS_Daily_Perimeters_Public/FeatureServer/0"
FINAL = f"{ARCGIS}/WFIGS_Interagency_Perimeters/FeatureServer/0"

#: Geometry simplification requested from the server, degrees (~5 m), well below a 30 m cell.
SIMPLIFY_DEG = 5e-5
#: Perimeters stamped outside this window around discovery are treated as data entry errors
#: (WFIGS has a few with the wrong year).
_MAX_DAYS_BEFORE, _MAX_DAYS_AFTER = 1, 120

#: Edits under one PolygonDateTime within this fraction of the first edit's area are taken
#: as refinements of the same mapped perimeter.
_SAME_GEOMETRY = 0.05

_IRWIN_RE = re.compile(r"^\{?[0-9A-Fa-f]{8}(-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}\}?$")
_IRWIN_CANONICAL = re.compile(r"^[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}$")
_SLUG_SEP = re.compile(r"[^a-z0-9]+")


class FireDataError(RuntimeError):
    pass


def canonical_irwin(text: str) -> str:
    """The canonical (upper case, no braces) form of an IRWIN ID; raises on anything else.

    IRWIN IDs name cache files, so a value from the network or the cache index is checked
    before it gets near a path.
    """
    s = str(text).strip().strip("{}").upper()
    if not _IRWIN_CANONICAL.match(s):
        raise FireDataError(f"not an IRWIN ID: {text!r}")
    return s


def slug(text: str) -> str:
    """A file-name-safe form of a fire name: lower case ASCII letters and digits joined by
    single hyphens (no path separators, dots or spaces). Raises if nothing is left."""
    s = _SLUG_SEP.sub("-", str(text).lower()).strip("-")
    if not s:
        raise FireDataError(f"no usable name in {text!r}")
    return s


def default_cache_dir() -> Path:
    return cache_root() / "fires"


def _utc(ms: float | None) -> dt.datetime | None:
    return None if ms is None else dt.datetime.fromtimestamp(ms / 1000, dt.UTC)


def _iso(t: dt.datetime | None) -> str | None:
    return None if t is None else t.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


def _parse(s: str | None) -> dt.datetime | None:
    return None if s is None else dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


@dataclass
class Perimeter:
    """One observed perimeter: when it was mapped (UTC) and a GeoJSON geometry in WGS84."""

    time: dt.datetime
    geometry: dict[str, Any]
    acres: float | None = None
    map_method: str | None = None

    @property
    def hectares(self) -> float | None:
        return None if self.acres is None else self.acres * 0.40468564224


@dataclass
class FireRecord:
    """An incident with its discovery time, point of origin and perimeters (oldest first)."""

    name: str
    irwin_id: str
    discovery: dt.datetime
    origin: tuple[float, float] | None  # (lon, lat)
    perimeters: list[Perimeter]
    state: str | None = None
    source: dict[str, Any] = field(default_factory=dict)

    @property
    def year(self) -> int:
        return self.discovery.year

    def bbox(self, pad_km: float = 3.0, pad_frac: float = 0.5) -> tuple[float, float, float, float]:
        """(west, south, east, north) around all perimeters and the origin, padded on each
        side by the larger of ``pad_km`` and ``pad_frac`` times the fire's extent."""
        lons: list[float] = []
        lats: list[float] = []
        for p in self.perimeters:
            for lon, lat in _coords(p.geometry):
                lons.append(lon)
                lats.append(lat)
        if self.origin:
            lons.append(self.origin[0])
            lats.append(self.origin[1])
        if not lons:
            raise FireDataError(f"{self.name}: no perimeter or origin to frame")
        west, east, south, north = min(lons), max(lons), min(lats), max(lats)
        lat0 = math.radians((south + north) / 2)
        km_per_deg_lat, km_per_deg_lon = 111.2, 111.2 * math.cos(lat0)
        pad_x = max(pad_km / km_per_deg_lon, pad_frac * (east - west))
        pad_y = max(pad_km / km_per_deg_lat, pad_frac * (north - south))
        return (west - pad_x, south - pad_y, east + pad_x, north + pad_y)

    # ---- persistence ------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "format": "simfire-fire/1",
            "name": self.name,
            "irwin_id": self.irwin_id,
            "state": self.state,
            "discovery": _iso(self.discovery),
            "origin": list(self.origin) if self.origin else None,
            "source": self.source,
            "perimeters": [
                {
                    "time": _iso(p.time),
                    "acres": p.acres,
                    "map_method": p.map_method,
                    "geometry": p.geometry,
                }
                for p in self.perimeters
            ],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> FireRecord:
        return cls(
            name=d["name"],
            irwin_id=d["irwin_id"],
            state=d.get("state"),
            discovery=_parse(d["discovery"]),  # type: ignore[arg-type]
            origin=tuple(d["origin"]) if d.get("origin") else None,  # type: ignore[arg-type]
            source=d.get("source", {}),
            perimeters=[
                Perimeter(
                    _parse(p["time"]),  # type: ignore[arg-type]
                    p["geometry"],
                    p.get("acres"),
                    p.get("map_method"),
                )
                for p in d["perimeters"]
            ],
        )

    def save(self, path: str | Path) -> Path:
        return atomic_write(path, json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: str | Path) -> FireRecord:
        return cls.from_json(json.loads(Path(path).read_text()))


def _polygons(geom: dict[str, Any]) -> list:
    if geom["type"] == "Polygon":
        return [geom["coordinates"]]
    if geom["type"] == "MultiPolygon":
        return geom["coordinates"]
    raise FireDataError(f"unexpected geometry type {geom['type']}")


def geodesic_acres(geom: dict[str, Any]) -> float:
    """Area of a WGS84 GeoJSON (multi)polygon on the ellipsoid, acres. Holes are subtracted."""
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    m2 = 0.0
    for poly in _polygons(geom):
        for k, ring in enumerate(poly):
            lons = [c[0] for c in ring]
            lats = [c[1] for c in ring]
            a = abs(geod.polygon_area_perimeter(lons, lats)[0])
            m2 += a if k == 0 else -a
    return m2 / 4046.8564224


def _coords(geom: dict[str, Any]):
    for poly in _polygons(geom):
        for ring in poly:
            for lon, lat, *_ in ring:
                yield lon, lat


# ---- lookup -----------------------------------------------------------------------------


def _query(client, layer: str, params: dict[str, str]) -> dict[str, Any]:
    r = client.get(f"{layer}/query", params={"f": "json", **params})
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise FireDataError(f"WFIGS query failed: {data['error']}")
    return data


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def _state_code(state: str | None) -> str | None:
    if not state:
        return None
    s = state.upper()
    return s if s.startswith("US-") else f"US-{s}"


def find(name: str, *, year: int | None = None, state: str | None = None) -> list[dict[str, Any]]:
    """Incidents named ``name`` (case-insensitive), largest first.

    Each entry has ``irwin_id``, ``name``, ``state``, ``acres`` (largest mapped perimeter)
    and ``discovery`` (UTC).
    """
    where = [f"UPPER(poly_IncidentName) = {_sql_str(name.strip().upper())}"]
    if year:
        where.append(
            f"attr_FireDiscoveryDateTime >= TIMESTAMP '{year}-01-01 00:00:00' AND "
            f"attr_FireDiscoveryDateTime < TIMESTAMP '{year + 1}-01-01 00:00:00'"
        )
    if code := _state_code(state):
        where.append(f"attr_POOState = {_sql_str(code)}")
    stats = [
        {"statisticType": "max", "onStatisticField": "poly_GISAcres", "outStatisticFieldName": "a"},
        {
            "statisticType": "min",
            "onStatisticField": "attr_FireDiscoveryDateTime",
            "outStatisticFieldName": "t",
        },
    ]
    found: dict[str, dict[str, Any]] = {}
    with http_client() as c:
        for layer in (DAILY, FINAL):
            data = _query(
                c,
                layer,
                {
                    "where": " AND ".join(where),
                    "outStatistics": json.dumps(stats),
                    "groupByFieldsForStatistics": "poly_IRWINID,poly_IncidentName,attr_POOState",
                },
            )
            for f in data.get("features", []):
                a = f["attributes"]
                try:
                    irwin = canonical_irwin(a["poly_IRWINID"] or "")
                except FireDataError:
                    continue
                e = found.setdefault(
                    irwin,
                    {
                        "irwin_id": irwin,
                        "name": a["poly_IncidentName"],
                        "state": a["attr_POOState"],
                        "acres": 0.0,
                        "discovery": _utc(a["t"]),
                    },
                )
                e["acres"] = max(e["acres"], a["a"] or 0.0)
    return sorted(found.values(), key=lambda e: -e["acres"])


def _features(client, layer: str, irwin_id: str) -> list[dict[str, Any]]:
    fields = [
        "poly_IncidentName",
        "poly_PolygonDateTime",
        "poly_DateCurrent",
        "poly_GISAcres",
        "poly_MapMethod",
        "attr_FireDiscoveryDateTime",
        "attr_InitialLatitude",
        "attr_InitialLongitude",
        "attr_POOState",
    ]
    r = client.get(
        f"{layer}/query",
        params={
            "where": f"poly_IRWINID = {_sql_str('{' + irwin_id + '}')}",
            "outFields": ",".join(fields),
            "outSR": "4326",
            "maxAllowableOffset": str(SIMPLIFY_DEG),
            "f": "geojson",
        },
    )
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise FireDataError(f"WFIGS query failed: {data['error']}")
    return data.get("features", [])


def _record(irwin_id: str, feats: list[dict[str, Any]], layer: str) -> FireRecord:
    props = [f["properties"] for f in feats]
    first = next(p for p in props if p.get("attr_FireDiscoveryDateTime"))
    discovery = _utc(first["attr_FireDiscoveryDateTime"])
    if discovery is None:
        raise ValueError(
            f"unreadable discovery time {first['attr_FireDiscoveryDateTime']!r} in a WFIGS record"
        )
    lat, lon = first.get("attr_InitialLatitude"), first.get("attr_InitialLongitude")
    lo = discovery - dt.timedelta(days=_MAX_DAYS_BEFORE)
    hi = discovery + dt.timedelta(days=_MAX_DAYS_AFTER)
    # The same mapped perimeter is often edited several times under one PolygonDateTime.
    # Small edits are refinements: keep the latest. But some records (notably
    # "Auto-generated" ones) get a new, larger geometry without a new PolygonDateTime; such a
    # geometry is dated by its edit time (DateCurrent), the latest it can have been mapped.
    # Records without a PolygonDateTime are dated the same way.
    feats = [f for f in feats if f.get("geometry")]
    feats.sort(key=lambda f: f["properties"].get("poly_DateCurrent") or 0)
    first_area: dict[Any, float] = {}
    by_time: dict[dt.datetime, tuple[dict[str, Any], float]] = {}
    for f in feats:
        p = f["properties"]
        area = geodesic_acres(f["geometry"])
        if area <= 0:
            continue
        stamp, edited = p.get("poly_PolygonDateTime"), p.get("poly_DateCurrent")
        base = first_area.setdefault(stamp, area)
        if stamp is not None and abs(area - base) <= _SAME_GEOMETRY * base:
            t = _utc(stamp)
        else:
            t = _utc(edited)
        if t is not None and lo <= t <= hi:
            by_time[t] = (f, area)  # later edits replace earlier ones at the same time
    perims = [
        Perimeter(t, f["geometry"], area, f["properties"].get("poly_MapMethod"))
        for t, (f, area) in sorted(by_time.items())
    ]
    return FireRecord(
        name=first.get("poly_IncidentName") or irwin_id,
        irwin_id=irwin_id,
        state=first.get("attr_POOState"),
        discovery=discovery,
        origin=(float(lon), float(lat)) if lat is not None and lon is not None else None,
        perimeters=perims,
        source={
            "service": layer,
            "retrieved": _iso(dt.datetime.now(dt.UTC)),
            "credit": "National Interagency Fire Center (NIFC), WFIGS",
        },
    )


def fetch(
    fire: str,
    *,
    year: int | None = None,
    state: str | None = None,
    cache_dir: str | Path | None = None,
    refresh: bool = False,
    progress=None,
) -> FireRecord:
    """Fetch (or load from cache) the perimeters of a fire given by name or IRWIN ID.

    A name that matches several incidents picks the largest; narrow it with ``year`` and
    ``state`` (e.g. ``"CA"``). ``refresh`` ignores the cache (name lookup and record) and
    downloads again, replacing the cached copy.
    """
    say = progress or (lambda msg: None)
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    if _IRWIN_RE.match(fire.strip()):
        irwin = canonical_irwin(fire)
    else:
        index_path = cache / "index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {}
        key = f"{fire.strip().upper()}|{year or ''}|{_state_code(state) or ''}"
        if key in index and not refresh:
            irwin = canonical_irwin(index[key])
        else:
            matches = find(fire, year=year, state=state)
            if not matches:
                raise FireDataError(
                    f"no WFIGS incident named {fire!r} (year={year}, state={state})"
                )
            irwin = matches[0]["irwin_id"]
            for m in matches[1:4]:
                say(
                    f"also named {m['name']}: {m['irwin_id']} {m['state']} "
                    f"{m['acres']:,.0f} ac, discovered {m['discovery']:%Y-%m-%d}"
                )
            index[key] = irwin
            atomic_write(index_path, json.dumps(index, indent=2))
    path = cache / f"{irwin}.json"
    if path.exists() and not refresh:
        return FireRecord.load(path)
    with http_client(timeout=120) as c:
        for layer in (DAILY, FINAL):
            feats = _features(c, layer, irwin)
            if not feats:
                continue
            rec = _record(irwin, feats, layer)
            if rec.perimeters:
                break
        else:
            raise FireDataError(f"WFIGS has no dated perimeters for incident {irwin}")
    say(f"{rec.name}: {len(rec.perimeters)} perimeters from {rec.source['service']}")
    rec.save(path)
    return rec


#: IRWIN incident records (one point per incident, all years), for incidents whose
#: perimeters come from elsewhere (e.g. BurnMD for 2018-2021 fires, for which WFIGS has
#: at most the final perimeter).
LOCATIONS = f"{ARCGIS}/WFIGS_Incident_Locations/FeatureServer/0"


def incident(
    irwin_id: str, *, cache_dir: str | Path | None = None, refresh: bool = False
) -> dict[str, Any]:
    """An incident's IRWIN record from WFIGS Incident Locations, cached (``refresh``
    re-fetches): ``name``, ``irwin_id``, ``state``, ``discovery`` (UTC), ``origin``
    ((lon, lat) of the initial location, or None) and ``containment`` (UTC or None)."""
    irwin = canonical_irwin(irwin_id)
    path = (Path(cache_dir) if cache_dir else default_cache_dir()) / "incidents" / f"{irwin}.json"
    if path.exists() and not refresh:
        a = json.loads(path.read_text())
    else:
        with http_client(timeout=60) as c:
            data = _query(
                c,
                LOCATIONS,
                {
                    "where": f"IrwinID = {_sql_str('{' + irwin + '}')}",
                    "outFields": "IncidentName,FireDiscoveryDateTime,InitialLatitude,"
                    "InitialLongitude,POOState,ContainmentDateTime",
                    "returnGeometry": "false",
                },
            )
        feats = data.get("features", [])
        if not feats:
            raise FireDataError(f"WFIGS has no incident record for {irwin}")
        a = feats[0]["attributes"]
        atomic_write(path, json.dumps(a))
    discovery = _utc(a.get("FireDiscoveryDateTime"))
    if discovery is None:
        raise FireDataError(f"incident {irwin} has no discovery time")
    lat, lon = a.get("InitialLatitude"), a.get("InitialLongitude")
    return {
        "name": a.get("IncidentName") or irwin,
        "irwin_id": irwin,
        "state": a.get("POOState"),
        "discovery": discovery,
        "origin": (float(lon), float(lat)) if lat is not None and lon is not None else None,
        "containment": _utc(a.get("ContainmentDateTime")),
    }


# ---- rasterizing ------------------------------------------------------------------------


def rasterize(geometry: dict[str, Any], scenario, *, all_touched: bool = False) -> np.ndarray:
    """Boolean mask of the scenario cells whose centers fall inside a WGS84 GeoJSON geometry.

    With ``all_touched`` every cell the geometry touches is set: use it for lines, which
    otherwise miss most cells (a line has no area to contain a cell center)."""
    from rasterio.features import rasterize as _rasterize
    from rasterio.transform import Affine
    from rasterio.warp import transform_geom

    if not (scenario.crs and scenario.transform):
        raise ValueError("rasterizing needs a georeferenced scenario")
    geom = transform_geom("EPSG:4326", scenario.crs, geometry)
    h, w = scenario.landscape.shape
    out = _rasterize(
        [(geom, 1)],
        out_shape=(h, w),
        transform=Affine(*scenario.transform),
        fill=0,
        dtype="uint8",
        all_touched=all_touched,
    )
    return out.astype(bool)


def burned_masks(fire: FireRecord, scenario) -> list[np.ndarray]:
    """One mask per perimeter of ``fire``, in order."""
    return [rasterize(p.geometry, scenario) for p in fire.perimeters]
