"""Read MITRE's BurnMD (Burn Mitigation Dataset) from a local extract. Read-only, no network.

BurnMD (Dotter, Schambach, Smith and Welsh, "BurnMD: A Fire Projection and Mitigation
Modeling Dataset", Tackling Climate Change with ML workshop at ICLR 2023; © 2023 The MITRE
Corporation, Apache-2.0, public release case 23-0837) is a cleaned copy of NIFC's 2018–2021
operational incident data (NIFS points, lines and polygons) for medium-sized fires in eleven
western states. MITRE added each fire's start date, origin and containment date to the
perimeters, and an *estimated* build time for every vertex of completed hand and dozer lines,
back-calculated from the line's mapped time with NWCG production rates.

Get the data once (≈362 MB zip, 1.1 GB extracted) from https://github.com/mitrefireline/burnmd
(``BurnMD.zip`` is a Git LFS object) and unzip it so that ``<root>/<State>/<year>/`` holds
the ``XX_LINES_<year>``, ``XX_POINTS_<year>`` and ``XX_POLYGONS_<year>`` shapefiles. The
default ``<root>`` is ``<cache_root()>/burnmd/BurnMD`` (``~/.cache/simfire/burnmd/BurnMD``).

What this module smooths over (see ``docs/validation.md``, N20):

- Rows are archived versions of NIFS features (``GDB_FROM_D``/``GDB_TO_DAT``). A line is kept
  once, at its latest version, with the time it was first seen in the archive.
- Some polygon layers have no ``.prj``; those are WGS84 or Web Mercator, told apart by
  coordinate size. Everything returned here is WGS84 (lon, lat).
- The per-vertex times are a Python-list string in a 254-character DBF field, so on most
  lines they are cut off after the first few vertices (``vertex_times_truncated``). Times
  before 1900 (an OLE "time only" date, 1899-12-29/30) are dropped as unknown.
- Timestamps are returned naive, as stored. They are UTC (perimeter times equal WFIGS's to
  the second, see :func:`_utc`), except MITRE's added ``DateStart``, which is local time.
  Many are a date only or end-of-day placeholders (23:59:59).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from simfire.data import cache_root

#: Source repository of the dataset (Git LFS).
SOURCE_URL = "https://github.com/mitrefireline/burnmd"

FEET = 0.3048
PERIMETER_CATEGORIES = ("Wildfire Daily Fire Perimeter", "Wildfire Final Fire Perimeter")

#: NIFS line categories that are built or applied suppression, mapped to the closest engine
#: treatment kind (the names ``Simulation.apply_treatment`` accepts), used by
#: :func:`schedule`. Roads used as line and contained edges are left out
#: (they are existing features or fire edges, not something crews built), and so are
#: burnouts, which the engine has no treatment for. "Completed Line" (method not recorded)
#: is taken as hand line.
TREATMENT_KIND: dict[str, str] = {
    "Completed Hand Line": "handline",
    "Completed Dozer Line": "dozer",
    "Completed Plow Line": "dozer",
    "Completed Line": "handline",
    "Completed Mixed Construction Line": "handline",
    "Aerial Retardant Drop": "retardant",
    "Air Tanker Retardant": "retardant",
    "Retardant Drop": "retardant",
    "Aerial Foam Drop": "wetline",
    "Air Tanker Foam": "wetline",
}

# Year first (2020/09/06, 2020/7/13) or US month first (06/18/2021), optional time of day.
_TS_YMD = re.compile(
    r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[ T](\d{1,2}):(\d\d):(\d\d)(?:\.(\d+))?)?"
)
_TS_MDY = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:[ T](\d{1,2}):(\d\d):(\d\d)(?:\.(\d+))?)?")


@dataclass(frozen=True)
class Perimeter:
    """One mapped fire perimeter: the parts recorded at one time by one map method."""

    time: datetime | None
    acres: float
    map_method: str
    category: str
    #: GeoJSON MultiPolygon, WGS84.
    geometry: dict


@dataclass(frozen=True)
class Line:
    """One NIFS line feature (latest archived version)."""

    global_id: str
    category: str
    #: Suggested engine treatment kind (see :data:`TREATMENT_KIND`), or None.
    kind: str | None
    #: ``LineDateTi``: when the line was mapped (for completed lines, completed by then).
    time: datetime | None
    #: Earliest ``GDB_FROM_D`` over the feature's versions: when it entered the database.
    first_seen: datetime | None
    #: ``LineWidthF`` in meters, or None when missing or zero (most lines).
    width_m: float | None
    length_m: float | None
    map_method: str
    feature_status: str
    #: MITRE's estimated build time per vertex (``Mitigation``); possibly fewer than the
    #: vertices when the field was cut off, with None for unknown entries.
    vertex_times: tuple[datetime | None, ...]
    vertex_times_truncated: bool
    #: GeoJSON LineString or MultiLineString, WGS84.
    geometry: dict | None


@dataclass
class Fire:
    """One BurnMD incident, keyed by (state, year, name)."""

    state: str
    year: int
    name: str
    irwin_ids: tuple[str, ...]
    start: datetime | None
    #: (lon, lat) of the reported origin, WGS84.
    origin: tuple[float, float] | None
    contained: datetime | None
    #: Distinct perimeter times (filled by :func:`list_fires`).
    n_perimeter_times: int = 0
    #: Distinct lines with a :data:`TREATMENT_KIND` (filled by :func:`list_fires`).
    n_mitigation_lines: int = 0
    #: How many of those carry per-vertex time estimates.
    n_timed_lines: int = 0
    perimeters: list[Perimeter] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.state}/{self.year}/{self.name}"

    @property
    def mitigations(self) -> list[Line]:
        """Lines that map to an engine treatment kind."""
        return [ln for ln in self.lines if ln.kind is not None]


def default_root() -> Path:
    """Where the extracted dataset is expected: ``<cache_root()>/burnmd/BurnMD``."""
    return cache_root() / "burnmd" / "BurnMD"


def parse_time(value: object) -> datetime | None:
    """A BurnMD date string or None. Year-first with one- or two-digit month and day
    (``2020/09/06 20:00:00.000``, ``2020/7/13 16:40:59.000``, ``2020-09-06``) and US
    month-first (``06/18/2021 18:45:00.000``) are read; impossible dates (month and day
    swapped, ``2020/17/12``) are None."""
    if isinstance(value, datetime):
        t = value
    elif isinstance(value, date):
        t = datetime(value.year, value.month, value.day)
    else:
        text = str(value or "")
        if m := _TS_YMD.search(text):
            y, mo, d, hh, mi, ss, frac = m.groups()
        elif m := _TS_MDY.search(text):
            mo, d, y, hh, mi, ss, frac = m.groups()
        else:
            return None
        try:
            t = datetime(
                int(y),
                int(mo),
                int(d),
                int(hh or 0),
                int(mi or 0),
                int(ss or 0),
                int((frac or "0")[:6].ljust(6, "0")),
            )
        except ValueError:
            return None
    return None if t.year < 1900 else t


def parse_vertex_times(value: object) -> tuple[tuple[datetime | None, ...], bool]:
    """The ``Mitigation`` list string as (times, truncated)."""
    s = str(value or "").strip()
    if not s.startswith("["):
        return (), False
    # Only complete quoted entries: a cut-off list ends in a partial one.
    times = tuple(parse_time(m) for m in re.findall(r"'([^']*)'", s))
    return times, not s.endswith("]")


def parse_origin(value: object) -> tuple[float, float] | None:
    """``FireInitPo`` ("lat, lon", sometimes "lon, lat") as (lon, lat)."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(value or ""))
    if len(nums) != 2:
        return None
    a, b = float(nums[0]), float(nums[1])
    lat, lon = (b, a) if abs(a) > 90 else (a, b)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lon, lat


def _clean_id(value: object) -> str | None:
    s = str(value or "").strip().strip("{}").upper()
    return (
        s
        if re.fullmatch(r"[0-9A-F]{8}(-[0-9A-F]{4}){3}-[0-9A-F]{12}", s) and s.strip("0-")
        else None
    )


def _number(value: object) -> float | None:
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _layers(
    root: Path, kind: str, state: str | None, year: int | None
) -> Iterator[tuple[str, int, Path]]:
    if not root.is_dir():
        raise FileNotFoundError(
            f"no BurnMD extract at {root}; download BurnMD.zip from {SOURCE_URL} (Git LFS) "
            "and unzip it there (see simfire.data.burnmd)"
        )
    for path in sorted(root.glob(f"*/*/*_{kind}_*.shp")):
        st, yr = path.parent.parent.name, path.parent.name
        if (
            not yr.isdigit()
            or (state and st.lower() != state.lower())
            or (year and int(yr) != year)
        ):
            continue
        yield st, int(yr), path


def _reader(path: Path):
    import shapefile  # pyshp, in the [data] extra

    return shapefile.Reader(str(path), encodingErrors="replace")


def _is_mercator(path: Path, reader) -> bool:
    prj = path.with_suffix(".prj")
    if prj.exists():
        text = prj.read_text(errors="replace").lower()
        if "auxiliary_sphere" in text or "pseudo" in text or "3857" in text:
            return True
        if "projcs" in text:
            raise ValueError(f"{prj}: unsupported projected CRS (only WGS84 and Web Mercator)")
        return False
    return any(abs(c) > 360 for c in reader.bbox)


def _to_wgs84(geom: dict, mercator: bool) -> dict:
    if not mercator:
        return _listify(geom)
    r = 6378137.0

    def pt(c):
        x, y = c[0], c[1]
        return [math.degrees(x / r), math.degrees(2 * math.atan(math.exp(y / r)) - math.pi / 2)]

    def walk(c):
        return pt(c) if isinstance(c[0], (int, float)) else [walk(x) for x in c]

    return {"type": geom["type"], "coordinates": walk(geom["coordinates"])}


def _listify(geom: dict) -> dict:
    def walk(c):
        return list(c) if isinstance(c[0], (int, float)) else [walk(x) for x in c]

    return {"type": geom["type"], "coordinates": walk(geom["coordinates"])}


def _deleted(rec: dict) -> bool:
    return str(rec.get("DeleteThis") or "").startswith("Yes") or rec.get("IsVisible") == "No"


def list_fires(
    root: str | Path | None = None, state: str | None = None, year: int | None = None
) -> list[Fire]:
    """Every incident with a perimeter or line, with counts but no geometry."""
    root = Path(root) if root else default_root()
    fires: dict[tuple[str, int, str], Fire] = {}
    times: dict[tuple[str, int, str], set] = {}
    irwin: dict[tuple[str, int, str], set] = {}

    def get(st: str, yr: int, name: str) -> Fire:
        k = (st, yr, name)
        if k not in fires:
            fires[k] = Fire(st, yr, name, (), None, None, None)
            times[k], irwin[k] = set(), set()
        return fires[k]

    for st, yr, path in _layers(root, "POLYGONS", state, year):
        for r in _reader(path).iterRecords():
            rec = r.as_dict()
            name = str(rec["IncidentNa"]).strip()
            if not name or _deleted(rec):
                continue
            f = get(st, yr, name)
            if (i := _clean_id(rec["IRWINID"])) is not None:
                irwin[(st, yr, name)].add(i)
            if f.start is None and (t := parse_time(rec.get("DateStart"))) and t.year == yr:
                f.start = t  # (one fire has a start in 2108)
            if f.origin is None:
                f.origin = parse_origin(rec.get("FireInitPo"))
            if f.contained is None:
                f.contained = parse_time(rec.get("DateContai"))
            if rec["FeatureCat"] in PERIMETER_CATEGORIES:
                times[(st, yr, name)].add(parse_time(rec["PolygonDat"]))
    for st, yr, path in _layers(root, "LINES", state, year):
        seen: dict[tuple[str, str], bool] = {}
        for r in _reader(path).iterRecords():
            rec = r.as_dict()
            name = str(rec["IncidentNa"]).strip()
            if not name or _deleted(rec) or rec["FeatureCat"] not in TREATMENT_KIND:
                continue
            get(st, yr, name)
            if (i := _clean_id(rec["IRWINID"])) is not None:
                irwin[(st, yr, name)].add(i)
            gid = (name, str(rec["GlobalID"]))
            seen[gid] = seen.get(gid, False) or bool(parse_vertex_times(rec.get("Mitigation"))[0])
        for (name, _), timed in seen.items():
            f = fires[(st, yr, name)]
            f.n_mitigation_lines += 1
            f.n_timed_lines += timed
    for k, f in fires.items():
        f.n_perimeter_times = len(times[k] - {None})
        f.irwin_ids = tuple(sorted(irwin[k]))
    return sorted(fires.values(), key=lambda f: (f.year, f.state, f.name))


def _latest_versions(
    reader, name: str, categories
) -> dict[str, tuple[datetime | None, list[int], dict]]:
    """Per GlobalID of incident ``name``: (first seen, row indices of its latest version,
    that version's record). A version's rows are the parts of one multi-part feature. Rows
    repeating a part's record (same object ID and size) are dropped: the extract repeats some
    records, and the repeats can carry a different shape."""
    first: dict[str, datetime] = {}
    latest: dict[str, tuple[datetime, list[int], dict, set]] = {}
    for i, r in enumerate(reader.iterRecords()):
        if str(r["IncidentNa"]).strip() != name or r["FeatureCat"] not in categories:
            continue
        rec = r.as_dict()
        gid = str(rec["GlobalID"])
        v = parse_time(rec.get("GDB_FROM_D")) or datetime.min
        first[gid] = min(v, first.get(gid, v))
        if gid not in latest or v > latest[gid][0]:
            latest[gid] = (v, [], rec, set())
        if v == latest[gid][0]:
            sig = (rec.get("OBJECTID"), rec.get("GISAcres"), rec.get("LengthFeet"))
            if sig not in latest[gid][3]:
                latest[gid][3].add(sig)
                latest[gid][1].append(i)
    return {
        gid: (first[gid] if first[gid] != datetime.min else None, rows, rec)
        for gid, (_, rows, rec, _) in latest.items()
        if not _deleted(rec)
    }


def _merge(reader, rows: list[int], mercator: bool, multi: str) -> dict | None:
    """The rows' shapes as one WGS84 GeoJSON geometry (``multi`` when there are several)."""
    geoms = [
        _to_wgs84(reader.shape(i).__geo_interface__, mercator)
        for i in rows
        if reader.shape(i).points
    ]
    if not geoms:
        return None
    if len(geoms) == 1 and multi == "MultiLineString":
        return geoms[0]
    coords = []
    for g in geoms:
        coords += g["coordinates"] if g["type"].startswith("Multi") else [g["coordinates"]]
    return {"type": multi, "coordinates": coords}


def load_fire(state: str, year: int, name: str, root: str | Path | None = None) -> Fire:
    """One incident with its perimeters (oldest first) and lines, geometry in WGS84.

    Each perimeter or line is one NIFS feature at its latest archived version. Perimeters
    mapped at the same time by different methods (e.g. infrared and mixed methods) are kept
    as separate, overlapping entries, as in BurnMD.
    """
    root = Path(root) if root else default_root()
    matches = [f for f in list_fires(root, state, year) if f.name.lower() == name.lower()]
    if not matches:
        raise KeyError(f"no BurnMD fire {name!r} in {state} {year}")
    fire = matches[0]
    fire.perimeters, fire.lines = [], []

    for _, _, path in _layers(root, "POLYGONS", fire.state, fire.year):
        reader = _reader(path)
        mercator = _is_mercator(path, reader)
        for _, rows, rec in _latest_versions(reader, fire.name, PERIMETER_CATEGORIES).values():
            acres = sum(_number(reader.record(i)["GISAcres"]) or 0.0 for i in rows)
            geom = _merge(reader, rows, mercator, "MultiPolygon")
            if geom is not None:
                fire.perimeters.append(
                    Perimeter(
                        parse_time(rec.get("PolygonDat")),
                        acres,
                        str(rec.get("MapMethod") or ""),
                        rec["FeatureCat"],
                        geom,
                    )
                )
    fire.perimeters.sort(key=lambda p: (p.time is None, p.time or datetime.min, p.map_method))

    for _, _, path in _layers(root, "LINES", fire.state, fire.year):
        reader = _reader(path)
        mercator = _is_mercator(path, reader)
        categories = {str(r["FeatureCat"]) for r in reader.iterRecords()}
        for gid, (first_seen, rows, rec) in _latest_versions(reader, fire.name, categories).items():
            vt, trunc = parse_vertex_times(rec.get("Mitigation"))
            width = _number(rec.get("LineWidthF"))
            length = _number(rec.get("LengthFeet"))
            fire.lines.append(
                Line(
                    global_id=gid.strip("{}").upper(),
                    category=rec["FeatureCat"],
                    kind=TREATMENT_KIND.get(rec["FeatureCat"]),
                    time=parse_time(rec.get("LineDateTi")),
                    first_seen=first_seen,
                    width_m=width * FEET if width else None,
                    length_m=length * FEET if length else None,
                    map_method=str(rec.get("MapMethod") or ""),
                    feature_status=str(rec.get("FeatureSta") or ""),
                    vertex_times=vt,
                    vertex_times_truncated=trunc,
                    geometry=_merge(reader, rows, mercator, "MultiLineString"),
                )
            )
    fire.lines.sort(key=lambda ln: (ln.time is None, ln.time or datetime.min, ln.global_id))
    return fire


def _utc(t: datetime) -> datetime:
    """A BurnMD timestamp as an aware UTC time. NIFS stores UTC, and the perimeter times of
    45 2020-2021 BurnMD fires equal their WFIGS ``poly_PolygonDateTime`` (UTC) to the
    second; ``LineDateTi`` equals the archive time ``GDB_FROM_D`` (same clock) on 95% of
    lines. (MITRE's added ``DateStart`` is local time; it isn't used here.)"""
    from datetime import UTC

    return t.replace(tzinfo=UTC)


def _date_only(t: datetime) -> bool:
    """True for a midnight time, which BurnMD uses for a date without a time of day."""
    return (t.hour, t.minute, t.second, t.microsecond) == (0, 0, 0, 0)


#: :func:`schedule` modes: "mapped" applies each line at ``LineDateTi`` (when it was mapped:
#: built by then). "estimated" applies each segment at MITRE's back-calculated build time
#: of its later vertex: a sensitivity run only, those times are estimates, not observations.
SCHEDULE_MODES = ("mapped", "estimated")


def schedule(fire: Fire, mode: str = "mapped") -> tuple[list, dict[str, int]]:
    """The fire's mitigation lines as replay treatments
    (:class:`simfire.replay.ScheduledTreatment`, UTC), and counts of what was left out.

    Only lines with a :data:`TREATMENT_KIND` are used. Left out and counted: other line
    categories (``"no kind: <category>"``; burnouts are among them, the engine has no
    treatment for them), lines without ``LineDateTi`` (``"no time"``) and lines without
    geometry (``"no geometry"``). A time of exactly midnight is taken to be a date without
    a time of day (all 2018-2019 lines, some later ones): applying it at 00:00 UTC could put
    a line in up to a day before it existed, so such lines are left out too (``"date only"``),
    and in "estimated" mode a midnight vertex estimate counts as no estimate. In
    "estimated" mode, segments whose vertices have no estimate (the list was cut off) fall
    back to ``LineDateTi``. The keys ``"segments at mapped time"`` and ``"segments at
    estimated time"`` count applied segments, not left-out ones.
    """
    from simfire.replay import ScheduledTreatment

    if mode not in SCHEDULE_MODES:
        raise ValueError(f"mode must be one of {SCHEDULE_MODES}, got {mode!r}")
    out: list[ScheduledTreatment] = []
    skipped: dict[str, int] = {}

    def skip(why: str) -> None:
        skipped[why] = skipped.get(why, 0) + 1

    for ln in fire.lines:
        if ln.kind is None:
            skip(f"no kind: {ln.category}")
            continue
        if ln.time is None:
            skip("no time")
            continue
        if ln.geometry is None:
            skip("no geometry")
            continue
        if _date_only(ln.time):
            skip("date only")
            continue
        if mode == "mapped":
            out.append(ScheduledTreatment(_utc(ln.time), ln.kind, ln.geometry, ln.global_id))
            continue
        parts = (
            [ln.geometry["coordinates"]]
            if ln.geometry["type"] == "LineString"
            else ln.geometry["coordinates"]
        )
        by_time: dict[datetime, list] = {}
        k = 0  # vertex index over all parts, as MITRE's list runs
        for part in parts:
            for a, b in zip(part, part[1:], strict=False):
                ta = ln.vertex_times[k] if k < len(ln.vertex_times) else None
                tb = ln.vertex_times[k + 1] if k + 1 < len(ln.vertex_times) else None
                ta, tb = (None if v is None or _date_only(v) else v for v in (ta, tb))
                t = max(ta, tb) if ta and tb else None
                skip("segments at estimated time" if t else "segments at mapped time")
                by_time.setdefault(t or ln.time, []).append([a, b])
                k += 1
            k += 1
        for t, segs in sorted(by_time.items()):
            geom = {"type": "MultiLineString", "coordinates": segs}
            out.append(ScheduledTreatment(_utc(t), ln.kind, geom, ln.global_id))
    out.sort(key=lambda s: (s.time, s.label))
    return out, skipped


def fire_record(fire: Fire, incident: dict):
    """A :class:`simfire.data.fires.FireRecord` with BurnMD's perimeters (UTC) and the
    discovery time and origin of the IRWIN record ``incident``
    (:func:`simfire.data.fires.incident`).

    Perimeters mapped at the same time by several methods overlap; the largest is kept.
    Perimeters without a time are dropped. BurnMD's own start (local time, often rounded)
    and origin are not used, so the replay ignites as it would from WFIGS."""
    from simfire.data import fires

    best: dict[datetime, Perimeter] = {}
    for p in fire.perimeters:
        if p.time is not None and (p.time not in best or p.acres > best[p.time].acres):
            best[p.time] = p
    perims = [
        fires.Perimeter(_utc(t), p.geometry, p.acres, p.map_method) for t, p in sorted(best.items())
    ]
    return fires.FireRecord(
        name=fire.name,
        irwin_id=incident["irwin_id"],
        discovery=incident["discovery"],
        origin=incident["origin"],
        perimeters=perims,
        state=incident.get("state"),
        source={
            "service": "BurnMD perimeters; IRWIN discovery and origin (WFIGS Incident Locations)",
            "burnmd": fire.key,
            "credit": "MITRE BurnMD (Apache-2.0); National Interagency Fire Center (NIFC), WFIGS",
        },
    )


def to_geojson(fire: Fire) -> dict:
    """The fire's perimeters and lines as one GeoJSON FeatureCollection (WGS84)."""

    def iso(t: datetime | None) -> str | None:
        return t.isoformat() if t else None

    feats = [
        {
            "type": "Feature",
            "geometry": p.geometry,
            "properties": {
                "layer": "perimeter",
                "category": p.category,
                "time": iso(p.time),
                "acres": p.acres,
                "map_method": p.map_method,
            },
        }
        for p in fire.perimeters
    ]
    feats += [
        {
            "type": "Feature",
            "geometry": ln.geometry,
            "properties": {
                "layer": "line",
                "category": ln.category,
                "kind": ln.kind,
                "time": iso(ln.time),
                "first_seen": iso(ln.first_seen),
                "width_m": ln.width_m,
                "vertex_times": [iso(t) for t in ln.vertex_times],
                "vertex_times_truncated": ln.vertex_times_truncated,
            },
        }
        for ln in fire.lines
    ]
    return {"type": "FeatureCollection", "features": feats}
