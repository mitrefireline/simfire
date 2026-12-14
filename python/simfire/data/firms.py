"""Active fire detections from NASA FIRMS (VIIRS 375 m), as observed arrival times (N28).

FIRMS (Fire Information for Resource Management System, part of NASA's LANCE and ESDIS)
serves the VIIRS 375 m active fire product (Schroeder et al. 2014, *Remote Sensing of
Environment* 143: 85-96) from three polar orbiters: Suomi NPP, NOAA-20 and NOAA-21. Each
detection is the center of a pixel that held an active fire when the satellite passed,
with the acquisition date and time (UTC), the pixel's size along scan and along track
(km; about 0.375 at nadir, up to about 0.8 at the swath edge), a confidence class and the
fire radiative power (FRP, MW).

The area API (``/api/area/csv/<MAP_KEY>/<SOURCE>/<west,south,east,north>/<DAY_RANGE>/<DATE>``)
returns the detections in a box for ``DATE`` through ``DATE + DAY_RANGE - 1`` (UTC days,
DAY_RANGE 1-5). Each satellite has two sources: ``*_SP`` (standard processing, archived,
the better geolocation and the ``type`` field) and ``*_NRT`` (near real time, for the months
the standard product doesn't cover yet). FIRMS lists each source's date range at
``/api/data_availability``; standard processing replaces NRT a few months behind real time.
This client takes the standard product for every day it covers and NRT only after it.

**Key.** The API needs a free MAP_KEY (request one at
https://firms.modaps.eosdis.nasa.gov/api/map_key/). It is read, in order, from the ``key``
argument, the ``SIMFIRE_FIRMS_KEY`` environment variable, or ``firms_map_key`` in
``~/.config/simfire/config.toml``. FIRMS puts it in the URL path, so this module never
shows a URL: every message and exception it raises has the key replaced by ``<MAP_KEY>``
(:func:`redact`), and while it makes requests it redacts the key from the ``httpx`` and
``httpcore`` loggers too. Cache file names and contents hold no key and aren't derived from
it.

**Cache.** One CSV per (source, box, UTC day) under ``<cache>/firms/<SOURCE>/<box>/``: the
API's header and that day's rows, exactly as returned. An empty day is a header-only file,
so it isn't fetched again. NRT days are cached only once complete (before the source's
last date). A day already cached from NRT is fetched again from the standard product once
that covers it, and the standard file is preferred from then on.

**Filter** (:func:`keep`): low-confidence detections (``confidence == "l"``) are dropped.
The product's documentation ties them to daytime sun glint and a weak (< 15 K) mid-infrared
anomaly, the class most often false. Standard-product rows whose ``type`` isn't 0
("presumed vegetation fire"; 1 is a volcano, 2 another static land source, 3 offshore) are
dropped too. NRT rows have no ``type`` and are kept.

FIRMS data are NASA data, openly shared without restriction (NASA Earth science data
policy). FIRMS asks for an acknowledgment, which ``NOTICE`` and ``ACKNOWLEDGMENTS.md``
carry.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import logging
import os
import re
import time
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from simfire.data import atomic_write, cache_root, http_client

API = "https://firms.modaps.eosdis.nasa.gov/api"
#: Days per area request: the API takes 1 to 5.
MAX_DAY_RANGE = 5
#: Seconds between requests. FIRMS allows 5,000 transactions per 10 minutes per key (a
#: multi-day request may count as several); one request a second stays far below it.
MIN_REQUEST_INTERVAL = 1.0
#: Seconds to wait before each retry after a rate-limit or server error.
RETRY_DELAYS = (30.0, 60.0, 120.0, 300.0)

#: Satellites by short name: (standard source, NRT source, the CSV ``satellite`` value).
SATELLITES = {
    "snpp": ("VIIRS_SNPP_SP", "VIIRS_SNPP_NRT", "N"),
    "noaa20": ("VIIRS_NOAA20_SP", "VIIRS_NOAA20_NRT", "N20"),
    "noaa21": ("VIIRS_NOAA21_SP", "VIIRS_NOAA21_NRT", "N21"),
}
_SAT_BY_CODE = {code: name for name, (_, _, code) in SATELLITES.items()}
# The CSV's satellite column for NOAA-20 has also been "1" in some FIRMS exports.
_SAT_BY_CODE["1"] = "noaa20"

#: Confidence classes dropped by :func:`keep`.
DROP_CONFIDENCE = ("l",)
#: Standard-product ``type`` values kept by :func:`keep` (NRT rows have none and are kept).
KEEP_TYPES = (0,)

#: Fire window (:func:`fire_window`): hours before discovery and after it.
WINDOW_BEFORE_HOURS = 24.0
WINDOW_AFTER_HOURS = 120.0 + 24.0

REDACTED = "<MAP_KEY>"
_KEY_RE = re.compile(r"^[A-Za-z0-9]{16,64}$")
_HEADER = "latitude,longitude,"


class FirmsError(RuntimeError):
    """A FIRMS request or response problem. Its message never holds the MAP_KEY."""


# ---- the key -------------------------------------------------------------------------------


def config_path() -> Path:
    return Path.home() / ".config" / "simfire" / "config.toml"


def resolve_key(key: str | None = None) -> str:
    """The FIRMS MAP_KEY: ``key``, else ``SIMFIRE_FIRMS_KEY``, else ``firms_map_key`` in
    ``~/.config/simfire/config.toml``. Raises (without echoing any value) if none is set or
    it isn't a plausible key."""
    where = "the key argument"
    if not key:
        key, where = os.environ.get("SIMFIRE_FIRMS_KEY") or None, "SIMFIRE_FIRMS_KEY"
    if not key:
        cfg = config_path()
        if cfg.exists():
            with cfg.open("rb") as f:
                key = tomllib.load(f).get("firms_map_key") or None
            where = f"firms_map_key in {cfg}"
    if not key:
        raise FirmsError(
            "NASA FIRMS needs a MAP_KEY (free: https://firms.modaps.eosdis.nasa.gov/api/map_key/): "
            'set SIMFIRE_FIRMS_KEY, or add firms_map_key = "<MAP_KEY>" to '
            "~/.config/simfire/config.toml"
        )
    key = str(key).strip()
    if not _KEY_RE.match(key):
        raise FirmsError(f"{where} is not a FIRMS MAP_KEY (expected 16-64 letters and digits)")
    return key


def redact(text: Any, key: str | None) -> str:
    """``text`` as a string with every occurrence of ``key`` replaced by ``<MAP_KEY>``."""
    s = str(text)
    return s.replace(key, REDACTED) if key else s


class _RedactFilter(logging.Filter):
    """Redacts the keys in use from log records (httpx logs each request's URL at INFO)."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        if self.keys:
            msg = record.getMessage()
            for k in self.keys:
                msg = msg.replace(k, REDACTED)
            record.msg, record.args = msg, None
        return True


_LOG_FILTER = _RedactFilter()
# A logger's filter doesn't see records from its child loggers, and httpcore logs from
# children (``httpcore.http11`` logs response headers, a redirect's Location among them).
_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


def _firms_client(timeout: float):
    """An HTTP client that doesn't follow redirects: a redirect's Location would carry the
    key into logs and messages, so FIRMS answering with one is an error here."""
    client = http_client(timeout=timeout)
    client.follow_redirects = False
    return client


class _redacted_logs:
    """While active, ``key`` is redacted from the httpx and httpcore loggers' records."""

    def __init__(self, key: str):
        self.key = key

    def __enter__(self):
        for name in _LOGGERS:
            lg = logging.getLogger(name)
            if _LOG_FILTER not in lg.filters:
                lg.addFilter(_LOG_FILTER)
        _LOG_FILTER.keys.add(self.key)
        return self

    def __exit__(self, *exc):
        # Keep the filter installed; a later record can't hold a key no longer in use.
        _LOG_FILTER.keys.discard(self.key)
        return False


# ---- requests ------------------------------------------------------------------------------


def _bbox_text(bbox: Sequence[float]) -> str:
    w, s, e, n = (float(v) for v in bbox)
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError(f"bbox must be (west, south, east, north) in degrees, got {bbox}")
    return ",".join(f"{v:.5f}" for v in (w, s, e, n))


def _bbox_dir(bbox: Sequence[float]) -> str:
    return _bbox_text(bbox).replace(",", "_")


_last_request = [0.0]


def _get(client, key: str, path: str, *, what: str, sleep=time.sleep) -> str:
    """GET ``API/<path>`` where ``path`` holds ``{key}``; the body text. Retries rate limits
    and server errors after :data:`RETRY_DELAYS`. Every error is raised with the key
    redacted and without the original exception chained (its message holds the URL)."""
    url = f"{API}/{path.format(key=key)}"
    with _redacted_logs(key):
        for attempt in range(len(RETRY_DELAYS) + 1):
            wait = MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request[0])
            if wait > 0:
                sleep(wait)
            _last_request[0] = time.monotonic()
            problem = None
            try:
                r = client.get(url)
                status, text = r.status_code, r.text
            except Exception as e:  # noqa: BLE001 (re-raised below, redacted)
                status, text = None, ""
                problem = f"{type(e).__name__}: {redact(e, key)}"
            limited = status == 429 or "exceed" in text[:300].lower()
            if problem is None and status == 200 and not limited:
                return text
            retry = problem is not None or limited or (status is not None and status >= 500)
            if not retry or attempt == len(RETRY_DELAYS):
                break
            sleep(RETRY_DELAYS[attempt])
    detail = problem or f"HTTP {status}: {redact(text.strip(), key)[:300]}"
    raise FirmsError(f"FIRMS {what}: {detail}")


def availability(
    key: str | None = None, *, client=None, cache_dir: str | Path | None = None, max_age_h=24.0
) -> dict[str, tuple[dt.date, dt.date]]:
    """{source: (first day, last day)} from FIRMS's data availability list, cached for
    ``max_age_h`` hours (the list holds no key)."""
    path = (Path(cache_dir) if cache_dir else default_cache_dir()) / "availability.json"
    if path.exists():
        data = json.loads(path.read_text())
        age = dt.datetime.now(dt.UTC) - dt.datetime.fromisoformat(data["fetched"])
        if age < dt.timedelta(hours=max_age_h):
            return {
                k: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
                for k, (a, b) in data["sources"].items()
            }
    key = resolve_key(key)
    own = client is None
    client = client or _firms_client(60)
    try:
        text = _get(client, key, "data_availability/csv/{key}/all", what="data availability")
    finally:
        if own:
            client.close()
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or "data_id" not in rows[0]:
        raise FirmsError(f"FIRMS data availability: unexpected response {redact(text, key)[:200]}")
    sources = {r["data_id"]: (r["min_date"], r["max_date"]) for r in rows}
    if key in json.dumps(sources):
        raise FirmsError("FIRMS data availability: response holds the key; not cached")
    atomic_write(
        path,
        json.dumps({"fetched": dt.datetime.now(dt.UTC).isoformat(), "sources": sources}, indent=1),
    )
    return {
        k: (dt.date.fromisoformat(a), dt.date.fromisoformat(b)) for k, (a, b) in sources.items()
    }


def default_cache_dir() -> Path:
    return cache_root() / "firms"


def day_path(source: str, bbox: Sequence[float], day: dt.date, cache_dir=None) -> Path:
    """Where one (source, box, UTC day) is cached. Nothing in it derives from the key."""
    if not re.match(r"^VIIRS_[A-Z0-9]+_(SP|NRT)$", source):
        raise ValueError(f"not a VIIRS FIRMS source: {source!r}")
    root = Path(cache_dir) if cache_dir else default_cache_dir()
    return root / source / _bbox_dir(bbox) / f"{day.isoformat()}.csv"


def _split_days(text: str, days: Sequence[dt.date]) -> dict[dt.date, str]:
    """The response ``text`` cut into one CSV per day of ``days`` (header kept on each)."""
    lines = text.strip().splitlines()
    if not lines or not lines[0].startswith(_HEADER):
        raise FirmsError(f"FIRMS: not a detection CSV: {lines[0][:120] if lines else '(empty)'}")
    header = lines[0]
    col = header.split(",").index("acq_date")
    out = {d: [header] for d in days}
    for ln in lines[1:]:
        if not ln.strip():
            continue
        d = dt.date.fromisoformat(ln.split(",")[col])
        if d not in out:
            raise FirmsError(f"FIRMS returned a row for {d}, outside the {days[0]}..{days[-1]}")
        out[d].append(ln)
    return {d: "\n".join(v) + "\n" for d, v in out.items()}


def _runs(days: Sequence[dt.date], n: int) -> list[list[dt.date]]:
    """Consecutive days grouped into runs of at most ``n``."""
    out: list[list[dt.date]] = []
    for d in sorted(days):
        if out and (d - out[-1][-1]).days == 1 and len(out[-1]) < n:
            out[-1].append(d)
        else:
            out.append([d])
    return out


@dataclass
class Fetched:
    """Which source each (satellite, day) was read from, and the days no source covers."""

    sources: dict[str, dict[str, str]] = field(default_factory=dict)
    uncovered: dict[str, list[str]] = field(default_factory=dict)
    requests: int = 0


def fetch_days(
    bbox: Sequence[float],
    start: dt.date,
    end: dt.date,
    *,
    satellites: Iterable[str] = tuple(SATELLITES),
    key: str | None = None,
    offline: bool = False,
    cache_dir: str | Path | None = None,
    client=None,
    sleep=time.sleep,
    progress=None,
) -> tuple[Detections, Fetched]:
    """Every VIIRS detection in ``bbox`` on UTC days ``start`` through ``end``, unfiltered,
    from the cache or the API (standard product where it covers a day, NRT after it).

    ``offline`` reads only the cache and raises on a missing day. A day no source of a
    satellite covers (e.g. NOAA-21 before 2023) is listed in ``Fetched.uncovered``."""
    say = progress or (lambda msg: None)
    days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    if not days:
        raise ValueError(f"empty day range {start}..{end}")
    info = Fetched()
    texts: list[tuple[str, str]] = []
    avail = None
    own = False
    try:
        for sat in satellites:
            if sat not in SATELLITES:
                raise ValueError(f"satellite must be one of {sorted(SATELLITES)}, got {sat!r}")
            sp, nrt, _ = SATELLITES[sat]
            chosen: dict[dt.date, str] = {}
            need: dict[str, list[dt.date]] = {sp: [], nrt: []}
            for d in days:
                sp_path, nrt_path = (
                    day_path(sp, bbox, d, cache_dir),
                    day_path(nrt, bbox, d, cache_dir),
                )
                if sp_path.exists():
                    chosen[d] = sp
                    continue
                gap = sp_path.with_suffix(".uncovered")
                if gap.exists():
                    info.uncovered.setdefault(sat, []).append(d.isoformat())
                    continue
                if offline:
                    if nrt_path.exists():
                        chosen[d] = nrt
                        continue
                    raise FirmsError(
                        f"FIRMS {sat} {d} for box {_bbox_text(bbox)} is not cached "
                        "(fetch it first, e.g. simfire firms --set fit)"
                    )
                if avail is None:
                    avail = availability(key, client=client, cache_dir=cache_dir)
                if sp in avail and avail[sp][0] <= d <= avail[sp][1]:
                    need[sp].append(d)
                    chosen[d] = sp
                elif nrt_path.exists():
                    chosen[d] = nrt
                elif nrt in avail and avail[nrt][0] <= d <= avail[nrt][1]:
                    need[nrt].append(d)
                    chosen[d] = nrt
                else:
                    # Uncovered. Only a day before both sources' first day (the satellite
                    # wasn't flying yet) stays uncovered for good: remember those, so an
                    # offline run calls them uncovered instead of uncached. Days past a
                    # source's last day or in a gap may be covered later, so no marker.
                    firsts = [avail[s][0] for s in (sp, nrt) if s in avail]
                    if firsts and d < min(firsts):
                        atomic_write(gap, "no FIRMS source covers this day\n")
                    info.uncovered.setdefault(sat, []).append(d.isoformat())
            for source, todo in need.items():
                if not todo:
                    continue
                k = resolve_key(key)
                if client is None:
                    client, own = _firms_client(120), True
                last = avail[source][1]
                for run in _runs(todo, MAX_DAY_RANGE):
                    say(f"FIRMS {source} {run[0]}..{run[-1]} ({len(run)} d)")
                    text = _get(
                        client,
                        k,
                        f"area/csv/{{key}}/{source}/{_bbox_text(bbox)}/{len(run)}/{run[0]}",
                        what=f"{source} {run[0]}..{run[-1]}",
                        sleep=sleep,
                    )
                    info.requests += 1
                    if k in text:
                        raise FirmsError(f"FIRMS {source}: response holds the key; not cached")
                    for d, part in _split_days(text, run).items():
                        complete = d <= last if source == sp else d < last
                        if complete:
                            atomic_write(day_path(source, bbox, d, cache_dir), part)
                        else:
                            texts.append((source, part))  # used now, fetched again later
                            chosen.pop(d)
            for d, source in sorted(chosen.items()):
                info.sources.setdefault(sat, {})[d.isoformat()] = source
                texts.append((source, day_path(source, bbox, d, cache_dir).read_text()))
    finally:
        if own:
            client.close()
    return Detections.concat([parse_csv(t, s) for s, t in texts]), info


def fire_window(discovery: dt.datetime) -> tuple[dt.date, dt.date]:
    """UTC days from :data:`WINDOW_BEFORE_HOURS` before discovery to
    :data:`WINDOW_AFTER_HOURS` after it."""
    t = discovery.astimezone(dt.UTC)
    a = t - dt.timedelta(hours=WINDOW_BEFORE_HOURS)
    b = t + dt.timedelta(hours=WINDOW_AFTER_HOURS)
    return a.date(), b.date()


def fetch_fire(fire, bbox: Sequence[float], **kw) -> tuple[Detections, Fetched]:
    """:func:`fetch_days` over a fire's window (:func:`fire_window`) in ``bbox`` (the
    scenario's frame, e.g. its fire-set ``bbox``)."""
    start, end = fire_window(fire.discovery)
    return fetch_days(bbox, start, end, **kw)


# ---- the detection table -------------------------------------------------------------------


@dataclass
class Detections:
    """VIIRS detections as columns: pixel center (lon, lat, degrees), acquisition time (UTC,
    seconds since the epoch), satellite (``snpp``, ``noaa20``, ``noaa21``), source
    (``VIIRS_*_SP``/``_NRT``), confidence (``l``, ``n``, ``h``), FRP (MW), pixel size along
    scan and along track (km), ``D``/``N`` for day or night, and ``type`` (-1: none, NRT)."""

    lon: np.ndarray
    lat: np.ndarray
    time: np.ndarray
    satellite: np.ndarray
    source: np.ndarray
    confidence: np.ndarray
    frp: np.ndarray
    scan: np.ndarray
    track: np.ndarray
    daynight: np.ndarray
    type: np.ndarray

    def __len__(self) -> int:
        return len(self.lon)

    @property
    def times(self) -> list[dt.datetime]:
        return [dt.datetime.fromtimestamp(float(t), dt.UTC) for t in self.time]

    def select(self, mask: np.ndarray) -> Detections:
        return Detections(**{k: getattr(self, k)[mask] for k in _COLUMNS})

    def sorted(self) -> Detections:
        order = np.lexsort((self.lat, self.lon, self.time))
        return self.select(order)

    @classmethod
    def concat(cls, parts: Sequence[Detections]) -> Detections:
        parts = [p for p in parts if len(p)] or [_empty()]
        return cls(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in _COLUMNS}).sorted()


_COLUMNS = (
    "lon",
    "lat",
    "time",
    "satellite",
    "source",
    "confidence",
    "frp",
    "scan",
    "track",
    "daynight",
    "type",
)


def _empty() -> Detections:
    f, s = np.zeros(0, float), np.zeros(0, "<U8")
    return Detections(f, f, f, s, np.zeros(0, "<U16"), s, f, f, f, s, np.zeros(0, int))


def parse_csv(text: str, source: str) -> Detections:
    """Parse a FIRMS VIIRS area CSV (``source`` is the FIRMS source it came from)."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        if not text.strip().startswith(_HEADER):
            raise FirmsError(f"FIRMS {source}: not a detection CSV")
        return _empty()
    missing = {
        "latitude",
        "longitude",
        "acq_date",
        "acq_time",
        "satellite",
        "confidence",
        "frp",
        "scan",
        "track",
    } - set(rows[0])
    if missing:
        raise FirmsError(f"FIRMS {source}: CSV lacks {sorted(missing)}")

    def when(r: dict[str, str]) -> float:
        hhmm = r["acq_time"].strip().zfill(4)
        t = dt.datetime.fromisoformat(f"{r['acq_date']}T{hhmm[:2]}:{hhmm[2:]}").replace(
            tzinfo=dt.UTC
        )
        return t.timestamp()

    def sat(code: str) -> str:
        if code not in _SAT_BY_CODE:
            raise FirmsError(f"FIRMS {source}: unknown satellite {code!r}")
        return _SAT_BY_CODE[code]

    conf = [r["confidence"].strip().lower()[:1] for r in rows]
    bad = sorted(set(conf) - {"l", "n", "h"})
    if bad:
        raise FirmsError(f"FIRMS {source}: unknown VIIRS confidence {bad}")
    return Detections(
        lon=np.array([float(r["longitude"]) for r in rows]),
        lat=np.array([float(r["latitude"]) for r in rows]),
        time=np.array([when(r) for r in rows]),
        satellite=np.array([sat(r["satellite"].strip()) for r in rows], "<U8"),
        source=np.array([source] * len(rows), "<U16"),
        confidence=np.array(conf, "<U8"),
        frp=np.array([float(r["frp"]) for r in rows]),
        scan=np.array([float(r["scan"]) for r in rows]),
        track=np.array([float(r["track"]) for r in rows]),
        daynight=np.array([r.get("daynight", "").strip() for r in rows], "<U8"),
        type=np.array([int(r["type"]) if r.get("type", "").strip() else -1 for r in rows]),
    ).sorted()


def keep(det: Detections) -> np.ndarray:
    """The detections :func:`filter_detections` keeps: not low confidence
    (:data:`DROP_CONFIDENCE`), and of a :data:`KEEP_TYPES` type where the row has one."""
    ok = ~np.isin(det.confidence, DROP_CONFIDENCE)
    return ok & ((det.type < 0) | np.isin(det.type, KEEP_TYPES))


def filter_detections(det: Detections) -> Detections:
    return det.select(keep(det))


# ---- arrival map ---------------------------------------------------------------------------

#: Detections of one satellite less than this many minutes apart belong to one overpass.
PASS_GAP_MINUTES = 20.0
#: Overpasses less than this many hours apart belong to one overpass window (VIIRS passes
#: come in two clusters a day, near 01:30 and 13:30 local solar time).
WINDOW_GAP_HOURS = 3.0


@dataclass(frozen=True)
class Overpass:
    """One satellite's pass over the fire, as seen through its detections."""

    satellite: str
    #: Hours after the map's ``t0`` of its first and last detection.
    start_hours: float
    hours: float
    detections: int
    #: Detections whose footprint overlaps the grid.
    on_grid: int
    frp: float
    #: Index of the overpass window (:data:`WINDOW_GAP_HOURS`) it belongs to.
    window: int = 0


@dataclass
class ArrivalMap:
    """Observed first-detection time per grid cell (hours after ``t0``; inf: never).

    A cell's time is the earliest detection whose footprint (scan × track km, centered on
    the pixel center, axis-aligned with the grid) covers the cell's center. It is an upper
    bound at overpass resolution: the fire may have arrived any time since the satellite
    before. It is also coarse: a 375 m pixel lights up when fire covers part of it, so a
    30 m cell inside it can be marked before the fire got there."""

    t0: dt.datetime
    first: np.ndarray
    count: np.ndarray
    overpasses: list[Overpass]
    #: Detections whose footprint misses the grid.
    off_grid: int
    #: Per detection (in time order): hours after ``t0`` and whether it touched the grid.
    det_hours: np.ndarray
    det_on_grid: np.ndarray
    #: Per detection: (x0, x1, y0, y1) cell bounds of its footprint, clipped (-1: off grid).
    det_boxes: np.ndarray

    def detected(self, hours: float) -> np.ndarray:
        """Cells detected at or before ``hours`` after ``t0``."""
        return self.first <= hours

    def windows(self) -> list[list[Overpass]]:
        out: list[list[Overpass]] = []
        for p in self.overpasses:
            if out and out[-1][-1].window == p.window:
                out[-1].append(p)
            else:
                out.append([p])
        return out


def _overpasses(hours: np.ndarray, sats: np.ndarray, on: np.ndarray, frp: np.ndarray):
    passes: list[dict[str, Any]] = []
    for sat in sorted(set(sats.tolist())):
        idx = np.nonzero(sats == sat)[0]
        idx = idx[np.argsort(hours[idx], kind="stable")]
        cur: list[int] = []
        for i in idx:
            if cur and (hours[i] - hours[cur[-1]]) * 60.0 > PASS_GAP_MINUTES:
                passes.append({"sat": sat, "idx": cur})
                cur = []
            cur.append(int(i))
        if cur:
            passes.append({"sat": sat, "idx": cur})
    passes.sort(key=lambda p: (hours[p["idx"]].min(), p["sat"]))
    out, window, prev_end = [], 0, None
    for p in passes:
        i = np.array(p["idx"])
        start, end = float(hours[i].min()), float(hours[i].max())
        if prev_end is not None and start - prev_end > WINDOW_GAP_HOURS:
            window += 1
        prev_end = end if prev_end is None else max(prev_end, end)
        out.append(
            Overpass(p["sat"], start, end, len(i), int(on[i].sum()), float(frp[i].sum()), window)
        )
    return out


def arrival_map(det: Detections, scenario, t0: dt.datetime) -> ArrivalMap:
    """Rasterize ``det`` onto ``scenario``'s grid as first-detection hours after ``t0``.

    Footprints are scan × track rectangles around each pixel center, aligned with the grid
    axes: VIIRS scans across track, close to east-west at these latitudes, and the grid is
    within a few degrees of true north (``Scenario.grid_convergence``), so the error of the
    alignment is small next to the footprint itself."""
    h, w = scenario.landscape.shape
    cell = scenario.landscape.cell_size
    first = np.full((h, w), np.inf)
    count = np.zeros((h, w), np.int32)
    hours = (det.time - t0.timestamp()) / 3600.0
    on = np.zeros(len(det), bool)
    boxes = np.full((len(det), 4), -1, np.int64)
    if len(det):
        cx, cy = scenario.lonlat_to_grid(det.lon, det.lat)
        hx = det.scan * 1000.0 / 2.0 / cell
        hy = det.track * 1000.0 / 2.0 / cell
        for i in np.argsort(hours, kind="stable"):
            # Cells whose centers (col + 0.5) lie within the footprint; at least the cell
            # holding the pixel center.
            x0 = int(np.ceil(cx[i] - hx[i] - 0.5))
            x1 = max(int(np.floor(cx[i] + hx[i] - 0.5)), x0)
            y0 = int(np.ceil(cy[i] - hy[i] - 0.5))
            y1 = max(int(np.floor(cy[i] + hy[i] - 0.5)), y0)
            x0, x1, y0, y1 = max(x0, 0), min(x1, w - 1), max(y0, 0), min(y1, h - 1)
            if x0 > x1 or y0 > y1:
                continue
            on[i] = True
            boxes[i] = (x0, x1, y0, y1)
            sub = first[y0 : y1 + 1, x0 : x1 + 1]
            np.minimum(sub, hours[i], out=sub)
            count[y0 : y1 + 1, x0 : x1 + 1] += 1
    return ArrivalMap(
        t0,
        first,
        count,
        _overpasses(hours, det.satellite, on, det.frp),
        int((~on).sum()),
        hours,
        on,
        boxes,
    )


def outside_report(amap: ArrivalMap, scar: np.ndarray) -> dict[str, Any]:
    """Detections against the eventual final perimeter ``scar`` (a grid mask): how many
    have a footprint inside it, touching it, or apart from it (the last are other fires,
    false detections or a scar mapped too small; listed, never masked)."""
    inside = touching = apart = 0
    apart_hours: list[float] = []
    for i, (x0, x1, y0, y1) in enumerate(amap.det_boxes):
        if x0 < 0:
            continue
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        if scar[cy, cx]:
            inside += 1
        elif scar[y0 : y1 + 1, x0 : x1 + 1].any():
            touching += 1
        else:
            apart += 1
            apart_hours.append(float(amap.det_hours[i]))
    footprint = np.isfinite(amap.first)
    return {
        "detections_on_grid": int(amap.det_on_grid.sum()),
        "detections_off_grid": amap.off_grid,
        "center_in_scar": inside,
        "footprint_touches_scar": touching,
        "apart_from_scar": apart,
        "apart_first_hours": min(apart_hours) if apart_hours else None,
        "footprint_cells": int(footprint.sum()),
        "footprint_cells_outside_scar": int((footprint & ~scar).sum()),
        "scar_cells": int(scar.sum()),
        "scar_cells_detected": int((footprint & scar).sum()),
    }


# ---- comparison with a simulation ----------------------------------------------------------


def _dice(a: np.ndarray, b: np.ndarray) -> float | None:
    na, nb = int(a.sum()), int(b.sum())
    return 2 * int((a & b).sum()) / (na + nb) if na + nb else None


def timing(
    sim_hours: np.ndarray,
    first: np.ndarray,
    *,
    until: float,
    horizon: float | None = None,
    cells: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per-cell timing error, simulated arrival minus first detection (hours), over the
    cells first detected after time 0 and by ``until`` hours that the simulation reached by
    ``horizon`` (default ``until``; later lets a late simulated arrival count instead of
    dropping out), within ``cells`` if given: median and interquartile range. Also counts
    the cells detected but not reached (``cells_detected_only``) and reached after time 0
    and by ``until`` but not detected (``cells_sim_only``).

    Cells detected at or before time 0, and cells burning at time 0 in the simulation (the
    ignition cell, or a perimeter start's seed perimeter), are left out: they have no
    arrival to time."""
    horizon = until if horizon is None else max(horizon, until)
    seeded = sim_hours <= 0
    det = (first > 0) & (first <= until) & ~seeded
    sim = ~seeded & (sim_hours <= horizon)
    # A cell detected at or before time 0 isn't "reached but not detected".
    sim_early = ~seeded & (sim_hours <= until) & ~(first <= 0)
    if cells is not None:
        det, sim, sim_early = det & cells, sim & cells, sim_early & cells
    both = det & sim
    err = sim_hours[both] - first[both]
    out: dict[str, Any] = {
        "cells_both": int(both.sum()),
        "cells_detected_only": int((det & ~sim).sum()),
        "cells_sim_only": int((sim_early & ~det).sum()),
        "median_h": None,
        "q25_h": None,
        "q75_h": None,
        "early_fraction": None,
    }
    if err.size:
        q25, med, q75 = np.percentile(err, [25, 50, 75])
        out.update(
            median_h=float(med),
            q25_h=float(q25),
            q75_h=float(q75),
            early_fraction=float((err < 0).mean()),
        )
    return out


def compare(
    amap: ArrivalMap,
    sim_hours: np.ndarray,
    *,
    end_hours: float,
    horizon: float,
    cell: tuple[int, int],
    rotation: float = 0.0,
    cell_ha: float = 0.09,
    scar: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare a simulation with the FIRMS arrival map (same grid and ``t0``).

    ``sim_hours`` is the simulation's arrival per cell in hours after ``t0`` (inf: never),
    ``end_hours`` the last hour scored (overpasses after ``t0`` and up to it are), ``horizon``
    how far the simulation ran, ``cell`` the ignition cell (x, y) for bearings, ``rotation``
    the grid rotation (``Scenario.grid_rotation``) and ``scar`` the eventual final perimeter.

    * per overpass: Dice of the simulated burned area against the cumulative detected
      footprint (and against the footprint clipped to ``scar``), with both areas;
    * per overpass window: the bearing of newly detected cells and of the simulated growth
      over the same interval (from the ignition cell, as :mod:`simfire.diagnose`);
    * timing (:func:`timing`) over all detected cells and over those in ``scar``."""
    from simfire import diagnose

    passes = [p for p in amap.overpasses if 0.0 < p.hours <= end_hours]
    rows = []
    for p in passes:
        det = amap.detected(p.hours)
        sim = sim_hours <= p.hours
        row = {
            "hours": p.hours,
            "satellite": p.satellite,
            "window": p.window,
            "detections": p.detections,
            "frp": p.frp,
            "det_ha": float(det.sum() * cell_ha),
            "sim_ha": float(sim.sum() * cell_ha),
            "dice": _dice(sim, det),
        }
        if scar is not None:
            row["det_in_scar_ha"] = float((det & scar).sum() * cell_ha)
            row["dice_in_scar"] = _dice(sim, det & scar)
        rows.append(row)
    windows = []
    prev_t = 0.0
    for group in amap.windows():
        t = max(p.hours for p in group)
        if not (0.0 < t <= end_hours):
            continue
        g_det = amap.detected(t) & ~amap.detected(prev_t)
        g_sim = (sim_hours <= t) & ~(sim_hours <= prev_t)
        co = diagnose.centroid_offset(g_det, cell)
        cs = diagnose.centroid_offset(g_sim, cell)
        ob = (diagnose.bearing(*co) - rotation) % 360 if co else None
        sb = (diagnose.bearing(*cs) - rotation) % 360 if cs else None
        windows.append(
            {
                "prev_hours": prev_t,
                "hours": t,
                "passes": len(group),
                "satellites": sorted({p.satellite for p in group}),
                "det_growth_ha": float(g_det.sum() * cell_ha),
                "sim_growth_ha": float(g_sim.sum() * cell_ha),
                "det_bearing": ob,
                "sim_bearing": sb,
                "direction_error": diagnose.angle_diff(sb, ob)
                if ob is not None and sb is not None
                else None,
                "growth_dice": _dice(g_sim, g_det),
            }
        )
        prev_t = t
    first_after = [p.hours for p in amap.overpasses if p.hours > 0.0]
    before = [p for p in amap.overpasses if p.hours <= 0.0]
    out = {
        "overpasses": rows,
        "windows": windows,
        "timing": timing(sim_hours, amap.first, until=end_hours, horizon=horizon),
        "passes_before_t0": len(before),
        "detections_before_t0": int(sum(p.detections for p in before)),
        "first_pass_hours": min(first_after) if first_after else None,
    }
    if scar is not None:
        out["timing_in_scar"] = timing(
            sim_hours, amap.first, until=end_hours, horizon=horizon, cells=scar
        )
    return out


# ---- fire sets -----------------------------------------------------------------------------


def fetch_set(
    set_name: str,
    keys: Sequence[str] | None = None,
    *,
    offline: bool = False,
    key: str | None = None,
    progress=None,
) -> dict[str, dict[str, Any]]:
    """Fetch (or read from the cache) every scored fire of a fire set over its window, in
    its set frame. Per fire: detection counts (all, kept by :func:`keep`), the sources used,
    the days no source covers and the first kept detection's hours after discovery."""
    from simfire.data import fire_set, fires

    say = progress or (lambda msg: None)
    entries = [f for f in fire_set.get(set_name) if f.scored]
    if keys:
        unknown = sorted(set(keys) - {f.key for f in entries})
        if unknown:
            raise ValueError(f"no scored fire {', '.join(unknown)} in set {set_name!r}")
        entries = [f for f in entries if f.key in keys]
    out: dict[str, dict[str, Any]] = {}
    for f in entries:
        rec = fires.fetch(f.irwin_id)
        det, info = fetch_fire(rec, f.bbox, key=key, offline=offline, progress=say)
        kept = filter_detections(det)
        t = rec.discovery.timestamp()
        out[f.key] = {
            "window": [d.isoformat() for d in fire_window(rec.discovery)],
            "requests": info.requests,
            "detections": len(det),
            "kept": len(kept),
            "low_confidence": int(np.isin(det.confidence, DROP_CONFIDENCE).sum()),
            "by_satellite": {s: int((kept.satellite == s).sum()) for s in SATELLITES},
            "sources": sorted({s for d in info.sources.values() for s in d.values()}),
            "uncovered": info.uncovered,
            "first_kept_hours": float((kept.time.min() - t) / 3600) if len(kept) else None,
        }
        say(f"{f.key}: {len(det)} detections, {len(kept)} kept, {info.requests} requests")
    return out
