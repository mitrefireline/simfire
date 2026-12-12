"""The scenario gallery: a few real landscapes checked into ``web/gallery/`` for the viewer.

The browser viewer lists these without any export step. :data:`GALLERY` is the manifest;
:func:`build` regenerates every bundle from cached data (``~/.cache/simfire``: LANDFIRE
clips, WFIGS fire records, Open-Meteo weather), so it runs offline once the fires have been
replayed or fetched before. ``tools/build_gallery.py`` is the command line.

Each bundle is what ``simfire export-web`` writes (``simfire-web/1``, with a
``simfire-replay/2`` block for a historical fire), with each file gzip-compressed
(``<file>.gz``, no name or time in the header, so a rerun gives the same bytes) and an
``about`` line in ``<name>.json`` naming the place or fire and the data sources. Grids are
at most :data:`MAX_SIDE` cells a side: a frame that is larger is cropped, at 30 m, to a
window centred on the scored perimeters. Replay bundles store the fuel moisture at ignition
palette-encoded (:func:`simfire.replay.encode_spinup`), which is lossless and about a
third the compressed size of plain float32. ``index.json`` (not compressed) lists the
bundles for the viewer's scenario picker.

Fires come from the calibration set (:data:`simfire.data.fire_set.FIT`), plus the Post Fire,
which is in the held-out set but already shown in the README; no other held-out fire may
be added (tested).
"""

from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: Largest grid side, in cells, of a gallery bundle.
MAX_SIDE = 600
#: Held-out fires allowed in the gallery (already public in the README).
HOLDOUT_ALLOWED = frozenset({"post-2024"})
#: Where the viewer reads the gallery, relative to the repository root.
WEB_GALLERY = Path("web") / "gallery"


@dataclass(frozen=True)
class Landscape:
    """A landscape without a fire: LANDFIRE fuels and terrain for a bounding box."""

    name: str
    label: str
    #: One or two sentences on the place; the data credits are added.
    blurb: str
    #: (west, south, east, north), WGS84 degrees, fetched with the default LANDFIRE layers.
    bbox: tuple[float, float, float, float] | None = None
    #: Suggested ignition point (lon, lat).
    ignite_lonlat: tuple[float, float] | None = None
    #: (width, height, seed) of a procedural landscape instead of LANDFIRE (tests).
    procedural: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class Replay:
    """A historical fire, replayed as ``simfire replay`` does (seed 0, default options)."""

    name: str
    label: str
    #: Fire set holding the fire (:mod:`simfire.data.fire_set`); ``name`` is its key.
    fire_set: str | None = None
    #: Or a fire directory as read by :func:`simfire.replay.load_bundle` (tests).
    fire_dir: str | None = None
    #: Perimeters up to this many hours after ignition are scored.
    max_hours: float = 120.0
    max_side: int = MAX_SIDE


GALLERY: tuple[Landscape | Replay, ...] = (
    Landscape(
        "julian",
        "Julian, CA (landscape)",
        "Chaparral and grass-shrub with patches of timber around Julian, San Diego County, "
        "California (SH 45%, GS 30%): the landscape of the README's quick start.",
        bbox=(-116.70, 32.98, -116.52, 33.12),
        ignite_lonlat=(-116.585, 33.095),
    ),
    Replay("post-2024", "Post Fire 2024, CA (replay)", fire_set="holdout"),
    Replay("thompson-2024", "Thompson Fire 2024, CA (replay)", fire_set="fit"),
    Replay("apple-acres-2025", "Apple Acres Fire 2025, WA (replay)", fire_set="fit"),
)


def gzip_bytes(data: bytes) -> bytes:
    """gzip at level 9 with no file name and mtime 0: the same input gives the same bytes."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=buf, mtime=0) as f:
        f.write(data)
    return buf.getvalue()


def crop(scenario, x0: int, y0: int, width: int, height: int):
    """The ``width`` x ``height`` window of ``scenario`` whose top-left cell is (x0, y0)."""
    from simfire._core import Landscape as Land
    from simfire.scenario import BANDS, Scenario

    land = scenario.landscape
    arrays = [
        np.ascontiguousarray(getattr(land, b)[y0 : y0 + height, x0 : x0 + width]) for b in BANDS
    ]
    transform = None
    if scenario.transform:
        a, b, c, d, e, f = scenario.transform
        transform = (a, b, c + a * x0 + b * y0, d, e, f + d * x0 + e * y0)
    return Scenario(
        Land(arrays[0], arrays[1], land.cell_size, *arrays[2:]),
        scenario.name,
        scenario.crs,
        transform,
        dict(scenario.metadata),
    )


def _window(lo: int, hi: int, n: int, size: int) -> tuple[int, int]:
    """(start, length) of a window of at most ``size`` cells of ``n``, centred on lo..hi."""
    size = min(n, size)
    start = (lo + hi + 1) // 2 - size // 2
    return max(0, min(start, n - size)), size


def fit_window(fire, scenario, ignition: dt.datetime, max_hours: float, max_side: int):
    """``scenario`` cropped to ``max_side`` cells a side around the fire's origin and its
    perimeters up to ``max_hours`` after ``ignition`` (unchanged if it already fits)."""
    from simfire.data import fires

    h, w = scenario.landscape.shape
    if max(h, w) <= max_side:
        return scenario
    union = np.zeros((h, w), bool)
    for p, m in zip(fire.perimeters, fires.burned_masks(fire, scenario), strict=True):
        if (p.time - ignition) / dt.timedelta(hours=1) <= max_hours:
            union |= m
    if fire.origin:
        ox, oy = scenario.lonlat_to_cell(*fire.origin)
        if 0 <= ox < w and 0 <= oy < h:
            union[oy, ox] = True
    if not union.any():
        union[h // 2, w // 2] = True
    ys, xs = np.nonzero(union)
    x0, cw = _window(int(xs.min()), int(xs.max()), w, max_side)
    y0, ch = _window(int(ys.min()), int(ys.max()), h, max_side)
    return crop(scenario, x0, y0, cw, ch)


def _landfire_version(layers: Sequence[str]) -> str:
    return next(name.split("_")[0] for name in layers if not name.endswith("_Elev"))


def _export_landscape(entry: Landscape, staging: Path, say) -> str:
    from simfire.scenario import Scenario

    if entry.procedural:
        w, h, seed = entry.procedural
        scn = Scenario.procedural(w, h, seed=seed)
        source = f"Procedural terrain and fuels, seed {seed}"
    else:
        from simfire.data import landfire

        scn = Scenario.from_landfire(entry.bbox, name=entry.name, progress=say)
        version = _landfire_version(landfire.DEFAULT_LAYERS)
        source = f"Data: LANDFIRE {version} fuels, canopy and terrain"
    scn = fit_window_plain(scn, MAX_SIDE)
    scn.name = entry.name
    ignition = scn.lonlat_to_cell(*entry.ignite_lonlat) if entry.ignite_lonlat else None
    scn.export_web(staging, ignition=ignition)
    return f"{entry.blurb} {source} ({scn.landscape.cell_size:g} m)."


def fit_window_plain(scenario, max_side: int):
    """``scenario`` cropped to its central ``max_side`` square (unchanged if it fits)."""
    h, w = scenario.landscape.shape
    x0, cw = _window(0, w - 1, w, max_side)
    y0, ch = _window(0, h - 1, h, max_side)
    return scenario if (cw, ch) == (w, h) else crop(scenario, x0, y0, cw, ch)


def _export_replay(entry: Replay, staging: Path, say) -> str:
    from simfire import replay
    from simfire.data import fire_set, fires, landfire
    from simfire.scenario import Scenario

    start = "origin"
    set_note = ""
    if entry.fire_set:
        f = next((e for e in fire_set.get(entry.fire_set) if e.key == entry.name), None)
        if f is None:
            raise KeyError(f"{entry.name} is not in the {entry.fire_set} set")
        if entry.fire_set == "holdout" and entry.name not in HOLDOUT_ALLOWED:
            raise ValueError(f"{entry.name} is a held-out fire; the gallery may not show it")
        fire = fires.fetch(f.irwin_id, progress=say)
        layers = landfire.prefire_layers(f.year)
        scn = Scenario.from_landfire(f.bbox, name=entry.name, layers=layers, progress=say)
        start = f.start
        wx = None
        set_name = {"holdout": "held-out", "fit": "calibration (fit)"}[entry.fire_set]
        set_note = f" {f.fuels[0].upper()}{f.fuels[1:]}. In SimFire's {set_name} fire set."
        version = f" {_landfire_version(layers)}"
    else:
        fire, scn, wx = replay.load_bundle(entry.fire_dir)
        version = ""
    cfg = replay.ReplayConfig(start=start, max_hours=entry.max_hours)
    full = scn.landscape.shape
    scn = fit_window(fire, scn, replay.ignition_time(fire, cfg), entry.max_hours, entry.max_side)
    scn.name = entry.name
    if wx is None:
        wx = replay.fetch_weather(fire, cfg)
    replay.export_web(fire, scn, wx, staging, cfg, progress=say, spinup_encoding="float32-palette")
    h, w = scn.landscape.shape
    cropped = f", cropped from {full[1]} × {full[0]} cells" if (h, w) != full else ""
    state = f", {fire.state.removeprefix('US-')}" if fire.state else ""
    found = fire.discovery.astimezone(dt.UTC).strftime("%Y-%m-%d")
    return (
        f"{fire.name.title()} Fire{state}, discovered {found}.{set_note} Data: LANDFIRE"
        f"{version} fuels and terrain mapped before the fire ({scn.landscape.cell_size:g} m"
        f"{cropped}), NIFC WFIGS perimeters ({len(fire.perimeters)}), Open-Meteo hourly "
        "weather (CC BY 4.0)."
    )


def build(
    out: str | Path,
    entries: Sequence[Landscape | Replay] = GALLERY,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Regenerate the gallery in ``out``: ``<file>.gz`` for every bundle file, and
    ``index.json``. Earlier ``*.gz`` files and ``index.json`` in ``out`` are replaced; other
    files are left alone. Returns the index entries, each with ``files`` (compressed size
    of each file in bytes) and ``bytes`` (their total)."""
    say = progress or (lambda msg: None)
    out = Path(out)
    names = [e.name for e in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate gallery names in {names}")
    index: list[dict[str, Any]] = []
    blobs: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory(prefix="simfire-gallery.") as tmp:
        for entry in entries:
            staging = Path(tmp) / entry.name
            say(f"{entry.name}: exporting")
            if isinstance(entry, Replay):
                about = _export_replay(entry, staging, say)
            else:
                about = _export_landscape(entry, staging, say)
            meta_path = staging / f"{entry.name}.json"
            meta = json.loads(meta_path.read_text())
            meta["about"] = about
            meta_path.write_text(json.dumps(meta, separators=(",", ":")))
            (staging / "index.json").unlink()
            files = {}
            for p in sorted(staging.iterdir()):
                raw = p.read_bytes()
                # The viewer inflates a gallery file only if it starts with the gzip magic
                # (a server may already have decoded it), so a raw file must not.
                if raw[:2] == b"\x1f\x8b":
                    raise RuntimeError(f"{p.name} starts with the gzip magic bytes")
                blob = gzip_bytes(raw)
                blobs[f"{p.name}.gz"] = blob
                files[f"{p.name}.gz"] = len(blob)
            index.append(
                {
                    "name": entry.name,
                    "label": entry.label,
                    "width": meta["width"],
                    "height": meta["height"],
                    "replay": "replay" in meta,
                    "about": about,
                    "files": files,
                    "bytes": sum(files.values()),
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.gz"), out / "index.json"]:
        old.unlink(missing_ok=True)
    for name, blob in blobs.items():
        (out / name).write_bytes(blob)
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index
