"""Named sets of historical fires for replay: a fixed list, so results can be compared.

``holdout`` holds eleven well-documented fires from California and Washington. Ten have
several WFIGS daily perimeters to score against, a final size of roughly 1,700 to 40,000
ha, and a frame that keeps the landscape within about 1,500 × 1,500 cells at 30 m. They
cover grass, oak woodland, chaparral, shrub-steppe, desert grass-shrub and conifer. The
set is held out: nothing in the engine is fitted to it, so use it to judge replay skill
rather than to tune parameters. Any calibration needs its own separate fires.

WFIGS carries daily perimeters mostly from 2023 on (earlier incidents have one final
perimeter each), so the set is mostly 2023 to 2026 fires. Fires with only a final
perimeter are marked ``scored=False``: they are in the set as landscapes for the browser
viewer and are left out of the per-perimeter skill scores.

Each frame (``bbox``) is fixed here, so every run downloads the same LANDFIRE clip. It was
made once with :meth:`simfire.data.fires.FireRecord.bbox`: a pad of 3 km or half the
fire's extent, reduced to a quarter of the extent and then to 3 km where the grid would
exceed about 1,500 cells. Coordinates were rounded outward to 1e-5°.

Mountain has no reported point of origin, so it starts from its earliest perimeter
(``start="perimeter"``) and its first run is not scored.

Scores in the README come from ``simfire replay --set holdout --seeds 5``.

``fit`` holds six other fires for calibrating global knobs (:mod:`simfire.calibrate`,
``docs/calibration.md``). It was chosen on 2026-12-10, before any tuning, from fire records
already cached while the held-out set was built, by the same rules: several WFIGS daily
perimeters within :data:`SET_MAX_HOURS`, a frame of at most about 1,500 cells a side made
the same way. No fire is in both sets and no fit frame overlaps a held-out one (tested),
but three fit fires are in north-central Washington near Pearl Hill and Lower Sugarloaf,
so the two sets share regional weather and fuels. Candidates left out: Line 2024 (the
largest grid, left out to keep calibration runs short), Pioneer 2024, Labor Mountain 2025
and Three Queens 2026 (little growth within 120 h on a large frame), and Coffee Pot 2024,
Pearch 2023 and Border 2 2025 (no perimeter within 120 h of discovery).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SetFire:
    #: Short name, ``<incident>-<year>``.
    key: str
    #: WFIGS incident name.
    name: str
    year: int
    #: IRWIN incident ID (WFIGS ``poly_IRWINID``, without braces).
    irwin_id: str
    #: Discovery date (local), for reference.
    discovered: str
    #: (west, south, east, north), WGS84 degrees.
    bbox: tuple[float, float, float, float]
    #: Where the replay starts: "origin" or "perimeter" (see :class:`simfire.replay.ReplayConfig`).
    start: str
    #: Main fuels and setting, in words.
    fuels: str
    #: Why the fire is in the set.
    why: str
    #: False when WFIGS has only a final perimeter: viewer landscape only, not scored.
    scored: bool = True


#: Hours after ignition up to which a set's perimeters are scored. The simulation has no
#: suppression, so later perimeters mostly measure containment, not spread.
SET_MAX_HOURS = 120.0

HOLDOUT: tuple[SetFire, ...] = (
    SetFire(
        "post-2024",
        "Post",
        2024,
        "0DC18BD0-8B1E-49B7-BF2D-75D5140D286B",
        "2024-06-15",
        (-118.91948, 34.577265, -118.75196, 34.878045),
        "origin",
        "grass and shrub, I-5 corridor near Gorman",
        "The original replay example (the drift suite pins a cropped copy). Wind-driven "
        "first-night run, then held by crews.",
    ),
    SetFire(
        "sites-2024",
        "SITES",
        2024,
        "669F10E0-1452-4080-906E-0C53EF6D2607",
        "2024-06-17",
        (-122.549, 39.07065, -122.26784, 39.44237),
        "origin",
        "chaparral, grass and oak woodland, Coast Range foothills (Colusa County)",
        "A foothill shrub and grass fire with a clean two-day run (1,800 ha at 10 h, 6,300 ha "
        "at 30 h).",
    ),
    SetFire(
        "franklin-2024",
        "Franklin",
        2024,
        "E3ECF651-9999-4283-B6C5-21846D041273",
        "2024-12-09",
        (-118.77053, 34.00424, -118.62435, 34.10063),
        "origin",
        "coastal sage and chaparral, Santa Monica Mountains (Malibu)",
        "A small, well-mapped Santa Ana wind fire through Malibu toward the coast, in December.",
    ),
    SetFire(
        "mountain-2024",
        "Mountain",
        2024,
        "70E13D7C-9894-401C-8BB4-F0A3C2F4DF4C",
        "2024-11-06",
        (-119.21691, 34.155, -118.84003, 34.42628),
        "perimeter",
        "grass and grass-shrub with orchards, Ventura County (Somis, Camarillo)",
        "A fast Santa Ana wind run (3,600 ha mapped 5 h after discovery) through farmland "
        "and homes. WFIGS has no point of origin.",
    ),
    SetFire(
        "borel-2024",
        "BOREL",
        2024,
        "4CB2F74D-51F9-47E3-8CFA-43F75DCB8A26",
        "2024-07-24",
        (-118.7734, 35.35775, -118.29463, 35.64521),
        "origin",
        "grass, shrub, oak and pinyon to conifer, Kern River Valley (Havilah)",
        "A slow start then large runs on days 3 and 4 (5,600 ha to 13,000 ha in 6 h).",
    ),
    SetFire(
        "bridge-2024",
        "BRIDGE",
        2024,
        "928C4DA9-5AD6-4E0C-A3A4-2C36FFEF7223",
        "2024-09-08",
        (-117.85111, 34.14271, -117.56931, 34.47778),
        "origin",
        "chaparral into mixed conifer, Angeles National Forest (Wrightwood)",
        "A blowup during a September heat wave: perimeters 10 h apart go from 1,700 ha to "
        "19,000 ha.",
    ),
    SetFire(
        "basin-2024",
        "Basin",
        2024,
        "8DC61EB2-33DD-40D0-BAD6-DD08BDEECD6C",
        "2024-06-26",
        (-119.30747, 36.81386, -118.9404, 36.98592),
        "origin",
        "grass, shrub and conifer understory, Kings River canyon, Sierra National Forest",
        "Steep Sierra canyon terrain with several days of growth.",
    ),
    SetFire(
        "york-2023",
        "YORK",
        2023,
        "B9E0F397-DE63-4B90-B5DA-9D04A7D2381B",
        "2023-07-28",
        (-115.35722, 35.1059, -115.05446, 35.50609),
        "origin",
        "desert grass and grass-shrub with Joshua tree woodland, Mojave National Preserve",
        "The largest fire in Mojave National Preserve's history, and the only desert fuels in "
        "the set. A 2023 fire, so it gets LF2016 fuels (the newest version that predates it).",
    ),
    SetFire(
        "lower-sugarloaf-2025",
        "Lower Sugarloaf",
        2025,
        "569FB7BD-BA9B-4706-9D42-F05C7C6AC148",
        "2025-09-01",
        (-120.66325, 47.4891, -120.23901, 47.86127),
        "origin",
        "mixed conifer and shrub, east slope of the Cascades, north-central Washington "
        "(Chelan County)",
        "A lightning fire with multi-day growth in its first five days "
        "(350 ha at 38 h, 3,700 ha at 107 h). It burned for weeks more; only the first "
        "120 h are scored.",
    ),
    SetFire(
        "pearl-hill-2026",
        "Pearl Hill",
        2026,
        "0F49DE69-5191-483F-BFE1-5B5F7F315ED3",
        "2026-07-25",
        (-119.75707, 47.93524, -119.18144, 48.12842),
        "origin",
        "grass and shrub-steppe among dryland farms, north-central Washington (Douglas County)",
        "A fast shrub-steppe run (2,400 ha at 20 h, 3,400 ha at 26 h).",
    ),
    SetFire(
        "valley-2020",
        "Valley",
        2020,
        "A55E40C0-7692-40CD-95ED-113D7936B7F7",
        "2020-09-05",
        (-116.86339, 32.64323, -116.51694, 32.83318),
        "origin",
        "grass and grass-shrub, Cleveland National Forest (San Diego County)",
        "For the viewer: a 6,600 ha foothill fire. WFIGS has only its "
        "final perimeter, so it is not scored.",
        scored=False,
    ),
)

#: Calibration fires, disjoint from :data:`HOLDOUT`. Fuel shares are of the final perimeter's
#: cells in the pre-fire LANDFIRE FBFM40 (GR grass, GS grass-shrub, SH shrub, TU timber
#: understory, TL timber litter).
FIT: tuple[SetFire, ...] = (
    SetFire(
        "lake-2024",
        "Lake",
        2024,
        "748283A9-D659-4FC4-9938-55DDE2484A19",
        "2024-07-05",
        (-120.22502, 34.63784, -119.84469, 34.88619),
        "origin",
        "chaparral, grass-shrub and oak woodland, Los Padres National Forest (Santa Barbara "
        "County); SH 54%, GS 24%",
        "A large multi-day run in July heat (1,900 ha at 2 h, 11,800 ha at 102 h).",
    ),
    SetFire(
        "airport-2024",
        "Airport",
        2024,
        "8DE09A3A-443F-4D3F-8A56-6A650C70C41A",
        "2024-09-09",
        (-117.66269, 33.56207, -117.29469, 33.78332),
        "perimeter",
        "chaparral and coastal sage, Santa Ana Mountains (Orange and Riverside Counties); "
        "SH 61%, GS 24%",
        "A September heat-wave run that doubled in a day (3,800 ha at 22 h, 7,700 ha at "
        "29 h). WFIGS has no point of origin.",
    ),
    SetFire(
        "thompson-2024",
        "THOMPSON",
        2024,
        "81E88223-B631-460F-BCA3-DF994048F12F",
        "2024-07-02",
        (-121.59342, 39.49205, -121.44046, 39.59662),
        "origin",
        "grass, oak woodland and timber understory, Sierra foothills at Oroville (Butte "
        "County); TU 33%, GR 22%, TL 17%",
        "A fast first-day run near Oroville (1,200 ha at 6 h), then held.",
    ),
    SetFire(
        "kartar-2026",
        "Kartar",
        2026,
        "860EF78F-F819-411E-B109-CE167510FC50",
        "2026-06-16",
        (-119.50005, 48.1413, -119.14762, 48.32619),
        "origin",
        "grass-shrub and grass, Okanogan County, north-central Washington; GS 48%, GR 33%",
        "A shrub-steppe run of 3,000 ha in its first 16 h, then slow growth.",
    ),
    SetFire(
        "chelan-hills-2026",
        "Chelan Hills",
        2026,
        "A5AB7E73-A987-42FC-A1CB-B15B7190A9AC",
        "2026-07-04",
        (-120.04979, 47.73893, -119.7908, 47.91238),
        "origin",
        "grass-shrub, grass and shrub above Lake Chelan, north-central Washington; GS 32%, "
        "GR 30%, SH 29%",
        "A one-day run (3,900 ha at 13 h), then held.",
    ),
    SetFire(
        "apple-acres-2025",
        "APPLE ACRES",
        2025,
        "E2A80642-A25D-4977-BDF2-0695321DEFF5",
        "2025-07-02",
        (-119.97158, 47.89699, -119.83579, 48.00374),
        "origin",
        "grass among orchards and dryland farms, north-central Washington; GR 81%",
        "A small grass fire with a clean first-day run (360 ha at 5 h, 1,300 ha at 11 h).",
    ),
)

SETS: dict[str, tuple[SetFire, ...]] = {"holdout": HOLDOUT, "fit": FIT}


def get(name: str) -> tuple[SetFire, ...]:
    """The fires of the set ``name``."""
    try:
        return SETS[name]
    except KeyError:
        raise KeyError(f"unknown fire set {name!r}; have {sorted(SETS)}") from None
