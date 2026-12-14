"""simfire.data.burnmd on a tiny synthetic extract written here (no network, no real data).

The fixture copies the quirks found in the real BurnMD extract (docs/validation.md,
BurnMD, N20): archived versions of one feature, repeated records, a multi-part perimeter, a
polygon layer in Web Mercator with no .prj, a "lon, lat" origin, a per-vertex time list cut
off at the DBF's 254 characters, a 1899 "time only" timestamp and a deleted feature.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest
import shapefile
from simfire.cli import main
from simfire.data import burnmd

WGS84_PRJ = (
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]'
)
IRWIN = "{A55E40C0-7692-40CD-95ED-113D7936B7F7}"


def merc(lon: float, lat: float) -> tuple[float, float]:
    r = 6378137.0
    return math.radians(lon) * r, r * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def square(lon: float, lat: float, d: float, mercator: bool = False):
    ring = [(lon, lat), (lon, lat + d), (lon + d, lat + d), (lon + d, lat), (lon, lat)]
    return [[merc(*p) if mercator else p for p in ring]]


POLY_FIELDS = [
    ("OBJECTID", "C", 20),
    ("IncidentNa", "C", 50),
    ("FeatureCat", "C", 50),
    ("MapMethod", "C", 50),
    ("GISAcres", "C", 30),
    ("DeleteThis", "C", 30),
    ("IsVisible", "C", 5),
    ("PolygonDat", "C", 30),
    ("IRWINID", "C", 40),
    ("GlobalID", "C", 40),
    ("GDB_FROM_D", "C", 30),
    ("FireInitPo", "C", 40),
    ("DateStart", "C", 30),
    ("DateContai", "C", 30),
]
LINE_FIELDS = [
    ("OBJECTID", "N", 10, 0),
    ("IncidentNa", "C", 50),
    ("FeatureCat", "C", 50),
    ("MapMethod", "C", 50),
    ("DeleteThis", "C", 30),
    ("IsVisible", "C", 5),
    ("FeatureSta", "C", 20),
    ("LineDateTi", "C", 30),
    ("LengthFeet", "N", 12, 1),
    ("IRWINID", "C", 40),
    ("GlobalID", "C", 40),
    ("LineWidthF", "N", 8, 1),
    ("GDB_FROM_D", "C", 30),
    ("Mitigation", "C", 254),
]


def write(path, shape_type, fields, rows, prj: str | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with shapefile.Writer(str(path), shapeType=shape_type) as w:
        for f in fields:
            w.field(*f)
        for geom, rec in rows:
            (w.poly if shape_type == shapefile.POLYGON else w.line)(geom)
            w.record(**rec)
    if prj is not None:
        path.with_suffix(".prj").write_text(prj)


def poly(oid, cat, acres, when, gid, frm, **extra):
    rec = dict(
        OBJECTID=oid,
        IncidentNa="Valley",
        FeatureCat=cat,
        MapMethod="Mixed Methods",
        GISAcres=str(acres),
        DeleteThis="No",
        IsVisible="Yes",
        PolygonDat=when,
        IRWINID=IRWIN,
        GlobalID=gid,
        GDB_FROM_D=frm,
        FireInitPo="-116.69, 32.76",  # lon first, as in a few real records
        DateStart="2020/09/05 21:15:00.000",
        DateContai="2020/09/24 23:59:59.000",
    )
    rec.update(extra)
    return rec


def line(oid, cat, when, gid, frm, mitigation="", width=None, **extra):
    rec = dict(
        OBJECTID=oid,
        IncidentNa="Valley",
        FeatureCat=cat,
        MapMethod="GPS-Walked",
        DeleteThis="No",
        IsVisible="Yes",
        FeatureSta="Approved",
        LineDateTi=when,
        LengthFeet=3280.8,
        IRWINID=IRWIN,
        GlobalID=gid,
        LineWidthF=width,
        GDB_FROM_D=frm,
        Mitigation=mitigation,
    )
    rec.update(extra)
    return rec


@pytest.fixture
def root(tmp_path):
    base = tmp_path / "BurnMD"
    # California 2020 polygons in Web Mercator with no .prj, as in several real layers.
    g1, g2 = "{11111111-0000-0000-0000-000000000001}", "{11111111-0000-0000-0000-000000000002}"
    t1, t2 = "2020/09/06 04:59:47.000", "2020/09/07 16:34:59.000"
    write(
        base / "California/2020/CA_POLYGONS_2020.shp",
        shapefile.POLYGON,
        POLY_FIELDS,
        [
            # g1: an early version, then the latest version in two parts, one repeated.
            (
                square(-116.7, 32.75, 0.01, True),
                poly("1", "Wildfire Daily Fire Perimeter", 50.0, t1, g1, "2020/09/06 05:00:00.000"),
            ),
            (
                square(-116.7, 32.75, 0.02, True),
                poly(
                    "2", "Wildfire Daily Fire Perimeter", 200.0, t1, g1, "2020/09/06 09:00:00.000"
                ),
            ),
            (
                square(-116.6, 32.75, 0.001, True),
                poly("2", "Wildfire Daily Fire Perimeter", 0.5, t1, g1, "2020/09/06 09:00:00.000"),
            ),
            (
                square(-116.5, 32.75, 0.001, True),
                poly(
                    "2", "Wildfire Daily Fire Perimeter", 200.0, t1, g1, "2020/09/06 09:00:00.000"
                ),
            ),
            (
                square(-116.7, 32.75, 0.05, True),
                poly(
                    "3", "Wildfire Daily Fire Perimeter", 900.0, t2, g2, "2020/09/07 17:00:00.000"
                ),
            ),
            # Not a perimeter, and a deleted perimeter: both left out.
            (
                square(-116.7, 32.75, 0.01, True),
                poly("4", "IR Intense Heat", 10.0, t2, "{X}", "2020/09/07 17:00:00.000"),
            ),
            (
                square(-116.7, 32.75, 0.06, True),
                poly(
                    "5",
                    "Wildfire Daily Fire Perimeter",
                    1.0,
                    t2,
                    "{Y}",
                    "2020/09/07 18:00:00.000",
                    DeleteThis="Yes - Editing Mistake",
                ),
            ),
        ],
        prj=None,
    )
    full = str(
        ["2020/09/06 16:00:00.000000", "2020/09/06 18:00:00.000000", "2020/09/06 20:00:00.000000"]
    )
    cut = str([f"2020/09/07 {h:02d}:00:00.000000" for h in range(12)])[:254]
    write(
        base / "California/2020/CA_LINES_2020.shp",
        shapefile.POLYLINE,
        LINE_FIELDS,
        [
            (
                [[(-116.70, 32.76), (-116.69, 32.76), (-116.68, 32.76)]],
                line(
                    1,
                    "Completed Dozer Line",
                    "2020/09/06 20:00:00.000",
                    "{D1}",
                    "2020/09/07 10:00:00.000",
                    full,
                    width=12,
                ),
            ),
            # A later version of the same line, with a new width.
            (
                [[(-116.70, 32.76), (-116.69, 32.76), (-116.68, 32.76)]],
                line(
                    1,
                    "Completed Dozer Line",
                    "2020/09/06 20:00:00.000",
                    "{D1}",
                    "2020/09/08 10:00:00.000",
                    full,
                    width=15,
                ),
            ),
            (
                [[(-116.70 + i / 1000, 32.77) for i in range(20)]],
                line(
                    2,
                    "Completed Hand Line",
                    "2020/09/07 21:00:00.000",
                    "{H1}",
                    "2020/09/08 01:00:00.000",
                    cut,
                ),
            ),
            (
                [[(-116.70, 32.78), (-116.69, 32.78)]],
                line(
                    3,
                    "Completed Hand Line",
                    "2020/09/07 21:00:00.000",
                    "{H2}",
                    "2020/09/08 01:00:00.000",
                    str(["1899/12/29 18:35:46.493384", "2020/09/07 21:00:00.000000"]),
                ),
            ),
            (
                [[(-116.70, 32.79), (-116.69, 32.79)]],
                line(
                    4,
                    "Uncontrolled Fire Edge",
                    "2020/09/06 20:00:00.000",
                    "{E1}",
                    "2020/09/07 10:00:00.000",
                ),
            ),
            (
                [[(-116.70, 32.80), (-116.69, 32.80)]],
                line(
                    5,
                    "Completed Dozer Line",
                    "2020/09/06 20:00:00.000",
                    "{D2}",
                    "2020/09/07 10:00:00.000",
                    DeleteThis="Yes",
                ),
            ),
        ],
        prj=WGS84_PRJ,
    )
    # A second state, WGS84, with "lat, lon" origin and no lines.
    write(
        base / "Nevada/2020/NV_POLYGONS_2020.shp",
        shapefile.POLYGON,
        POLY_FIELDS,
        [
            (
                square(-119.6, 38.8, 0.02),
                poly(
                    "9",
                    "Wildfire Daily Fire Perimeter",
                    300.0,
                    t1,
                    "{N1}",
                    "2020/09/06 05:00:00.000",
                    IncidentNa="Numbers",
                    FireInitPo="38.843, -119.639",
                    IRWINID="",
                ),
            )
        ],
        prj=WGS84_PRJ,
    )
    return base


def test_parsers():
    assert burnmd.parse_time("2020/09/06 20:00:00.000") == datetime(2020, 9, 6, 20)
    assert burnmd.parse_time("2018-07-27") == datetime(2018, 7, 27)
    assert burnmd.parse_time("1899/12/29 18:35:46.493384") is None
    assert burnmd.parse_time("") is None
    # Formats in the real extract that a two-digit-only pattern dropped (review of a2c52d5).
    assert burnmd.parse_time("2020/7/13 16:40:59.000") == datetime(2020, 7, 13, 16, 40, 59)
    assert burnmd.parse_time("06/18/2021 18:45:00.000") == datetime(2021, 6, 18, 18, 45)
    assert burnmd.parse_time("2020/17/12") is None  # month and day swapped: impossible


def test_projected_prj_other_than_web_mercator_is_refused(tmp_path):
    utm = (
        'PROJCS["NAD_1983_UTM_Zone_11N",GEOGCS["GCS_North_American_1983"],'
        'PROJECTION["Transverse_Mercator"]]'
    )
    shp = tmp_path / "x.shp"
    shp.with_suffix(".prj").write_text(utm)
    with pytest.raises(ValueError, match="unsupported projected CRS"):
        burnmd._is_mercator(shp, None)
    shp.with_suffix(".prj").write_text('PROJCS["WGS_1984_Web_Mercator_Auxiliary_Sphere"]')
    assert burnmd._is_mercator(shp, None)
    assert burnmd.parse_origin("33.965, -111.1131") == (-111.1131, 33.965)
    assert burnmd.parse_origin("-120.143473, 39.702438") == (-120.143473, 39.702438)
    assert burnmd.parse_origin("()") is None
    times, cut = burnmd.parse_vertex_times("['2020/09/06 16:00:00.000000', '2020/09/06 17:0")
    assert times == (datetime(2020, 9, 6, 16),) and cut


def test_list_fires(root):
    fires = {f.key: f for f in burnmd.list_fires(root)}
    assert set(fires) == {"California/2020/Valley", "Nevada/2020/Numbers"}
    v = fires["California/2020/Valley"]
    assert v.irwin_ids == ("A55E40C0-7692-40CD-95ED-113D7936B7F7",)
    assert v.start == datetime(2020, 9, 5, 21, 15)
    assert v.origin == (-116.69, 32.76)
    assert v.n_perimeter_times == 2
    # D1 (two versions) and H1, H2; not the fire edge or the deleted D2.
    assert (v.n_mitigation_lines, v.n_timed_lines) == (3, 3)
    n = fires["Nevada/2020/Numbers"]
    assert n.origin == (-119.639, 38.843) and n.irwin_ids == () and n.n_mitigation_lines == 0
    assert [f.name for f in burnmd.list_fires(root, state="nevada")] == ["Numbers"]


def test_load_fire(root):
    fire = burnmd.load_fire("California", 2020, "valley", root=root)
    # Perimeters: g1 at its latest version (two parts, the repeat dropped), then g2.
    assert [(p.time, p.acres) for p in fire.perimeters] == [
        (datetime(2020, 9, 6, 4, 59, 47), 200.5),
        (datetime(2020, 9, 7, 16, 34, 59), 900.0),
    ]
    first = fire.perimeters[0].geometry
    assert first["type"] == "MultiPolygon" and len(first["coordinates"]) == 2
    lon, lat = first["coordinates"][0][0][0]  # reprojected from Web Mercator
    assert lon == pytest.approx(-116.7) and lat == pytest.approx(32.75)

    lines = {ln.global_id: ln for ln in fire.lines}
    assert set(lines) == {"D1", "H1", "H2", "E1"}
    assert [ln.global_id for ln in fire.mitigations] == ["D1", "H1", "H2"]
    d1 = lines["D1"]
    assert d1.kind == "dozer" and d1.width_m == pytest.approx(15 * 0.3048)  # latest version
    assert d1.first_seen == datetime(2020, 9, 7, 10)
    assert d1.time == datetime(2020, 9, 6, 20) and d1.length_m == pytest.approx(1000.0, abs=0.1)
    assert len(d1.vertex_times) == len(d1.geometry["coordinates"]) == 3
    assert not d1.vertex_times_truncated and d1.vertex_times[-1] == d1.time
    h1 = lines["H1"]
    assert h1.kind == "handline" and h1.width_m is None
    assert h1.vertex_times_truncated and 0 < len(h1.vertex_times) < 20
    assert lines["H2"].vertex_times == (None, datetime(2020, 9, 7, 21))
    assert lines["E1"].kind is None

    with pytest.raises(KeyError):
        burnmd.load_fire("California", 2020, "Nope", root=root)


def test_missing_extract(tmp_path):
    with pytest.raises(FileNotFoundError, match="BurnMD.zip"):
        burnmd.list_fires(tmp_path / "absent")


def test_cli(root, tmp_path, capsys):
    assert main(["burnmd", "--root", str(root), "--min-perimeters", "2"]) == 0
    out = capsys.readouterr().out
    assert "Valley" in out and "Numbers" not in out and "1 fires" in out
    gj = tmp_path / "valley.geojson"
    args = ["burnmd", "--root", str(root), "--state", "California", "--year", "2020"]
    assert main([*args, "--fire", "Valley", "--geojson", str(gj)]) == 0
    feats = json.loads(gj.read_text())["features"]
    assert [f["properties"]["layer"] for f in feats].count("perimeter") == 2
    assert {f["properties"]["kind"] for f in feats if f["properties"]["layer"] == "line"} == {
        "dozer",
        "handline",
        None,
    }
    with pytest.raises(SystemExit):
        main(["burnmd", "--root", str(root), "--fire", "Valley"])


def test_schedule_at_mapped_time(root):
    fire = burnmd.load_fire("California", 2020, "Valley", root=root)
    trs, skipped = burnmd.schedule(fire, "mapped")
    assert [(t.label, t.kind, t.time) for t in trs] == [
        ("D1", "dozer", datetime(2020, 9, 6, 20, tzinfo=UTC)),
        ("H1", "handline", datetime(2020, 9, 7, 21, tzinfo=UTC)),
        ("H2", "handline", datetime(2020, 9, 7, 21, tzinfo=UTC)),
    ]
    assert skipped == {"no kind: Uncontrolled Fire Edge": 1}
    with pytest.raises(ValueError):
        burnmd.schedule(fire, "early")


def test_schedule_leaves_out_date_only_lines(root):
    # A midnight LineDateTi is a date without a time of day: at 00:00 UTC the line could go
    # in up to a day before it existed, so it is left out (and a midnight vertex estimate
    # counts as no estimate).
    import dataclasses

    fire = burnmd.load_fire("California", 2020, "Valley", root=root)
    fire.lines = [
        dataclasses.replace(ln, time=ln.time.replace(hour=0, minute=0, second=0, microsecond=0))
        if ln.time is not None and ln.kind == "dozer"
        else ln
        for ln in fire.lines
    ]
    trs, skipped = burnmd.schedule(fire, "mapped")
    assert [t.label for t in trs] == ["H1", "H2"]
    assert skipped["date only"] == 1
    trs, _ = burnmd.schedule(fire, "estimated")
    assert all(t.label != "D1" for t in trs)


def test_incident_reads_its_cache(tmp_path):
    # Offline: a cached IRWIN record is parsed without touching the network.
    from simfire.data import fires

    irwin = "A55E40C0-0000-4000-8000-000000000001"
    cache = tmp_path / "incidents"
    cache.mkdir()
    attrs = {
        "IncidentName": "Test",
        "FireDiscoveryDateTime": 1599365700000,  # 2020-09-06 04:15 UTC
        "InitialLatitude": 32.7,
        "InitialLongitude": -116.6,
        "POOState": "US-CA",
        "ContainmentDateTime": None,
    }
    (cache / f"{fires.canonical_irwin(irwin)}.json").write_text(json.dumps(attrs))
    inc = fires.incident(irwin, cache_dir=tmp_path)
    assert inc["discovery"] == datetime(2020, 9, 6, 4, 15, tzinfo=UTC)
    assert inc["origin"] == (-116.6, 32.7)
    assert inc["state"] == "US-CA" and inc["containment"] is None


def test_schedule_at_estimated_time(root):
    fire = burnmd.load_fire("California", 2020, "Valley", root=root)
    trs, skipped = burnmd.schedule(fire, "estimated")
    d1 = [t for t in trs if t.label == "D1"]
    # Two segments, each at its later vertex's estimate (18:00, 20:00).
    assert [t.time.hour for t in d1] == [18, 20]
    assert all(len(t.geometry["coordinates"]) == 1 for t in d1)
    # H2's first vertex has no estimate (1899 time-only value): its segment keeps LineDateTi.
    (h2,) = [t for t in trs if t.label == "H2"]
    assert h2.time == datetime(2020, 9, 7, 21, tzinfo=UTC)
    # H1's list is cut off: the segments past it fall back to the mapped time.
    h1 = [t for t in trs if t.label == "H1"]
    assert len(h1) > 1 and h1[-1].time == datetime(2020, 9, 7, 21, tzinfo=UTC)
    assert skipped["segments at mapped time"] >= 2 and skipped["segments at estimated time"] >= 3


def test_fire_record_takes_discovery_and_origin_from_irwin(root):
    fire = burnmd.load_fire("California", 2020, "Valley", root=root)
    disc = datetime(2020, 9, 6, 4, 15, tzinfo=UTC)
    inc = {"irwin_id": fire.irwin_ids[0], "discovery": disc, "origin": (-116.6, 32.7)}
    rec = burnmd.fire_record(fire, inc)
    assert rec.discovery == disc and rec.origin == (-116.6, 32.7)
    assert [p.time for p in rec.perimeters] == [
        datetime(2020, 9, 6, 4, 59, 47, tzinfo=UTC),
        datetime(2020, 9, 7, 16, 34, 59, tzinfo=UTC),
    ]
    assert rec.source["burnmd"] == "California/2020/Valley"
