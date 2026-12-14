"""Offline tests of the NASA FIRMS client and the satellite arrival map (N28).

The fixture ``tests/data/firms_apple_acres_2025/`` holds two days of real VIIRS detections
over Apple Acres 2025 as FIRMS returned them (public NASA data; no key, no URL)."""

import datetime as dt
import logging
import traceback
from pathlib import Path

import httpx
import numpy as np
import pytest
import rasterio  # noqa: F401  (the data extra is required; fail loudly, never skip)
from simfire import diagnose, replay
from simfire.data import fires, firms

DATA = Path(__file__).parent / "data"
FIXTURE = DATA / "firms_apple_acres_2025"
APPLE = DATA / "replay_apple_acres_2025"
UTC = dt.UTC
#: A made-up key in the FIRMS format (32 hex digits); never a real one.
KEY = "0123456789abcdef0123456789abcdef"


def _fixture(name: str) -> str:
    return (FIXTURE / name).read_text()


@pytest.fixture
def no_config(tmp_path, monkeypatch):
    """No key anywhere: an empty home and no environment variable."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SIMFIRE_FIRMS_KEY", raising=False)
    return tmp_path / "home"


# ---- the key -------------------------------------------------------------------------------


def test_key_from_env_then_config(no_config, monkeypatch):
    with pytest.raises(firms.FirmsError, match="SIMFIRE_FIRMS_KEY") as e:
        firms.resolve_key()
    assert "firms_map_key" in str(e.value)
    cfg = no_config / ".config" / "simfire" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(f'firms_map_key = "{KEY}"\n')
    assert firms.resolve_key() == KEY
    other = "f" * 32
    monkeypatch.setenv("SIMFIRE_FIRMS_KEY", other)
    assert firms.resolve_key() == other  # the environment wins over the file
    assert firms.resolve_key(KEY) == KEY  # an explicit key wins over both


def test_bad_key_is_refused_without_echoing_it(no_config, monkeypatch):
    bad = "secret/../" + KEY
    monkeypatch.setenv("SIMFIRE_FIRMS_KEY", bad)
    with pytest.raises(firms.FirmsError) as e:
        firms.resolve_key()
    assert bad not in str(e.value) and KEY not in str(e.value)


def test_redact():
    url = f"{firms.API}/area/csv/{KEY}/VIIRS_SNPP_SP/-1,0,1,2/1/2024-07-05"
    assert KEY not in firms.redact(url, KEY)
    assert "/area/csv/<MAP_KEY>/VIIRS_SNPP_SP" in firms.redact(url, KEY)
    assert firms.redact("no key here", KEY) == "no key here"


def _assert_clean(exc: BaseException):
    """The key appears nowhere in the exception, its chain or its printed traceback."""
    text = "".join(traceback.format_exception(exc))
    assert KEY not in text
    assert KEY not in repr(exc)
    assert exc.__cause__ is None and exc.__context__ is None


def test_http_errors_are_redacted(caplog):
    def bad_request(request):
        return httpx.Response(400, text=f"Invalid area for {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(bad_request))
    caplog.set_level(logging.DEBUG)
    with pytest.raises(firms.FirmsError) as e:
        firms._get(client, KEY, "area/csv/{key}/VIIRS_SNPP_SP/x/1/2024-07-05", what="t")
    assert "<MAP_KEY>" in str(e.value) and "HTTP 400" in str(e.value)
    _assert_clean(e.value)
    # httpx logs each request's URL; the filter redacts it.
    logged = [r.getMessage() for r in caplog.records]
    assert any("<MAP_KEY>" in m for m in logged)
    assert not any(KEY in m for m in logged)


def test_long_error_bodies_are_redacted_before_truncation():
    # A key straddling the truncation point must not leave a fragment behind.
    body = "x" * 290 + KEY + " trailing"
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(400, text=body)))
    with pytest.raises(firms.FirmsError) as e:
        firms._get(client, KEY, "x/{key}", what="t")
    assert KEY[:6] not in str(e.value)
    _assert_clean(e.value)


def test_connection_errors_are_redacted_and_retried():
    calls = []

    def drop(request):
        calls.append(request)
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    client = httpx.Client(transport=httpx.MockTransport(drop))
    with pytest.raises(firms.FirmsError) as e:
        firms._get(client, KEY, "x/{key}", what="t", sleep=lambda s: None)
    assert len(calls) == len(firms.RETRY_DELAYS) + 1
    assert "ConnectError" in str(e.value) and "<MAP_KEY>" in str(e.value)
    _assert_clean(e.value)


def test_rate_limit_backs_off_then_succeeds():
    answers = iter([httpx.Response(429, text="Too many"), httpx.Response(200, text="ok")])
    waits = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: next(answers)))
    assert firms._get(client, KEY, "x/{key}", what="t", sleep=waits.append) == "ok"
    assert firms.RETRY_DELAYS[0] in waits


# ---- fetching and the cache ----------------------------------------------------------------

AVAILABILITY = (
    "data_id,min_date,max_date\n"
    "VIIRS_SNPP_SP,2012-01-20,2025-07-03\n"
    "VIIRS_SNPP_NRT,2025-07-04,2025-07-05\n"
)


def test_fetch_caches_per_day_without_the_key(tmp_path):
    snpp = _fixture("VIIRS_SNPP_SP_2025-07-03.csv")
    header = snpp.splitlines()[0]
    nrt_row = "47.9,-119.9,330,0.4,0.4,2025-07-04,1012,N,VIIRS,n,2.0NRT,290,5.5,N"
    nrt = header.rsplit(",type", 1)[0] + "\n" + nrt_row + "\n"
    seen = []

    def handler(request):
        path = request.url.path
        seen.append(path)
        assert f"/{KEY}/" in path  # the key travels only in the request
        if "data_availability" in path:
            return httpx.Response(200, text=AVAILABILITY)
        if "/VIIRS_SNPP_SP/" in path:
            assert path.endswith("/2/2025-07-02")  # two days from Jul 2
            return httpx.Response(200, text=snpp)
        if "/VIIRS_SNPP_NRT/" in path:
            assert path.endswith("/2/2025-07-04")
            return httpx.Response(200, text=nrt)
        raise AssertionError(path)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    bbox = (-120.0, 47.8, -119.8, 48.0)
    det, info = firms.fetch_days(
        bbox,
        dt.date(2025, 7, 2),
        dt.date(2025, 7, 5),
        satellites=["snpp"],
        key=KEY,
        cache_dir=tmp_path,
        client=client,
        sleep=lambda s: None,
    )
    assert info.requests == 2 and len(det) == 58 + 1
    assert info.sources["snpp"] == {
        "2025-07-02": "VIIRS_SNPP_SP",
        "2025-07-03": "VIIRS_SNPP_SP",
        "2025-07-04": "VIIRS_SNPP_NRT",
    }
    # 2025-07-05 is NRT's last (incomplete) day: used, not cached, and not in sources.
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.csv"))
    box = "-120.00000_47.80000_-119.80000_48.00000"
    assert files == [
        f"VIIRS_SNPP_NRT/{box}/2025-07-04.csv",
        f"VIIRS_SNPP_SP/{box}/2025-07-02.csv",
        f"VIIRS_SNPP_SP/{box}/2025-07-03.csv",
    ]
    for p in tmp_path.rglob("*"):
        assert KEY not in p.as_posix()
        if p.is_file():
            assert KEY not in p.read_text()
    # An empty day is a header-only file, so it isn't fetched again.
    assert (tmp_path / f"VIIRS_SNPP_SP/{box}/2025-07-02.csv").read_text() == header + "\n"
    # Offline, from the cache alone: no request at all.
    n = len(seen)
    again, info2 = firms.fetch_days(
        bbox,
        dt.date(2025, 7, 2),
        dt.date(2025, 7, 4),
        satellites=["snpp"],
        offline=True,
        cache_dir=tmp_path,
    )
    assert len(seen) == n and info2.requests == 0 and len(again) == 59
    with pytest.raises(firms.FirmsError, match="not cached"):
        firms.fetch_days(
            bbox,
            dt.date(2025, 7, 5),
            dt.date(2025, 7, 5),
            satellites=["snpp"],
            offline=True,
            cache_dir=tmp_path,
        )


def test_fire_window():
    a, b = firms.fire_window(dt.datetime(2025, 7, 2, 22, 28, tzinfo=UTC))
    assert (a, b) == (dt.date(2025, 7, 1), dt.date(2025, 7, 8))


# ---- parsing and the filter ----------------------------------------------------------------


def test_parse_fixture_and_drop_low_confidence():
    det = firms.parse_csv(_fixture("VIIRS_SNPP_SP_2025-07-03.csv"), "VIIRS_SNPP_SP")
    assert len(det) == 58
    assert set(det.satellite) == {"snpp"} and set(det.source) == {"VIIRS_SNPP_SP"}
    assert det.times[0] == dt.datetime(2025, 7, 3, 9, 23, tzinfo=UTC)  # "923" is 09:23 UTC
    assert det.times[-1] == dt.datetime(2025, 7, 3, 20, 50, tzinfo=UTC)
    assert np.all(np.diff(det.time) >= 0)
    assert det.scan.min() >= 0.3 and det.track.max() <= 0.8  # km
    assert (det.confidence == "l").sum() == 5
    kept = firms.filter_detections(det)
    assert len(kept) == 53 and "l" not in set(kept.confidence)


def test_filter_types_and_nrt_rows():
    header = "latitude,longitude,scan,track,acq_date,acq_time,satellite,confidence,frp,type"
    rows = [
        "48,-120,0.4,0.4,2025-07-03,0105,N20,n,1,0",
        "48,-120,0.4,0.4,2025-07-03,0105,N20,h,1,2",  # static land source: dropped
        "48,-120,0.4,0.4,2025-07-03,0105,N21,l,1,0",  # low confidence: dropped
    ]
    det = firms.parse_csv("\n".join([header, *rows]), "VIIRS_NOAA20_SP")
    assert list(firms.keep(det)) == [True, False, False]
    assert det.times[0] == dt.datetime(2025, 7, 3, 1, 5, tzinfo=UTC)
    nrt = firms.parse_csv(
        "latitude,longitude,scan,track,acq_date,acq_time,satellite,confidence,frp\n"
        "48,-120,0.4,0.4,2025-07-03,1012,N,nominal,1\n",
        "VIIRS_SNPP_NRT",
    )
    assert nrt.type.tolist() == [-1] and firms.keep(nrt).tolist() == [True]
    with pytest.raises(firms.FirmsError, match="satellite"):
        firms.parse_csv(f"{header}\n48,-120,0.4,0.4,2025-07-03,0105,X9,n,1,0", "VIIRS_SNPP_SP")
    with pytest.raises(firms.FirmsError):
        firms._split_days("Invalid MAP_KEY.", [dt.date(2025, 7, 3)])


# ---- the arrival map -----------------------------------------------------------------------


def _apple():
    fire, scn, wx = replay.load_bundle(APPLE)
    det = firms.Detections.concat(
        [
            firms.parse_csv(_fixture("VIIRS_SNPP_SP_2025-07-03.csv"), "VIIRS_SNPP_SP"),
            firms.parse_csv(_fixture("VIIRS_NOAA20_SP_2025-07-04.csv"), "VIIRS_NOAA20_SP"),
        ]
    )
    return fire, scn, wx, firms.filter_detections(det)


def test_arrival_map_footprints_on_the_apple_acres_grid():
    fire, scn, _, det = _apple()
    amap = firms.arrival_map(det, scn, fire.discovery)
    first = amap.first
    # First detections: Jul 3 09:23 UTC, 10.9 h after discovery (Jul 2 22:28).
    assert np.nanmin(first[np.isfinite(first)]) == pytest.approx(10.9166, abs=1e-3)
    # One footprint is about scan × track km: 0.53 × 0.50 km is about 18 × 17 cells at 30 m.
    # The first detection: 0.53 x 0.50 km is 18 x 17 cells at 30 m, around its own cell.
    x0, x1, y0, y1 = amap.det_boxes[0]
    assert (x1 - x0 + 1, y1 - y0 + 1) == (18, 17)
    cx, cy = scn.lonlat_to_cell(det.lon[0], det.lat[0])
    assert (cx, cy) == (66, 114) and x0 <= cx <= x1 and y0 <= cy <= y1
    assert first[cy, cx] <= amap.det_hours[0]
    # Times only fall at overpasses: every finite cell time is a detection time.
    assert set(np.unique(first[np.isfinite(first)])) <= set(amap.det_hours.tolist())
    # SNPP passes on Jul 3 at 09:23 and 11:04 UTC (one window) and 20:50 (low confidence
    # rows dropped), then NOAA-20 on Jul 4 at 11:07 and 20:54 UTC.
    passes = [(p.satellite, round(p.hours, 2), p.window) for p in amap.overpasses]
    assert passes == [
        ("snpp", 10.92, 0),
        ("snpp", 12.6, 0),
        ("snpp", 22.37, 1),
        ("noaa20", 36.65, 2),
        ("noaa20", 46.43, 3),
    ]
    assert [len(w) for w in amap.windows()] == [2, 1, 1, 1]
    assert amap.off_grid + int(amap.det_on_grid.sum()) == len(det)
    # Detections against the eventual scar are counted, never dropped.
    scar = fires.rasterize(fire.perimeters[-1].geometry, scn)
    rep = firms.outside_report(amap, scar)
    assert rep["detections_on_grid"] == (
        rep["center_in_scar"] + rep["footprint_touches_scar"] + rep["apart_from_scar"]
    )
    assert rep["center_in_scar"] > 0


# ---- the metrics on synthetic data ---------------------------------------------------------


def test_timing_metric_on_synthetic_grids():
    first = np.full((4, 5), np.inf)
    first[0, :] = 10.0  # detected at 10 h
    first[1, :] = 22.0  # detected at 22 h
    first[2, :2] = 200.0  # detected after the scoring window
    sim = np.full((4, 5), np.inf)
    sim[0, :] = [4, 6, 8, 10, 12]  # errors -6, -4, -2, 0, +2
    sim[1, :3] = 30.0  # +8 h late on three cells; two never reached
    sim[3, :] = 5.0  # simulated, never detected
    t = firms.timing(sim, first, until=120.0)
    assert t["cells_both"] == 8
    assert t["median_h"] == pytest.approx(np.median([-6, -4, -2, 0, 2, 8, 8, 8]))
    assert t["q25_h"] == pytest.approx(np.percentile([-6, -4, -2, 0, 2, 8, 8, 8], 25))
    assert t["early_fraction"] == pytest.approx(3 / 8)
    assert t["cells_detected_only"] == 2 and t["cells_sim_only"] == 5
    # A simulated arrival after ``until`` counts when the run went on (``horizon``).
    sim[1, 3:] = 130.0
    t = firms.timing(sim, first, until=120.0, horizon=150.0)
    assert t["cells_both"] == 10 and t["cells_detected_only"] == 0
    # Detections before time 0 and cells burning at time 0 (a seed perimeter) don't count.
    first[3, 0], sim[3, 0] = -3.0, 5.0
    first[3, 1], sim[3, 1] = 2.0, 0.0
    t2 = firms.timing(sim, first, until=120.0, horizon=150.0)
    # Neither is "reached but not detected" either (before the fix, [3, 0] was).
    assert t2["cells_both"] == 10 and t2["cells_sim_only"] == 3
    only = np.zeros_like(first, bool)
    only[0, :] = True
    assert firms.timing(sim, first, until=120.0, cells=only)["median_h"] == pytest.approx(-2)


def test_compare_scores_overpasses_and_growth_direction():
    h = w = 121
    c = (60, 60)
    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = xs - c[0], ys - c[1]
    bearing = np.degrees(np.arctan2(dx, -dy)) % 360
    r = np.hypot(dx, dy)
    north = (r <= 20) & ((bearing < 30) | (bearing > 330))
    east = (r <= 40) & (r > 20) & (np.abs(bearing - 90) < 30)
    first = np.full((h, w), np.inf)
    first[north] = 5.0
    first[east] = 15.0
    sim = np.full((h, w), np.inf)
    sim[north] = 3.0
    sim[(r <= 40) & (r > 20) & (np.abs(bearing - 180) < 30)] = 12.0  # south, not east
    passes = [
        firms.Overpass("snpp", 5.0, 5.0, 10, 10, 1.0, 0),
        firms.Overpass("noaa20", 15.0, 15.0, 10, 10, 1.0, 1),
        firms.Overpass("noaa21", 200.0, 200.0, 1, 1, 1.0, 2),  # after the scored window
    ]
    amap = firms.ArrivalMap(
        dt.datetime(2025, 1, 1, tzinfo=UTC),
        first,
        np.isfinite(first).astype(np.int32),
        passes,
        0,
        np.array([5.0, 15.0, 200.0]),
        np.ones(3, bool),
        np.zeros((3, 4), int),
    )
    out = firms.compare(amap, sim, end_hours=100.0, horizon=100.0, cell=c, scar=north | east)
    assert [p["hours"] for p in out["overpasses"]] == [5.0, 15.0]
    assert out["overpasses"][0]["dice"] == pytest.approx(1.0)  # same cells at 5 h
    assert out["overpasses"][1]["dice"] == pytest.approx(
        2 * north.sum() / (2 * north.sum() + east.sum() + sim[sim == 12.0].size)
    )
    w0, w1 = out["windows"]
    assert w0["det_bearing"] == pytest.approx(0, abs=1) or w0["det_bearing"] > 359
    assert w1["det_bearing"] == pytest.approx(90, abs=1)
    assert w1["sim_bearing"] == pytest.approx(180, abs=1)
    assert w1["direction_error"] == pytest.approx(90, abs=1)
    assert out["timing"]["median_h"] == pytest.approx(-2.0)  # the north cells, 2 h early
    assert out["timing"]["cells_detected_only"] == int(east.sum())


# ---- diagnose --firms ----------------------------------------------------------------------


def test_diagnose_firms_run_on_apple_acres():
    fire, scn, wx, det = _apple()
    cfg = replay.ReplayConfig(seed=0, max_hours=24.0)
    res = replay.run(fire, scn, wx, cfg)
    base = diagnose.diagnose_run(fire, scn, wx, res, extend_hours=12.0)
    out = diagnose.firms_run(fire, scn, res, det)
    assert out["detections"] == len(det)
    assert out["first_pass_hours"] == pytest.approx(10.9166, abs=1e-3)
    assert all(0 < p["hours"] <= res.observations[-1].hours for p in out["overpasses"])
    assert out["timing"]["cells_both"] > 0 and out["timing"]["median_h"] is not None
    assert [p["obs_ha"] for p in out["perimeters"]] == [o.obs_ha for o in res.observations]
    summary = diagnose.summarize_firms([out, out])
    assert summary["dice_median"] == pytest.approx(
        float(np.median([p["dice"] for p in out["overpasses"]]))
    )
    md = diagnose.report_firms({"apple-acres-2025": {"firms": summary}})
    assert "FIRMS" in md and "apple-acres-2025" in md
    # Without --firms the diagnose output carries no FIRMS section.
    assert "FIRMS" not in diagnose.markdown(
        "fit", {"apple-acres-2025": diagnose.summarize([base])}, 1
    )


@pytest.mark.network
def test_live_area_request(tmp_path):
    """One live day over Apple Acres (needs a MAP_KEY: SIMFIRE_FIRMS_KEY or the config file)."""
    det, info = firms.fetch_days(
        (-119.97158, 47.89699, -119.83579, 48.00374),
        dt.date(2025, 7, 3),
        dt.date(2025, 7, 3),
        satellites=["snpp"],
        cache_dir=tmp_path,
    )
    assert info.sources == {"snpp": {"2025-07-03": "VIIRS_SNPP_SP"}}
    assert len(det) == 58
    key = firms.resolve_key()
    leaks = [
        p.name
        for p in tmp_path.rglob("*")
        if key in p.as_posix() or (p.is_file() and key in p.read_text())
    ]
    assert not leaks, f"the key appears in {len(leaks)} cache files"  # never print the key


def test_child_httpcore_loggers_are_redacted(caplog):
    # httpcore logs response headers (a redirect's Location) from child loggers, which a
    # filter on "httpcore" alone wouldn't see.
    caplog.set_level(logging.DEBUG)
    with firms._redacted_logs(KEY):
        logging.getLogger("httpcore.http11").debug("Location: /api/area/csv/%s/x", KEY)
    assert caplog.records and not any(KEY in r.getMessage() for r in caplog.records)


def test_redirects_are_errors_not_followed():
    assert firms._firms_client(5).follow_redirects is False

    def redirect(request):
        return httpx.Response(302, headers={"Location": str(request.url)}, text="moved")

    client = httpx.Client(transport=httpx.MockTransport(redirect), follow_redirects=False)
    with pytest.raises(firms.FirmsError, match="HTTP 302") as e:
        firms._get(client, KEY, "area/csv/{key}/x", what="t", sleep=lambda s: None)
    _assert_clean(e.value)


def test_uncovered_days_stay_uncovered_offline(tmp_path):
    # A day no source covers is remembered, so an offline run doesn't call it uncached.
    def handler(request):
        if "data_availability" in request.url.path:
            return httpx.Response(200, text=AVAILABILITY)
        raise AssertionError(request.url.path)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    day, bbox = dt.date(2010, 7, 1), (-120.0, 47.8, -119.8, 48.0)
    args = dict(satellites=["snpp"], key=KEY, cache_dir=tmp_path, sleep=lambda s: None)
    _, online = firms.fetch_days(bbox, day, day, client=client, **args)
    _, offline = firms.fetch_days(bbox, day, day, offline=True, **args)
    assert online.uncovered == offline.uncovered == {"snpp": ["2010-07-01"]}


def test_cells_detected_before_ignition_are_not_sim_only():
    inf = np.inf
    t = firms.timing(np.array([2.0, 4.0, inf]), np.array([-5.0, 3.0, inf]), until=120.0)
    assert t["cells_sim_only"] == 0 and t["cells_both"] == 1


def test_days_past_the_last_source_day_are_not_marked(tmp_path):
    # A day after NRT's last day may be covered later: it's uncovered now, but nothing is
    # remembered, so an offline run says it isn't cached and a later online run fetches it.
    def handler(request):
        if "data_availability" in request.url.path:
            return httpx.Response(200, text=AVAILABILITY)
        raise AssertionError(request.url.path)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    day, bbox = dt.date(2025, 7, 10), (-120.0, 47.8, -119.8, 48.0)
    args = dict(satellites=["snpp"], key=KEY, cache_dir=tmp_path, sleep=lambda s: None)
    _, online = firms.fetch_days(bbox, day, day, client=client, **args)
    assert online.uncovered == {"snpp": ["2025-07-10"]}
    assert not list(tmp_path.rglob("*.uncovered"))
    with pytest.raises(firms.FirmsError, match="not cached"):
        firms.fetch_days(bbox, day, day, offline=True, **args)
