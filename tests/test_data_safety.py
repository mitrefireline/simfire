"""Data clients: names and IDs from the network stay out of paths, LANDFIRE polls politely."""

import json

import pytest
from simfire.data import fires, landfire


def test_names_and_ids_are_path_safe(tmp_path):
    assert fires.slug("Lower Sugarloaf-2025") == "lower-sugarloaf-2025"
    assert fires.slug("../../etc/passwd") == "etc-passwd"
    assert fires.slug("A/B\\C 3-9 ..") == "a-b-c-3-9"
    for bad in ("", "..", "/", " - "):
        with pytest.raises(fires.FireDataError):
            fires.slug(bad)
    irwin = "0DC18BD0-8B1E-49B7-BF2D-75D5140D286B"
    assert fires.canonical_irwin("{" + irwin.lower() + "}") == irwin
    for bad in ("../" + irwin, irwin + "/x", irwin[:-1], "", "..", "x" * 36):
        with pytest.raises(fires.FireDataError):
            fires.canonical_irwin(bad)
    # A tampered cache index can't steer the record path (and nothing is fetched).
    (tmp_path / "index.json").write_text(json.dumps({"POST|2024|US-CA": "../../evil"}))
    with pytest.raises(fires.FireDataError):
        fires.fetch("Post", year=2024, state="CA", cache_dir=tmp_path)


def test_landfire_polling_backs_off():
    delays = list(landfire.poll_delays(5.0, 900.0))
    assert delays[0] == 5.0
    assert all(b >= a for a, b in zip(delays, delays[1:], strict=False))
    assert max(delays) == landfire.MAX_POLL_INTERVAL
    assert sum(delays[:-1]) < 900.0 <= sum(delays)
    assert len(delays) < 30  # vs 180 polls at a fixed 5 s


def _zip_with_tif(payload: bytes) -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("job/landfire.tif", payload)
        z.writestr("job/readme.txt", "x")
    return buf.getvalue()


def test_landfire_polling_survives_bad_responses_and_streams(tmp_path, monkeypatch):
    import httpx

    payload = b"II*\x00" + bytes(range(256)) * 4096  # 1 MiB: more than one stream chunk
    statuses = iter(
        [
            httpx.Response(502, text="<html>Bad Gateway</html>"),
            httpx.Response(200, text="<html>maintenance</html>"),
            "drop",
            httpx.Response(200, json={"status": "Executing"}),
            httpx.Response(200, json={"status": "Succeeded", "outputFile": "https://dl/x.zip"}),
        ]
    )
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path.endswith("/job/submit"):
            return httpx.Response(200, json={"jobId": "J1"})
        if request.url.path.endswith("/job/status"):
            r = next(statuses)
            if r == "drop":
                raise httpx.ConnectError("connection reset", request=request)
            return r
        return httpx.Response(200, content=_zip_with_tif(payload))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(landfire, "_client", lambda timeout=60.0: client)
    monkeypatch.setattr(landfire.time, "sleep", lambda s: None)
    tif = landfire.fetch((-120, 35, -119.9, 35.1), email="x", cache_dir=tmp_path)
    assert tif.read_bytes() == payload
    assert seen.count("/api/job/status") == 5 and seen[-1] == "/x.zip"
    assert json.loads((tif.parent / "request.json").read_text())["job_id"] == "J1"
    assert sorted(p.name for p in tif.parent.iterdir()) == ["landfire.tif", "request.json"]


def test_landfire_gives_up_after_repeated_bad_responses(tmp_path, monkeypatch):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/job/submit"):
            return httpx.Response(200, json={"jobId": "J2"})
        return httpx.Response(503, text="down")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(landfire, "_client", lambda timeout=60.0: client)
    monkeypatch.setattr(landfire.time, "sleep", lambda s: None)
    with pytest.raises(landfire.LandfireError, match="bad status responses in a row"):
        landfire.fetch((-120, 35, -119.9, 35.1), email="x", cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.tif"))


def test_fire_cache_writes_are_atomic_and_refreshable(tmp_path, monkeypatch):
    import datetime as dt

    from simfire.data import atomic_write

    irwin = "0DC18BD0-8B1E-49B7-BF2D-75D5140D286B"
    calls = []

    def record(n_perims: int) -> fires.FireRecord:
        t = dt.datetime(2024, 6, 15, tzinfo=dt.UTC)
        geom = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        return fires.FireRecord(
            "POST",
            irwin,
            t,
            (-118.8, 34.7),
            [fires.Perimeter(t, geom)] * n_perims,
            source={"service": "test"},
        )

    monkeypatch.setattr(
        fires, "find", lambda *a, **k: calls.append("find") or [{"irwin_id": irwin}]
    )
    monkeypatch.setattr(fires, "_features", lambda c, layer, i: calls.append("get") or [{}])
    monkeypatch.setattr(fires, "_record", lambda i, f, layer: record(len(calls)))

    first = fires.fetch("Post", year=2024, state="CA", cache_dir=tmp_path)
    cached = fires.fetch("Post", year=2024, state="CA", cache_dir=tmp_path)
    assert calls == ["find", "get"] and len(cached.perimeters) == len(first.perimeters) == 2
    fresh = fires.fetch("Post", year=2024, state="CA", cache_dir=tmp_path, refresh=True)
    assert calls == ["find", "get", "find", "get"] and len(fresh.perimeters) == 4
    assert len(fires.FireRecord.load(tmp_path / f"{irwin}.json").perimeters) == 4
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{irwin}.json", "index.json"]

    # A write that dies part way leaves the old file whole and no temporary behind.
    target = tmp_path / "index.json"
    before = target.read_text()

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        atomic_write(target, "{}")
    monkeypatch.undo()
    assert target.read_text() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{irwin}.json", "index.json"]


def test_default_suite_is_offline():
    # tests/conftest.py blocks connections to other hosts in tests not marked network.
    import httpx
    from conftest import NetworkBlocked

    with pytest.raises(NetworkBlocked):
        httpx.get("https://example.invalid/", timeout=1)
