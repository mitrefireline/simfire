"""Historical replay export for the browser viewer (``simfire export-web --replay``)."""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio  # noqa: F401  (the data extra is required; fail loudly, never skip)
from simfire import Moisture, Scenario, Simulation, replay
from simfire.cli import main
from simfire.data import fires

POST = Path(__file__).parent / "data" / "replay_post_2024"
# Short spin-up and horizon keep the export (which runs the replay once) quick.
CFG = replay.ReplayConfig(spinup_hours=24, max_hours=8)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp("web")
    fire, scn, wx = replay.load_bundle(POST)
    path = replay.export_web(fire, scn, wx, out, CFG)
    return out, path, fire, scn, wx


def _masks(out: Path, block: dict, shape: tuple[int, int]) -> list[np.ndarray]:
    h, w = shape
    raw = (out / block["masks"]["file"]).read_bytes()
    stride = block["masks"]["bytes_per_perimeter"]
    assert stride == -(-h * w // 8)
    assert len(raw) == stride * len(block["perimeters"])
    return [
        np.unpackbits(
            np.frombuffer(raw[i * stride : (i + 1) * stride], np.uint8), bitorder="little"
        )[: h * w]
        .reshape(h, w)
        .astype(bool)
        for i in range(len(block["perimeters"]))
    ]


def test_export_layout_and_backward_compatible_fields(exported):
    out, path, fire, scn, _ = exported
    meta = json.loads(path.read_text())
    h, w = scn.landscape.shape
    # The plain viewer fields are unchanged; the replay block is an addition.
    assert meta["format"] == "simfire-web/1"
    assert (meta["name"], meta["width"], meta["height"]) == ("post-2024", w, h)
    assert len(meta["corners"]) == 4
    raw = (out / "post-2024.bin").read_bytes()
    assert len(raw) == -(-h * w // 4) * 4 + 5 * 4 * h * w
    block = meta["replay"]
    assert block["format"] == replay.WEB_FORMAT
    assert block["fire"]["irwin_id"] == fire.irwin_id
    assert meta["ignition"] == block["ignition_cell"]
    # The weather model is recorded with the config and the source.
    assert block["config"]["weather_model"] == block["weather"]["source"]["model"] == "era5"
    index = json.loads((out / "index.json").read_text())
    assert index == [{"name": "post-2024", "width": w, "height": h, "replay": True}]


def test_perimeters_ordered_in_bounds_and_rasterized(exported):
    out, path, fire, scn, _ = exported
    block = json.loads(path.read_text())["replay"]
    h, w = scn.landscape.shape
    perims = block["perimeters"]
    assert len(perims) == len(fire.perimeters)
    times = [dt.datetime.fromisoformat(p["time"]) for p in perims]
    assert times == sorted(times) and len(set(times)) == len(times)
    minutes = [p["minutes"] for p in perims]
    assert minutes == sorted(minutes)
    assert all(m > block["ignition_minutes"] for m in minutes)  # all after discovery
    for p in perims:
        pts = np.array([pt for ring in p["rings"] for pt in ring])
        assert len(p["rings"]) >= 1 and pts.shape[1] == 2
        assert (pts >= 0).all() and (pts[:, 0] <= w).all() and (pts[:, 1] <= h).all()
        assert all(ring[0] == ring[-1] for ring in p["rings"])  # closed
    masks = _masks(out, block, (h, w))
    for p, m, expected in zip(perims, masks, fires.burned_masks(fire, scn), strict=True):
        np.testing.assert_array_equal(m, expected)
        assert p["cells"] == int(m.sum()) > 0
    # Rings and masks agree: the centers of the mask's cells lie inside the outline's
    # bounding box, and its extreme cells within a cell of the outline.
    ys, xs = np.nonzero(masks[-1])
    pts = np.array([pt for ring in perims[-1]["rings"] for pt in ring])
    for axis, cells in ((0, xs), (1, ys)):
        lo, hi = pts[:, axis].min(), pts[:, axis].max()
        assert lo <= cells.min() + 0.5 < lo + 1 and hi - 1 < cells.max() + 0.5 <= hi
    # Only perimeters within max_hours are scored offline.
    assert [p["scored"] for p in perims] == [
        m - block["ignition_minutes"] <= 8 * 60 for m in minutes
    ]
    # Scored perimeters carry the free/held flag (N24); the others None.
    assert [p["held"] is None for p in perims] == [not p["scored"] for p in perims]
    assert [p["held"] for p in perims if p["scored"]][0] is False


def test_weather_schedule_is_what_replay_applies(exported):
    _, path, fire, scn, wx = exported
    block = json.loads(path.read_text())["replay"]
    rows = block["weather"]["rows"]
    # Directions are turned from true north to grid north, as replay.run turns them.
    rotation = block["weather"]["grid_rotation_deg"]
    assert rotation == scn.grid_rotation() != 0.0
    assert abs(rotation) < 0.05
    t0 = dt.datetime.fromisoformat(block["sim_start"])
    assert t0 == fire.discovery - dt.timedelta(hours=CFG.spinup_hours)
    assert block["ignition_minutes"] == CFG.spinup_hours * 60
    assert rows[0][0] == 0.0
    assert np.diff([r[0] for r in rows[1:]]) == pytest.approx(60.0)
    # Row k > 0 is the hour starting at t0 + minutes; wind is reduced to 20 ft.
    by_time = {t: i for i, t in enumerate(wx.times)}
    assert block["weather"]["columns"][6] == "rain_mm_h"
    for row in rows[1:]:
        i = by_time[t0 + dt.timedelta(minutes=row[0])]
        assert row[1] == pytest.approx(wx.wind_speed_10m[i] / 1.15)
        assert row[2:] == pytest.approx(
            [
                (wx.wind_from[i] + rotation) % 360,
                wx.temperature[i],
                wx.relative_humidity[i],
                wx.cloud_cover[i] / 100,
                wx.precipitation_rate[i],
            ]
        )
    assert rows[-1][0] >= max(p["minutes"] for p in block["perimeters"])


def _spinup(out: Path, block: dict) -> dict:
    spin = block["spinup"]
    assert spin["encoding"] == "float32-le"
    dead = np.frombuffer((out / spin["file"]).read_bytes(), "<f4").reshape(spin["cells"], 3)
    return {k: spin[k] for k in ("time", "updated", "next_update", "rain_start")} | {"dead": dead}


def test_spinup_section_is_the_block_spun_up(exported):
    """The saved state equals the spin-up the viewer would run from the block, bit for bit."""
    out, path, _, scn, _ = exported
    block = json.loads(path.read_text())["replay"]
    saved = _spinup(out, block)
    h, w = scn.landscape.shape
    assert saved["dead"].shape == (h * w, 3)
    assert saved["time"] == block["ignition_minutes"]
    sim = _block_sim(block, scn)
    sim.advance(block["ignition_minutes"])
    mine = sim.moisture_state()
    np.testing.assert_array_equal(mine.pop("dead"), saved.pop("dead"))
    assert mine == saved


@pytest.mark.parametrize("resume", [False, True], ids=["spin-up", "saved-state"])
def test_block_alone_reproduces_offline_scores(exported, resume):
    """What the viewer does with the block (engine.js / app.js), done with the Python engine:
    spin the fuels up from the weather rows, or resume the saved state."""
    out, path, _, scn, _ = exported
    block = json.loads(path.read_text())["replay"]
    sim = _block_sim(block, scn)
    if resume:
        sim.resume_moisture(**_spinup(out, block))
        assert sim.time == block["ignition_minutes"]
    else:
        sim.advance(block["ignition_minutes"])
    assert sim.ignite(*block["ignition_cell"])
    masks = _masks(out, block, scn.landscape.shape)
    cell_ha = scn.landscape.cell_size**2 / 1e4
    scored = [(p, m) for p, m in zip(block["perimeters"], masks, strict=True) if p["scored"]]
    assert len(scored) == len(block["reference"]) >= 1
    for (p, m), ref in zip(scored, block["reference"], strict=True):
        assert p["time"] == ref["time"]
        sim.advance(p["minutes"] - sim.time)
        s = replay.skill(sim.arrival <= sim.time, m, cell_ha)
        assert s["dice"] == pytest.approx(ref["dice"], abs=1e-9)
        assert s["sim_ha"] == pytest.approx(ref["sim_ha"])


def _block_sim(block: dict, scn) -> Simulation:
    """A simulation built from the block's weather rows, as the viewer builds it."""
    c = block["clock"]
    moisture = Moisture(*block["moisture"])
    sim = Simulation(
        scn.landscape,
        moisture=moisture,
        moisture_model=True,
        latitude=c["latitude"],
        day_of_year=c["day_of_year"],
        start_hour=c["start_hour"],
        seed=block["config"]["seed"],
    )

    def wx(row):
        return {
            "wind_speed": row[1],
            "wind_from": row[2],
            "air_temperature": row[3],
            "relative_humidity": row[4],
            "cloud_cover": row[5],
            "precipitation": row[6],
            "moisture": moisture,
        }

    rows = block["weather"]["rows"]
    sim.set_weather(**wx(rows[0]))
    for row in rows[1:]:
        sim.schedule_weather(row[0], **wx(row))
    return sim


def test_plain_export_unchanged_next_to_a_replay(exported, tmp_path):
    out, *_ = exported
    scn = Scenario.procedural(20, 10, seed=1)
    meta = json.loads(scn.export_web(tmp_path).read_text())
    assert "replay" not in meta
    assert json.loads((tmp_path / "index.json").read_text()) == [
        {"name": scn.name, "width": 20, "height": 10}
    ]


def test_cli_export_web_replay(tmp_path, capsys):
    argv = ["export-web", "--replay", str(POST), "--out", str(tmp_path), "--name", "post-test"]
    assert main([*argv, "--spinup-hours", "12", "--max-hours", "3", "--start", "perimeter"]) == 0
    assert "5 perimeters" in capsys.readouterr().out
    meta = json.loads((tmp_path / "post-test.json").read_text())
    block = meta["replay"]
    assert block["config"]["start"] == "perimeter"
    # Starting from the first perimeter: it is not scored, the next one is.
    assert [p["scored"] for p in block["perimeters"]][:2] == [False, True]
    assert (tmp_path / "post-test.replay.bin").exists()
    h, w = meta["height"], meta["width"]
    assert (tmp_path / "post-test.spinup.bin").stat().st_size == 12 * h * w
    with pytest.raises(SystemExit):
        main(["export-web", "--out", str(tmp_path)])
