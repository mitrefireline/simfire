"""Terrain-aware wind (N3): the solver binding, the cached downscaler, and the opt-in
replay hookup. Parity with WindNinja itself is in crates/simfire-core/tests/windninja_parity.rs.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio  # noqa: F401  (the data extra is required; fail loudly, never skip)
from simfire import Landscape, Scenario, Simulation, replay
from simfire.cli import main as cli_main
from simfire.data import weather
from simfire.wind import DownscaledWind, TerrainWind

POST = Path(__file__).parent / "data" / "replay_post_2024"
UTC = dt.UTC


def _hill(n=48, cell=30.0, height=150.0):
    x = (np.arange(n) - (n - 1) / 2) * cell
    xx, yy = np.meshgrid(x, x)
    elev = (800.0 + height * np.exp(-(xx**2 + yy**2) / (2 * 250.0**2))).astype(np.float32)
    return Landscape(np.full((n, n), 102, np.uint8), elev, cell)


def _angle(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def test_flat_terrain_keeps_the_uniform_wind():
    land = Landscape(np.full((20, 24), 102, np.uint8), np.full((20, 24), 500, np.float32), 30.0)
    speed, frm = TerrainWind(land).solve(7.0, 225.0)
    assert speed.shape == frm.shape == (20, 24) and speed.dtype == np.float32
    # The output is interpolated between mesh layers of the log profile: within 1%.
    assert np.allclose(speed, 7.0, rtol=0.01)
    assert np.allclose(_angle(frm, 225.0), 0.0, atol=1e-3)


def test_hill_speeds_up_the_crest_and_deflects_the_flanks():
    land = _hill()
    speed, frm = TerrainWind(land, latitude=40.0).solve(6.0, 270.0)
    c = 24
    assert speed[c, c] > 1.08 * 6.0  # crest
    assert speed[c, 4] < 6.0 and speed[c, 44] < 6.0  # upwind and lee feet
    # Flow diverges around the hill's upwind half and converges behind it: north of the
    # hill it turns north (from south of west) upwind and south (from north of west) in
    # the lee, and the reverse south of it. Row 0 is north.
    north, south, up, lee = c - 8, c + 8, c - 8, c + 8
    assert frm[north, up] < 268 and frm[south, up] > 272
    assert frm[north, lee] > 272 and frm[south, lee] < 268


def test_downscaled_wind_matches_direct_solves_and_caches_by_speed_bin():
    land = _hill()
    dw = DownscaledWind(land, latitude=40.0, mesh_resolution=None)
    ref = DownscaledWind(land, latitude=40.0, mesh_resolution=None)
    # 0.3 and 0.6 m/s once shared the 0.5 m/s bin (up to ~10% off in speed); low speeds now
    # get bins 10% of the speed wide.
    speeds = ((0.3, 40.0), (0.6, 200.0), (2.5, 300.0), (6.0, 225.0), (6.1, 10.0), (12.3, 280.0))
    for speed, frm in speeds:
        s, d = dw(speed, frm)
        ds, dd = ref.direct(speed, frm)
        assert s.shape == ds.shape == land.shape
        # Basis fields solved at the bin's center are combined linearly; each solve stops at
        # WindNinja's 10% residual. Observed: max 0.16% of the speed, 0.14 deg.
        assert np.percentile(np.abs(s - ds), 95) < 0.005 * speed, speed
        assert np.abs(s - ds).max() < 0.01 * speed, speed
        assert np.percentile(_angle(d, dd), 95) < 0.2, speed
    assert dw.solves == 10  # 6.0 and 6.1 share a bin; the other four have their own
    _, center = dw._bin(0.3)
    assert abs(center / 0.3 - 1) < 0.05
    s, d = dw(0.0, 90.0)
    assert (s == 0).all() and (d == 90.0).all()
    with pytest.raises(ValueError):
        dw(-1.0, 0.0)
    with pytest.raises(ValueError):
        dw(1.0, float("nan"))


def test_downscaled_wind_cache_is_bounded():
    dw = DownscaledWind(_hill(n=24), latitude=40.0, mesh_resolution=None, max_bins=2)
    for speed in (3.0, 6.0, 9.0):
        dw(speed, 270.0)
    assert len(dw._basis) == 2 and dw.solves == 6
    dw(6.0, 90.0)  # touch older cached bin: promotes it so 9.0 is now LRU
    assert dw.solves == 6
    dw(3.0, 90.0)  # evicts 9.0 (LRU), keeps 6.0
    assert dw.solves == 8 and len(dw._basis) == 2
    dw(6.0, 180.0)  # still cached
    assert dw.solves == 8
    dw(9.0, 180.0)  # 9.0 was evicted, so it must be solved again
    assert dw.solves == 10
    assert all(g.dtype == np.float32 for g in dw.basis(3.0))
    with pytest.raises(ValueError):
        DownscaledWind(_hill(n=24), latitude=40.0, max_bins=0)
    with pytest.raises(ValueError):
        DownscaledWind(_hill(n=24), latitude=40.0, pad_cells=-1)
    with pytest.raises(ValueError):
        DownscaledWind(_hill(n=24), latitude=40.0, mesh_resolution=-1.0)
    with pytest.raises(ValueError):
        DownscaledWind(_hill(n=24), latitude=40.0, mesh_resolution=float("inf"))
    with pytest.raises(ValueError):
        dw.basis(0.0)


def test_downscaled_wind_padding_removes_the_edge_slowdown():
    # The same hill in a domain three times wider is the reference: its edges are far away.
    # Near the small domain's own edges the flow-through boundaries slow the wind; padding
    # with edge-replicated terrain moves that outside. Observed edge-band max error 0.83 m/s
    # unpadded, 0.14 padded by 8 cells.
    truth = TerrainWind(_hill(n=144), latitude=40.0).solve(8.0, 270.0)[0][48:96, 48:96]
    band = np.ones(truth.shape, bool)
    band[6:-6, 6:-6] = False

    def edge_error(pad):
        dw = DownscaledWind(_hill(), latitude=40.0, mesh_resolution=None, pad_cells=pad)
        return np.abs(dw.direct(8.0, 270.0)[0] - truth)[band].max()

    bare, padded = edge_error(0), edge_error(8)
    assert bare > 0.5
    assert padded < 0.25 and padded < 0.3 * bare


def test_downscaled_directions_stay_below_360():
    dw = DownscaledWind(_hill(n=24), latitude=40.0, mesh_resolution=None)
    for speed in (0.0, 5.0):
        _, d = dw(speed, 360.0 - 1e-9)
        assert ((d >= 0) & (d < 360)).all()


def test_coarse_mesh_interpolates_back_to_every_cell():
    land = _hill(n=60)
    fine = TerrainWind(land, latitude=40.0)
    coarse = TerrainWind(land, latitude=40.0, mesh_resolution=90.0)
    assert coarse.mesh_shape == (20, 20, 20) and coarse.mesh_resolution == 90.0
    s_fine, _ = fine.solve(6.0, 270.0)
    s_coarse, d_coarse = coarse.solve(6.0, 270.0)
    assert s_coarse.shape == (60, 60)
    # Same hill resolved by 3x coarser cells: the crest speed-up survives.
    assert s_coarse[30, 30] > 1.1 * 6.0
    assert np.median(np.abs(s_coarse - s_fine)) < 0.1 * 6.0


def test_solver_rejects_bad_input():
    land = _hill()
    with pytest.raises(ValueError):
        TerrainWind(land, vegetation="moss")
    with pytest.raises(ValueError):
        TerrainWind(land, latitude=95.0)
    with pytest.raises(ValueError):
        TerrainWind(land, mesh_resolution=-1.0)
    tiny = Landscape(np.full((2, 2), 102, np.uint8), np.zeros((2, 2), np.float32), 30.0)
    with pytest.raises(ValueError):
        TerrainWind(tiny)
    with pytest.raises(ValueError):
        TerrainWind(land).solve(float("inf"), 0.0)


def test_scenario_terrain_wind_feeds_the_engine():
    scn = Scenario.procedural(64, 64, seed=2)
    dw = scn.terrain_wind(mesh_resolution=None)
    grid = dw(8.0, 250.0)
    sims = {}
    for name, kw in (("uniform", {}), ("terrain", {"wind_grid": grid})):
        sims[name] = scn.simulation(wind_speed=8.0, wind_from=250.0, seed=1, **kw)
        sims[name].ignite(32, 32)
        sims[name].advance(60)
    assert sims["terrain"].burned_cells > 0
    assert not np.array_equal(sims["terrain"].arrival, sims["uniform"].arrival)


def _weather(t0, hours):
    return weather.HourlyWeather.from_open_meteo(
        {
            "hourly": {
                "time": [
                    (t0 + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(hours)
                ],
                "temperature_2m": [25] * hours,
                "relative_humidity_2m": [20] * hours,
                "wind_speed_10m": [11.5] * hours,
                "wind_direction_10m": [270] * hours,
                "cloud_cover": [0] * hours,
                "precipitation": [0] * hours,
            }
        }
    )


def test_weather_apply_downscales_the_hours_asked_for():
    t0 = dt.datetime(2024, 6, 15, 0, tzinfo=UTC)
    wx = _weather(t0, 4)
    land = _hill()
    dw = DownscaledWind(land, latitude=40.0, mesh_resolution=None)
    seen = []

    def downscale(t, speed, wind_from):
        seen.append((t, speed, wind_from))
        return dw(speed, wind_from) if t >= t0 + dt.timedelta(hours=2) else None

    sim = Simulation(land)
    assert weather.apply(sim, wx, t0, downscale=downscale) == 3
    assert [s[0] for s in seen] == [t0 + dt.timedelta(hours=h) for h in (1, 2, 3, 0)]
    assert seen[0][1] == pytest.approx(10.0) and seen[0][2] == 270.0
    plain = Simulation(land)
    weather.apply(plain, wx, t0)
    assert np.array_equal(sim.rate_of_spread, plain.rate_of_spread)  # hour 0: uniform
    sim.advance(150)
    plain.advance(150)
    assert not np.array_equal(sim.rate_of_spread, plain.rate_of_spread)  # hour 2: terrain


def test_replay_terrain_wind_is_opt_in(tmp_path):
    fire, scn, wx = replay.load_bundle(POST)
    base = dict(spinup_hours=24, max_hours=8, start="perimeter")
    uniform = replay.run(fire, scn, wx, replay.ReplayConfig(**base))
    default = replay.run(fire, scn, wx, replay.ReplayConfig(**base, wind_model="uniform"))
    assert uniform.observations == default.observations
    terrain = replay.run(fire, scn, wx, replay.ReplayConfig(**base, wind_model="terrain"))
    assert len(terrain.observations) == 1
    assert terrain.observations[0].sim_ha != uniform.observations[0].sim_ha
    again = replay.run(fire, scn, wx, replay.ReplayConfig(**base, wind_model="terrain"))
    assert again.observations == terrain.observations  # deterministic, cache reused
    assert json.loads(json.dumps(terrain.summary()))["config"]["wind_model"] == "terrain"
    with pytest.raises(ValueError):
        replay.run(fire, scn, wx, replay.ReplayConfig(**base, wind_model="gusty"))
    with pytest.raises(ValueError, match="viewer"):
        replay.web_block(fire, scn, wx, replay.ReplayConfig(**base, wind_model="terrain"))


def test_cli_wind_mesh_needs_terrain_wind(capsys):
    with pytest.raises(SystemExit):
        cli_main(["replay", "--wind-mesh", "90"])
    assert "--wind-mesh would be ignored" in capsys.readouterr().err
