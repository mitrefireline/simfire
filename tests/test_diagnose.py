"""Offline tests of the replay error breakdown (simfire.diagnose, N22)."""

import dataclasses
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio  # noqa: F401  (the data extra is required; fail loudly, never skip)
from simfire import diagnose, replay

POST = Path(__file__).parent / "data" / "replay_post_2024"
UTC = dt.UTC


def _wedge(shape, center, toward, half_width, radius):
    """Cells within ``radius`` of ``center`` (x, y) and ``half_width`` degrees of the bearing
    ``toward`` (clockwise from north, y down)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = xs - center[0], ys - center[1]
    r = np.hypot(dx, dy)
    b = np.degrees(np.arctan2(dx, -dy)) % 360
    off = (b - toward + 180) % 360 - 180
    return (r <= radius) & (np.abs(off) <= half_width) & (r > 0)


def test_bearing_and_angle_diff():
    assert diagnose.bearing(0, -1) == pytest.approx(0)  # up the grid is north
    assert diagnose.bearing(1, 0) == pytest.approx(90)
    assert diagnose.bearing(0, 1) == pytest.approx(180)
    assert diagnose.bearing(-1, 0) == pytest.approx(270)
    assert diagnose.angle_diff(10, 350) == pytest.approx(20)
    assert diagnose.angle_diff(350, 10) == pytest.approx(-20)
    assert diagnose.angle_diff(180, 0) == pytest.approx(180)


def test_rotate_mask_turns_clockwise():
    m = np.zeros((41, 41), bool)
    m[5:15, 20] = True  # north of the centre
    r = diagnose.rotate_mask(m, (20, 20), 90)
    ys, xs = np.nonzero(r)
    assert set(ys) == {20} and xs.min() == 26 and xs.max() == 35  # now east
    assert diagnose.rotate_mask(m, (20, 20), 0).sum() == m.sum()


def _arrival(shape, stages, ign_min=0.0):
    """Arrival grid (minutes): each (mask, hours) stage burns at its hour, earliest first."""
    arr = np.full(shape, np.inf, np.float32)
    for mask, hours in stages:
        arr[mask & ~np.isfinite(arr)] = ign_min + hours * 60
    return arr


def test_known_rotation_gives_direction_error_and_rotated_dice():
    shape, c = (201, 201), (100, 100)
    obs = _wedge(shape, c, 40, 20, 60)
    sim = _wedge(shape, c, 80, 20, 60)  # right size, 40 degrees clockwise of the observed
    arr = _arrival(shape, [(sim, 3.0)])
    arr[c[1], c[0]] = 0.0  # ignition
    rows = diagnose.intervals([obs], arr, [5.0], 0.0, c, cell_ha=0.09, rotation=0.0)
    r = rows[0]
    assert r["obs_bearing"] == pytest.approx(40, abs=1.5)
    assert r["sim_bearing"] == pytest.approx(80, abs=1.5)
    assert r["direction_error"] == pytest.approx(40, abs=2)
    assert r["growth_ratio"] == pytest.approx(1.0, rel=0.03)
    assert r["growth_dice"] < 0.1
    assert r["best_rotation"] == pytest.approx(-40, abs=5)
    assert r["rotated_growth_dice"] > 0.9
    # Bearings are reported from true north: grid bearings minus the grid's rotation.
    turned = diagnose.intervals([obs], arr, [5.0], 0.0, c, cell_ha=0.09, rotation=10.0)[0]
    assert turned["obs_bearing"] == pytest.approx(30, abs=1.5)
    assert turned["direction_error"] == pytest.approx(r["direction_error"])


def test_area_ratio_timing_and_held_interval():
    shape, c = (201, 201), (100, 100)
    small = _wedge(shape, c, 90, 30, 30)
    big = _wedge(shape, c, 90, 30, 60)
    huge = _wedge(shape, c, 90, 60, 90)
    # Observed: small at 4 h, big at 10 h, then the fire stops (a slightly redrawn perimeter
    # at 30 h). Simulated: half of the small wedge by 4 h, big by 10 h, huge by 30 h.
    half = small & (np.indices(shape)[1] < c[0] + 15)
    arr = _arrival(shape, [(half, 3.0), (small, 6.0), (big, 9.0), (huge, 20.0)])
    arr[c[1], c[0]] = 0.0
    obs = [small, big, big & (np.indices(shape)[1] < c[0] + 59)]
    rows = diagnose.intervals(obs, arr, [4.0, 10.0, 30.0], 0.0, c, cell_ha=0.09, sim_time=1e9)
    first, second, third = rows
    assert first["area_ratio"] == pytest.approx((half.sum() + 1) / small.sum(), rel=1e-6)
    assert first["area_ratio"] < 0.6 and not first["held"]
    assert first["timing_error_hours"] == pytest.approx(6.0 - 4.0)  # the sim is 2 h late
    # Growth counts from each side's own previous state: the sim catches up from half.
    expected = (big.sum() - half.sum()) / (big.sum() - small.sum())
    assert second["growth_ratio"] == pytest.approx(expected) and not second["held"]
    assert second["area_ratio"] == pytest.approx((big.sum() + 1) / big.sum())  # + ignition
    assert third["held"]  # observed area shrank a little: held
    assert third["sim_growth_ha"] == pytest.approx((huge & ~big).sum() * 0.09)
    s = diagnose.summarize(
        [
            {
                "seed": 0,
                "intervals": [
                    {**r, "time": "", "sim_at_edge": False, "wind_toward": None}
                    | {"wind_speed": None, "wind_steadiness": None, "wind_vs_obs": None}
                    for r in rows
                ],
                "fuel": {"nb": 0.0, "agriculture": 0.0},
                "ignition": {},
            }
        ]
    )
    assert s["held_intervals"] == 1
    assert s["held_sim_growth_ha"] == pytest.approx(third["sim_growth_ha"])
    assert s["held_overshoot_ratio"] == pytest.approx(third["sim_growth_ha"] / third["obs_ha"])


def test_timing_beyond_the_horizon_is_none():
    arr = np.full((5, 5), np.inf, np.float32)
    arr[2, 2] = 0.0
    assert diagnose.reach_hours(arr, 0.0, 3) is None
    arr[2, 3] = 120.0
    assert diagnose.reach_hours(arr, 0.0, 2) == pytest.approx(2.0)


def test_fuel_fractions_and_region():
    fuel = np.full((4, 4), 101, np.uint8)
    fuel[0, :] = 93
    fuel[1, 0] = 91
    mask = np.ones((4, 4), bool)
    f = diagnose.fuel_fractions(fuel, mask)
    assert f["nb"] == pytest.approx(5 / 16) and f["agriculture"] == pytest.approx(4 / 16)
    burnable = ~np.isin(fuel, list(diagnose.NB_CODES))
    burnable[2:, 1] = False  # a road cuts off column 0 below row 1
    assert replay.burnable_region(burnable, 3, 3).sum() == 11 - 2 - 2
    assert replay.burnable_region(burnable, 0, 3).sum() == 2
    assert not replay.burnable_region(burnable, 0, 0).any()


def test_mean_wind_is_speed_weighted_toward():
    from simfire.data.weather import HourlyWeather

    t0 = dt.datetime(2024, 6, 1, tzinfo=UTC)
    times = [t0 + dt.timedelta(hours=k) for k in range(4)]
    wx = HourlyWeather(
        times=times,
        temperature=np.zeros(4),
        relative_humidity=np.zeros(4),
        wind_speed_10m=np.array([1.0, 1.0, 1.0, 9.0]),
        wind_from=np.array([270.0, 180.0, 270.0, 0.0]),  # toward 90, 0, 90, then 180
        cloud_cover=np.zeros(4),
        precipitation=np.zeros(4),
        source={},
    )
    w = diagnose.mean_wind(wx, t0, t0 + dt.timedelta(hours=3))
    assert w["hours"] == 3
    assert w["toward"] == pytest.approx(math.degrees(math.atan2(2, 1)), abs=0.01)
    assert 0 < w["steadiness"] < 1


def test_diagnose_post_fixture():
    """End to end on the checked-in Post bundle, cropped and short, like the drift suite."""
    fire, scn, wx = replay.load_bundle(POST)
    cfg = replay.ReplayConfig(max_hours=8.0, spotting=False)
    res = replay.run(fire, scn, wx, cfg)
    before = [dataclasses.asdict(o) for o in res.observations]
    d = diagnose.diagnose_run(fire, scn, wx, res, extend_hours=2.0)
    assert [dataclasses.asdict(o) for o in res.observations] == before
    rows = d["intervals"]
    assert len(rows) == len(res.observations) >= 2
    for r, o in zip(rows, res.observations, strict=True):
        assert r["sim_ha"] == pytest.approx(o.sim_ha)
        assert r["obs_ha"] == pytest.approx(o.obs_ha)
        assert r["dice"] == pytest.approx(o.dice)
        assert r["wind_speed"] > 0 and 0 <= r["wind_toward"] < 360
    # One held rule for both modules (N24).
    assert diagnose.HELD_GROWTH is replay.HELD_GROWTH
    assert [r["held"] for r in rows] == res.held
    ign = d["ignition"]
    assert ign["offset_m"] >= 0 and ign["region_ha"] > 0
    assert 0 < ign["first_perimeter_in_region"] <= 1
    assert 0 <= d["fuel"]["nb"] < 1


def test_seed_medians_go_around_the_circle_and_never_is_late():
    assert diagnose.circular_median([179.0, -179.0], signed=True) in (179.0, -179.0)
    assert diagnose.circular_median([164.0, -143.0, 136.0], signed=True) == 164.0
    assert diagnose.circular_median([350.0, 10.0, 20.0]) == 10.0
    assert diagnose.circular_median([None]) is None
    # Two of three seeds never reach the observed area: the median is "never".
    assert diagnose._late_median([None, None, 40.0]) is None
    assert diagnose._late_median([None, 2.0, 40.0]) == 40.0


def test_held_excess_counts_overshoot_not_catching_up():
    # A run trailing the fire (1,000 ha observed) that grows 300 ha in a held interval
    # catches up: no excess. One already ahead adds its whole growth.
    trailing = {"sim_ha": 900.0, "sim_growth_ha": 300.0}
    assert diagnose._held_excess_ha(trailing, 1000.0) == 0.0
    crossing = {"sim_ha": 1200.0, "sim_growth_ha": 400.0}
    assert diagnose._held_excess_ha(crossing, 1000.0) == 200.0
    ahead = {"sim_ha": 2000.0, "sim_growth_ha": 500.0}
    assert diagnose._held_excess_ha(ahead, 1000.0) == 500.0
