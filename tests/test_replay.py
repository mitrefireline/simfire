import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio  # noqa: F401  (the data extra is required; fail loudly, never skip)
from simfire import Landscape, Scenario, Simulation, replay
from simfire.data import fires, landfire, weather

DATA = Path(__file__).parent / "data"
JULIAN = DATA / "landfire_julian_48x40.tif"
POST = DATA / "replay_post_2024"
UTC = dt.UTC


def test_skill_scores():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :6] = True  # 60 cells
    b[:, 4:] = True  # 60 cells, 20 shared
    s = replay.skill(a, b, cell_ha=0.09)
    assert s["dice"] == pytest.approx(2 * 20 / 120)
    assert s["jaccard"] == pytest.approx(20 / 100)
    assert s["sim_ha"] == pytest.approx(5.4) and s["obs_ha"] == pytest.approx(5.4)
    assert s["hit_ha"] == pytest.approx(1.8)
    assert s["miss_ha"] == pytest.approx(3.6) and s["false_ha"] == pytest.approx(3.6)
    assert replay.skill(a, a, 0.09)["dice"] == 1.0


def test_prefire_layers_predate_the_fire():
    layers = landfire.prefire_layers(2024)
    assert "LF2023_FBFM40" in layers and "LF2020_Elev" in layers
    assert not any(name.startswith("LF2024") or name.startswith("LF2025") for name in layers)
    assert "LF2016_FBFM40" in landfire.prefire_layers(2020)
    with pytest.raises(ValueError):
        landfire.prefire_layers(2010)


def _square(lon, lat, d):
    ring = [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
    return {"type": "Polygon", "coordinates": [ring]}


def _feature(stamp, edited, geom):
    ms = lambda t: None if t is None else t.timestamp() * 1000  # noqa: E731
    return {
        "geometry": geom,
        "properties": {
            "poly_IncidentName": "Test",
            "poly_PolygonDateTime": ms(stamp),
            "poly_DateCurrent": ms(edited),
            "poly_GISAcres": 1.0,  # deliberately stale: areas come from the geometry
            "poly_MapMethod": "Auto-generated",
            "attr_FireDiscoveryDateTime": ms(dt.datetime(2024, 6, 15, 20, tzinfo=UTC)),
            "attr_InitialLatitude": 34.8,
            "attr_InitialLongitude": -118.9,
            "attr_POOState": "US-CA",
        },
    }


def test_perimeter_dating_handles_stale_timestamps():
    t1 = dt.datetime(2024, 6, 16, 1, tzinfo=UTC)
    edits = [
        _feature(t1, t1 + dt.timedelta(hours=1), _square(-118.9, 34.8, 0.010)),
        # Refinement under the same timestamp (area within 5%): replaces the first.
        _feature(t1, t1 + dt.timedelta(hours=2), _square(-118.9, 34.8, 0.0101)),
        # Much larger geometry, same stale timestamp: dated by its edit time.
        _feature(t1, t1 + dt.timedelta(hours=20), _square(-118.9, 34.8, 0.03)),
        # No timestamp: dated by its edit time.
        _feature(None, t1 + dt.timedelta(hours=30), _square(-118.9, 34.8, 0.04)),
        # Wrong year: dropped.
        _feature(t1.replace(year=2025), t1, _square(-118.9, 34.8, 0.05)),
    ]
    rec = fires._record("ABC", edits, fires.DAILY)
    times = [p.time - t1 for p in rec.perimeters]
    assert times == [dt.timedelta(hours=h) for h in (0, 20, 30)]
    areas = [p.acres for p in rec.perimeters]
    assert areas[0] == pytest.approx(fires.geodesic_acres(_square(-118.9, 34.8, 0.0101)))
    assert areas[0] > 200 and areas[0] < areas[1] < areas[2]
    assert rec.origin == (-118.9, 34.8)
    again = fires.FireRecord.from_json(json.loads(json.dumps(rec.to_json())))
    assert again.perimeters[1].time == rec.perimeters[1].time
    assert again.discovery == rec.discovery


def test_rasterize_matches_area():
    scn = Scenario.from_geotiff(JULIAN)
    lon, lat = scn.cell_to_lonlat(10, 30)  # lower left of a square inside the grid
    geom = _square(lon, lat, 0.006)  # ~555 m x ~660 m
    mask = fires.rasterize(geom, scn)
    area_ha = mask.sum() * scn.landscape.cell_size**2 / 1e4
    assert area_ha == pytest.approx(fires.geodesic_acres(geom) * 0.40468564224, rel=0.1)
    assert mask[30 - 2, 10 + 2]  # just inside the square's lower left corner


def test_weather_schedule_reduces_wind_to_20ft():
    t0 = dt.datetime(2024, 6, 15, 0, tzinfo=UTC)
    wx = weather.HourlyWeather.from_open_meteo(
        {
            "hourly": {
                "time": [(t0 + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(4)],
                "temperature_2m": [20, 21, 22, 23],
                "relative_humidity_2m": [30, 25, 20, 15],
                "wind_speed_10m": [1.15, 2.3, 11.5, 11.5],
                "wind_direction_10m": [0, 90, 270, 270],
                "cloud_cover": [0, 0, 50, 100],
                "precipitation": [0, 0, 0, 0],
            }
        }
    )
    assert wx.wind_speed_20ft == pytest.approx([1.0, 2.0, 10.0, 10.0])
    land = Landscape(np.full((30, 30), 102, np.uint8), np.zeros((30, 30), np.float32), 30.0)
    calm = Simulation(land)
    n = weather.apply(calm, wx, t0 + dt.timedelta(minutes=30))
    assert n == 3  # hour 0 applies at once, hours 1-3 are scheduled
    windy = Simulation(land)
    weather.apply(windy, wx, t0 + dt.timedelta(hours=2))
    assert calm.rate_of_spread[15, 15] < windy.rate_of_spread[15, 15]
    calm.advance(120)  # past hour 2: same weather now
    assert calm.rate_of_spread[15, 15] == pytest.approx(windy.rate_of_spread[15, 15])
    with pytest.raises(ValueError):
        weather.apply(Simulation(land), wx, t0 - dt.timedelta(hours=1))


def test_open_meteo_units_and_utc_offset_are_honored():
    # A response in km/h and local time (UTC-7) must parse to the same SI/UTC values.
    base = {
        "time": ["2024-06-15T00:00", "2024-06-15T01:00"],
        "temperature_2m": [20, 21],
        "relative_humidity_2m": [30, 25],
        "wind_direction_10m": [0, 90],
        "cloud_cover": [0, 0],
    }
    rain = {"precipitation": [0.0, 0.1]}
    utc = weather.HourlyWeather.from_open_meteo(
        {
            "hourly": {**base, **rain, "wind_speed_10m": [5.0, 10.0]},
            "hourly_units": {"wind_speed_10m": "m/s", "precipitation": "mm"},
        }
    )
    local = weather.HourlyWeather.from_open_meteo(
        {
            "hourly": {
                **base,
                "time": ["2024-06-14T17:00", "2024-06-14T18:00"],
                "wind_speed_10m": [18.0, 36.0],
                "precipitation": [0.0, 0.1 / 25.4],
            },
            "hourly_units": {"wind_speed_10m": "km/h", "precipitation": "inch"},
            "utc_offset_seconds": -7 * 3600,
        }
    )
    assert local.times == utc.times
    assert local.wind_speed_10m == pytest.approx(utc.wind_speed_10m)
    assert local.precipitation == pytest.approx(utc.precipitation)
    with pytest.raises(ValueError, match="unit"):
        weather.HourlyWeather.from_open_meteo(
            {
                "hourly": {**base, **rain, "wind_speed_10m": [1, 2]},
                "hourly_units": {"wind_speed_10m": "bft"},
            }
        )
    with pytest.raises(ValueError, match="unit"):
        weather.HourlyWeather.from_open_meteo(
            {
                "hourly": {**base, **rain, "wind_speed_10m": [1, 2]},
                "hourly_units": {"precipitation": "cm"},
            }
        )
    # A response cached before rain was wired in is refused, not read as a dry fire.
    with pytest.raises(ValueError, match="precipitation"):
        weather.HourlyWeather.from_open_meteo({"hourly": {**base, "wind_speed_10m": [1, 2]}})


def _rainy_weather(t0: dt.datetime, hours: int, rain_hours: range) -> weather.HourlyWeather:
    """Calm, warm, dry weather with ``rain_hours`` (hours after t0) at 2 mm/h. Open-Meteo
    labels each total with the end of its hour, so hour h's rain sits at index h + 1."""
    precip = [0.0] * hours
    for h in rain_hours:
        precip[h + 1] = 2.0
    return weather.HourlyWeather.from_open_meteo(
        {
            "hourly": {
                "time": [
                    (t0 + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(hours)
                ],
                "temperature_2m": [30.0] * hours,
                "relative_humidity_2m": [15.0] * hours,
                "wind_speed_10m": [0.0] * hours,
                "wind_direction_10m": [0.0] * hours,
                "cloud_cover": [0.0] * hours,
                "precipitation": precip,
            },
            "hourly_units": {"precipitation": "mm"},
        }
    )


def test_open_meteo_rain_falls_in_the_hour_it_was_measured():
    t0 = dt.datetime(2024, 6, 15, 0, tzinfo=UTC)
    wx = _rainy_weather(t0, 6, range(2, 4))  # rain from 02:00 to 04:00
    assert wx.precipitation.tolist() == [0, 0, 0, 2, 2, 0]
    assert wx.precipitation_rate.tolist() == [0, 0, 2, 2, 0, 0]


def test_rain_in_the_weather_wets_dead_fuels():
    """Open-Meteo precipitation reaches the engine through weather.apply: fuels wet during
    the rain hours and dry back after them, and a dry schedule stays dry."""
    t0 = dt.datetime(2024, 6, 15, 0, tzinfo=UTC)
    land = Landscape(np.full((10, 10), 102, np.uint8), np.zeros((10, 10), np.float32), 30.0)
    rainy = Simulation(land, moisture_model=True)
    dry = Simulation(land, moisture_model=True)
    weather.apply(rainy, _rainy_weather(t0, 30, range(4, 8)), t0)
    weather.apply(dry, _rainy_weather(t0, 30, range(0)), t0)
    for sim in (rainy, dry):
        sim.advance(4 * 60)
    assert rainy.dead_moisture(0).mean() == pytest.approx(dry.dead_moisture(0).mean())
    for sim in (rainy, dry):
        sim.advance(4 * 60)  # through the four rain hours
    assert rainy.dead_moisture(0).mean() > 0.25 > dry.dead_moisture(0).mean()
    assert rainy.dead_moisture(1).mean() > dry.dead_moisture(1).mean() + 0.02
    for sim in (rainy, dry):
        sim.advance(16 * 60)
    assert rainy.dead_moisture(0).mean() < dry.dead_moisture(0).mean() + 0.01


def test_ignition_avoids_enclosed_pockets():
    fuel = np.full((40, 40), 102, np.uint8)
    fuel[10:15, 10:15] = 91  # a block of town with one burnable cell in the middle
    fuel[12, 12] = 102
    land = Landscape(fuel, np.zeros((40, 40), np.float32), 30.0)
    sim = Simulation(land)
    x, y = replay.ignition_cell(sim, 12, 12, need=100)
    assert (x, y) != (12, 12) and fuel[y, x] == 102
    assert abs(x - 12) + abs(y - 12) == 3  # just outside the block
    within = np.zeros((40, 40), bool)
    within[30:, 30:] = True
    x, y = replay.ignition_cell(sim, 12, 12, within=within, need=100)
    assert within[y, x]


def _split_landscape():
    """Grass split by a one-cell water column at x = 20; the left and right halves are
    separate burnable regions (1,200 and 2,340 cells)."""
    fuel = np.full((60, 60), 102, np.uint8)
    fuel[:, 20] = 98
    land = Landscape(fuel, np.zeros((60, 60), np.float32), 30.0)
    return fuel, Simulation(land)


def test_ignition_moves_to_the_region_holding_the_first_perimeter():
    fuel, sim = _split_landscape()
    within = np.zeros((60, 60), bool)
    within[20:41, 15:41] = True  # 5 columns left of the water, 20 right of it
    # Reported on the water: (19, 30) and (21, 30) are equally near, and the nearest rule
    # takes the first in raster order, in the small share of the perimeter.
    near = replay.ignition_cell(sim, 20, 30, within=within, need=100, rule="nearest")
    assert near == (19, 30)
    x, y = replay.ignition_cell(sim, 20, 30, within=within, need=100, rule="region")
    assert (x, y) == (21, 30) and within[y, x] and fuel[y, x] == 102
    # Reported far to the left: still the right-hand region, at its perimeter cell nearest.
    assert replay.ignition_cell(sim, 2, 25, within=within, need=100, rule="region") == (21, 25)
    # A region smaller than `need` can't take it: the left one (1,200 cells) here.
    within[:] = False
    within[20:41, 2:23] = True  # 18 columns left of the water, 2 right of it
    assert replay.ignition_cell(sim, 40, 30, within=within, need=100, rule="region") == (19, 30)
    assert replay.ignition_cell(sim, 40, 30, within=within, need=2000, rule="region") == (22, 30)


def test_ignition_stays_when_the_origin_region_holds_most_of_the_perimeter():
    fuel, sim = _split_landscape()
    within = np.zeros((60, 60), bool)
    within[20:41, 5:23] = True  # 15 columns left of the water, 2 right of it
    for origin in ((20, 30), (10, 12), (19, 50)):
        old = replay.ignition_cell(sim, *origin, within=within, need=100, rule="nearest")
        assert replay.ignition_cell(sim, *origin, within=within, need=100, rule="region") == old
        assert old[0] < 20
    # Without a perimeter the rules are the same.
    assert replay.ignition_cell(sim, 21, 3, need=100) == (21, 3)
    with pytest.raises(ValueError, match="ignition rule"):
        replay.ignition_cell(sim, 21, 3, rule="farthest")


def test_burnable_regions_are_4_connected():
    burnable = np.zeros((5, 5), bool)
    burnable[0, 0] = burnable[1, 1] = True  # touching only at a corner
    burnable[3:, 3:] = True
    labels = replay.burnable_regions(burnable)
    assert labels[0, 0] != labels[1, 1] and len(set(labels[burnable])) == 3
    assert (labels[3:, 3:] == labels[3, 3]).all() and not labels[~burnable].any()
    seeds = np.zeros((5, 5), bool)
    seeds[4, 4] = True
    assert (replay.burnable_regions(burnable, seeds) > 0).sum() == 4


def test_replay_fixture_end_to_end(tmp_path):
    scn = Scenario.from_geotiff(POST / "landfire.tif")
    fire = fires.FireRecord.load(POST / "fire.json")
    wx = weather.HourlyWeather.from_open_meteo(json.loads((POST / "weather.json").read_text()))
    cfg = replay.ReplayConfig(spinup_hours=48, max_hours=8, start="perimeter")
    res = replay.run(fire, scn, wx, cfg)
    assert len(res.observations) == 1  # 01:47 is the start, 04:11 is scored
    o = res.observations[0]
    assert o.hours == pytest.approx(2.4, abs=0.05)
    assert 0 < o.dice <= 1 and 0 < o.jaccard <= o.dice
    assert o.sim_ha > 816  # it starts from the first perimeter (816 ha) and grows
    assert json.dumps(res.summary())
    assert "Dice" in res.table() and "Dice" in replay.ensemble_table([res, res])
    img = replay.overlay(res, scale=2)
    assert img.shape == (2 * scn.landscape.height, 2 * scn.landscape.width, 3)
    assert ((img == (40, 220, 255)).all(axis=-1)).any()  # perimeter outline drawn


def test_run_applies_the_configured_ignition_rule():
    # The Post fixture's origin falls outside its first perimeter. The default (nearest)
    # rule lights a 3,062-cell region holding 7% of it; the opt-in region rule moves to the
    # 4,808-cell region holding 21% (N29).
    scn = Scenario.from_geotiff(POST / "landfire.tif")
    fire = fires.FireRecord.load(POST / "fire.json")
    wx = weather.HourlyWeather.from_open_meteo(json.loads((POST / "weather.json").read_text()))
    cells = {}
    for rule in ("nearest", "region"):
        cfg = replay.ReplayConfig(spinup_hours=48, max_hours=6, ignition=rule)
        res = replay.run(fire, scn, wx, cfg)
        cells[rule] = (res.ignition_cell, int(res.ignition_region.sum()))
    assert cells == {"nearest": ((101, 99), 3062), "region": ((78, 138), 4808)}
    assert replay.ReplayConfig().ignition == "nearest"
    with pytest.raises(ValueError, match="ignition"):
        replay.run(fire, scn, wx, replay.ReplayConfig(spinup_hours=48, ignition="farthest"))


def _post_run(treatments=()):
    scn = Scenario.from_geotiff(POST / "landfire.tif")
    fire = fires.FireRecord.load(POST / "fire.json")
    wx = weather.HourlyWeather.from_open_meteo(json.loads((POST / "weather.json").read_text()))
    cfg = replay.ReplayConfig(spinup_hours=48, max_hours=8, start="perimeter")
    return fire, replay.run(fire, scn, wx, cfg, treatments=treatments)


def _ring(geometry, inner: float, outer: float) -> dict:
    """A square band around a WGS84 geometry's bounding box, ``inner``-``outer`` degrees out."""
    pts = list(fires._coords(geometry))
    w, e = min(p[0] for p in pts), max(p[0] for p in pts)
    s, n = min(p[1] for p in pts), max(p[1] for p in pts)

    def box(d):
        return [[w - d, s - d], [e + d, s - d], [e + d, n + d], [w - d, n + d], [w - d, s - d]]

    return {"type": "Polygon", "coordinates": [box(outer), box(inner)[::-1]]}


def test_scheduled_treatments_apply_at_their_time():
    fire, plain = _post_run()
    t0 = fire.perimeters[0].time
    # Off the grid: applied but touches nothing, so the run is exactly the plain one (the
    # extra stop in advance() doesn't change the simulation).
    far = {"type": "LineString", "coordinates": [[-100.0, 30.0], [-100.01, 30.0]]}
    late = t0 + dt.timedelta(hours=30)  # after the last scored perimeter
    _, res = _post_run(
        [
            replay.ScheduledTreatment(t0 + dt.timedelta(hours=1), "dozer", far, "far"),
            replay.ScheduledTreatment(late, "dozer", far, "late"),
        ]
    )
    assert [o.dice for o in res.observations] == [o.dice for o in plain.observations]
    assert [(t.label, t.applied, t.cells) for t in res.treatments] == [
        ("far", True, 0),
        ("late", False, 0),
    ]
    assert res.treatments[0].hours == pytest.approx(1.0)
    assert len(json.loads(json.dumps(res.summary()))["treatments"]) == 2
    assert "treatments" not in plain.summary()

    # A dozer band around the seed perimeter, put in an hour after ignition, holds the fire.
    band = replay.ScheduledTreatment(
        t0 + dt.timedelta(hours=1), "dozer", _ring(fire.perimeters[0].geometry, 0.004, 0.006)
    )
    _, held = _post_run([band])
    (tr,) = held.treatments
    assert tr.applied and tr.cells > 100 and tr.cells_burned < tr.cells
    assert held.observations[0].sim_ha < plain.observations[0].sim_ha
    treated = held.sim.treatment == 4
    assert treated.sum() == tr.cells - tr.cells_burned


@pytest.mark.network
def test_wfigs_and_open_meteo_live(tmp_path):
    fire = fires.fetch("Post", year=2024, state="CA", cache_dir=tmp_path)
    assert fire.irwin_id == "0DC18BD0-8B1E-49B7-BF2D-75D5140D286B"
    assert len(fire.perimeters) >= 5
    assert 5500 < fire.perimeters[-1].hectares < 7000
    assert (tmp_path / f"{fire.irwin_id}.json").exists()
    wx = replay.fetch_weather(fire, cache_dir=tmp_path)
    assert wx.times[0] <= fire.discovery - dt.timedelta(hours=240)
    assert wx.times[-1] >= fire.perimeters[-1].time
    assert 0 < np.median(wx.wind_speed_10m) < 30


def test_calibration_knobs_scale_wind_and_shift_humidity():
    t0 = dt.datetime(2024, 6, 15, 0, tzinfo=UTC)
    wx = _rainy_weather(t0, 4, range(1, 2))
    wx.wind_speed_10m[:] = 11.5
    wx.relative_humidity[:] = [5, 15, 50, 95]
    plain = weather.hourly_values(wx)
    tuned = weather.hourly_values(wx, wind_factor=1.5, rh_offset=10)
    assert [v["wind_speed"] for v in plain] == pytest.approx([10.0] * 4)
    assert [v["wind_speed"] for v in tuned] == pytest.approx([15.0] * 4)
    assert [v["relative_humidity"] for v in tuned] == [15, 25, 60, 100]  # clipped at 100
    drier = weather.hourly_values(wx, rh_offset=-10)
    assert [v["relative_humidity"] for v in drier] == [0, 5, 40, 85]
    assert [v["precipitation"] for v in tuned] == [0, 2, 0, 0]
    with pytest.raises(ValueError):
        weather.hourly_values(wx, wind_factor=-1)
    with pytest.raises(ValueError):
        weather.hourly_values(wx, rh_offset=float("nan"))
    # A humidity offset moves the dead fuel moisture the model computes.
    land = Landscape(np.full((10, 10), 102, np.uint8), np.zeros((10, 10), np.float32), 30.0)
    sims = {}
    for off in (0.0, 20.0):
        sims[off] = Simulation(land, moisture_model=True)
        weather.apply(sims[off], _rainy_weather(t0, 30, range(0)), t0, rh_offset=off)
        sims[off].advance(24 * 60)
    assert sims[20.0].dead_moisture(0).mean() > sims[0.0].dead_moisture(0).mean() + 0.02


def test_bundle_scenario_name_is_a_slug(tmp_path):
    import shutil

    for f in ("landfire.tif", "weather.json"):
        shutil.copy(POST / f, tmp_path / f)
    rec = json.loads((POST / "fire.json").read_text())
    rec["name"] = "Mt. St. Helena / North"
    (tmp_path / "fire.json").write_text(json.dumps(rec))
    _, scn, _ = replay.load_bundle(tmp_path)
    assert scn.name == "mt-st-helena-north-2024" == fires.slug(scn.name)


# ---- free and held perimeters (N24) --------------------------------------------------------


def test_held_flags_follow_the_largest_earlier_perimeter():
    # Apple Acres 2025's observed areas: it stopped after 11 h (1,121 is a redrawn perimeter).
    assert replay.held_flags([365, 1310, 1121, 1313, 1314]) == [False, False, True, True, True]
    # The threshold is 5% over the largest earlier area, not over the previous one.
    assert replay.HELD_GROWTH == 0.05
    assert replay.held_flags([100, 104.9, 110.25]) == [False, True, False]
    assert replay.held_flags([100, 50, 104, 110]) == [False, True, True, False]
    # The first perimeter is never held; ``start`` (the seed perimeter) counts as earlier.
    assert replay.held_flags([100, 104], start=200) == [False, True]
    assert replay.held_flags([100, 300], start=200) == [False, False]
    assert replay.held_flags([]) == []


def test_free_phase_ends_before_the_first_held_perimeter():
    # A fire that stalls, then grows again (Lake 2024): only the perimeters before the stall.
    held = replay.held_flags([10, 20, 20, 30, 40])
    assert held == [False, False, True, False, False]
    assert replay.free_phase(held) == 2
    assert replay.free_phase([False, False, False]) == 3
    assert replay.free_phase([False, True, False]) == 1


def test_held_excess_counts_growth_beyond_the_observed_fire_while_held():
    obs = [100.0, 200.0, 200.0, 200.0]
    held = [False, False, True, True]
    # A run ahead of the fire: 300 - max(150, 200) = 100, then 350 - max(300, 200) = 50.
    sim = [50.0, 150.0, 300.0, 350.0]
    assert replay.held_excess(obs, sim, held, [0.0, *sim[:-1]]) == 150.0
    # A trailing run that only catches up adds nothing; free intervals never count.
    sim = [50.0, 100.0, 180.0, 200.0]
    assert replay.held_excess(obs, sim, held, [0.0, *sim[:-1]]) == 0.0
    sim = [500.0, 900.0, 900.0, 900.0]
    assert replay.held_excess(obs, sim, held, [0.0, *sim[:-1]]) == 0.0
    assert replay.interval_excess(1200.0, 800.0, 1000.0) == 200.0


def _post_with_a_held_perimeter():
    """The Post bundle's first two perimeters (5.0 and 7.4 h after discovery) and a copy of
    the second mapped an hour later: the fire did not grow, so that one is held."""
    import dataclasses

    fire, scn, wx = replay.load_bundle(POST)
    second = fire.perimeters[1]
    copy = dataclasses.replace(second, time=second.time + dt.timedelta(hours=1))
    return dataclasses.replace(fire, perimeters=[*fire.perimeters[:2], copy]), scn, wx


def test_summary_adds_the_phase_split_and_keeps_the_old_fields():
    import dataclasses

    fire, scn, wx = _post_with_a_held_perimeter()
    cfg = replay.ReplayConfig(max_hours=9.0, spotting=False)
    res = replay.run(fire, scn, wx, cfg)
    obs = res.observations
    assert [round(o.hours, 1) for o in obs] == [5.0, 7.4, 8.4]
    assert res.held == [False, False, True]
    assert res.ignition_ha == pytest.approx(0.09)  # the ignition cell, 30 m

    s = json.loads(json.dumps(res.summary()))
    # The existing fields are exactly what they were; the split is one new key.
    old = {
        "fire": res.fire,
        "irwin_id": res.irwin_id,
        "ignition_time": res.ignition_time.isoformat(),
        "ignition_cell": list(res.ignition_cell),
        "config": {k: v for k, v in dataclasses.asdict(cfg).items() if k != "wind_member"},
        "observations": [{**dataclasses.asdict(o), "time": o.time.isoformat()} for o in obs],
    }
    assert {k: v for k, v in s.items() if k != "phases"} == old
    # A plain replay's config has no wind_member key (N25 left the default JSON alone).
    assert "wind_member" not in s["config"]
    member = replay.WindMember(30.0, index=1)
    assert replay.config_dict(dataclasses.replace(cfg, wind_member=member))["wind_member"] == (
        dataclasses.asdict(member)
    )
    assert set(s["observations"][0]) == {f.name for f in dataclasses.fields(replay.Observation)}
    p = s["phases"]
    assert p["held"] == [False, False, True]
    assert (p["free_phase_perimeters"], p["free_perimeters"], p["held_perimeters"]) == (2, 2, 1)
    assert p["free_phase_dice_median"] == pytest.approx(np.median([obs[0].dice, obs[1].dice]))
    assert p["dice_median"] == pytest.approx(np.median([o.dice for o in obs]))
    excess = max(0.0, obs[2].sim_ha - max(obs[1].sim_ha, obs[1].obs_ha))
    assert p["held_excess_ha"] == pytest.approx(excess)
    assert p["held_excess_ratio"] == pytest.approx(excess / obs[2].obs_ha)
    table = res.table().splitlines()
    assert "(held)" in table[3] and "(held)" not in table[2] and "free phase" in table[-1]

    # Ensembles: the old keys keep their values, the new ones are added.
    e = replay.ensemble_summary([res, res])
    assert e["dice_median"] == pytest.approx(np.median([o.dice for o in obs]))
    assert e["perimeters"] == 3 and e["runs"] == 2
    assert e["free_phase_dice_median"] == pytest.approx(p["free_phase_dice_median"])
    assert e["held_excess_ha"] == pytest.approx(excess)
    assert e["held_perimeters"] == 1
    assert "(held)" in replay.ensemble_table([res, res])


def test_score_until_held_stops_after_the_free_phase():
    import dataclasses

    fire, scn, wx = _post_with_a_held_perimeter()
    cfg = replay.ReplayConfig(max_hours=9.0, spotting=False)
    full = replay.run(fire, scn, wx, cfg)
    short = replay.run(fire, scn, wx, dataclasses.replace(cfg, score_until="held"))
    # The same run, cut before the first held perimeter.
    assert [dataclasses.asdict(o) for o in short.observations] == [
        dataclasses.asdict(o) for o in full.observations[:2]
    ]
    assert short.held == [False, False] and short.sim.time < full.sim.time
    p = short.phases()
    assert p["held_perimeters"] == 0 and p["held_excess_ha"] == 0.0
    assert p["free_phase_dice_median"] == full.phases()["free_phase_dice_median"]
    with pytest.raises(ValueError, match="score_until"):
        replay.run(fire, scn, wx, dataclasses.replace(cfg, score_until="contained"))
