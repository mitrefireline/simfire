import copy

import numpy as np
import pytest
import simfire
from simfire import Landscape, Moisture, Simulation, mph

GR2 = 102


def flat(n=60, fuel=GR2):
    return Landscape(np.full((n, n), fuel, np.uint8), np.full((n, n), 100, np.float32), 30.0)


def test_basic_run_and_arrays():
    land = Landscape.procedural(96, 80, seed=2)
    assert land.shape == (80, 96)
    sim = Simulation(land, wind_speed=mph(10), wind_from=270, moisture=Moisture.dry())
    assert sim.ignite(40, 40)
    sim.advance(120)
    assert sim.time == 120
    assert sim.arrival.shape == (80, 96)
    assert sim.arrival.dtype == np.float32
    burned = np.isfinite(sim.arrival)
    assert burned.sum() == sim.burned_cells > 10
    assert (sim.arrival[burned] <= 120).all()
    state = sim.burn_state
    assert set(np.unique(state)) <= {0, 1, 2}
    assert ((state > 0) == burned).all()
    assert sim.burned_area_ha == pytest.approx(sim.burned_cells * 0.09)


def test_step_size_invariance():
    land = Landscape.procedural(64, 64, seed=5)
    a = Simulation(land, wind_speed=4, wind_from=200)
    b = a.copy()
    a.ignite(30, 30)
    b.ignite(30, 30)
    a.advance(180)
    for _ in range(36):
        b.advance(5)
    np.testing.assert_array_equal(a.arrival, b.arrival)


def test_copy_is_independent():
    sim = Simulation(flat(), wind_speed=3, wind_from=270)
    sim.ignite(10, 30)
    sim.advance(10)
    other = copy.deepcopy(sim)
    other.apply_treatment([(40, y) for y in range(60)], "dozer")
    sim.advance(500)
    other.advance(500)
    assert np.isfinite(sim.arrival[30, 50])
    assert np.isinf(other.arrival[30, 50])
    assert sim.treatment.max() == 0 and other.treatment[0, 40] == 4


def test_handline_vs_dozer_line():
    def crossed(kind):
        sim = Simulation(flat(80), wind_speed=8, wind_from=270, moisture=Moisture.very_dry())
        sim.apply_treatment([(50, y) for y in range(80)], kind)
        sim.ignite(20, 40)
        sim.advance(10_000)
        return bool(np.isfinite(sim.arrival[:, 60]).any())

    assert crossed("handline")
    assert not crossed("dozer")


def test_wetline_dries_out_after_its_duration():
    def run(**kw):
        sim = Simulation(
            flat(80), wind_speed=5, wind_from=270, spotting=False, wetline_factor=0.0, **kw
        )
        sim.apply_treatment([(x, y) for x in range(40, 45) for y in range(80)], "wetline")
        sim.ignite(10, 40)
        sim.advance(2000)
        return sim

    held = run()  # default: the wet line never dries
    assert np.isfinite(held.arrival[40, 39])
    assert np.isinf(held.arrival[40, 45:]).all()
    assert held.is_extinguished

    dried = run(wetline_duration=200)
    assert dried.arrival[40, 39] < 200
    assert dried.arrival[40, 45] >= 200
    assert np.isfinite(dried.arrival[40, 79])


def test_errors():
    sim = Simulation(flat())
    with pytest.raises(IndexError):
        sim.ignite(100, 0)
    with pytest.raises(ValueError):
        sim.apply_treatment([(1, 1)], "moat")
    with pytest.raises(ValueError):
        sim.advance(-1)
    with pytest.raises(ValueError):
        Landscape(np.zeros((4, 4), np.uint8), np.zeros((5, 4), np.float32), 30)
    with pytest.raises(ValueError):
        Moisture(dead_1h=-0.1)
    unburnable = Simulation(flat(fuel=98))
    assert not unburnable.ignite(5, 5)


def test_input_validation():
    """N9: bad inputs (non-finite times, NaN schedules, wrong layer shapes) raise instead of
    hanging or misreading."""
    sim = Simulation(flat(), moisture_model=True)
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            sim.advance(bad)
    with pytest.raises(ValueError, match="weather change time"):
        sim.schedule_weather(float("nan"), wind_speed=0, wind_from=0)
    assert sim.time == 0
    # Canopy layers with the right length but the wrong shape (transposed).
    fuel, elev = np.full((4, 6), GR2, np.uint8), np.zeros((4, 6), np.float32)
    for layer in ("canopy_cover", "canopy_height", "canopy_base_height", "canopy_bulk_density"):
        with pytest.raises(ValueError, match=layer):
            Landscape(fuel, elev, 30.0, **{layer: np.zeros((6, 4), np.float32)})
    Landscape(fuel, elev, 30.0, canopy_cover=np.zeros((4, 6), np.float32))
    for kw in (
        {"width": 0},
        {"cell_size": 0.0},
        {"feature_scale": float("nan")},
        {"relief": float("inf")},
    ):
        with pytest.raises(ValueError):
            Landscape.procedural(**{"width": 16, "height": 16, **kw})


def test_wind_grid_and_weather_schedule():
    n = 50
    land = flat(n)
    speed = np.full((n, n), 6, np.float32)
    direction = np.full((n, n), 270, np.float32)
    sim = Simulation(land, wind_grid=(speed, direction))
    uniform = Simulation(land, wind_speed=6, wind_from=270)
    for s in (sim, uniform):
        s.ignite(10, 25)
        s.advance(30)
    np.testing.assert_array_equal(sim.arrival, uniform.arrival)

    sim.schedule_weather(30, wind_speed=0, wind_from=0, moisture=Moisture(0.4, 0.4, 0.4, 3, 3))
    before = sim.burned_cells
    sim.advance(60)
    assert sim.burned_cells == before


def test_fuel_models_catalog():
    models = {m["code"]: m for m in simfire.fuel_models()}
    assert len(models) == 13 + 40 + 5
    assert models["SH5"]["number"] == 145
    assert not models["NB9"]["burnable"]


def river_land():
    fuel = np.full((80, 200), 145, np.uint8)  # SH5 chaparral
    fuel[:, 100:110] = 98  # 300 m of open water
    return Landscape(fuel, np.full(fuel.shape, 100, np.float32), 30.0)


def test_spotting_jumps_a_river_and_is_seeded():
    def run(**kw):
        sim = Simulation(
            river_land(),
            wind_speed=9,
            wind_from=270,
            moisture=Moisture.very_dry(),
            air_temperature=32,
            **kw,
        )
        sim.ignite(40, 40)
        sim.advance(240)
        return sim

    off = run(spotting=False)
    assert not np.isfinite(off.arrival[:, 110:]).any()
    assert off.embers_launched == off.spot_fires == 0
    on = run(seed=1)
    assert on.spot_fires > 0 and np.isfinite(on.arrival[:, 110:]).any()
    np.testing.assert_array_equal(on.arrival, run(seed=1).arrival)
    assert not np.array_equal(on.arrival, run(seed=2).arrival)


def test_terrain_and_torching_tree_spotting_are_opt_in():
    land = Landscape.procedural(128, 128, seed=3)

    def run(steps=1, **kw):
        sim = Simulation(
            land,
            wind_speed=9,
            wind_from=250,
            moisture=Moisture.very_dry(),
            air_temperature=32,
            **kw,
        )
        sim.ignite(30, 64)
        for _ in range(steps):
            sim.advance(240 / steps)
        return sim

    base = run()
    assert base.spot_fires > 0
    np.testing.assert_array_equal(
        base.arrival, run(spot_terrain=False, torching_tree_spotting=False).arrival
    )
    on = dict(spot_terrain=True, torching_tree_spotting=True, torching_species="douglas_fir")
    a = run(**on)
    assert not np.array_equal(a.arrival, base.arrival)
    np.testing.assert_array_equal(a.arrival, run(steps=16, **on).arrival)
    with pytest.raises(ValueError, match="torching_species"):
        Simulation(land, torching_species="oak")


def test_crown_fire_in_a_low_canopy_stand():
    n = 120
    full = lambda v: np.full((40, n), v, np.float32)  # noqa: E731
    land = Landscape(
        np.full((40, n), 2, np.uint8),
        full(100),
        30.0,
        canopy_cover=full(0.5),
        canopy_height=full(15),
        canopy_base_height=full(1),
        canopy_bulk_density=full(0.1),
    )
    assert land.canopy_bulk_density[0, 0] == pytest.approx(0.1)

    def run(**kw):
        sim = Simulation(
            land,
            wind_speed=mph(25),
            wind_from=270,
            moisture=Moisture.very_dry(),
            spotting=False,
            **kw,
        )
        sim.ignite(10, 20)
        sim.advance(30)
        return sim

    crown, surface = run(), run(crown_fire=False)
    assert (crown.crown_state == 2).any()
    assert not surface.crown_state.any()
    assert crown.burned_cells > 2 * surface.burned_cells
    assert crown.fireline_intensity.max() > 10_000


def test_fuel_moisture_model_follows_the_day():
    land = Landscape.procedural(48, 48, seed=3)
    kw = dict(
        wind_speed=mph(8),
        wind_from=270,
        moisture=Moisture.dry(),
        diurnal=(12.0, 32.0, 12.0, 65.0),
        moisture_model=True,
        start_hour=6.0,
    )
    sim = Simulation(land, **kw)
    dawn = sim.dead_moisture(0)
    assert dawn.shape == (48, 48) and dawn.dtype == np.float32
    sim.advance(9 * 60)  # 15:00
    afternoon = sim.dead_moisture(0)
    assert afternoon.mean() < 0.6 * dawn.mean()
    # 10-h fuels start at the scenario value and move slowly.
    assert abs(float(sim.dead_moisture(1).mean()) - 0.07) < 0.03
    # Off by default: moisture is the weather's.
    plain = Simulation(land, moisture=Moisture.dry())
    assert np.all(plain.dead_moisture(0) == np.float32(0.06))
    with pytest.raises(ValueError):
        plain.dead_moisture(3)
    with pytest.raises(ValueError):
        Simulation(land, relative_humidity=120.0)


def test_rain_wets_fuels_and_they_dry_back():
    kw = dict(wind_speed=mph(8), wind_from=270, moisture=Moisture.dry(), cloud_cover=1.0)
    sim = Simulation(flat(), moisture_model=True, **kw)
    sim.ignite(10, 30)
    sim.advance(30)
    dry = sim.dead_moisture(0).mean()
    sim.schedule_weather(60, precipitation=2.0, **kw)  # mm/h
    sim.schedule_weather(240, **kw)
    sim.advance(210)  # rain from 60 to 240
    wet, burned = sim.dead_moisture(0).mean(), sim.burned_cells
    assert wet > 0.3 > dry
    sim.advance(360)
    assert sim.dead_moisture(0).mean() < dry + 0.01
    assert sim.burned_cells > burned
    with pytest.raises(ValueError):
        sim.set_weather(wind_speed=0.0, wind_from=0.0, precipitation=-1.0)


@pytest.mark.parametrize("fuel", [102, 145])  # GR2 grass, SH5 brush
def test_results_converge_across_cell_sizes(fuel):
    # The same fire on 30, 10 and 5 m grids: burned area agrees within 3% and the head fire
    # matches ROS x t within one cell, so finer grids are a valid choice, not a new model.
    areas = []
    for cs in (30.0, 10.0, 5.0):
        n = int(2400 / cs)
        land = Landscape(np.full((n, n), fuel, np.uint8), np.full((n, n), 100, np.float32), cs)
        sim = Simulation(
            land,
            wind_speed=4.0,
            wind_from=270,
            moisture=Moisture.dry(),
            spotting=False,
            acceleration=0.0,
        )
        cx, cy = n // 5, n // 2
        sim.ignite(cx, cy)
        sim.advance(45)
        head = (np.nonzero(np.isfinite(sim.arrival[cy]))[0].max() - cx) * cs
        assert abs(head - sim.rate_of_spread[cy, cx] * 45) <= cs
        areas.append(sim.burned_area_ha)
    assert max(areas) / min(areas) < 1.03, areas


def test_core_classes_have_docstrings():
    # A Rust item inserted between a doc comment and its #[pyclass] silently drops the doc.
    from simfire import _core

    for cls in (_core.Simulation, _core.TerrainWind):
        assert cls.__doc__ and cls.__doc__.strip(), cls.__name__
    assert "fire spread simulation" in _core.Simulation.__doc__
