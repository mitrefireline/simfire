"""simfire.compat.v2: MITRE SimFire v2's interface on the v3 engine. Offline and fast.

The v2 example configs are copied, with attribution headers, in tests/data/v2_configs/.
"""

import copy
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import simfire
from simfire.compat import v2
from simfire.compat.v2 import (
    BurnStatus,
    Config,
    ConfigError,
    FireSimulation,
    UnsupportedV2Feature,
    V2CompatWarning,
    str_to_minutes,
)

DATA = Path(__file__).parent / "data"
CONFIGS = DATA / "v2_configs"
FUNCTIONAL = CONFIGS / "functional_config.yml"
JULIAN = DATA / "landfire_julian_48x40.tif"


def load(path=FUNCTIONAL, **kw) -> Config:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", V2CompatWarning)
        return Config(path, **kw)


def config_dict(path=FUNCTIONAL) -> dict:
    import yaml

    return yaml.safe_load(path.read_text())


def small(**changes) -> dict:
    """The functional config on a 64x64 grid, with nested overrides."""
    d = config_dict()
    d["area"]["screen_size"] = [64, 64]
    for key, value in changes.items():
        node = d
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return d


def sim_from(d: dict, **kw) -> FireSimulation:
    return FireSimulation(load(None, config_dict=d, **kw))


# ---- configs ---------------------------------------------------------------------------------


def test_functional_config_runs_and_reports_approximations():
    with pytest.warns(V2CompatWarning, match="perlin") as record:
        config = Config(FUNCTIONAL)
    text = str(record[0].message)
    assert "chaparral" in text and "max_fire_duration" in text
    assert config.area.screen_size == (225, 225)
    assert config.landscape.shape == (225, 225)
    assert config.landscape.cell_size == pytest.approx(50 * 0.3048)  # pixel_scale is feet
    assert config.fire.fire_initial_position == (16, 16)
    assert config.simulation.update_rate == 1 and config.simulation.runtime == 24 * 60

    sim = FireSimulation(config)
    assert sim.fire_map.shape == (225, 225)
    assert sim.fire_map[16, 16] == BurnStatus.BURNING  # (x, y) = (column, row)
    fire_map, active = sim.run("30m")
    assert active and sim.elapsed_time == 30 and sim.elapsed_steps == 30
    assert set(np.unique(fire_map)) <= {BurnStatus.UNBURNED, BurnStatus.BURNING, BurnStatus.BURNED}
    assert (fire_map != BurnStatus.UNBURNED).sum() > 1


def test_dict_and_path_give_the_same_config():
    a = load(FUNCTIONAL)
    b = load(None, config_dict=config_dict())
    np.testing.assert_array_equal(a.landscape.elevation, b.landscape.elevation)
    with pytest.raises(ValueError, match="Either a path"):
        Config()
    with pytest.raises(ValueError, match="Either a path"):
        Config(FUNCTIONAL, config_dict=config_dict())


def test_v2_units_translate():
    config = load(FUNCTIONAL)
    kw = config.simulation_kwargs()
    assert kw["wind_speed"] == pytest.approx(simfire.mph(7))
    assert kw["wind_from"] == pytest.approx(270.0)  # v2's 90 = blowing toward the east
    assert kw["moisture"].dead_1h == pytest.approx(0.03)
    elevation_ft = config.landscape.elevation / 0.3048
    assert elevation_ft.min() == pytest.approx(100, abs=1e-3)  # perlin range_min/max, feet
    assert elevation_ft.max() == pytest.approx(300, abs=1e-3)


def test_wind_direction_pushes_fire_downwind():
    sim = sim_from(small(**{"fire.fire_initial_position.static.position": "(20, 32)"}))
    sim.run("1h")
    rows, cols = np.nonzero(sim.fire_map != BurnStatus.UNBURNED)
    assert cols.mean() > 20 + 2  # v2 direction 90: the wind blows toward the east
    assert abs(rows.mean() - 32) < 2


@pytest.mark.parametrize(
    "position",
    ["(10, 50)", [10, 50], {"type": "static", "static": {"position": [10, 50]}}],
)
def test_fire_initial_position_forms(position):
    d = small()
    d["fire"]["fire_initial_position"] = position
    assert load(None, config_dict=d).fire.fire_initial_position == (10, 50)


def test_random_fire_start_is_seeded():
    def start(seed):
        d = small()
        d["fire"]["fire_initial_position"] = {"type": "random", "random": {"seed": seed}}
        return load(None, config_dict=d).fire.fire_initial_position

    assert start(1234) == start(1234)
    assert start(1234) != start(4321)
    rng = np.random.default_rng(1234)  # v2's draw: column, then row
    assert start(1234) == (int(rng.integers(64)), int(rng.integers(64)))


def test_str_to_minutes():
    assert str_to_minutes("2h") == 120
    assert str_to_minutes("1d 23h 60m") == 48 * 60
    assert str_to_minutes("90") == 90
    assert str_to_minutes("2hours") == 120


def test_config_save_round_trips(tmp_path):
    config = load(FUNCTIONAL)
    config.save(tmp_path / "c.yml")
    again = load(tmp_path / "c.yml")
    assert again.yaml_data == config.yaml_data


# ---- run and status --------------------------------------------------------------------------


def test_run_counts_updates_or_parses_time():
    d = small()
    d["simulation"]["update_rate"] = 5
    sim = sim_from(d)
    sim.run(3)  # three updates of 5 minutes
    assert sim.elapsed_time == 15 and sim.elapsed_steps == 3
    sim.run("1h")
    assert sim.elapsed_time == 75 and sim.elapsed_steps == 15
    with pytest.raises(TypeError):
        sim.run(1.5)
    with pytest.raises(ValueError):
        sim.run(-1)


def test_run_stops_at_runtime():
    sim = sim_from(small(**{"simulation.runtime": "45m"}))
    fire_map, active = sim.run("2h")
    assert not active and sim.elapsed_time == 45
    assert sim.fire_status == v2.GameStatus.QUIT
    before = fire_map.copy()
    fire_map, active = sim.run(10)  # nothing more happens, as in v2
    assert not active and sim.elapsed_time == 45
    np.testing.assert_array_equal(fire_map, before)


def test_burn_status_codes_are_v2s():
    assert [(s.name, s.value) for s in BurnStatus] == [
        ("UNBURNED", 0),
        ("BURNING", 1),
        ("BURNED", 2),
        ("FIRELINE", 3),
        ("SCRATCHLINE", 4),
        ("WETLINE", 5),
    ]
    sim = sim_from(small())
    assert sim.get_disaster_categories() == {s.name: s.value for s in BurnStatus}
    assert sim.get_actions() == {"fireline": 3, "scratchline": 4, "wetline": 5}


# ---- mitigations -----------------------------------------------------------------------------


def test_mitigation_codes_map_to_v3_treatments():
    sim = sim_from(small())
    sim.update_mitigation(
        [
            (40, 10, BurnStatus.FIRELINE),
            (41, 10, BurnStatus.SCRATCHLINE),
            (42, 10, BurnStatus.WETLINE),
        ]
    )
    # v3 treatment codes: 1 hand line, 2 wet line, 4 dozer line.
    assert sim.native.treatment[10, 40:43].tolist() == [4, 1, 2]
    assert sim.fire_map[10, 40:43].tolist() == [3, 4, 5]


def test_mitigation_mapping_can_be_overridden():
    sim = FireSimulation(load(None, config_dict=small()), treatments={3: "handline"})
    sim.update_mitigation([(40, 10, BurnStatus.FIRELINE)])
    assert sim.native.treatment[10, 40] == 1
    assert sim.fire_map[10, 40] == BurnStatus.FIRELINE


def test_treatment_overrides_take_only_line_codes_and_known_kinds():
    config = load(None, config_dict=small())
    with pytest.raises(ValueError, match="line codes"):
        FireSimulation(config, treatments={BurnStatus.BURNED: "handline"})
    with pytest.raises(ValueError):
        FireSimulation(config, treatments={BurnStatus.FIRELINE: "moat"})


def test_bad_mitigations_are_skipped_or_refused():
    sim = sim_from(small())
    with pytest.warns(V2CompatWarning, match="not an available mitigation"):
        sim.update_mitigation([(5, 5, BurnStatus.BURNED), (6, 5, 99)])
    assert sim.native.treatment.sum() == 0
    with pytest.raises(IndexError):
        sim.update_mitigation([(64, 0, BurnStatus.FIRELINE)])


def test_burning_cells_keep_their_fire_status():
    sim = sim_from(small())
    sim.update_mitigation([(16, 16, BurnStatus.FIRELINE)])  # the ignition cell
    assert sim.fire_map[16, 16] == BurnStatus.BURNING


def hard_line_run(ros_attenuation: bool) -> np.ndarray:
    d = small(**{"mitigation.ros_attenuation": ros_attenuation, "environment.moisture": 0.03})
    d["wind"]["simple"]["speed"] = 20
    d["fire"]["fire_initial_position"]["static"]["position"] = "(20, 32)"
    sim = sim_from(d, engine_options={"spotting": False})
    sim.update_mitigation([(30, y, BurnStatus.SCRATCHLINE) for y in range(64)])
    fire_map, _ = sim.run("3h")
    return fire_map


def test_ros_attenuation_false_makes_lines_hold():
    kw = load(None, config_dict=small(**{"mitigation.ros_attenuation": False}))
    assert kw.simulation_kwargs()["breach_factor"] == 0.0
    fire_map = hard_line_run(False)
    assert (fire_map[:, :30] == BurnStatus.BURNED).sum() > 100
    burned_beyond = np.isin(fire_map[:, 31:], [BurnStatus.BURNING, BurnStatus.BURNED]).sum()
    assert burned_beyond == 0


def test_ros_attenuation_true_uses_v3_line_physics():
    assert "breach_factor" not in load(None, config_dict=small()).simulation_kwargs()
    # A 1 m hand line across 20 mph chaparral is breached by the long flames.
    fire_map = hard_line_run(True)
    assert np.isin(fire_map[:, 31:], [BurnStatus.BURNING, BurnStatus.BURNED]).sum() > 0


def test_load_mitigation():
    sim = sim_from(small())
    m = sim.fire_map.copy()
    m[50, 0:10] = BurnStatus.WETLINE
    sim.load_mitigation(m)
    assert (sim.fire_map[50, 0:10] == BurnStatus.WETLINE).all()
    assert (sim.native.treatment[50, 0:10] == 2).all()

    with pytest.warns(V2CompatWarning, match="Invalid values"):
        sim.load_mitigation(np.full_like(m, 9))
    assert (sim.fire_map[50, 0:10] == BurnStatus.WETLINE).all()

    cleared = sim.fire_map.copy()
    cleared[50, 0:10] = BurnStatus.UNBURNED
    cleared[60, 60] = BurnStatus.BURNING
    with pytest.warns(V2CompatWarning):
        sim.load_mitigation(cleared)
    assert (sim.fire_map[50, 0:10] == BurnStatus.WETLINE).all()  # lines can't be removed
    assert sim.fire_map[60, 60] == BurnStatus.BURNING


def test_agent_positions():
    sim = sim_from(small())
    sim.update_agent_positions([(3, 4, 1), (5, 6, 2)])
    sim.update_agent_positions([(7, 8, 1)])
    assert sim.agent_positions[8, 7] == 1 and sim.agent_positions[4, 3] == 0
    assert sim.agent_positions[6, 5] == 2
    assert sim.agents == {1: (7, 8), 2: (5, 6)}


# ---- attributes -----------------------------------------------------------------------------


def test_attribute_data_shapes_units_and_bounds():
    sim = sim_from(small())
    data = sim.get_attribute_data()
    bounds = sim.get_attribute_bounds()
    assert list(data) == FireSimulation.supported_attributes() == list(bounds)
    for name, arr in data.items():
        assert arr.shape == (64, 64), name
    assert data["sigma"].dtype == np.uint32 and data["w_0"].dtype == np.float32
    # Chaparral (Anderson 4): v2's preset was w_0 0.2296, delta 6, M_x 0.2, sigma 1739.
    assert data["sigma"][0, 0] == 1739
    assert data["w_0"][0, 0] == pytest.approx(0.23, abs=1e-3)
    assert data["delta"][0, 0] == 6.0 and data["M_x"][0, 0] == pytest.approx(0.2)
    assert data["wind_speed"][0, 0] == 7 * 88  # ft/min, as v2 stored it
    assert data["wind_direction"][0, 0] == 90.0
    assert data["elevation"].min() >= 100 - 1e-3 and data["elevation"].max() <= 300 + 1e-3
    for name in ("w_0", "sigma", "delta", "M_x", "elevation"):
        assert bounds[name]["min"] <= data[name].min() <= data[name].max() <= bounds[name]["max"]
    assert bounds["wind_speed"] == {"min": 0, "max": 250}  # v2's mph bounds


def test_wind_keeps_v2s_direction_and_reports_engine_overrides():
    sim = sim_from(small(**{"wind.simple.direction": 450}))
    assert sim.get_attribute_data()["wind_direction"][0, 0] == 450.0  # not normalized, as v2

    mps = simfire.units.mph(10)
    sim = sim_from(small(), engine_options={"wind_speed": mps, "wind_from": 0.0})
    data = sim.get_attribute_data()
    assert data["wind_speed"][0, 0] == pytest.approx(10 * 88)
    assert data["wind_direction"][0, 0] == 180.0  # from the north = blowing toward the south

    speed = np.linspace(1, 5, 64 * 64, dtype=np.float32).reshape(64, 64)
    from_deg = np.full((64, 64), 270.0, dtype=np.float32)
    sim = sim_from(small(), engine_options={"wind_grid": (speed, from_deg)})
    data = sim.get_attribute_data()
    np.testing.assert_allclose(data["wind_speed"], speed / simfire.units.mph(1) * 88, rtol=1e-6)
    assert (data["wind_direction"] == 90.0).all()


def test_terrain_has_v2s_fuels_and_elevations():
    sim = sim_from(small())
    terrain = sim.terrain
    data = sim.get_attribute_data()
    assert terrain.fuels.shape == terrain.elevations.shape == (64, 64)
    np.testing.assert_allclose(terrain.elevations, data["elevation"], rtol=1e-6)  # feet
    fuel = terrain.fuels[3, 5]
    assert isinstance(fuel, v2.Fuel)
    assert (fuel.w_0, fuel.sigma) == pytest.approx((data["w_0"][3, 5], data["sigma"][3, 5]))
    assert (fuel.delta, fuel.M_x) == pytest.approx((data["delta"][3, 5], data["M_x"][3, 5]))
    sim.set_seeds({"elevation": 5})
    sim.reset()  # a new landscape, a new terrain
    assert not np.array_equal(sim.terrain.elevations, terrain.elevations)


def test_display_is_an_object_and_functional_configs_have_no_lat_long_box():
    config = load()
    assert config.display.fire_size == 2 and config.display.agent_size == 4
    assert config.display.rescale_factor is None
    assert config.lat_long_box is None and config.landfire_lat_long_box is None


def test_fuel_attributes_derive_from_the_fuel_table():
    tables = v2._fuel_attribute_tables()
    models = {m["number"]: m for m in simfire.fuel_models()}
    assert {"sav_1h", "sav_herb", "sav_woody", "heat_dead", "heat_live"} <= set(models[1])
    assert tables["sigma"][1] == pytest.approx(3500)  # FM1 is all 1-h grass
    assert tables["w_0"][145] == pytest.approx(models[145]["load_1h"])
    assert tables["delta"][102] == models[102]["depth_ft"]
    for nb in (0, 91, 98, 99):  # v2's non-burnable placeholders
        assert (tables["w_0"][nb], tables["sigma"][nb], tables["delta"][nb]) == (0, 1, 1)


# ---- seeds and layers ------------------------------------------------------------------------


def test_same_config_same_fire():
    a, b = sim_from(small()), sim_from(small())
    np.testing.assert_array_equal(a.run("90m")[0], b.run("90m")[0])


def test_seeds_round_trip_and_reproduce():
    sim = sim_from(small())
    seeds = sim.get_seeds()
    assert seeds == {"elevation": 827, "fuel": 1113, "spotting": 0}
    elevation = sim.get_attribute_data()["elevation"]
    assert sim.set_seeds({"elevation": 5})
    sim.reset()  # as in v2, seeds apply from the next reset
    changed = sim.get_attribute_data()["elevation"]
    assert not np.array_equal(changed, elevation)
    assert sim.get_seeds()["elevation"] == 5
    sim.set_seeds(seeds)
    sim.reset()
    np.testing.assert_array_equal(sim.get_attribute_data()["elevation"], elevation)

    with pytest.warns(V2CompatWarning, match="Valid keys"):
        assert sim.set_seeds({"wind_speed": 3}) is False


def test_spotting_seed():
    def burned(seed):
        d = small()
        d["wind"]["simple"]["speed"] = 40  # strong enough to loft embers on this grid
        sim = sim_from(d)
        sim.set_seeds({"spotting": seed})
        sim.reset()
        fire_map = sim.run("30m")[0].copy()
        assert sim.native.spot_fires > 0
        return fire_map

    np.testing.assert_array_equal(burned(1), burned(1))
    assert not np.array_equal(burned(1), burned(2))


def test_set_fire_initial_position():
    sim = sim_from(small())
    sim.set_fire_initial_position((40, 12))
    assert sim.fire_map[16, 16] == BurnStatus.BURNING  # applies at reset, as in v2
    sim.reset()
    assert sim.fire_map[12, 40] == BurnStatus.BURNING and sim.fire_map[16, 16] == 0


def test_layer_types():
    sim = sim_from(small())
    assert sim.get_layer_types() == {"elevation": "functional", "fuel": "functional"}
    with pytest.warns(V2CompatWarning):
        assert sim.set_layer_types({"wind": "functional"}) is False


def test_failed_layer_switch_leaves_the_config_unchanged(tmp_path):
    d = small()
    d["operational"]["longitude"] = -119.8  # v2's example box, in CONUS this time
    sim = FireSimulation(load(None, config_dict=d, cache_dir=tmp_path))
    before = copy.deepcopy(sim.config.yaml_data)
    with pytest.raises(ConfigError, match="not cached"):
        sim.set_layer_types({"fuel": "operational"})  # no data, no network
    assert sim.config.yaml_data == before
    assert sim.get_layer_types() == {"elevation": "functional", "fuel": "functional"}


# ---- output ----------------------------------------------------------------------------------


def test_save_gif(tmp_path):
    from PIL import Image

    sim = sim_from(small())
    with pytest.raises(ValueError, match="record"):
        sim.save_gif(tmp_path / "none.gif")
    sim.record = True
    sim.run("20m")
    sim.run("20m")
    out = sim.save_gif(tmp_path / "fire")  # a directory: v2's default file name
    assert out.parent == tmp_path / "fire" and out.suffix == ".gif"
    with Image.open(out) as im:
        assert im.n_frames == 2 and im.size == (64, 64)

    d = small(**{"simulation.record": True, "simulation.sf_home": str(tmp_path / "home")})
    sim = sim_from(d)
    sim.run("10m")
    out = sim.save_gif()
    assert out.parent == tmp_path / "home" / "gifs"
    with Image.open(out) as im:
        assert im.n_frames == 2  # the reset frame and one run


# ---- refusals --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"wind.function": "perlin"}, "wind.function: perlin"),
        ({"wind.function": "cfd"}, "wind.function: cfd"),
        ({"fire.diagonal_spread": False}, "diagonal_spread"),
        ({"simulation.save_data": True}, "save_data"),
        ({"simulation.draw_spread_graph": True}, "draw_spread_graph"),
        ({"terrain.topography.type": "historical"}, "historical"),
        ({"fire.fire_initial_position.type": "historical"}, "historical"),
    ],
)
def test_unsupported_keys_refuse_with_an_alternative(change, match):
    with pytest.raises(UnsupportedV2Feature, match=match) as err:
        load(None, config_dict=small(**change))
    assert err.value.alternative
    assert "Instead:" in str(err.value)
    assert isinstance(err.value, ConfigError) and isinstance(err.value, NotImplementedError)


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("operational_config.yml", "save_data"),  # then wind.function: perlin
        ("build_wind_config.yml", "wind.function: cfd"),
        ("historical_config.yml", "historical"),
    ],
)
def test_v2_example_configs_that_v3_cannot_run(name, match):
    with pytest.raises(UnsupportedV2Feature, match=match):
        load(CONFIGS / name)


def test_malformed_configs_are_errors():
    with pytest.raises(ConfigError, match="unknown v2 config key"):
        load(None, config_dict=small(**{"fire.ignition_delay": 3}))
    with pytest.raises(ConfigError, match="unknown v2 config key"):
        load(None, config_dict=dict(small(), extras={}))
    d = small()
    del d["wind"]
    with pytest.raises(ConfigError, match="missing wind"):
        load(None, config_dict=d)
    with pytest.raises(ConfigError, match="outside"):
        load(None, config_dict=small(**{"fire.fire_initial_position.static.position": "(64, 0)"}))
    with pytest.raises(ConfigError):
        load(CONFIGS / "does_not_exist.yml")
    with pytest.raises(UnsupportedV2Feature, match="cfd_precompute"):
        Config(FUNCTIONAL, cfd_precompute=True)


def test_unsupported_methods_raise_not_implemented():
    sim = sim_from(small())
    with pytest.raises(NotImplementedError, match="viewer"):
        sim.rendering = True
    sim.rendering = False
    assert sim.rendering is False
    with pytest.raises(NotImplementedError, match="arrival"):
        sim.save_spread_graph()


# ---- operational (LANDFIRE) without the network ---------------------------------------------


def operational_dict(**changes) -> dict:
    d = config_dict(CONFIGS / "operational_config.yml")
    d["wind"]["function"] = "simple"  # v2's operational example uses Perlin wind
    d["simulation"]["save_data"] = False  # and v2's data writer
    for key, value in changes.items():
        d["operational"][key] = value
    return d


def test_operational_builds_the_landfire_request_without_sending(tmp_path, monkeypatch):
    from simfire.data import landfire

    def no_fetch(*a, **kw):
        raise AssertionError("must not fetch without allow_network")

    monkeypatch.setattr(landfire, "fetch", no_fetch)
    with pytest.raises(ConfigError, match="allow_network=True") as err:
        load(None, config_dict=operational_dict(), cache_dir=tmp_path)
    assert "-118.266000" in str(err.value) and "LF2016_FBFM40" in str(err.value)


def test_operational_request_geometry(tmp_path):
    from simfire.data import landfire

    config = copy.copy(load(None, config_dict=small()))
    config.cache_dir = tmp_path
    config.operational = v2.OperationalConfig(None, 38.422, -118.266, 2000, 2000, 30, 2020)
    req = config.landfire_request()
    west, south, east, north = req.bbox
    assert (west, north) == (-118.266, 38.422)  # v2: top-left corner
    assert (north - south) * 111_320 == pytest.approx(2000)
    assert (east - west) * 111_320 * np.cos(np.radians(north)) == pytest.approx(2000)
    assert req.layers == landfire.prefire_layers(2021)  # newest version up to 2020
    assert req.cache_path == tmp_path / landfire.cache_key(req.bbox, req.layers) / "landfire.tif"
    assert not req.cached


def test_operational_refusals(tmp_path):
    with pytest.raises(UnsupportedV2Feature, match="operational.seed"):
        load(None, config_dict=operational_dict(seed=3), cache_dir=tmp_path)
    with pytest.raises(UnsupportedV2Feature, match="resolution"):
        load(None, config_dict=operational_dict(resolution=10), cache_dir=tmp_path)
    with pytest.raises(ConfigError, match="CONUS"):  # v2's mix_config has longitude +119.8
        d = config_dict(CONFIGS / "mix_config.yml")
        d["wind"]["function"] = "simple"
        load(None, config_dict=d, cache_dir=tmp_path)


def _cache_julian(config_dict_: dict, tmp_path: Path) -> None:
    """Put the Julian LANDFIRE fixture where the config's request would be cached."""
    probe = copy.copy(load(None, config_dict=small()))
    probe.cache_dir = tmp_path
    op = config_dict_["operational"]
    probe.operational = v2.OperationalConfig(
        None, op["latitude"], op["longitude"], op["height"], op["width"], 30, op["year"]
    )
    path = probe.landfire_request().cache_path
    path.parent.mkdir(parents=True)
    shutil.copy(JULIAN, path)


def test_operational_from_cache(tmp_path):
    from simfire.scenario import Scenario

    d = operational_dict(latitude=33.1, longitude=-116.6)
    fuel = Scenario.from_geotiff(JULIAN).landscape.fuel
    row, col = np.argwhere(fuel > 100)[len(np.argwhere(fuel > 100)) // 2]
    d["fire"]["fire_initial_position"]["static"]["position"] = [int(col), int(row)]
    _cache_julian(d, tmp_path)
    config = load(None, config_dict=d, cache_dir=tmp_path)
    assert config.landscape.shape == (40, 48)
    assert config.area.screen_size == (40, 48)  # operational data sets the grid, as in v2
    assert config.landscape.cell_size == 30.0
    assert config.area.pixel_scale == int(30 / 0.3048) == 98  # v2 truncated to whole feet
    box = config.landfire_lat_long_box
    assert config.lat_long_box is box
    (north, west), (south, east) = box.points
    assert (north, west) == (33.1, -116.6)  # v2: top-left corner first
    assert box.center == pytest.approx(((north + south) / 2, (west + east) / 2))
    assert box.bbox == config.landfire_request().bbox
    np.testing.assert_array_equal(box.fuel, config.landscape.fuel)
    np.testing.assert_array_equal(box.topography, config.landscape.elevation)  # meters
    sim = FireSimulation(config)
    assert sim.terrain.fuels.shape == sim.terrain.elevations.shape == (40, 48)
    np.testing.assert_allclose(sim.terrain.elevations, config.landscape.elevation / 0.3048)
    sim.run("30m")
    data = sim.get_attribute_data()
    assert data["elevation"].shape == (40, 48)
    assert data["elevation"].mean() == pytest.approx(config.landscape.elevation.mean() / 0.3048)

    # Mixed layers (v2's mix_config): functional topography over operational fuels.
    d["terrain"]["topography"]["type"] = "functional"
    mixed = load(None, config_dict=d, cache_dir=tmp_path)
    np.testing.assert_array_equal(mixed.landscape.fuel, config.landscape.fuel)
    elevation_ft = mixed.landscape.elevation / 0.3048
    assert elevation_ft.min() == pytest.approx(100, abs=1e-3)


def test_operational_fetch_is_opt_in(tmp_path, monkeypatch):
    from simfire.data import landfire

    calls = []

    def fake_fetch(bbox, *, layers, email=None, cache_dir=None, progress=None):
        calls.append((tuple(bbox), tuple(layers), cache_dir))
        return JULIAN

    monkeypatch.setattr(landfire, "fetch", fake_fetch)
    d = operational_dict()
    config = load(None, config_dict=d, cache_dir=tmp_path, allow_network=True)
    req = config.landfire_request()
    assert calls == [(req.bbox, req.layers, tmp_path)]
    assert config.landscape.shape == (40, 48)
