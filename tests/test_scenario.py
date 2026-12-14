from pathlib import Path

import numpy as np
import pytest
import rasterio  # the data extra is required; fail loudly, never skip
from simfire import Scenario

FIXTURE = Path(__file__).parent / "data" / "landfire_julian_48x40.tif"


def test_landfire_geotiff_loads_with_units():
    scn = Scenario.from_geotiff(FIXTURE, name="julian")
    land = scn.landscape
    assert land.shape == (40, 48)
    assert land.cell_size == 30.0
    assert land.fuel.dtype == np.uint8
    assert set(np.unique(land.fuel)) <= set(range(91, 205))
    assert 800 < land.elevation.mean() < 1600  # meters
    assert land.canopy_cover.min() >= 0 and land.canopy_cover.max() <= 1
    assert land.canopy_height.max() < 60  # meters, not decimeters
    # Crown fuels: LANDFIRE stores base height in m * 10 and bulk density in kg/m^3 * 100.
    cbh, cbd = land.canopy_base_height, land.canopy_bulk_density
    assert cbd.max() > 0 and cbd.max() < 0.5  # kg/m^3
    assert cbh.max() < 20  # meters
    forested = cbd > 0
    assert (cbh[forested] <= land.canopy_height[forested]).mean() > 0.9


def test_georeferencing_roundtrip():
    scn = Scenario.from_geotiff(FIXTURE)
    west, south, east, north = scn.bounds_lonlat()
    assert -116.7 < west < east < -116.5 and 33.0 < south < north < 33.15
    lon, lat = scn.cell_to_lonlat(10, 20)
    assert scn.lonlat_to_cell(lon, lat) == (10, 20)


def test_save_load_roundtrip(tmp_path):
    scn = Scenario.from_geotiff(FIXTURE, name="julian")
    loaded = Scenario.load(scn.save(tmp_path / "julian"))
    assert loaded.name == "julian"
    for attr in ("fuel", "elevation", "canopy_cover", "canopy_height"):
        np.testing.assert_array_equal(getattr(loaded.landscape, attr), getattr(scn.landscape, attr))
    assert loaded.lonlat_to_cell(*scn.cell_to_lonlat(5, 5)) == (5, 5)


def test_procedural_scenario_runs():
    scn = Scenario.procedural(64, 64, seed=9)
    sim = scn.simulation(wind_speed=5, wind_from=180)
    assert sim.ignite(32, 32)
    sim.advance(60)
    assert sim.burned_cells > 1


@pytest.mark.network
def test_landfire_fetch_live(tmp_path):
    scn = Scenario.from_landfire((-116.60, 33.06, -116.59, 33.07), cache_dir=tmp_path)
    assert scn.landscape.cell_size == 30
    assert scn.landscape.fuel.size > 0


def test_save_load_keeps_crown_fuels(tmp_path):
    scn = Scenario.procedural(48, 40, seed=3)
    land = scn.landscape
    assert land.canopy_bulk_density.max() > 0
    loaded = Scenario.load(scn.save(tmp_path / "s"))
    np.testing.assert_array_equal(loaded.landscape.canopy_base_height, land.canopy_base_height)
    np.testing.assert_array_equal(loaded.landscape.canopy_bulk_density, land.canopy_bulk_density)


def test_export_web_layout(tmp_path):
    import json

    scn = Scenario.procedural(50, 30, seed=2)
    path = scn.export_web(tmp_path, ignition=(10, 12))
    meta = json.loads(path.read_text())
    assert (meta["width"], meta["height"], meta["ignition"]) == (50, 30, [10, 12])
    raw = (tmp_path / f"{scn.name}.bin").read_bytes()
    n = 50 * 30
    fuel_bytes = -(-n // 4) * 4
    assert len(raw) == fuel_bytes + 5 * 4 * n
    np.testing.assert_array_equal(
        np.frombuffer(raw[:n], np.uint8).reshape(30, 50), scn.landscape.fuel
    )
    cbd = np.frombuffer(raw, "<f4", count=n, offset=fuel_bytes + 4 * 4 * n).reshape(30, 50)
    np.testing.assert_array_equal(cbd, scn.landscape.canopy_bulk_density)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["name"] for e in index] == [scn.name]


def test_geotiff_in_feet_is_rejected(tmp_path):
    # State Plane in US survey feet: cells would otherwise be read as meters (3.28x too big).
    with rasterio.open(FIXTURE) as src:
        profile = {**src.profile, "crs": "EPSG:2229"}
        data, descriptions = src.read(), src.descriptions
    feet = tmp_path / "feet.tif"
    with rasterio.open(feet, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = descriptions
    with pytest.raises(ValueError, match="meters"):
        Scenario.from_geotiff(feet)


def test_grid_convergence_is_checked(tmp_path):
    # LFPS output is Albers centred on the data: grid north within a few hundredths of a
    # degree of true north. The same grid in CONUS-wide EPSG:5070 near the Post fire is turned
    # about 13 degrees: wind is rotated, but slope aspects in the moisture model would be off
    # by as much, so it is refused.
    scn = Scenario.from_geotiff(FIXTURE)
    assert abs(scn.grid_convergence()) < 0.05
    assert Scenario.procedural(8, 8).grid_convergence() == 0.0

    from pyproj import Transformer
    from rasterio.transform import from_origin

    x, y = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(-118.8, 34.7)
    with rasterio.open(FIXTURE) as src:
        profile = {**src.profile, "crs": "EPSG:5070", "transform": from_origin(x, y, 30, 30)}
        data, descriptions = src.read(), src.descriptions
    conus = tmp_path / "conus.tif"
    with rasterio.open(conus, "w", **profile) as dst:
        dst.write(data)
        dst.descriptions = descriptions
    with pytest.raises(ValueError, match="from true north"):
        Scenario.from_geotiff(conus)

    # A saved scenario with the same georeferencing is refused on load too.
    scn.crs = rasterio.crs.CRS.from_epsg(5070).to_wkt()
    scn.transform = tuple(from_origin(x, y, 30, 30))[:6]
    assert 10 < abs(scn.grid_convergence()) < 16
    with pytest.raises(ValueError, match="from true north"):
        Scenario.load(scn.save(tmp_path / "conus"))


def _rotated(theta_deg: float, n: int = 60, lon0: float = -119.9, lat0: float = 47.9):
    """A flat grass grid whose grid north points ``theta_deg`` clockwise of true north, by
    construction: a transverse Mercator CRS centred on the grid (true north is the CRS's
    +y at its centre) and an affine transform rotated by ``theta_deg``."""
    from simfire import Landscape

    crs = f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
    s, t = 30.0, np.radians(theta_deg)
    # One row up (-row) moves s along bearing theta, one column right along theta + 90.
    a, b, d, e = s * np.cos(t), -s * np.sin(t), -s * np.sin(t), -s * np.cos(t)
    # Put the grid centre at the CRS origin.
    c, f = -(a + b) * n / 2, -(d + e) * n / 2
    land = Landscape(np.full((n, n), 102, np.uint8), np.zeros((n, n), np.float32), s)
    return Scenario(land, "rotated", rasterio.crs.CRS.from_proj4(crs).to_wkt(), (a, b, c, d, e, f))


@pytest.mark.parametrize("theta", [3.0, -2.0, 30.0])
def test_grid_rotation_sign(theta):
    scn = _rotated(theta)
    # True north lies theta counterclockwise of grid north, so a true bearing is theta less
    # measured from grid north.
    assert scn.grid_rotation() == pytest.approx(-theta, abs=1e-3)
    assert scn.grid_convergence() == pytest.approx(-theta, abs=0.05)
    assert scn.grid_wind_from(90.0) == pytest.approx((90.0 - theta) % 360)
    assert scn.grid_wind_from(theta / 2) == pytest.approx((-theta / 2) % 360)
    assert Scenario.procedural(8, 8).grid_wind_from(370.0) == pytest.approx(10.0)


def test_rotated_grid_within_bound_loads(tmp_path):
    from simfire.scenario import MAX_GRID_CONVERGENCE_DEG

    scn = Scenario.load(_rotated(3.0).save(tmp_path / "rot3"))
    assert scn.grid_rotation() == pytest.approx(-3.0, abs=1e-3)
    assert MAX_GRID_CONVERGENCE_DEG < 10  # EPSG:5070 in the West stays refused (above)
    with pytest.raises(ValueError, match="from true north"):
        Scenario.load(_rotated(MAX_GRID_CONVERGENCE_DEG + 1).save(tmp_path / "rot-big"))


def test_rotated_wind_spreads_fire_along_true_bearing():
    """A true-west wind on a grid turned 30° pushes the fire true east, checked in lon/lat,
    independent of the sign convention."""
    import datetime as dt

    from simfire import Moisture
    from simfire.data import weather

    scn = _rotated(30.0, n=120)
    t0 = dt.datetime(2025, 7, 1, tzinfo=dt.UTC)
    hours = 4
    wx = weather.HourlyWeather(
        [t0 + dt.timedelta(hours=i) for i in range(hours)],
        *(np.full(hours, v, np.float64) for v in (30.0, 15.0, 8.0, 270.0, 0.0, 0.0)),
        source={},
    )
    bearings = {}
    for name, rotation in (("rotated", scn.grid_rotation()), ("unrotated", 0.0)):
        sim = scn.simulation(moisture=Moisture.dry(), spotting=False, crown_fire=False)
        weather.apply(sim, wx, t0, moisture=Moisture.dry(), grid_rotation=rotation)
        assert sim.ignite(30, 60)
        sim.advance(30)
        rows, cols = np.nonzero(sim.arrival <= sim.time)
        lon0, lat0 = scn.cell_to_lonlat(30, 60)
        lon1, lat1 = scn.cell_to_lonlat(float(cols.mean()), float(rows.mean()))
        dx = (lon1 - lon0) * np.cos(np.radians(lat0))
        bearings[name] = float(np.degrees(np.arctan2(dx, lat1 - lat0)))
    assert bearings["rotated"] == pytest.approx(90.0, abs=3.0)
    assert bearings["unrotated"] == pytest.approx(120.0, abs=3.0)  # turned by the grid


def test_export_web_refuses_unsafe_names(tmp_path):
    scn = Scenario.procedural(8, 8)
    scn.name = "../evil"
    with pytest.raises(ValueError, match="path-safe"):
        scn.export_web(tmp_path / "web")
    assert not (tmp_path / "web" / "index.json").exists()
    assert not list(tmp_path.rglob("*.bin"))


def test_viewer_url_encodes_scenario_names():
    # Scenario names reach fetch() URLs from index.json and the page's URL hash.
    import re

    app = (Path(__file__).parents[1] / "web" / "app.js").read_text()
    # Bundle files (local exports and the gallery) are fetched as `${source.dir}/<file>`.
    interpolated = re.findall(r"`(?:scenarios|gallery|\$\{source\.dir\})/\$\{([^}]*)\}", app)
    assert interpolated, "app.js no longer fetches <dir>/<name>: update this test"
    assert all(expr.startswith("encodeURIComponent(") for expr in interpolated), interpolated
