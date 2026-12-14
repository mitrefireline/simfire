"""GIS outputs (N15): GeoTIFFs round-trip the in-memory simulation exactly, and the
GeoJSON perimeters enclose the burned area."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio  # the data extra is required; fail loudly, never skip
from pyproj import CRS, Geod
from simfire import Moisture, Scenario, cli, mph, outputs

DATA = Path(__file__).parent / "data"
JULIAN = DATA / "landfire_julian_48x40.tif"
POST = DATA / "replay_post_2024" / "landfire.tif"


def burn(scn: Scenario, cell: tuple[int, int], minutes: float, **kw):
    sim = scn.simulation(wind_speed=mph(15), wind_from=45, moisture=Moisture.dry(), seed=1, **kw)
    assert sim.ignite(*cell)
    sim.advance(minutes)
    return sim


@pytest.fixture(scope="module")
def julian():
    scn = Scenario.from_geotiff(JULIAN, name="julian")
    return scn, burn(scn, (24, 20), 120)


def test_rasters_round_trip(julian, tmp_path):
    scn, sim = julian
    manifest = outputs.write_outputs(sim, scn, tmp_path, perimeter_interval=30)
    burned = sim.burn_state > 0
    assert 0 < burned.sum() < burned.size  # some burned, some not: both cases are checked
    assert set(manifest["rasters"]) == {layer.name for layer in outputs.LAYERS}
    assert json.loads((tmp_path / "outputs.json").read_text()) == manifest
    for layer in outputs.LAYERS:
        with rasterio.open(tmp_path / f"{layer.name}.tif") as ds:
            assert CRS.from_wkt(ds.crs.to_wkt()) == CRS.from_wkt(scn.crs)
            assert tuple(ds.transform)[:6] == pytest.approx(scn.transform, abs=1e-9)
            assert (ds.height, ds.width) == scn.landscape.shape
            assert ds.nodata == layer.nodata
            assert ds.tags(1)["units"] == layer.units
            band = ds.read(1, masked=True)
        expected = np.asarray(getattr(sim, layer.attr))
        np.testing.assert_array_equal(band.mask, ~burned, err_msg=layer.name)
        np.testing.assert_array_equal(band.data[burned], expected[burned], err_msg=layer.name)
    with rasterio.open(tmp_path / "arrival_time.tif") as ds:
        arrival = ds.read(1, masked=True)
    assert arrival.max() <= sim.time
    np.testing.assert_array_equal(np.isinf(sim.arrival), arrival.mask)


def ring_area_m2(geod: Geod, ring) -> float:
    lons, lats = zip(*ring, strict=True)
    area, _ = geod.polygon_area_perimeter(lons, lats)
    return abs(area)


def ring_length_m(geod: Geod, ring) -> float:
    lons, lats = zip(*ring, strict=True)
    return geod.line_length(lons, lats)


def test_perimeters_match_burned_area(tmp_path):
    """Each perimeter's geodesic area matches its burned cells within one cell width of its
    edge (in practice far closer: LANDFIRE's Albers grid is equal-area)."""
    scn = Scenario.from_geotiff(POST, name="post")
    sim = burn(scn, (160, 330), 6 * 60)
    manifest = outputs.write_outputs(sim, scn, tmp_path, perimeter_interval=60)
    assert manifest["perimeters"]["times_min"] == [60.0, 120.0, 180.0, 240.0, 300.0, 360.0]
    fc = json.loads((tmp_path / "perimeters.geojson").read_text())
    features = fc["features"]
    assert [f["properties"]["time_min"] for f in features] == [60, 120, 180, 240, 300, 360]
    geod = Geod(ellps="WGS84")
    cell = scn.landscape.cell_size
    previous = 0
    for f in features:
        props, geom = f["properties"], f["geometry"]
        assert geom["type"] == "MultiPolygon"
        assert props["cells"] == int((sim.arrival <= props["time_min"]).sum())
        assert props["cells"] >= previous  # burned area only grows
        previous = props["cells"]
        area = sum(
            ring_area_m2(geod, poly[0]) - sum(ring_area_m2(geod, hole) for hole in poly[1:])
            for poly in geom["coordinates"]
        )
        edge = sum(ring_length_m(geod, ring) for poly in geom["coordinates"] for ring in poly)
        burned_m2 = props["area_ha"] * 1e4
        assert burned_m2 == pytest.approx(props["cells"] * cell**2)
        assert abs(area - burned_m2) <= edge * cell, props
        assert abs(area - burned_m2) <= 0.01 * burned_m2, props
    assert features[-1]["properties"]["area_ha"] == pytest.approx(sim.burned_area_ha)
    assert features[-1]["properties"]["cells"] > 1000


def test_perimeter_coordinates_are_lon_lat(julian, tmp_path):
    scn, sim = julian
    outputs.write_outputs(sim, scn, tmp_path)
    fc = json.loads((tmp_path / "perimeters.geojson").read_text())
    (final,) = fc["features"]
    assert final["properties"]["time_min"] == sim.time
    lons = [x for poly in final["geometry"]["coordinates"] for r in poly for x, _ in r]
    lats = [y for poly in final["geometry"]["coordinates"] for r in poly for _, y in r]
    west, south, east, north = scn.bounds_lonlat()
    assert west <= min(lons) < max(lons) <= east
    assert south <= min(lats) < max(lats) <= north
    lon, lat = scn.cell_to_lonlat(24, 20)  # the ignition cell is inside the outline
    assert min(lons) < lon < max(lons) and min(lats) < lat < max(lats)


def test_procedural_rasters_have_no_crs_and_no_perimeters(tmp_path):
    scn = Scenario.procedural(40, 30, seed=2)
    sim = burn(scn, (20, 15), 60)
    manifest = outputs.write_outputs(sim, scn, tmp_path, perimeter_interval=30)
    assert manifest["georeferenced"] is False and manifest["perimeters"] is None
    assert "no CRS" in manifest["notes"][0]
    assert not (tmp_path / "perimeters.geojson").exists()
    with rasterio.open(tmp_path / "arrival_time.tif") as ds:
        assert ds.crs is None
        assert ds.transform.a == scn.landscape.cell_size
        np.testing.assert_array_equal(ds.read(1, masked=True).mask, sim.burn_state == 0)


def test_layer_selection_and_checks(julian, tmp_path):
    scn, sim = julian
    manifest = outputs.write_outputs(sim, scn, tmp_path, layers=["flame_length"])
    assert list(manifest["rasters"]) == ["flame_length"]
    assert not (tmp_path / "arrival_time.tif").exists()
    with pytest.raises(ValueError, match="unknown layers"):
        outputs.write_outputs(sim, scn, tmp_path, layers=["nope"])
    with pytest.raises(ValueError, match="not the scenario"):
        outputs.write_outputs(sim, Scenario.procedural(10, 10), tmp_path)
    assert outputs.perimeter_times(90, 30) == [30, 60, 90]
    assert outputs.perimeter_times(100, 30) == [30, 60, 90, 100]
    assert outputs.perimeter_times(90, None) == [90]


def test_cli_run_writes_outputs(tmp_path, capsys):
    scn_dir = Scenario.from_geotiff(JULIAN, name="julian").save(tmp_path / "julian")
    out_dir = tmp_path / "gis"
    argv = ["run", "--scenario", str(scn_dir), "--ignite", "24,20", "--hours", "1"]
    argv += ["--out", str(tmp_path / "fire.png"), "--out-dir", str(out_dir)]
    assert cli.main([*argv, "--perimeter-interval", "20"]) == 0
    assert (tmp_path / "fire.png").exists()
    manifest = json.loads((out_dir / "outputs.json").read_text())
    assert manifest["perimeters"]["times_min"] == [20.0, 40.0, 60.0]
    assert "GIS outputs ->" in capsys.readouterr().out
    for layer in outputs.LAYERS:
        assert (out_dir / f"{layer.name}.tif").exists()


@pytest.mark.parametrize(
    "argv, message",
    [
        (["run", "--perimeter-interval", "30"], "--perimeter-interval would be ignored"),
        (["run", "--out-dir", "x", "--perimeter-interval", "0"], "must be positive"),
    ],
)
def test_cli_output_usage_errors(argv, message, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    assert message in capsys.readouterr().err
