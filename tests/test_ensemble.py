"""Burn-probability ensembles (N16): deterministic from (scenario, seed, N),
probabilities in [0, 1], percentiles consistent with them, and N = 1 without perturbation is
exactly a single run."""

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio  # the data extra is required; fail loudly, never skip
from simfire import Moisture, Scenario, cli, mph
from simfire.ensemble import Perturbation, draw_members, run_ensemble, write_ensemble

JULIAN = Path(__file__).parent / "data" / "landfire_julian_48x40.tif"
IGNITION = (24, 20)
INPUTS = {"wind_speed": mph(15), "wind_from": 45.0, "moisture": Moisture.dry()}


@pytest.fixture(scope="module")
def julian():
    return Scenario.from_geotiff(JULIAN, name="julian")


@pytest.fixture(scope="module")
def result(julian):
    return run_ensemble(julian, IGNITION, n=12, minutes=120, seed=3, **INPUTS)


def test_single_unperturbed_member_is_a_single_run(julian):
    ens = run_ensemble(
        julian, IGNITION, n=1, minutes=120, seed=7, perturbation=Perturbation.none(), **INPUTS
    )
    sim = julian.simulation(seed=7, **INPUTS)
    assert sim.ignite(*IGNITION)
    sim.advance(120)
    # Bit for bit, including inf where unburned.
    np.testing.assert_array_equal(ens.arrival[0], sim.arrival)
    assert ens.arrival[0].tobytes() == sim.arrival.tobytes()
    np.testing.assert_array_equal(ens.burn_probability, (sim.burn_state > 0).astype(np.float32))
    np.testing.assert_array_equal(ens.arrival_percentile(50), sim.arrival)


def test_rerun_is_identical(julian, result, tmp_path):
    again = run_ensemble(julian, IGNITION, n=12, minutes=120, seed=3, **INPUTS)
    assert again.members == result.members
    assert again.arrival.tobytes() == result.arrival.tobytes()
    a = write_ensemble(result, julian, tmp_path / "a", perimeter_interval=30)
    b = write_ensemble(again, julian, tmp_path / "b", perimeter_interval=30)
    assert a == b
    for name in ("arrival_p50.geojson", "arrival_p90.geojson", "ensemble.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    for name in a["rasters"]:
        with (
            rasterio.open(tmp_path / "a" / f"{name}.tif") as x,
            rasterio.open(tmp_path / "b" / f"{name}.tif") as y,
        ):
            assert x.read().tobytes() == y.read().tobytes()


def test_members_differ_and_extend(result):
    speeds = {m.wind_speed for m in result.members}
    assert len(speeds) == result.n  # every member drew its own inputs
    assert [m.seed for m in result.members] == list(range(3, 15))
    assert len({result.arrival[k].tobytes() for k in range(result.n)}) > 1
    # A larger ensemble with the same seed extends a smaller one.
    more = draw_members(20, seed=3, wind_speed=mph(15), wind_from=45, perturbation=Perturbation())
    assert more[:12] == result.members
    # Turning one term off leaves the other draws alone.
    no_wind = draw_members(
        12, seed=3, wind_speed=mph(15), wind_from=45, perturbation=Perturbation(wind_from_sd=0)
    )
    assert [m.wind_speed for m in no_wind] == [m.wind_speed for m in result.members]
    assert {m.wind_from for m in no_wind} == {45.0}


def test_draws_follow_the_stated_distributions():
    members = draw_members(
        4000, seed=0, wind_speed=10.0, wind_from=350.0, perturbation=Perturbation()
    )
    log_speed = np.log([m.wind_speed / 10.0 for m in members])
    turn = (np.array([m.wind_from for m in members]) - 350.0 + 180) % 360 - 180
    log_moist = np.log([m.moisture_factor for m in members])
    assert abs(log_speed.mean()) < 0.02 and log_speed.std() == pytest.approx(0.2, rel=0.05)
    assert abs(turn.mean()) < 1.0 and turn.std() == pytest.approx(15.0, rel=0.05)
    assert abs(log_moist.mean()) < 0.02 and log_moist.std() == pytest.approx(0.15, rel=0.05)


def test_probability_and_percentiles(result):
    prob = result.burn_probability
    assert prob.dtype == np.float32
    assert prob.min() >= 0 and prob.max() <= 1
    assert prob[IGNITION[1], IGNITION[0]] == 1  # every member burns its ignition cell
    assert 0 < prob.mean() < 1 and ((prob > 0) & (prob < 1)).any()
    burned = np.isfinite(result.arrival).sum(axis=0)
    p10, p50, p90 = (result.arrival_percentile(q) for q in (10, 50, 90))
    # A percentile exists exactly where at least that share of members burned.
    for q, p in ((10, p10), (50, p50), (90, p90)):
        np.testing.assert_array_equal(np.isfinite(p), burned >= np.ceil(q / 100 * result.n))
    both = np.isfinite(p90)
    assert (p10[both] <= p50[both]).all() and (p50[both] <= p90[both]).all()
    # Each value is one member's arrival time (no interpolation), within the run.
    finite = np.isfinite(p50)
    assert p50[finite].max() <= result.minutes
    assert np.isin(p50[finite], result.arrival[:, finite]).all()


def test_percentiles_match_numpy_inverted_cdf(result):
    # One sort for all percentiles gives exactly numpy's inverted-CDF quantiles.
    qs = (1, 8.3, 10, 25, 50, 75, 90, 99, 100)
    got = result.arrival_percentiles(qs)
    for q in qs:
        want = np.quantile(result.arrival, q / 100, axis=0, method="inverted_cdf")
        np.testing.assert_array_equal(got[q], want.astype(np.float32))
        assert got[q].dtype == np.float32
    with pytest.raises(ValueError, match="percentile"):
        result.arrival_percentiles([50, 0])


def test_written_outputs(julian, result, tmp_path):
    m = write_ensemble(result, julian, tmp_path, perimeter_interval=60)
    assert set(m["rasters"]) == {"burn_probability", "arrival_p10", "arrival_p50", "arrival_p90"}
    assert m["caveat"] == "uncalibrated spread of inputs, not a forecast"
    assert json.loads((tmp_path / "ensemble.json").read_text()) == m
    with rasterio.open(tmp_path / "burn_probability.tif") as ds:
        assert ds.nodata is None
        assert tuple(ds.transform)[:6] == pytest.approx(julian.transform)
        np.testing.assert_array_equal(ds.read(1), result.burn_probability)
    with rasterio.open(tmp_path / "arrival_p50.tif") as ds:
        band = ds.read(1, masked=True)
    p50 = result.arrival_percentile(50)
    np.testing.assert_array_equal(band.mask, ~np.isfinite(p50))
    np.testing.assert_array_equal(band.data[~band.mask], p50[np.isfinite(p50)])
    for q, level in ((50, 0.5), (90, 0.9)):
        fc = json.loads((tmp_path / f"arrival_p{q}.geojson").read_text())
        last = fc["features"][-1]["properties"]
        assert last["percentile"] == q and last["time_min"] == 120
        # The final percentile perimeter is the burn-probability contour at that level.
        assert last["cells"] == int((result.burn_probability >= level - 1e-6).sum())
    assert (tmp_path / "burn_probability.png").exists()


def test_procedural_ensemble_has_no_perimeters(tmp_path):
    scn = Scenario.procedural(40, 30, seed=2)
    ens = run_ensemble(scn, (20, 15), n=3, minutes=60, wind_speed=5.0, wind_from=270)
    m = write_ensemble(ens, scn, tmp_path, png=False)
    assert m["perimeters"] is None and "no CRS" in m["notes"][0]
    assert not list(tmp_path.glob("*.geojson")) and m["preview"] is None


def test_bad_ignition_and_sizes(julian):
    with pytest.raises(ValueError, match="at least 1"):
        run_ensemble(julian, IGNITION, n=0, minutes=10)
    with pytest.raises(ValueError, match=">= 0"):
        Perturbation(wind_from_sd=-1)
    unburnable = np.argwhere(julian.simulation().rate_of_spread == 0)[0]
    with pytest.raises(ValueError, match="cannot burn"):
        run_ensemble(julian, (int(unburnable[1]), int(unburnable[0])), n=1, minutes=10)


def test_cli_ensemble(julian, tmp_path, capsys):
    scn_dir = julian.save(tmp_path / "julian")
    argv = ["run", "--scenario", str(scn_dir), "--ignite", "24,20", "--hours", "1"]
    argv += ["--wind-mph", "15", "--wind-from", "45", "--seed", "3", "--ensemble", "4"]
    assert cli.main([*argv, "--out-dir", str(tmp_path / "a"), "--perimeter-interval", "30"]) == 0
    out = capsys.readouterr().out
    assert "4 members" in out and "ensemble outputs ->" in out
    m = json.loads((tmp_path / "a" / "ensemble.json").read_text())
    assert m["members"] == 4 and m["seed"] == 3
    assert m["perimeters"]["p50"]["times_min"] == [30.0, 60.0]
    # The CLI's members are the Python API's.
    api = run_ensemble(
        julian,
        IGNITION,
        n=4,
        minutes=60,
        seed=3,
        wind_speed=mph(15),
        wind_from=45,
        moisture=Moisture.dry(),
    )
    with rasterio.open(tmp_path / "a" / "burn_probability.tif") as ds:
        np.testing.assert_array_equal(ds.read(1), api.burn_probability)


@pytest.mark.parametrize(
    "argv, message",
    [
        (["run", "--ensemble", "3"], "--ensemble needs --out-dir"),
        (["run", "--ensemble", "0", "--out-dir", "x"], "must be at least 1"),
        (["run", "--wind-from-sd", "5"], "--wind-from-sd would be ignored"),
        (["run", "--ensemble", "2", "--out-dir", "x", "--out", "f.gif"], "--out would be"),
        (["run", "--ensemble", "2", "--out-dir", "x", "--moisture-sigma", "-1"], "zero or more"),
    ],
)
def test_cli_ensemble_usage_errors(argv, message, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    assert message in capsys.readouterr().err
