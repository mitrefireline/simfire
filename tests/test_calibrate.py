import numpy as np
import pytest
from simfire import Landscape, Moisture, Simulation, calibrate


def test_start_is_the_untuned_model():
    """START must be what ReplayConfig's defaults run: the engine's ember rate, observed
    weather. If the engine default changes, ENGINE_EMBER_RATE has to follow."""
    from simfire.replay import ReplayConfig

    land = Landscape(np.full((80, 80), 145, np.uint8), np.zeros((80, 80), np.float32), 30.0)

    def embers(**kw):
        sim = Simulation(land, wind_speed=12, moisture=Moisture.very_dry(), seed=3, **kw)
        sim.ignite(10, 40)
        sim.advance(60)
        return sim.embers_launched

    assert embers() > 0
    assert embers() == embers(ember_rate=calibrate.ENGINE_EMBER_RATE)
    cfg = ReplayConfig()
    assert cfg.wind_factor == calibrate.START["wind_factor"]
    assert cfg.rh_offset == calibrate.START["rh_offset"]
    for name, values in calibrate.GRID.items():
        assert calibrate.START[name] in values  # the untuned model is a candidate


def test_coordinate_search_is_deterministic_and_keeps_ties():
    calls = []

    def evaluate(k):
        calls.append(dict(k))
        # Best at a=2, b=0.5; c doesn't matter (every value ties).
        return {calibrate.OBJECTIVE: -((k["a"] - 2) ** 2) - (k["b"] - 0.5) ** 2}

    grid = {"a": (0.0, 1.0, 2.0, 3.0), "b": (0.0, 0.5, 1.0), "c": (5.0, 6.0, 7.0)}
    best, trace = calibrate.coordinate_search(evaluate, {"a": 1.0, "b": 1.0, "c": 6.0}, grid, 3)
    assert best == {"a": 2.0, "b": 0.5, "c": 6.0}  # c keeps its start value on ties
    assert trace[0]["pass"] == 0 and trace[-1]["pass"] == 2  # pass 2 changed nothing
    again, trace2 = calibrate.coordinate_search(evaluate, {"a": 1.0, "b": 1.0, "c": 6.0}, grid, 3)
    assert again == best and trace2 == trace


def _obs(hours, dice, sim_ha, obs_ha, edge=False):
    return {"hours": hours, "dice": dice, "sim_ha": sim_ha, "obs_ha": obs_ha, "sim_at_edge": edge}


def test_fire_and_set_scores():
    runs = [
        {"observations": [_obs(5, 0.2, 50, 100), _obs(20, 0.6, 300, 200)]},
        {"observations": [_obs(5, 0.4, 150, 100), _obs(20, 0.8, 500, 200, edge=True)]},
    ]
    s = calibrate.fire_score(runs)
    assert s["dice"] == pytest.approx([0.3, 0.7])
    assert s["dice_median"] == pytest.approx(0.5) and s["dice_last"] == pytest.approx(0.7)
    assert s["area_ratio"] == pytest.approx([1.0, 2.0])
    assert s["growth_perimeters"] == 2 and s["growth_dice"] == pytest.approx(0.5)
    assert s["edge_runs"] == 1 and s["runs"] == 2
    other = {**s, "dice_median": 0.1, "growth_dice": 0.3, "area_ratio_last": 0.5}
    agg = calibrate.set_score({"a": s, "b": other})
    assert agg["dice_mean"] == pytest.approx(0.3)
    assert agg["growth_dice_mean"] == pytest.approx(0.4)
    assert agg["area_ratio_geomean"] == pytest.approx(1.0)


def test_growth_phase_ends_when_the_fire_is_nearly_full_size():
    assert calibrate.growth_phase([365, 1310, 1121, 1313, 1314]) == 2  # 1310 >= 0.9 * 1314
    assert calibrate.growth_phase([100, 200, 300]) == 3
    assert calibrate.growth_phase([3909, 3957, 4000]) == 1


def test_refuses_a_fit_set_that_shares_held_out_fires():
    with pytest.raises(SystemExit):
        calibrate.main(["--fit", "holdout", "--holdout", "holdout"])
