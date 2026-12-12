"""simfire ensemble-fit (N25): run cache keys and the choice, without running replays."""

import dataclasses

import pytest
from simfire import ensemble_fit as ef
from simfire.ensemble import WindSpread
from simfire.refit import git_state


def test_cache_key_changes_with_every_setting(tmp_path):
    runs = ef.Runs("fit", None, tmp_path)
    base = ef.member_fields(WindSpread(30.0, 0.2), 3)
    variants = {
        "plain": ("kartar-2026", "era5", None),
        "member": ("kartar-2026", "era5", base),
        "fire": ("lake-2024", "era5", base),
        "weather": ("kartar-2026", "hrrr", base),
        "index": ("kartar-2026", "era5", ef.member_fields(WindSpread(30.0, 0.2), 4)),
        "dir": ("kartar-2026", "era5", ef.member_fields(WindSpread(45.0, 0.2), 3)),
        "speed": ("kartar-2026", "era5", ef.member_fields(WindSpread(30.0, 0.35), 3)),
        "corr": ("kartar-2026", "era5", ef.member_fields(WindSpread(30.0, 0.2, 6.0), 3)),
    }
    paths = {name: runs._path(*v) for name, v in variants.items()}
    assert len(set(paths.values())) == len(paths)
    assert all(p.parent == tmp_path and p.suffix == ".npz" for p in paths.values())
    # The same settings give the same file; the member's ember seed is its index.
    assert runs._path("kartar-2026", "era5", dict(base)) == paths["member"]
    _, cfg = ef.run_config("fit", "kartar-2026", "era5", base)
    assert cfg.seed == 3 and cfg.score_until == "held" and cfg.weather_model == "era5"
    assert dataclasses.asdict(cfg.wind_member) == base
    _, plain = ef.run_config("fit", "kartar-2026", "hrrr", None)
    assert plain.seed == 0 and plain.wind_member is None and plain.weather_model == "hrrr"


def _grid(skills: dict[str, dict[str, float]]) -> dict:
    return {
        name: {"weather": name.split()[0], "fires": {f: {"brier_skill": v} for f, v in s.items()}}
        for name, s in skills.items()
    }


def test_choose_and_leave_one_out_on_a_tiny_grid():
    # Means over a, b, c (exact in binary): A 0.25, B 0.25 (a tie: the earlier wins), C 1/3.
    grid = _grid(
        {
            "era5 A": {"a": 0.25, "b": 0.25, "c": 0.25},
            "era5 B": {"a": 0.75, "b": 0.0, "c": 0.0},
            "hrrr C": {"a": 0.0, "b": 0.5, "c": 0.5},
        }
    )
    fires = ["a", "b", "c"]
    assert ef.choose(grid, fires) == "hrrr C"
    assert ef.choose(grid, fires, ["era5 A", "era5 B"]) == "era5 A"  # tie -> earlier
    assert ef.choose(grid, fires, ["era5 B", "era5 A"]) == "era5 B"  # order decides ties
    lofo = ef.leave_one_out(grid, fires)
    # Without a: A 0.25, B 0, C 0.5 -> C; ERA5 only -> A.
    assert lofo["a"]["chosen"] == "hrrr C" and lofo["a"]["chosen_era5"] == "era5 A"
    assert lofo["a"]["score"] == {"brier_skill": 0.0}  # a is scored with C, chosen without it
    assert lofo["a"]["score_era5"] == {"brier_skill": 0.25}
    # Without b (or c): A 0.25, B 0.375, C 0.25 -> B, in both.
    for left in ("b", "c"):
        assert lofo[left]["chosen"] == lofo[left]["chosen_era5"] == "era5 B"
        assert lofo[left]["score"] == {"brier_skill": 0.0}
    with pytest.raises(ValueError):
        ef.choose(grid, fires, [])


def test_spreads_are_in_tie_break_order():
    s = ef.spreads()
    assert s[0] == (0.0, 0.0) and s == sorted(s)
    assert len(s) == len(ef.DIR_SDS) * len(ef.SPEED_SIGMAS)


def test_git_state_names_a_commit_or_nothing():
    g = git_state()
    assert g is None or (len(g["sha"]) == 40 and isinstance(g["dirty"], bool))


def test_fire_score_on_a_tiny_case():
    # Four domain cells; the observed fire burned the first two. The plain ERA5 run burned
    # cells 1 and 2 (half right), the plain HRRR run all four; of 4 members, all burned
    # cell 0, 2 burned cell 1 and 1 burned cell 2.
    import numpy as np

    f = ef.Fire.__new__(ef.Fire)
    f.key, f.shape, f.held = "tiny", (1, 4), [False]
    f.observed = [np.array([[1, 1, 0, 0]], bool)]
    f.domain = np.ones((1, 4), bool)
    f.det = {"era5": [np.array([[0, 1, 1, 0]], bool)], "hrrr": [np.ones((1, 4), bool)]}
    counts = [np.array([[4, 2, 1, 0]], np.uint16)]
    s = f.score(counts, 4, "hrrr")
    # Ensemble: (0 + 0.25 + 0.0625 + 0) / 4; ERA5 and HRRR both get 2 of 4 cells wrong.
    assert s["brier"] == pytest.approx(0.078125)
    assert s["brier_det"] == pytest.approx(0.5) and s["brier_own"] == pytest.approx(0.5)
    assert s["brier_skill"] == pytest.approx(1 - 0.078125 / 0.5)
    assert s["brier_skill_own"] == pytest.approx(1 - 0.078125 / 0.5)
    assert s["dice_det_median"] == pytest.approx(0.5)  # ERA5: 1 hit; 2 + 2 cells
    assert s["dice_own_median"] == pytest.approx(4 / 6)  # HRRR: 2 hits; 4 + 2 cells
    assert s["dice_p50_median"] == pytest.approx(1.0)  # p >= 0.5: cells 0 and 1
