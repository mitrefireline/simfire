"""Wind-uncertainty ensembles of a replay (N25): seeded member draws, the default left
exactly as it was, a deterministic ensemble whose scores follow from its probabilities, and
the CLI's option checks."""

import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pytest
import rasterio  # the data extra is required; fail loudly, never skip
from simfire import cli, ensemble, probscore, replay
from simfire.data import weather
from simfire.replay import WindMember

POST = Path(__file__).parent / "data" / "replay_post_2024"


def test_constant_member_is_one_draw_per_term_and_seeded():
    m = WindMember(dir_sd=30.0, speed_sigma=0.2, seed=7, index=3)
    off, fac = m.series(50)
    assert np.all(off == off[0]) and np.all(fac == fac[0])
    assert off[0] != 0 and fac[0] > 0 and fac[0] != 1
    again = WindMember(dir_sd=30.0, speed_sigma=0.2, seed=7, index=3).series(50)
    assert np.array_equal(again[0], off) and np.array_equal(again[1], fac)
    # Other members and seeds draw differently.
    assert WindMember(30.0, 0.2, seed=7, index=4).series(1)[0][0] != off[0]
    assert WindMember(30.0, 0.2, seed=8, index=3).series(1)[0][0] != off[0]
    # Direction and speed draw from separate streams: turning one off leaves the other.
    assert np.array_equal(WindMember(30.0, 0.0, seed=7, index=3).series(50)[0], off)
    assert np.array_equal(WindMember(0.0, 0.2, seed=7, index=3).series(50)[1], fac)
    # Scaling the sd scales the offset; a zero spread is no perturbation at all.
    assert WindMember(60.0, 0.2, seed=7, index=3).series(5)[0] == pytest.approx(2 * off[:5])
    zero_off, zero_fac = WindMember(seed=7, index=3).series(5)
    assert np.all(zero_off == 0) and np.all(zero_fac == 1)
    # The series doesn't depend on how many hours were asked for.
    assert WindMember(30.0, 0.2, seed=7, index=3).series(1)[0][0] == off[0]


def test_ar1_member_is_stationary_with_the_set_correlation():
    m = WindMember(dir_sd=1.0, speed_sigma=0.0, corr_hours=6.0, seed=1, index=0)
    x, fac = m.series(40_000)
    assert np.all(fac == 1)
    rho = np.exp(-1 / 6)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(rho, abs=0.02)
    assert x.std() == pytest.approx(1.0, abs=0.06) and abs(x.mean()) < 0.1
    # It starts from the constant member's draw.
    assert x[0] == WindMember(1.0, 0.0, None, seed=1, index=0).series(1)[0][0]
    for bad in (
        {"dir_sd": -1.0},
        {"speed_sigma": float("nan")},
        {"corr_hours": 0.0},
        {"index": -1},
    ):
        with pytest.raises(ValueError):
            WindMember(**bad)
    with pytest.raises(ValueError):
        m.series(0)


def test_hourly_values_apply_the_member_offsets_and_factors():
    fire, scn, wx = replay.load_bundle(POST)
    plain = weather.hourly_values(wx, grid_rotation=2.0)
    n = len(wx.times)
    off = np.full(n, 350.0)
    fac = np.full(n, 2.0)
    pert = weather.hourly_values(wx, grid_rotation=2.0, wind_from_offset=off, wind_speed_scale=fac)
    for a, b in zip(plain, pert, strict=True):
        assert b["wind_speed"] == pytest.approx(2 * a["wind_speed"])
        assert b["wind_from"] == pytest.approx((a["wind_from"] + 350.0) % 360.0)
        assert b["relative_humidity"] == a["relative_humidity"]
    with pytest.raises(ValueError, match="one per hour"):
        weather.hourly_values(wx, wind_from_offset=off[:-1])
    with pytest.raises(ValueError, match=">= 0"):
        weather.hourly_values(wx, wind_speed_scale=-fac)


@pytest.fixture(scope="module")
def post():
    fire, scn, wx = replay.load_bundle(POST)
    return fire, scn, wx, replay.ReplayConfig(spinup_hours=48, max_hours=8, spotting=False)


def _obs(res):
    return [dataclasses.asdict(o) for o in res.observations]


def test_default_and_a_zero_member_leave_the_replay_unchanged(post):
    fire, scn, wx, cfg = post
    assert cfg.wind_member is None
    plain = replay.run(fire, scn, wx, cfg)
    zero = replay.run(fire, scn, wx, dataclasses.replace(cfg, wind_member=WindMember(index=5)))
    assert _obs(zero) == _obs(plain)
    assert np.array_equal(zero.sim.arrival, plain.sim.arrival)
    # A member moves the run, and the spin-up resumes exactly under it.
    member = dataclasses.replace(cfg, wind_member=WindMember(45.0, 0.3, index=1))
    moved = replay.run(fire, scn, wx, member, keep_spinup=True)
    assert not np.array_equal(moved.sim.arrival, plain.sim.arrival)
    resumed = replay.run(fire, scn, wx, member, spinup=moved.spinup)
    assert np.array_equal(resumed.sim.arrival, moved.sim.arrival)


def test_replay_ensemble_is_deterministic_and_extends(post, tmp_path):
    fire, scn, wx, cfg = post
    spread = ensemble.WindSpread(dir_sd=40.0, speed_sigma=0.3)
    e3 = ensemble.replay_ensemble(fire, scn, wx, cfg, n=3, spread=spread, keep_arrival=True)
    again = ensemble.replay_ensemble(fire, scn, wx, cfg, n=3, spread=spread)
    assert all(np.array_equal(a, b) for a, b in zip(e3.counts, again.counts, strict=True))
    e2 = ensemble.replay_ensemble(fire, scn, wx, cfg, n=2, spread=spread)
    assert np.array_equal(e3.member_dice[:2], e2.member_dice)
    assert [m.index for m in e3.members] == [0, 1, 2]
    # Probabilities in [0, 1] on the k/n grid; the deterministic run is the plain replay.
    for p in e3.probability:
        assert p.min() >= 0 and p.max() <= 1
        assert np.allclose(p * 3, np.round(p * 3))
    assert _obs(e3.deterministic) == _obs(replay.run(fire, scn, wx, cfg))
    assert len(set(map(tuple, e3.member_dice.tolist()))) > 1  # the members differ
    # A zero spread: member 0 is the deterministic run.
    z = ensemble.replay_ensemble(fire, scn, wx, cfg, n=2, spread=ensemble.WindSpread())
    assert z.member_dice[0].tolist() == [o.dice for o in z.deterministic.observations]

    # Scores follow from the probabilities on the documented domain.
    s = e3.scores("free")
    dom = e3.domain
    assert not dom[e3.deterministic.start_cells].any()
    assert not dom[~probscore.burnable_fuel(scn.landscape.fuel)].any()
    m = s["perimeters"]
    p = np.concatenate([a[dom] for a in e3.probability[:m]])
    o = np.concatenate([a[dom] for a in e3.deterministic.observed[:m]])
    d = np.concatenate([a[dom] for a in e3.deterministic.burned[:m]])
    assert s["brier"] == pytest.approx(probscore.brier(p, o))
    assert s["brier_det"] == pytest.approx(probscore.brier(d, o))
    assert s["brier_skill"] == pytest.approx(1 - s["brier"] / s["brier_det"])
    assert s["dice_det"] == pytest.approx([ob.dice for ob in e3.deterministic.observations[:m]])
    assert "free phase" in e3.table() and "member Dice" in e3.table()
    summary = e3.summary()
    assert summary["spread"] == dataclasses.asdict(spread) and summary["members"] == 3

    # Burn probability at the last perimeter, written with N16's writers.
    r = e3.burn_probability_result()
    assert np.array_equal(r.burn_probability, e3.probability[-1].astype(np.float32))
    manifest = ensemble.write_ensemble(r, scn, tmp_path, png=False)
    with rasterio.open(tmp_path / manifest["rasters"]["burn_probability"]["file"]) as src:
        assert np.array_equal(src.read(1), r.burn_probability)
    with pytest.raises(ValueError, match="keep_arrival"):
        again.burn_probability_result()
    with pytest.raises(ValueError, match="wind_member"):
        ensemble.replay_ensemble(
            fire, scn, wx, dataclasses.replace(cfg, wind_member=WindMember()), n=1, spread=spread
        )


def test_export_web_carries_a_member_wind(post):
    fire, scn, wx, cfg = post
    member = WindMember(30.0, 0.2, index=2)
    plain, _ = replay.web_block(fire, scn, wx, cfg)
    moved, _ = replay.web_block(fire, scn, wx, dataclasses.replace(cfg, wind_member=member))
    off, fac = member.series(len(wx.times))
    # Rows are the hours from the simulation start; compare wind on the matching hours.
    t0 = dt.datetime.fromisoformat(plain["sim_start"])
    first = next(i for i, t in enumerate(wx.times) if t > t0) - 1
    for k, (a, b) in enumerate(
        zip(plain["weather"]["rows"], moved["weather"]["rows"], strict=True)
    ):
        assert b[1] == pytest.approx(a[1] * fac[first + k])
        assert b[2] == pytest.approx((a[2] + off[first + k]) % 360.0)
    assert moved["config"]["wind_member"] == dataclasses.asdict(member)
    assert "wind_member" not in plain["config"]  # a plain export is unchanged


def test_ten_members_bin_k_over_n_exactly():
    # With 10 members p = k / 10 sits on the bin edges; float32 rounds 0.1, 0.2 and 0.3 up
    # into the next bin. Each k lands in its own bin (0 alone, then (0, 0.1], (0.1, 0.2] ...).
    from types import SimpleNamespace

    k = np.arange(11, dtype=np.uint16).reshape(1, 11)
    observed = np.ones((1, 11), bool)
    det = SimpleNamespace(burned=[observed], observed=[observed], held=[False])
    ens = ensemble.ReplayEnsemble(
        det,
        list(range(10)),
        ensemble.WindSpread(),
        0,
        [k],
        np.ones((1, 11), bool),
        np.zeros((10, 1)),
    )
    rows = ens.scores()["reliability"]
    assert [r["cells"] for r in rows] == [1] * 11
    assert [r["forecast_mean"] for r in rows] == pytest.approx([j / 10 for j in range(11)])


@pytest.mark.parametrize(
    "argv, flag",
    [
        (["replay", "--wind-from-sd", "10"], "--wind-from-sd"),
        (["replay", "--wind-speed-sigma", "0.1"], "--wind-speed-sigma"),
        (["replay", "--wind-corr-hours", "6"], "--wind-corr-hours"),
        (["replay", "--out-dir", "x"], "--out-dir"),
        (["replay", "--ensemble", "4", "--seeds", "2"], "--seeds"),
        (["replay", "--set", "fit", "--ensemble", "4", "--out-dir", "x"], "--out-dir"),
    ],
)
def test_ensemble_options_need_an_ensemble(argv, flag, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    assert f"{flag} would be ignored" in capsys.readouterr().err


def test_ensemble_counts_must_be_positive(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["replay", "--ensemble", "0"])
    assert e.value.code == 2


def test_set_ensemble_uses_the_seed_and_writes_pngs(tmp_path, monkeypatch):
    # `replay --set ... --ensemble N --seed S --png DIR` with every data source stubbed: this
    # checks only what the CLI hands the ensemble, and that it writes one PNG per fire.
    from types import SimpleNamespace

    from simfire import viz
    from simfire.data import fires, landfire

    land = SimpleNamespace(shape=(4, 5))
    monkeypatch.setattr(fires, "fetch", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(landfire, "prefire_layers", lambda year: ())
    monkeypatch.setattr(
        cli.Scenario, "from_landfire", lambda *a, **k: SimpleNamespace(landscape=land)
    )
    monkeypatch.setattr(replay, "fetch_weather", lambda fire, cfg: None)
    seen = {}
    score = dict.fromkeys(
        ("brier_skill", "auc", "auc_det", "dice_p50_median", "dice_det_median", "brier"), 0.5
    )
    score.update(perimeters=1, brier_det=0.5)

    def fake_ensemble(fire, scn, wx, config, *, n, spread):
        seen.update(seed=config.seed, n=n, spread=spread)
        return SimpleNamespace(
            n=n,
            deterministic="det",
            table=lambda: "table",
            scores=lambda phase="free": score,
            summary=lambda: {},
        )

    monkeypatch.setattr(ensemble, "replay_ensemble", fake_ensemble)
    monkeypatch.setattr(replay, "overlay", lambda res, scale=1: res)
    written = []
    monkeypatch.setattr(viz, "save_png", lambda img, path, **k: written.append((img, path)))
    argv = ["replay", "--set", "fit", "--only", "kartar-2026", "--ensemble", "3", "--seed", "7"]
    assert cli.main([*argv, "--png", str(tmp_path)]) == 0
    assert seen == {"seed": 7, "n": 3, "spread": ensemble.WindSpread(45.0, 0.35)}
    assert written == [("det", tmp_path / "kartar-2026.png")]
