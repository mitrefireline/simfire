"""Benchmark statistics and a tiny end-to-end run."""

import numpy as np
from simfire.rl import bench


def test_iqm_and_bootstrap():
    x = np.array([0, 1, 2, 3, 4, 5, 6, 100.0])
    assert bench.iqm(x) == np.mean([2, 3, 4, 5])  # the outlier does not move it
    lo, hi = bench.bootstrap_ci(np.full(20, 7.0))
    assert lo == hi == 7.0
    lo, hi = bench.bootstrap_ci(np.arange(40.0))
    assert lo < bench.iqm(np.arange(40.0)) < hi


def test_bootstrap_is_deterministic_and_resamples_runs_and_episodes():
    # N11. Seeded: the same call gives the same replicates, another seed does not.
    x = np.arange(24.0).reshape(3, 8)
    a = bench.bootstrap(x, n=500, seed=3)
    assert np.array_equal(a, bench.bootstrap(x, n=500, seed=3))
    assert not np.array_equal(a, bench.bootstrap(x, n=500, seed=4))
    # Two runs of one episode each, scored 0 and 1: only the run draw varies, so the mean
    # is 0, 1/2 or 1 with probabilities 1/4, 1/2, 1/4 and the 95% CI is [0, 1].
    reps = bench.bootstrap(np.array([[0.0], [1.0]]), stat=np.mean, n=4000)
    assert set(np.unique(reps)) == {0.0, 0.5, 1.0}
    assert abs(np.mean(reps == 0.5) - 0.5) < 0.05
    assert bench.percentile_ci(reps) == (0.0, 1.0)
    # One run of two episodes behaves the same through the episode draw.
    reps = bench.bootstrap(np.array([0.0, 1.0]), stat=np.mean, n=4000)
    assert set(np.unique(reps)) == {0.0, 0.5, 1.0}
    # Runs that disagree widen the CI beyond any one run's episode noise.
    eps = np.linspace(0, 10, 40)
    runs = np.stack([eps, eps + 20, eps + 40])
    one = bench.bootstrap_ci(runs[1])
    pooled = bench.bootstrap_ci(runs)
    assert pooled[0] < one[0] - 10 and pooled[1] > one[1] + 10


def test_comparisons_are_paired_by_episode():
    # A policy that saves exactly 5 ha more than direct attack on every episode: the
    # unpaired CIs overlap widely, but the paired difference is exactly 5.
    rng = np.random.default_rng(0)
    hard = rng.uniform(0, 100, 40)  # episode difficulty dominates the spread
    saved = {
        "random": np.zeros(40),
        "direct attack": hard,
        "min cut (MPC)": hard - 1,
        "ppo": np.stack([hard + 5, hard + 5]),
    }
    burned = {k: np.zeros_like(np.atleast_2d(v), bool) for k, v in saved.items()}
    by = {s.policy: s for s in bench.compare(saved, burned, "dozer-64", n=500)}
    assert by["ppo"].runs == 2 and by["direct attack"].runs == 1
    assert np.allclose(by["ppo"].vs_direct_ci, 5.0)
    assert by["ppo"].ci[0] < by["direct attack"].ci[1]  # unpaired CIs overlap
    assert by["direct attack"].normalized == 1.0 and by["random"].normalized == 0.0
    assert by["direct attack"].normalized_ci == (1.0, 1.0)  # the reference, every replicate
    lo, hi = by["ppo"].normalized_ci
    assert 1.0 < lo <= by["ppo"].normalized <= hi
    table = bench.table(list(by.values()))
    assert "| dozer-64 | ppo | 2 |" in table and "+5.0 [+5.0, +5.0]" in table


def test_run_normalizes_to_random_and_best_planner():
    scores = bench.run({}, tracks=("dozer-64",), seeds=range(10_000, 10_004))
    by = {s.policy: s for s in scores}
    assert by["random"].normalized == 0.0
    assert max(by["direct attack"].normalized, by["min cut (MPC)"].normalized) == 1.0
    assert "| dozer-64 | random | 1 |" in bench.table(scores)


def test_checkpoint_groups_pool_runs(tmp_path):
    from simfire.cli import _checkpoint_groups

    for k in range(3):
        (tmp_path / f"r{k}.best.pt").write_bytes(b"")
    pattern = str(tmp_path / "r*.best.pt")
    groups = _checkpoint_groups([f"ppo={pattern}", "x/solo.pt", f"two={tmp_path}/r0.best.pt,b.pt"])
    assert [p.split("/")[-1] for p in groups["ppo"]] == ["r0.best.pt", "r1.best.pt", "r2.best.pt"]
    assert groups["solo"] == ["x/solo.pt"]
    assert len(groups["two"]) == 2
