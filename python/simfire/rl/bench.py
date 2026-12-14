"""A fixed benchmark for firefighting policies, with robust, gradable metrics.

Tracks are fixed task configurations, scored on fixed seeds: ``TEST_SEEDS`` for the
benchmark and ``VALIDATION_SEEDS`` for model selection during training. Training draws
episode seeds at random from [0, 2^31), so the chance it meets one of these is negligible.

Per track we report, following Agarwal et al. (2021), "Deep RL at the Edge of the
Statistical Precipice":

* the **IQM** (interquartile mean) of hectares saved per episode, which is robust to outliers
  but uses more data than the median, pooled over every training run of a policy and every
  test episode, with a 95% percentile-bootstrap confidence interval;
* the mean, and the **burnover rate** (fraction of episodes losing a resource);
* a **normalized score**: 0 is the random policy, 1 is the best classical planner (direct
  attack or min cut with replanning, chosen on the point estimate) on the same seeds, with
  a CI;
* the **difference from direct attack** in IQM, with a paired CI.

A trained policy is several training runs (different seeds), not one: one run's CI covers
episode noise but not run-to-run variance, which in deep RL is often the larger part. The
bootstrap resamples both. Each track is a stratum, scored on its own. Within it, each
replicate draws the test episodes with replacement, and, independently for each policy, its
runs with replacement. It then takes the statistic over the resampled runs x episodes. The
episode draw is shared by every policy on the track, so comparisons (the normalized score,
the difference from direct attack) are paired by episode: the episode-to-episode spread in
difficulty, which dominates the per-policy CIs, cancels in them. Planners and the random
policy are deterministic given the seed, so they count as one run.

``simfire rl-bench`` prints a markdown table and writes JSON.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simfire.rl.mincut import MinCutPolicy
from simfire.rl.policies import PerimeterPolicy, RandomPolicy, evaluate
from simfire.rl.task import TaskConfig

TEST_SEEDS = range(10_000, 10_040)
VALIDATION_SEEDS = range(20_000, 20_016)

TRACKS: dict[str, TaskConfig] = {
    "dozer-64": TaskConfig(size=64, resource="dozer", n_agents=1),
    "crews-64": TaskConfig(size=64, resource="crew", n_agents=3),
    # Generalization: a larger map than the 64² used for training by default.
    "dozer-96": TaskConfig(size=96, resource="dozer", n_agents=1),
}


def iqm(x: np.ndarray) -> float:
    """Mean of the middle 50% of values."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def _as_runs(x) -> np.ndarray:
    """(runs, episodes) float array; a 1-D array is one run."""
    x = np.asarray(x, float)
    return x[None] if x.ndim == 1 else x


def episode_draws(n_episodes: int, n: int = 2000, seed: int = 0) -> np.ndarray:
    """(n, n_episodes) episode indices drawn with replacement: one row per replicate.
    Share them across the policies being compared to pair the comparison by episode."""
    return np.random.default_rng([seed, 0]).integers(n_episodes, size=(n, n_episodes))


def bootstrap(
    x, stat=iqm, n: int = 2000, seed: int = 0, episodes: np.ndarray | None = None, stream: int = 0
) -> np.ndarray:
    """Bootstrap replicates of ``stat`` over runs x episodes.

    ``x`` is (runs, episodes), or 1-D for a single run. Each replicate resamples the episode
    columns (row ``b`` of ``episodes``, by default :func:`episode_draws` with ``seed``) and,
    with more than one run, the run rows (from the generator ``[seed, 1, stream]``), then
    applies ``stat`` to the pooled values. Deterministic for a given ``seed`` and ``stream``.
    """
    x = _as_runs(x)
    runs, eps = x.shape
    if episodes is None:
        episodes = episode_draws(eps, n, seed)
    rng = np.random.default_rng([seed, 1, stream])
    out = np.empty(len(episodes))
    for b, e in enumerate(episodes):
        r = rng.integers(runs, size=runs) if runs > 1 else np.zeros(1, int)
        out[b] = stat(x[np.ix_(r, e)].ravel())
    return out


def percentile_ci(replicates: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    r = np.asarray(replicates, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(r, a)), float(np.quantile(r, 1 - a))


def bootstrap_ci(
    x, stat=iqm, n: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile CI of ``stat`` over runs x episodes (see :func:`bootstrap`)."""
    return percentile_ci(bootstrap(x, stat, n, seed), level)


def normalized(score, low, high):
    """(score - low) / (high - low), elementwise; NaN where high <= low."""
    score, low, high = (np.asarray(v, float) for v in (score, low, high))
    span = high - low
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(span > 0, (score - low) / span, np.nan)


@dataclass
class Score:
    policy: str
    track: str
    iqm: float
    ci: tuple[float, float]
    mean: float
    burnover_rate: float
    runs: int = 1
    normalized: float = float("nan")
    normalized_ci: tuple[float, float] = (float("nan"), float("nan"))
    vs_direct: float = float("nan")
    vs_direct_ci: tuple[float, float] = (float("nan"), float("nan"))

    def row(self) -> str:
        def ci(c):
            return f"[{c[0]:.2f}, {c[1]:.2f}]"

        diff = (
            "-"
            if self.policy == "direct attack"
            else f"{self.vs_direct:+.1f} [{self.vs_direct_ci[0]:+.1f}, {self.vs_direct_ci[1]:+.1f}]"
        )
        return (
            f"| {self.track} | {self.policy} | {self.runs} "
            f"| {self.iqm:.1f} [{self.ci[0]:.1f}, {self.ci[1]:.1f}] | {self.mean:.1f} "
            f"| {self.burnover_rate:.0%} | {self.normalized:.2f} {ci(self.normalized_ci)} "
            f"| {diff} |"
        )


def evaluate_runs(runs, track: str, seeds=TEST_SEEDS) -> tuple[np.ndarray, np.ndarray]:
    """(saved ha, burned over) arrays, each (runs, episodes), for policies ``runs``."""
    saved, burned = [], []
    for policy in runs:
        results = evaluate(policy, TRACKS[track], seeds)
        saved.append([r["saved_ha"] for r in results])
        burned.append([r["burned_over"] > 0 for r in results])
    return np.array(saved, float), np.array(burned, bool)


def score(policy, name: str, track: str, seeds=TEST_SEEDS) -> Score:
    """Score one policy, or a list of its training runs, without normalization."""
    runs = policy if isinstance(policy, list | tuple) else [policy]
    saved, burned = evaluate_runs(runs, track, seeds)
    return Score(
        name,
        track,
        iqm(saved.ravel()),
        bootstrap_ci(saved),
        float(saved.mean()),
        burned.mean(),
        runs=len(runs),
    )


def baselines() -> dict[str, object]:
    return {
        "random": RandomPolicy(0),
        "direct attack": PerimeterPolicy(),
        "min cut (MPC)": MinCutPolicy(),
    }


PLANNERS = ("direct attack", "min cut (MPC)")


def compare(
    saved: dict[str, np.ndarray],
    burned: dict[str, np.ndarray],
    track: str,
    n: int = 2000,
    seed: int = 0,
) -> list[Score]:
    """Scores for every policy on one track from (runs, episodes) results, normalized to
    ``"random"`` (0) and the best of :data:`PLANNERS` (1), with paired bootstrap CIs."""
    names = list(saved)
    n_eps = {_as_runs(v).shape[1] for v in saved.values()}
    if len(n_eps) != 1:
        raise ValueError("every policy must be scored on the same episodes")
    episodes = episode_draws(n_eps.pop(), n, seed)
    reps = {
        name: bootstrap(saved[name], n=n, seed=seed, episodes=episodes, stream=k)
        for k, name in enumerate(names)
    }
    point = {name: iqm(_as_runs(saved[name]).ravel()) for name in names}
    low = "random"
    high = max((p for p in PLANNERS if p in saved), key=point.get)
    out = []
    for name in names:
        x = _as_runs(saved[name])
        s = Score(
            name,
            track,
            point[name],
            percentile_ci(reps[name]),
            float(x.mean()),
            float(np.mean(burned[name])),
            runs=x.shape[0],
        )
        s.normalized = float(normalized(point[name], point[low], point[high]))
        s.normalized_ci = percentile_ci(normalized(reps[name], reps[low], reps[high]))
        if "direct attack" in saved:
            s.vs_direct = point[name] - point["direct attack"]
            s.vs_direct_ci = percentile_ci(reps[name] - reps["direct attack"])
        out.append(s)
    return out


def run(policies: dict[str, object], tracks=tuple(TRACKS), seeds=TEST_SEEDS) -> list[Score]:
    """Score ``policies`` and the baselines on ``tracks``.

    A value in ``policies`` is one policy or a list of training runs of the same policy
    (pooled; see the module docstring). Each track is normalized to random (0) and the best
    planner (1)."""
    out: list[Score] = []
    for track in tracks:
        saved, burned = {}, {}
        for name, p in {**baselines(), **policies}.items():
            runs = p if isinstance(p, list | tuple) else [p]
            saved[name], burned[name] = evaluate_runs(runs, track, seeds)
        out.extend(compare(saved, burned, track))
    return out


def table(scores: list[Score]) -> str:
    head = (
        "| Track | Policy | Runs | IQM ha saved [95% CI] | Mean | Burnovers "
        "| Normalized [95% CI] | IQM vs direct attack [paired 95% CI] |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    return "\n".join([head, *(s.row() for s in scores)])
