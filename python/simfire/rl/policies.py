"""Baseline policies for :class:`~simfire.rl.task.FireTask`.

Each policy has ``reset(task)`` and ``act(task) -> (n_agents, 2)`` (move, dig) actions.
They control every resource at once, so they work for single and multi-agent tasks.

* :class:`NoAction` - resources stay put (reward 0 unless they get burned over).
* :class:`RandomPolicy` - uniform random actions, the floor any learner must beat.
* :class:`PerimeterPolicy` - direct/parallel attack: build line ``offset`` cells outside
  the current fire edge, nearest unbuilt cell first. Each cell is line before the fire
  advances, so a resource on its own line cannot be burned over.
* :class:`ContourPolicy` - a model-based planner: it reads the no-action forecast (the
  task's baseline arrival times), picks the earliest arrival-time contour the resources can
  line before the fire gets there, walks to it and builds line along it. RL results should
  be reported against this, not only against random.
"""

from __future__ import annotations

import numpy as np

from simfire.rl.task import MOVES, STAY, FireTask


class NoAction:
    def reset(self, task: FireTask) -> None:
        pass

    def act(self, task: FireTask) -> np.ndarray:
        a = np.zeros((task.config.n_agents, 2), int)
        a[:, 0] = STAY
        return a


class RandomPolicy:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, task: FireTask) -> None:
        pass

    def act(self, task: FireTask) -> np.ndarray:
        n = task.config.n_agents
        return np.stack([self.rng.integers(len(MOVES), size=n), self.rng.integers(2, size=n)], 1)


def _step_toward(dx: int, dy: int) -> int:
    """Index in MOVES of the compass move toward (dx, dy)."""
    sx, sy = int(np.sign(dx)), int(np.sign(dy))
    for k, (mx, my) in enumerate(MOVES):
        if (mx, my) == (sx, sy):
            return k
    return STAY


def _follow(task: FireTask, target: np.ndarray) -> np.ndarray:
    """Actions that build line on the unbuilt cells of ``target``, nearest first."""
    c = task.config
    sim = task.sim
    actions = np.zeros((c.n_agents, 2), int)
    actions[:, 0] = STAY
    todo = target & (sim.treatment == 0) & (sim.burn_state == 0)
    if not todo.any():
        return actions
    ys, xs = np.nonzero(todo)
    fire_y, fire_x = np.nonzero(sim.burn_state == 1)
    claimed: list[int] = []
    for i, (x, y) in enumerate(task.positions):
        if not task.alive[i]:
            continue
        d = np.hypot(xs - x, ys - y)
        d[claimed] = np.inf
        k = int(np.argmin(d))
        if not np.isfinite(d[k]):
            continue
        claimed.append(k)
        dx, dy = int(xs[k] - x), int(ys[k] - y)
        near_fire = len(fire_x) and np.hypot(fire_x - x, fire_y - y).min() < c.walk_cells + 2
        if d[k] > 1.5 * c.walk_cells and not near_fire:
            actions[i] = (_step_toward(dx, dy), 0)
        elif d[k] > 0:
            # Build 4-connected line toward the target along the longer axis; a built cell
            # cannot burn, so this is also the safe way to move near the fire.
            # Never step into flames: try the other axis, else hold and wait.
            steps = [(dx, 0), (0, dy)] if abs(dx) >= abs(dy) else [(0, dy), (dx, 0)]
            actions[i] = (STAY, 0)
            for sx, sy in steps:
                nx, ny = x + int(np.sign(sx)), y + int(np.sign(sy))
                if (sx or sy) and sim.burn_state[ny, nx] != 1:
                    actions[i] = (_step_toward(sx, sy), 1)
                    break
        else:
            actions[i] = (STAY, 1)
    return actions


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for _ in range(r):
        grown = out.copy()
        grown[1:] |= out[:-1]
        grown[:-1] |= out[1:]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


class PerimeterPolicy:
    """Build line ``offset`` cells outside the current fire edge."""

    def __init__(self, offset: int = 2):
        self.offset = offset

    def reset(self, task: FireTask) -> None:
        pass

    def act(self, task: FireTask) -> np.ndarray:
        fire = task.sim.burn_state > 0
        ring = _dilate(fire, self.offset) & ~_dilate(fire, self.offset - 1)
        return _follow(task, ring & (task.sim.rate_of_spread > 0))


class ContourPolicy:
    """Line the earliest forecast arrival contour the resources can finish in time.

    ``margin`` is the fraction of the time to arrival kept in reserve; ``band`` is the
    contour thickness in minutes. With no feasible contour it falls back to direct attack
    (:class:`PerimeterPolicy`).
    """

    def __init__(self, margin: float = 0.3, band: float | None = None):
        self.margin = margin
        self.band = band
        self.fallback = PerimeterPolicy()

    def reset(self, task: FireTask) -> None:
        c = task.config
        sim = task.sim
        now = sim.time
        arrival = task.baseline_arrival
        burnable = sim.rate_of_spread > 0
        band = self.band or 4 * c.step_minutes
        self.target = None
        for t in np.arange(now + 30.0, c.horizon_minutes, 15.0):
            ring = burnable & (arrival >= t) & (arrival < t + band)
            cells = int(ring.sum())
            if cells == 0:
                continue
            ys, xs = np.nonzero(ring)
            nearest = min(np.hypot(xs - x, ys - y).min() for x, y in task.positions)
            travel = nearest * c.cell_size / c.resource_spec().walk_rate
            build = cells / c.n_agents * c.step_minutes
            if travel + build < (1 - self.margin) * (t - now):
                self.target = ring
                break

    def act(self, task: FireTask) -> np.ndarray:
        if self.target is None:
            return self.fallback.act(task)
        return _follow(task, self.target)


def evaluate(policy, config=None, seeds=range(10), *, max_steps: int | None = None) -> list[dict]:
    """Run ``policy`` for one episode per seed and return the final info per episode."""
    task = FireTask(config)
    results = []
    for seed in seeds:
        task.reset(seed=seed)
        policy.reset(task)
        total, info = 0.0, {}
        limit = max_steps or task.config.max_steps
        for _ in range(limit):
            reward, terminated, truncated, info = task.step(policy.act(task))
            total += reward
            if terminated or truncated:
                break
        results.append({"seed": seed, "return": total, **info})
    return results
