"""The firefighting task shared by the Gymnasium and PettingZoo environments.

A task episode:

* draws a procedural landscape, an ignition, wind and fuel moisture from a seeded RNG,
* lets the fire burn for ``preburn_minutes`` before the resources arrive,
* runs a *baseline*: the same fire with no action, to the episode horizon, and
* then advances in fixed steps of ``step_minutes`` while each resource moves on the grid
  and builds line at its production rate.

Two rewards, in hectares, measure the same goal, area saved versus no action:

* ``"forecast"`` (default): how much the step shrank the *forecast* final burned area. After
  any line is built the task runs the fire to the horizon from the current state. Over an
  episode that reaches the horizon this sums to the area saved, but a line gets credit as
  soon as it is built, not hours later when the fire reaches it. Learning is much easier.
* ``"saved"``: the area the baseline burned during the step minus the area the real run
  burned. Credit arrives only as the fire spreads.

Either way, the last step settles the account at the horizon, so an episode's return
(before burnover penalties and line costs) is exactly the baseline's final burned area
minus the real run's forecast final area, and ``info["saved_ha"]`` reports that.

A resource is *burned over*, ending the episode with ``burnover_penalty``, when during a
step it walks into or across a cell that was flaming at the start of the step, or the fire
reaches a cell on its path (start, every cell crossed, end) within the step (arrival time
in ``(t0, t1]``), or it ends the step on a flaming cell. A fast front can cross many cells
and burn out within one step, so checking only the end cell after the step misses it.
Already-burned ground ("the black") is safe, as it is for real crews. The check is
conservative: it does not try to time the resource's walk against the front within a step.

The episode ends at ``horizon_minutes`` with ``terminated=True``, not ``truncated``: the
horizon is part of the task (the reward is measured against a no-action baseline that stops
there), so there is nothing to bootstrap past it. The observation carries the fraction of
the episode elapsed, so the state stays Markov with a fixed horizon. When the horizon isn't
a whole number of steps, the last step is clamped to end exactly at the horizon.

Each step a resource either builds line into one neighboring cell (``dig``), or walks up to
``walk_rate / dig_rate`` cells in a direction without building line. Line is built
4-connected so fire cannot slip between diagonal cells: a diagonal dig move builds only its
east/west step (the next step can take the north/south one). Production rates are
rough figures for a Type 2 hand crew and a medium dozer in brush; they are configurable,
not calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from simfire._core import Landscape, Moisture, Simulation

# Eight compass moves (dx, dy) with y growing southward; index 8 is "stay".
MOVES = np.array([(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, 0)])
N_MOVES = len(MOVES)
STAY = 8


@lru_cache
def _shield_offsets(walk: int) -> np.ndarray:
    """(8, walk + 1, 2) cells a move may cross: its path, and the east/west cell a diagonal
    dig builds."""
    out = np.zeros((STAY, walk + 1, 2), np.int64)
    for k, (dx, dy) in enumerate(MOVES[:STAY]):
        out[k, :walk] = [(dx * j, dy * j) for j in range(1, walk + 1)]
        out[k, walk] = (dx, 0)
    return out


@dataclass(frozen=True)
class Resource:
    """A line-building resource. Rates are meters per minute."""

    treatment: str
    dig_rate: float
    walk_rate: float


RESOURCES = {
    # ~15 chains/hour of hand line for a 20-person crew in brush.
    "crew": Resource("handline", dig_rate=5.0, walk_rate=30.0),
    # A medium dozer on moderate slopes, building and travelling.
    "dozer": Resource("dozer", dig_rate=15.0, walk_rate=60.0),
}

MOISTURES = {
    "very_dry": Moisture.very_dry,
    "dry": Moisture.dry,
    "moderate": Moisture.moderate,
}


@dataclass
class TaskConfig:
    """Episode distribution and rules. Lengths are cells unless noted; times are minutes."""

    size: int = 64
    cell_size: float = 30.0
    n_agents: int = 1
    resource: str = "dozer"
    preburn_minutes: float = 30.0
    horizon_minutes: float = 8 * 60.0
    wind_mps: tuple[float, float] = (2.0, 8.0)
    moistures: tuple[str, ...] = ("very_dry", "dry", "moderate")
    relief: float = 300.0
    spotting: bool = False
    crown_fire: bool = True
    # Resources start this many cells from the ignition, on the upwind half (the heel and
    # flanks, where crews anchor), unless ``start_anywhere``.
    start_anywhere: bool = False
    start_distance: tuple[int, int] = (8, 16)
    burnover_penalty: float = 50.0
    # Reward cost per cell of line built, in cell areas (0 = line is free).
    line_cost: float = 0.0
    reward: str = "forecast"  # or "saved"; see the module docstring

    def resource_spec(self) -> Resource:
        return RESOURCES[self.resource]

    @property
    def step_minutes(self) -> float:
        """Time to build one cell of line."""
        return self.cell_size / self.resource_spec().dig_rate

    @property
    def walk_cells(self) -> int:
        r = self.resource_spec()
        return max(1, round(r.walk_rate / r.dig_rate))

    @property
    def max_steps(self) -> int:
        """Steps to the horizon; the last one is shorter when they don't divide it evenly."""
        return int(np.ceil((self.horizon_minutes - self.preburn_minutes) / self.step_minutes))


class FireTask:
    """State and rules of one episode for ``n_agents`` resources (cooperative)."""

    N_CHANNELS = 8

    def __init__(self, config: TaskConfig | None = None):
        self.config = config or TaskConfig()
        self.rng = np.random.default_rng()
        self.sim: Simulation | None = None

    # ---- episode ---------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.config
        rng = self.rng
        n = c.size
        land = Landscape.procedural(
            n,
            n,
            cell_size=c.cell_size,
            seed=int(rng.integers(2**31)),
            relief=c.relief,
            feature_scale=n * c.cell_size,
            road=False,
        )
        self.wind_speed = float(rng.uniform(*c.wind_mps))
        self.wind_from = float(rng.uniform(0, 360))
        moisture = c.moistures[int(rng.integers(len(c.moistures)))]
        self.moisture = moisture
        sim = Simulation(
            land,
            wind_speed=self.wind_speed,
            wind_from=self.wind_from,
            moisture=MOISTURES[moisture](),
            spotting=c.spotting,
            crown_fire=c.crown_fire,
            seed=int(rng.integers(2**31)),
        )
        # Ignite a burnable cell in the middle half, upwind of center so the head has room.
        ros = sim.rate_of_spread
        lo, hi = n // 4, 3 * n // 4
        ys, xs = np.nonzero(ros[lo:hi, lo:hi] > 0.05)
        if len(xs) == 0:
            ys, xs = np.nonzero(ros > 0)
            lo = 0
        k = int(rng.integers(len(xs)))
        self.ignition = (int(xs[k]) + lo, int(ys[k]) + lo)
        sim.ignite(*self.ignition)
        sim.advance(c.preburn_minutes)
        self.sim = sim

        baseline = sim.copy()
        baseline.advance(c.horizon_minutes - c.preburn_minutes)
        self.baseline_arrival = baseline.arrival
        self._forecast = int(np.isfinite(baseline.arrival).sum())
        self._baseline_total = self._forecast
        self.cell_ha = c.cell_size**2 / 1e4

        self.positions = np.array([self._start_cell(sim) for _ in range(c.n_agents)])
        self.alive = np.ones(c.n_agents, bool)
        self.steps = 0
        self.saved_ha = 0.0
        self.line_cells = 0
        self._burned_prev = self._burned_by(self.sim.arrival, sim.time)
        self._base_prev = self._burned_by(self.baseline_arrival, sim.time)

    def _start_cell(self, sim: Simulation) -> tuple[int, int]:
        c = self.config
        burning = sim.burn_state > 0
        for _ in range(100):
            d = self.rng.uniform(*c.start_distance)
            if c.start_anywhere:
                a = self.rng.uniform(0, 2 * np.pi)
            else:
                a = np.radians(self.wind_from + self.rng.uniform(-90, 90))
            x = int(round(self.ignition[0] + d * np.sin(a)))
            y = int(round(self.ignition[1] - d * np.cos(a)))
            if 0 <= x < c.size and 0 <= y < c.size and not burning[y, x]:
                return x, y
        return 0, 0

    @staticmethod
    def _burned_by(arrival: np.ndarray, t: float) -> int:
        return int((arrival <= t).sum())

    def step(self, actions: np.ndarray) -> tuple[float, bool, bool, dict]:
        """Apply one (move, dig) action per resource and advance the fire.

        ``actions`` has shape (n_agents, 2): move index in 0..8 and dig flag. Returns
        (reward, terminated, truncated, info). ``truncated`` is always False: the horizon
        ends the task (see the module docstring).
        """
        c = self.config
        sim = self.sim
        if sim is None:
            raise RuntimeError("call reset() first")
        kind = c.resource_spec().treatment
        t0 = sim.time
        state0 = sim.burn_state
        dug: list[tuple[int, int]] = []
        paths: list[list[tuple[int, int]]] = [[] for _ in range(c.n_agents)]
        for i, (move, dig) in enumerate(np.asarray(actions, dtype=int).reshape(-1, 2)):
            if not self.alive[i]:
                continue
            dx, dy = MOVES[move]
            if dig:
                dy = 0 if dx else dy
            reach = 1 if (dig or move == STAY) else c.walk_cells
            x, y = self.positions[i]
            paths[i].append((int(x), int(y)))
            for _ in range(reach):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < c.size and 0 <= ny < c.size):
                    break
                x, y = nx, ny
                paths[i].append((int(x), int(y)))
            self.positions[i] = (x, y)
            if dig:
                dug.append((int(x), int(y)))
        if dug:
            before = int((sim.treatment > 0).sum())
            sim.apply_treatment(dug, kind)
            self.line_cells += int((sim.treatment > 0).sum()) - before

        # Clamp the last step to the horizon: the baseline stops there.
        sim.advance(max(0.0, min(c.step_minutes, c.horizon_minutes - t0)))
        self.steps += 1
        t = sim.time
        burned = self._burned_by(sim.arrival, t)
        base = self._burned_by(self.baseline_arrival, t)
        saved = ((base - self._base_prev) - (burned - self._burned_prev)) * self.cell_ha
        self._burned_prev, self._base_prev = burned, base
        self.saved_ha += saved
        if c.reward == "forecast":
            # Without new line the forecast cannot change: the engine is deterministic and
            # independent of step size, so only re-run it after building.
            reward = 0.0
            if dug:
                forecast = sim.copy()
                forecast.advance(max(0.0, c.horizon_minutes - t))
                f = int(np.isfinite(forecast.arrival).sum())
                reward = (self._forecast - f) * self.cell_ha
                self._forecast = f
        else:
            reward = saved
        if c.line_cost and dug:
            reward -= c.line_cost * len(dug) * self.cell_ha

        burned_over = self._burnovers(paths, state0, t0)
        for i in burned_over:
            self.alive[i] = False
        if burned_over:
            reward -= c.burnover_penalty * len(burned_over)
        horizon = self.steps >= c.max_steps or t >= c.horizon_minutes
        terminated = bool(burned_over) or sim.is_extinguished or horizon
        truncated = False
        if terminated:
            # Settle the account at the horizon: the baseline keeps burning after a fire is
            # contained (or a resource is lost), so area saved is the baseline's final area
            # minus the forecast final area of the real run.
            if c.reward != "forecast":
                forecast = sim.copy()
                forecast.advance(max(0.0, c.horizon_minutes - t))
                self._forecast = int(np.isfinite(forecast.arrival).sum())
            final = (self._baseline_total - self._forecast) * self.cell_ha
            if c.reward != "forecast":
                reward += final - self.saved_ha
            self.saved_ha = final
        info = {
            "time": t,
            "burned_ha": burned * self.cell_ha,
            "baseline_burned_ha": base * self.cell_ha,
            "baseline_final_ha": self._baseline_total * self.cell_ha,
            "saved_ha": self.saved_ha,
            "forecast_burned_ha": self._forecast * self.cell_ha,
            "line_cells": self.line_cells,
            "burned_over": len(burned_over),
        }
        return float(reward), terminated, truncated, info

    def _burnovers(
        self, paths: list[list[tuple[int, int]]], state0: np.ndarray, t0: float
    ) -> list[int]:
        """Resources burned over during the step from ``t0`` (see the module docstring)."""
        sim = self.sim
        t1 = sim.time
        arrival = sim.arrival
        state1 = sim.burn_state
        out = []
        for i, path in enumerate(paths):
            if not self.alive[i] or not path:
                continue
            xs, ys = np.array(path).T
            arrived = (arrival[ys, xs] > t0) & (arrival[ys, xs] <= t1)
            crossed = state0[ys, xs] == 1
            x, y = path[-1]
            if arrived.any() or crossed.any() or state1[y, x] == 1:
                out.append(i)
        return out

    def progress(self) -> float:
        """Fraction of the episode (resource arrival to horizon) elapsed, in [0, 1]."""
        c = self.config
        span = c.horizon_minutes - c.preburn_minutes
        return float(np.clip((self.sim.time - c.preburn_minutes) / span, 0.0, 1.0))

    def safe_moves(self, agent: int) -> np.ndarray:
        """(9,) bool: moves that do not enter or cross a flaming cell, for a safety shield.

        Conservative: a move is unsafe if any cell within walking reach along it (or the
        east/west cell a diagonal dig builds) is burning. Staying is always allowed.
        """
        c = self.config
        cells = _shield_offsets(c.walk_cells) + self.positions[agent]
        cx, cy = cells[..., 0], cells[..., 1]
        inside = (cx >= 0) & (cx < c.size) & (cy >= 0) & (cy < c.size)
        hit = np.zeros(inside.shape, bool)
        hit[inside] = self.sim.burn_state[cy[inside], cx[inside]] == 1
        ok = np.ones(len(MOVES), bool)
        ok[:STAY] = ~hit.any(1)
        return ok

    # ---- observation -----------------------------------------------------------------

    def observation(self, agent: int = 0) -> np.ndarray:
        """(channels, size, size) float32 in [-1, 1]:

        0 burning, 1 burned, 2 line, 3 head-fire rate of spread (log scale), 4 elevation
        (normalized), 5 this resource, 6 other resources, 7 fire age at the current time
        (0 for unburned, decaying toward 1 over two hours).

        Wind is not a channel: it is in the ``wind`` vector of the observation dict.
        """
        sim = self.sim
        if sim is None:
            raise RuntimeError("call reset() first")
        n = self.config.size
        obs = np.zeros((self.N_CHANNELS, n, n), np.float32)
        state = sim.burn_state
        obs[0] = state == 1
        obs[1] = state == 2
        obs[2] = sim.treatment > 0
        ros = sim.rate_of_spread
        obs[3] = np.log1p(ros) / np.log1p(200.0)
        z = sim.landscape.elevation
        obs[4] = (z - z.min()) / max(float(np.ptp(z)), 1.0)
        for i, (x, y) in enumerate(self.positions):
            if self.alive[i]:
                obs[5 if i == agent else 6, y, x] = 1.0
        age = sim.time - sim.arrival
        obs[7] = np.where(np.isfinite(age), 1 - np.exp(-np.maximum(age, 0) / 120.0), 0)
        return np.clip(obs, -1, 1)

    def wind_vector(self) -> np.ndarray:
        """Direction the wind blows *toward* as (east, south) components, scaled by 10 m/s."""
        rad = np.radians(self.wind_from + 180.0)
        return np.array(
            [np.sin(rad), -np.cos(rad), self.wind_speed / 10.0],
            np.float32,
        )

    def render(self, scale: int = 4) -> np.ndarray:
        from simfire import viz

        img = viz.render(self.sim).copy()
        for i, (x, y) in enumerate(self.positions):
            img[y, x] = (40, 120, 255) if self.alive[i] else (255, 0, 255)
        return viz.upscale(img, scale)
