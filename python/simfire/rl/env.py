"""Gymnasium and PettingZoo environments over :class:`~simfire.rl.task.FireTask`.

Both use the same observation per resource, a dict with

* ``grid``: (8, size, size) float32 channels, see :meth:`FireTask.observation`
* ``wind``: (3,) float32, direction the wind blows toward (east, south) and speed / 10 m/s
* ``progress``: (1,) float32, the fraction of the episode elapsed (0 when the resources
  arrive, 1 at the horizon)

The horizon ends an episode with ``terminated=True``; ``truncated`` is never set (see
:mod:`simfire.rl.task`).

and the same action, ``MultiDiscrete([9, 2])``: a move (8 compass directions, then stay)
and whether to build line into the cell moved to.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from simfire.rl.task import N_MOVES, FireTask, TaskConfig


def _observation_space(size: int) -> spaces.Dict:
    return spaces.Dict(
        {
            "grid": spaces.Box(-1.0, 1.0, (FireTask.N_CHANNELS, size, size), np.float32),
            "wind": spaces.Box(-5.0, 5.0, (3,), np.float32),
            "progress": spaces.Box(0.0, 1.0, (1,), np.float32),
        }
    )


def _action_space() -> spaces.MultiDiscrete:
    return spaces.MultiDiscrete([N_MOVES, 2])


class FireEnv(gym.Env):
    """One resource against one fire. Reward: hectares saved versus doing nothing."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(self, config: TaskConfig | None = None, render_mode: str | None = None, **kw):
        config = config or TaskConfig(**kw)
        if config.n_agents != 1:
            raise ValueError("FireEnv has one resource; use FireParallelEnv for more")
        self.task = FireTask(config)
        self.render_mode = render_mode
        self.observation_space = _observation_space(config.size)
        self.action_space = _action_space()

    def _obs(self) -> dict[str, np.ndarray]:
        return {
            "grid": self.task.observation(0),
            "wind": self.task.wind_vector(),
            "progress": np.array([self.task.progress()], np.float32),
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # Draw the episode from the env's seeded generator so reset(seed) is reproducible.
        self.task.reset(seed=int(self.np_random.integers(2**63)))
        return self._obs(), {"ignition": self.task.ignition, "moisture": self.task.moisture}

    def step(self, action):
        reward, terminated, truncated, info = self.task.step(np.asarray(action).reshape(1, 2))
        return self._obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self.task.render()
        return None


try:
    from pettingzoo import ParallelEnv
except ImportError:  # pragma: no cover - optional dependency
    ParallelEnv = object  # type: ignore[assignment,misc]


class FireParallelEnv(ParallelEnv):
    """Several resources on one fire (PettingZoo parallel API). All share the reward."""

    metadata = {"render_modes": ["rgb_array"], "name": "simfire_v0"}

    def __init__(self, config: TaskConfig | None = None, render_mode: str | None = None, **kw):
        kw.setdefault("n_agents", 3)
        config = config or TaskConfig(**kw)
        self.task = FireTask(config)
        self.render_mode = render_mode
        self.possible_agents = [f"{config.resource}_{i}" for i in range(config.n_agents)]
        self.agents: list[str] = []
        self._obs_space = _observation_space(config.size)
        self._act_space = _action_space()
        self._rng = np.random.default_rng()

    def observation_space(self, agent: str) -> spaces.Dict:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.MultiDiscrete:
        return self._act_space

    def _observations(self) -> dict[str, Any]:
        wind = self.task.wind_vector()
        progress = np.array([self.task.progress()], np.float32)
        return {
            a: {
                "grid": self.task.observation(self.possible_agents.index(a)),
                "wind": wind,
                "progress": progress,
            }
            for a in self.agents
        }

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.task.reset(seed=int(self._rng.integers(2**63)))
        self.agents = list(self.possible_agents)
        infos = {a: {"ignition": self.task.ignition} for a in self.agents}
        return self._observations(), infos

    def step(self, actions: dict[str, Any]):
        joint = np.zeros((len(self.possible_agents), 2), int)
        joint[:, 0] = 8  # agents without an action stay put
        for a, act in actions.items():
            joint[self.possible_agents.index(a)] = np.asarray(act).reshape(2)
        reward, terminated, truncated, info = self.task.step(joint)
        alive = {a: bool(self.task.alive[i]) for i, a in enumerate(self.possible_agents)}
        rewards = {a: reward for a in self.agents}
        terms = {a: terminated or not alive[a] for a in self.agents}
        truncs = {a: truncated for a in self.agents}
        infos = {a: dict(info) for a in self.agents}
        obs = self._observations()
        self.agents = [a for a in self.agents if not (terms[a] or truncs[a])]
        return obs, rewards, terms, truncs, infos

    def render(self):
        if self.render_mode == "rgb_array":
            return self.task.render()
        return None

    def close(self):
        pass
