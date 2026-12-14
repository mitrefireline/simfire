"""Reinforcement learning on SimFire: resources building line against a fire.

Needs the ``rl`` extra (``pip install simfire[rl]``) for the environments.

>>> from simfire.rl import FireEnv
>>> env = FireEnv(size=48)
>>> obs, info = env.reset(seed=0)
>>> obs["grid"].shape
(8, 48, 48)
"""

from simfire.rl.mincut import MinCutPolicy
from simfire.rl.policies import ContourPolicy, NoAction, PerimeterPolicy, RandomPolicy, evaluate
from simfire.rl.task import RESOURCES, FireTask, Resource, TaskConfig

__all__ = [
    "RESOURCES",
    "ContourPolicy",
    "FireEnv",
    "FireParallelEnv",
    "FireTask",
    "MinCutPolicy",
    "NoAction",
    "PerimeterPolicy",
    "RandomPolicy",
    "Resource",
    "TaskConfig",
    "evaluate",
]


def __getattr__(name: str):
    # The environments import gymnasium; load them only when asked for.
    if name in ("FireEnv", "FireParallelEnv"):
        from simfire.rl import env

        return getattr(env, name)
    raise AttributeError(name)
