"""Thin skrl ``Wrapper`` around :class:`MujocoWarpResidualEnv`.

Stands in for ``isaaclab_rl.skrl.SkrlVecEnvWrapper`` (``dexengine/rl/train/env_build.py``): the raw env's
``reset()``/``step()`` already return exactly what ``skrl.envs.wrappers.torch.base.Wrapper`` expects (torch
tensors, same tuple shapes), so this class only has to exist for skrl's trainers to recognize it as a wrapped env.
"""
from __future__ import annotations

import torch

from skrl.envs.wrappers.torch.base import Wrapper


class MujocoWarpWrapper(Wrapper):
    def reset(self):
        return self._env.reset()

    def step(self, actions: torch.Tensor):
        return self._env.step(actions)

    def state(self):
        raise NotImplementedError

    def render(self, *args, **kwargs):
        return self._env.render(*args, **kwargs)

    def close(self) -> None:
        self._env.close()
