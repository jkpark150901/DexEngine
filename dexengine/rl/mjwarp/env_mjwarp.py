"""GPU-batched MuJoCo-warp residual-tracking env for Stage 3.

Replaces Isaac Lab's PhysX ``ManagerBasedRLEnv`` (``dexengine/rl/tasks/env.py`` and friends) for this task: a single
MJCF model (RB-Y1 + DG5F-S + the DexCanvas cube) is stepped for ``nworld`` worlds at once with
``mujoco_warp.step``. The learned action is a residual on top of the Stage-2 grounded reference trajectory
(``dexengine/rl/mjwarp/reference.py``) — same "reference-base + residual" action design as
``dexengine/rl/tasks/floating_hand/action.py`` / ``mdp/actions/arm_ik.py``, reimplemented for MuJoCo position
actuators instead of a PhysX wrist wrench.

Only the right arm (7) + right hand (20) actuators are under policy control (27-dim action); every other actuator
(torso, head, wheels, left arm/hand) is held at its reference ctrl target every step, matching the "오른팔만" scope
of this task.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import gymnasium as gym
import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from dexengine.rl.mjwarp import observations as _obs
from dexengine.rl.mjwarp import rewards as _rew
from dexengine.rl.mjwarp import terminations as _term
from dexengine.rl.mjwarp.reference import build_reference

_ACTION_ACTUATOR_RE = re.compile(r"^right_arm_\d+_act$|^right_joint_\d+_\d+_position$")


def _load_mj_model(scene_path: Path) -> mujoco.MjModel:
    scene_path = scene_path.resolve()
    old = Path.cwd()
    os.chdir(scene_path.parent)
    try:
        model = mujoco.MjModel.from_xml_path(scene_path.name)
    finally:
        os.chdir(old)
    _enable_right_hand_collision(model)
    return model


def _enable_right_hand_collision(model: mujoco.MjModel) -> None:
    """The DG5F-S hand MJCF ships with every hand geom's ``contype``/``conaffinity`` zeroed out (both
    hands, all 42 bodies) — i.e. the hand cannot physically contact anything, including the DexCanvas
    object, in stock MuJoCo. Only everything else (torso/arm/base, contype=conaffinity=1) collides.
    Turn collision on between the right hand and the object only (left hand and this task's scope
    stop at the right side; re-enabling full hand self-collision is a separate, likely-deliberate
    decision by the asset's authors that this does not touch): give the right-hand geoms a private
    ``contype`` bit and the object a matching ``conaffinity`` bit. A MuJoCo contact needs
    ``(contype_A & conaffinity_B) or (contype_B & conaffinity_A)``; since the hand's own
    ``conaffinity`` and the object's own ``contype`` are left untouched, this activates hand<->object
    contacts without creating any hand<->hand (finger self-collision) or object<->rest-of-robot pairs.
    """
    # Each hand link also carries 2-4 duplicate visual mesh geoms (groups 0/1) alongside the single
    # curated collision proxy ("collision_hand_right_<finger>_0", group 3: a capsule per finger, a
    # box for the palm). Only enable the curated proxies — turning on every mesh duplicate too made
    # each link contact the object through 4-5 redundant, slightly-offset geoms at once, which
    # overloaded the solver (30 iterations) and let the cube sink visibly into the desk under the
    # hand's press instead of staying rigid.
    hand_bit = 1 << 2
    for gid in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if geom_name and geom_name.startswith("collision_hand_right_"):
            model.geom_contype[gid] |= hand_bit
    for gid in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if geom_name == "dexcanvas_cube1_geom":
            model.geom_conaffinity[gid] |= hand_bit


class MujocoWarpResidualEnv:
    """Batched residual-tracking env. ``reset()``/``step()`` already match skrl's torch env contract
    (``skrl.envs.wrappers.torch.base.Wrapper``): no separate gym VectorEnv layer is needed."""

    def __init__(
        self,
        scene_path: Path,
        reference_npz: Path,
        nworld: int,
        device: str = "cuda:0",
        max_residual: float = 0.15,
        init_noise_std: float = 0.01,
        action_rate_weight: float = 0.3,
        episode_length: int | None = None,
    ):
        self.device = torch.device(device)
        self.num_envs = nworld
        self.max_residual = float(max_residual)
        self.init_noise_std = float(init_noise_std)
        self.action_rate_weight = float(action_rate_weight)

        mj_model = _load_mj_model(scene_path)
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, mj_data)
        self.mj_model = mj_model

        names = [mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(mj_model.nu)]
        self.action_actuator_ids = np.array(
            [i for i, n in enumerate(names) if n and _ACTION_ACTUATOR_RE.match(n)], dtype=np.int64
        )
        if self.action_actuator_ids.size == 0:
            raise RuntimeError("[mjwarp.env] no right arm/hand actuators matched in the scene")
        self.action_actuator_ids_t = torch.as_tensor(self.action_actuator_ids, device=self.device)
        self.act_dim = int(self.action_actuator_ids.size)

        ctrlrange = mj_model.actuator_ctrlrange  # (nu, 2)
        self.ctrlrange = torch.as_tensor(ctrlrange, dtype=torch.float32, device=self.device)

        self.ref = build_reference(scene_path, reference_npz, self.device)
        self.episode_length = int(episode_length or (self.ref.frames - 1))

        self.wm = mjw.put_model(mj_model)
        self.wd = mjw.put_data(mj_model, mj_data, nworld=nworld)

        self.qpos = wp.to_torch(self.wd.qpos)
        self.qvel = wp.to_torch(self.wd.qvel)
        self.ctrl = wp.to_torch(self.wd.ctrl)

        self.phase = torch.zeros(nworld, dtype=torch.long, device=self.device)
        self.prev_residual = torch.zeros(nworld, self.act_dim, device=self.device)

        obs_dim = _obs.observation_dim(self)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.act_dim,), dtype=np.float32)
        self.state_space = None

        self._reset_idx(torch.arange(nworld, device=self.device))

    # -- skrl Wrapper contract -------------------------------------------------
    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return _obs.compute(self), {}

    def step(self, actions: torch.Tensor):
        residual = torch.clamp(actions, -1.0, 1.0) * self.max_residual
        ref_ctrl = self.ref.ctrl[self.phase]  # (nworld, nu)
        full_ctrl = ref_ctrl.clone()
        full_ctrl[:, self.action_actuator_ids_t] = (
            ref_ctrl[:, self.action_actuator_ids_t] + residual
        )
        lo = self.ctrlrange[:, 0].unsqueeze(0)
        hi = self.ctrlrange[:, 1].unsqueeze(0)
        full_ctrl = torch.clamp(full_ctrl, lo, hi)
        self.ctrl.copy_(full_ctrl)

        mjw.step(self.wm, self.wd)
        self.phase = torch.clamp(self.phase + 1, max=self.ref.frames - 1)

        action_rate = torch.exp(-1.0 * torch.norm(residual - self.prev_residual, dim=-1))
        reward = _rew.compute(self, action_rate_bonus=action_rate, action_rate_weight=self.action_rate_weight)
        self.prev_residual = residual

        terminated = _term.compute(self)
        truncated = self.phase >= (self.episode_length)
        done = terminated | truncated
        reset_ids = done.nonzero(as_tuple=True)[0]
        obs = _obs.compute(self)
        info = {}
        if reset_ids.numel() > 0:
            self._reset_idx(reset_ids)
            obs = _obs.compute(self)  # re-read post-reset state for the envs that just restarted
        # skrl's memory expects (num_envs, 1) for scalar-per-env quantities.
        return obs, reward.unsqueeze(-1), terminated.unsqueeze(-1), truncated.unsqueeze(-1), info

    def render(self, *args, **kwargs):
        return None

    def close(self):
        return None

    # -- internals ---------------------------------------------------------
    def _reset_idx(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[ids] = True
        mjw.reset_data(self.wm, self.wd, reset=wp.from_torch(mask))

        frame0_qpos = self.ref.qpos[0].unsqueeze(0).expand(ids.numel(), -1).clone()
        frame0_qvel = torch.zeros(ids.numel(), self.ref.qvel.shape[-1], device=self.device)
        noise = torch.randn(ids.numel(), self.act_dim, device=self.device) * self.init_noise_std
        frame0_qpos[:, torch.as_tensor(self.ref.action_qpos_adr[self.action_actuator_ids], device=self.device)] += (
            noise
        )
        self.qpos[ids] = frame0_qpos
        self.qvel[ids] = frame0_qvel
        self.ctrl[ids] = self.ref.ctrl[0].unsqueeze(0).expand(ids.numel(), -1)
        mjw.forward(self.wm, self.wd)

        self.phase[ids] = 0
        self.prev_residual[ids] = 0.0
