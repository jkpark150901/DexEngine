"""Observation term for the MuJoCo-warp residual env.

MuJoCo-state analogue of Isaac Lab's ``dexengine/rl/tasks/mdp/observations/hand.py``: robot joint state, fingertip
positions, object pose/velocity and near-future reference values, concatenated into one vector per world. The exact
item set and ordering differ from the Isaac Lab observation (this task is right-hand-only and reads MuJoCo state
directly instead of PhysX articulation views); the categories of information are the same.
"""
from __future__ import annotations

import mujoco
import torch

LOOKAHEAD_FRAMES = 5


def wp_site_xpos(env) -> torch.Tensor:
    import warp as wp

    return wp.to_torch(env.wd.site_xpos)


def wp_body_xpos(env) -> torch.Tensor:
    import warp as wp

    return wp.to_torch(env.wd.xpos)


def wp_body_xquat(env) -> torch.Tensor:
    import warp as wp

    return wp.to_torch(env.wd.xquat)


def current_fingertip_pos(env) -> torch.Tensor:
    """(nworld, 5, 3) current right fingertip world positions."""
    ids = env._fingertip_site_ids
    return wp_site_xpos(env)[:, ids, :]


def current_wrist_pose(env) -> tuple[torch.Tensor, torch.Tensor]:
    bid = env._wrist_body_id
    return wp_body_xpos(env)[:, bid, :], wp_body_xquat(env)[:, bid, :]


def current_object_pose(env) -> tuple[torch.Tensor, torch.Tensor]:
    bid = env._object_body_id
    return wp_body_xpos(env)[:, bid, :], wp_body_xquat(env)[:, bid, :]


def _ensure_cached_ids(env) -> None:
    if hasattr(env, "_fingertip_site_ids"):
        return
    from dexengine.rl.mjwarp.reference import (
        OBJECT_BODY, RIGHT_FINGERTIP_SITES, RIGHT_LEVEL1_BODIES, RIGHT_LEVEL2_BODIES, WRIST_BODY,
    )

    m = env.mj_model
    env._fingertip_site_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in RIGHT_FINGERTIP_SITES]
    env._wrist_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, WRIST_BODY)
    env._object_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
    env._level1_body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in RIGHT_LEVEL1_BODIES]
    env._level2_body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in RIGHT_LEVEL2_BODIES]
    obj_joint_id = next(j for j in range(m.njnt) if m.jnt_bodyid[j] == env._object_body_id)
    env._object_dof_adr = int(m.jnt_dofadr[obj_joint_id])


def compute(env) -> torch.Tensor:
    _ensure_cached_ids(env)
    import warp as wp

    qpos = wp.to_torch(env.wd.qpos)
    qvel = wp.to_torch(env.wd.qvel)
    act_qpos_adr = torch.as_tensor(env.ref.action_qpos_adr[env.action_actuator_ids], device=env.device)
    act_dof_adr = torch.as_tensor(env.ref.action_dof_adr[env.action_actuator_ids], device=env.device)

    cur_q = qpos[:, act_qpos_adr]  # (N, 27)
    cur_dq = qvel[:, act_dof_adr]  # (N, 27)

    phase = env.phase
    lookahead = torch.clamp(phase + LOOKAHEAD_FRAMES, max=env.ref.frames - 1)
    ref_q = env.ref.qpos[phase][:, act_qpos_adr]  # (N, 27)
    ref_q_future = env.ref.qpos[lookahead][:, act_qpos_adr]  # (N, 27)

    fingertip = current_fingertip_pos(env).reshape(env.num_envs, -1)  # (N, 15)
    ref_fingertip = env.ref.fingertip_pos[phase].reshape(env.num_envs, -1)

    wrist_pos, wrist_quat = current_wrist_pose(env)
    obj_pos, obj_quat = current_object_pose(env)

    ref_obj_pos = env.ref.object_pos[phase]
    ref_obj_quat = env.ref.object_quat[phase]
    ref_obj_linvel = env.ref.object_linvel[phase]
    ref_obj_angvel = env.ref.object_angvel[phase]

    phase_frac = (phase.float() / max(env.episode_length, 1)).unsqueeze(-1)

    return torch.cat(
        [
            cur_q, cur_dq,
            ref_q, ref_q_future,
            fingertip, ref_fingertip,
            wrist_pos, wrist_quat,
            obj_pos, obj_quat,
            ref_obj_pos, ref_obj_quat, ref_obj_linvel, ref_obj_angvel,
            phase_frac,
        ],
        dim=-1,
    ).to(torch.float32)


def observation_dim(env) -> int:
    return int(compute(env).shape[-1])
