"""Reward terms for the MuJoCo-warp residual env.

Each term below re-derives the exp(-k * error) formula of the matching Isaac Lab reward class against MuJoCo state
instead of PhysX tensors; the file-level docstring of each function names the class it stands in for
(``dexengine/rl/tasks/mdp/rewards/tracking.py``, ``tracking_base.py``, ``task.py``). ``k`` defaults are copied
verbatim from those classes. The contact term has no Isaac Lab equivalent reused as-is: the original
``contact_grasp``/``contact_match``/``contact_closure`` reward families need ground-truth per-fingertip contact
labels from retargeting (``contact_mano_right.npz``), which this DexCanvas clip does not have
(docs/dexcanvas_mujoco_stages.md: "contact_labels: false"). The term here instead reads MuJoCo's own live contact
buffer directly: a simplified, un-labelled "is the right hand touching the object" signal, not a port of those
label-matched rewards.
"""
from __future__ import annotations

import mujoco
import torch

from dexengine.rl.mjwarp import observations as _obs

_FINGERTIP_K = (100.0, 90.0, 80.0, 60.0, 60.0)  # thumb, index, middle, ring, pinky — RewardThumbTip..RewardPinkyTip
_EEF_POS_K = 40.0  # RewardEefPos
_EEF_ROT_K = 3.0  # RewardEefRot
_LEVEL1_K = 50.0  # RewardLevel1
_LEVEL2_K = 40.0  # RewardLevel2
_OBJ_POS_K = 80.0  # task.RewardObjPos — "the dominant task reward"
_OBJ_ROT_K = 3.0  # task.RewardObjRot
_OBJ_VEL_K = 1.0  # task.RewardObjVel
_OBJ_ANGVEL_K = 1.0  # task.RewardObjAngVel
_CONTACT_DIST_M = 0.002  # "touching" threshold, matches the 2mm tolerance in check_stage2_mujoco_collisions.py


def _quat_geodesic_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    dot = torch.sum(q1 * q2, dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


def _ensure_contact_masks(env) -> None:
    if hasattr(env, "_is_object_geom"):
        return
    m = env.mj_model
    body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    is_object_body = torch.zeros(m.nbody, dtype=torch.bool, device=env.device)
    is_object_body[env._object_body_id] = True
    is_right_hand_body = torch.as_tensor(
        [n.startswith("right_") for n in body_names], dtype=torch.bool, device=env.device
    )
    geom_bodyid = torch.as_tensor(m.geom_bodyid, dtype=torch.long, device=env.device)
    env._is_object_geom = is_object_body[geom_bodyid]
    env._is_right_hand_geom = is_right_hand_body[geom_bodyid]


def _contact_count(env) -> torch.Tensor:
    """(nworld,) count of active right-hand<->object contacts closer than ``_CONTACT_DIST_M``."""
    import warp as wp

    _ensure_contact_masks(env)
    geom = wp.to_torch(env.wd.contact.geom).long()
    dist = wp.to_torch(env.wd.contact.dist)
    worldid = wp.to_torch(env.wd.contact.worldid).long()
    nacon = wp.to_torch(env.wd.nacon)[0]
    naconmax = geom.shape[0]
    valid = torch.arange(naconmax, device=env.device) < nacon
    g0, g1 = geom[:, 0], geom[:, 1]
    pair = (env._is_object_geom[g0] & env._is_right_hand_geom[g1]) | (
        env._is_object_geom[g1] & env._is_right_hand_geom[g0]
    )
    touching = valid & pair & (dist < _CONTACT_DIST_M)
    counts = torch.zeros(env.num_envs, device=env.device)
    if touching.any():
        counts.index_add_(0, worldid[touching], torch.ones(touching.sum(), device=env.device))
    return counts


def compute(env, action_rate_bonus: torch.Tensor, action_rate_weight: float) -> torch.Tensor:
    _obs._ensure_cached_ids(env)
    phase = env.phase

    # tracking.RewardEefPos / RewardEefRot
    wrist_pos, wrist_quat = _obs.current_wrist_pose(env)
    ref_wrist_pos = env.ref.wrist_pos[phase]
    ref_wrist_quat = env.ref.wrist_quat[phase]
    r_eef_pos = torch.exp(-_EEF_POS_K * torch.norm(wrist_pos - ref_wrist_pos, dim=-1))
    r_eef_rot = torch.exp(-_EEF_ROT_K * _quat_geodesic_angle(wrist_quat, ref_wrist_quat))

    # tracking.RewardThumbTip..RewardPinkyTip
    fingertip = _obs.current_fingertip_pos(env)  # (N, 5, 3)
    ref_fingertip = env.ref.fingertip_pos[phase]
    tip_err = torch.norm(fingertip - ref_fingertip, dim=-1)  # (N, 5)
    k_tip = torch.as_tensor(_FINGERTIP_K, device=env.device)
    r_fingertips = torch.exp(-k_tip.unsqueeze(0) * tip_err).mean(dim=-1)

    # tracking.RewardLevel1 / RewardLevel2
    import warp as wp

    xpos = wp.to_torch(env.wd.xpos)
    level1 = xpos[:, env._level1_body_ids, :]
    level2 = xpos[:, env._level2_body_ids, :]
    ref_level1 = env.ref.level1_pos[phase]
    ref_level2 = env.ref.level2_pos[phase]
    r_level1 = torch.exp(-_LEVEL1_K * torch.norm(level1 - ref_level1, dim=-1).mean(dim=-1))
    r_level2 = torch.exp(-_LEVEL2_K * torch.norm(level2 - ref_level2, dim=-1).mean(dim=-1))

    # task.RewardObjPos / RewardObjRot / RewardObjVel / RewardObjAngVel
    obj_pos, obj_quat = _obs.current_object_pose(env)
    obj_dof_adr = env._object_dof_adr
    qvel = wp.to_torch(env.wd.qvel)
    obj_linvel = qvel[:, obj_dof_adr:obj_dof_adr + 3]
    obj_angvel = qvel[:, obj_dof_adr + 3:obj_dof_adr + 6]
    r_obj_pos = torch.exp(-_OBJ_POS_K * torch.norm(obj_pos - env.ref.object_pos[phase], dim=-1))
    r_obj_rot = torch.exp(-_OBJ_ROT_K * _quat_geodesic_angle(obj_quat, env.ref.object_quat[phase]))
    r_obj_vel = torch.exp(-_OBJ_VEL_K * torch.norm(obj_linvel - env.ref.object_linvel[phase], dim=-1))
    r_obj_angvel = torch.exp(-_OBJ_ANGVEL_K * torch.norm(obj_angvel - env.ref.object_angvel[phase], dim=-1))

    # simplified contact/object-grasp term (see module docstring)
    contact_n = _contact_count(env)
    r_contact = torch.tanh(contact_n / 3.0)

    terms = torch.stack(
        [r_eef_pos, r_eef_rot, r_fingertips, r_level1, r_level2, r_obj_pos, r_obj_rot, r_obj_vel, r_obj_angvel],
        dim=-1,
    )
    reward = terms.mean(dim=-1) + 0.2 * r_contact + action_rate_weight * action_rate_bonus
    return reward
