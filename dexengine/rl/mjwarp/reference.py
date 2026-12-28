"""Kinematic reference trajectory for the MuJoCo-warp Stage 3 env.

Loads the Stage-2 grounded qpos trajectory (``scripts/stage2_mujoco_ground.py``'s
output, e.g. ``runs/mujoco_stage_web/stage2_grounded.npz``) and, with a single CPU
``mujoco`` forward-kinematics pass per frame, precomputes every quantity the reward
and observation terms need: fingertip/wrist/knuckle world positions, object pose,
and per-actuator reference ctrl targets. Everything here is plain numpy/torch; no
mujoco_warp import, so it also works as an offline precompute step.

This is the MuJoCo-state analogue of Isaac Lab's ``dexengine/rl/tasks/mdp/trajectory/manager.py``
(``get_reference_body_pos`` / ``get_reference_state``): same "reference-base + residual"
role, recomputed here against this repo's own MuJoCo scene instead of PhysX tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

RIGHT_FINGERTIP_SITES = (
    "right_thumb_tip", "right_index_tip", "right_middle_tip", "right_ring_tip", "right_pinky_tip",
)
# DG5F-S finger joints are right_joint_{finger}_{1..4}_position (finger 1..5, segment 1=proximal .. 4=distal).
# level1/level2 approximate Isaac Lab's tracking_base.py _LEVEL_1_INDICES/_LEVEL_2_INDICES (proximal / intermediate
# body groups) for this hand's own link layout (right_link_{finger}_{segment}), not a literal index match.
RIGHT_LEVEL1_BODIES = tuple(f"right_link_{f}_1" for f in range(1, 6))
RIGHT_LEVEL2_BODIES = tuple(f"right_link_{f}_2" for f in range(1, 6))
WRIST_BODY = "right_dg5f_s"  # hand-mount body at the end of the right arm; stands in for Isaac Lab's palm/virtual wrist
OBJECT_BODY = "dexcanvas_cube1"


def _load_model(scene_path: Path) -> mujoco.MjModel:
    scene_path = scene_path.resolve()
    old = Path.cwd()
    os.chdir(scene_path.parent)
    try:
        return mujoco.MjModel.from_xml_path(scene_path.name)
    finally:
        os.chdir(old)


def _actuator_qpos_adr(m: mujoco.MjModel) -> np.ndarray:
    """qpos address each actuator's target joint reads from (position actuators only; this scene has none other)."""
    out = np.zeros(m.nu, dtype=np.int64)
    for a in range(m.nu):
        joint_id = int(m.actuator_trnid[a, 0])
        out[a] = int(m.jnt_qposadr[joint_id])
    return out


def _actuator_dof_adr(m: mujoco.MjModel) -> np.ndarray:
    """qvel/dof address of each actuator's target joint (differs from its qpos address after a free joint)."""
    out = np.zeros(m.nu, dtype=np.int64)
    for a in range(m.nu):
        joint_id = int(m.actuator_trnid[a, 0])
        out[a] = int(m.jnt_dofadr[joint_id])
    return out


@dataclass
class ReferenceTrajectory:
    frames: int
    dt: float
    qpos: torch.Tensor  # (T, nq)
    qvel: torch.Tensor  # (T, nv)
    ctrl: torch.Tensor  # (T, nu) — reference actuator targets (= reference qpos at each actuator's joint)
    fingertip_pos: torch.Tensor  # (T, 5, 3) right fingertip world positions
    level1_pos: torch.Tensor  # (T, 5, 3)
    level2_pos: torch.Tensor  # (T, 5, 3)
    wrist_pos: torch.Tensor  # (T, 3)
    wrist_quat: torch.Tensor  # (T, 4) wxyz
    object_pos: torch.Tensor  # (T, 3)
    object_quat: torch.Tensor  # (T, 4) wxyz
    object_linvel: torch.Tensor  # (T, 3)
    object_angvel: torch.Tensor  # (T, 3)
    action_qpos_adr: np.ndarray  # qpos index of every actuator's joint, in actuator order
    action_dof_adr: np.ndarray  # qvel/dof index of every actuator's joint, in actuator order


def build_reference(scene_path: Path, reference_npz: Path, device: str | torch.device) -> ReferenceTrajectory:
    m = _load_model(scene_path)
    d = mujoco.MjData(m)
    z = np.load(reference_npz)
    qpos = np.asarray(z["qpos"], dtype=np.float64)  # (T, nq)
    dt = float(z["dt"]) if "dt" in z.files else float(m.opt.timestep)
    t_frames = qpos.shape[0]

    fingertip_sid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in RIGHT_FINGERTIP_SITES]
    if any(s < 0 for s in fingertip_sid):
        raise RuntimeError(f"[mjwarp.reference] missing fingertip site in {scene_path.name}: {RIGHT_FINGERTIP_SITES}")
    level1_bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in RIGHT_LEVEL1_BODIES]
    level2_bid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in RIGHT_LEVEL2_BODIES]
    wrist_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, WRIST_BODY)
    obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
    if wrist_bid < 0 or obj_bid < 0 or any(b < 0 for b in level1_bid + level2_bid):
        raise RuntimeError(f"[mjwarp.reference] missing body in {scene_path.name}")

    fingertip_pos = np.zeros((t_frames, 5, 3))
    level1_pos = np.zeros((t_frames, 5, 3))
    level2_pos = np.zeros((t_frames, 5, 3))
    wrist_pos = np.zeros((t_frames, 3))
    wrist_quat = np.zeros((t_frames, 4))
    object_pos = np.zeros((t_frames, 3))
    object_quat = np.zeros((t_frames, 4))

    for t in range(t_frames):
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(m, d)
        fingertip_pos[t] = d.site_xpos[fingertip_sid]
        level1_pos[t] = d.xpos[level1_bid]
        level2_pos[t] = d.xpos[level2_bid]
        wrist_pos[t] = d.xpos[wrist_bid]
        wrist_quat[t] = d.xquat[wrist_bid]
        object_pos[t] = d.xpos[obj_bid]
        object_quat[t] = d.xquat[obj_bid]

    # Reference qvel via mj_differentiatePos (handles the two free joints' quaternions correctly), last frame repeats.
    qvel = np.zeros((t_frames, m.nv))
    for t in range(t_frames - 1):
        mujoco.mj_differentiatePos(m, qvel[t], dt, qpos[t], qpos[t + 1])
    if t_frames > 1:
        qvel[-1] = qvel[-2]
    obj_joint_id = next(j for j in range(m.njnt) if m.jnt_bodyid[j] == obj_bid)
    obj_dofadr = int(m.jnt_dofadr[obj_joint_id])
    object_linvel = qvel[:, obj_dofadr:obj_dofadr + 3]
    object_angvel = qvel[:, obj_dofadr + 3:obj_dofadr + 6]

    action_qpos_adr = _actuator_qpos_adr(m)
    action_dof_adr = _actuator_dof_adr(m)
    ctrl = qpos[:, action_qpos_adr]  # (T, nu) reference position-actuator targets

    def _t(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    return ReferenceTrajectory(
        frames=t_frames, dt=dt,
        qpos=_t(qpos), qvel=_t(qvel), ctrl=_t(ctrl),
        fingertip_pos=_t(fingertip_pos), level1_pos=_t(level1_pos), level2_pos=_t(level2_pos),
        wrist_pos=_t(wrist_pos), wrist_quat=_t(wrist_quat),
        object_pos=_t(object_pos), object_quat=_t(object_quat),
        object_linvel=_t(object_linvel), object_angvel=_t(object_angvel),
        action_qpos_adr=action_qpos_adr,
        action_dof_adr=action_dof_adr,
    )
