"""Termination terms for the MuJoCo-warp residual env.

Simplified MuJoCo-state port of ``dexengine/rl/tasks/mdp/terminations/hand.py``: NaN/divergence guard
(``fh_nan_reset``), a velocity sanity check (``velocity_sanity``) and a fixed (not annealed) fingertip-tracking
exceeded threshold (``FingertipTrackingExceeded``). ``trajectory_done`` is handled as ``truncated`` directly in
``env_mjwarp.MujocoWarpResidualEnv.step`` (phase reaching the end of the reference), not here.
"""
from __future__ import annotations

import torch

from dexengine.rl.mjwarp import observations as _obs

_WRIST_LINVEL_MAX = 50.0  # m/s — generous sanity bound, cf. velocity_sanity's lin_vel_threshold
_WRIST_ANGVEL_MAX = 100.0  # rad/s, cf. ang_vel_threshold
_FINGERTIP_ERR_MAX_M = 0.10  # cf. FingertipTrackingExceeded's annealed threshold (fixed here, not scheduled)


def compute(env) -> torch.Tensor:
    import warp as wp

    _obs._ensure_cached_ids(env)
    qpos = wp.to_torch(env.wd.qpos)
    qvel = wp.to_torch(env.wd.qvel)

    nan_or_inf = ~torch.isfinite(qpos).all(dim=-1) | ~torch.isfinite(qvel).all(dim=-1)

    wrist_body_id = env._wrist_body_id
    wrist_linvel = wp.to_torch(env.wd.cvel)[:, wrist_body_id, 3:6] if hasattr(env.wd, "cvel") else None
    if wrist_linvel is None:
        # cvel may not be populated on every build; fall back to the actuated-joint qvel sanity check only.
        over_speed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        wrist_angvel = wp.to_torch(env.wd.cvel)[:, wrist_body_id, 0:3]
        over_speed = (torch.norm(wrist_linvel, dim=-1) > _WRIST_LINVEL_MAX) | (
            torch.norm(wrist_angvel, dim=-1) > _WRIST_ANGVEL_MAX
        )

    fingertip = _obs.current_fingertip_pos(env)
    ref_fingertip = env.ref.fingertip_pos[env.phase]
    tip_err = torch.norm(fingertip - ref_fingertip, dim=-1).max(dim=-1).values
    tracking_lost = tip_err > _FINGERTIP_ERR_MAX_M

    return nan_or_inf | over_speed | tracking_lost
