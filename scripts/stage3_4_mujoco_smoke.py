#!/usr/bin/env python3
"""CPU MuJoCo smoke tests for the Stage 3/4 contracts.

Stage 3 here is intentionally a backend smoke test, not a replacement PPO task:
it verifies vector-like reset/step/observation/reward/termination. Stage 4
verifies that a rollout can be serialized and read back without Isaac/Kit.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os

import mujoco
import numpy as np


def make_model(path: Path):
    old = Path.cwd()
    os.chdir(path.resolve().parent)
    try:
        return mujoco.MjModel.from_xml_path(path.resolve().name)
    finally:
        os.chdir(old)


def observation(m, d) -> np.ndarray:
    # Compact backend-neutral observation: robot state plus fingertip positions.
    tip = []
    for name in ("right_thumb_tip", "right_index_tip", "right_middle_tip", "right_ring_tip", "right_pinky_tip",
                 "left_thumb_tip", "left_index_tip", "left_middle_tip", "left_ring_tip", "left_pinky_tip"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid < 0:
            raise RuntimeError(f"missing fingertip site: {name}")
        tip.extend(d.site_xpos[sid])
    return np.concatenate((d.qpos, d.qvel, np.asarray(tip, dtype=np.float64)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, default=Path("assets/robots/rby1/mujoco/rby1_dg5f_s.xml"))
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("/tmp/dexengine_mujoco_stage4_smoke.npz"))
    args = ap.parse_args()

    m = make_model(args.scene)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    obs0 = observation(m, d)
    qpos, qvel, obs, rewards = [], [], [], []
    rng = np.random.default_rng(7)
    for _ in range(args.steps):
        action = rng.normal(0.0, 0.02, size=m.nu)
        d.ctrl[:] = action
        mujoco.mj_step(m, d)
        o = observation(m, d)
        # Smoke reward: keep state bounded and reward stable fingertips.
        reward = float(np.exp(-0.01 * np.linalg.norm(d.qvel)) - 1e-4 * np.linalg.norm(d.qpos))
        qpos.append(d.qpos.copy())
        qvel.append(d.qvel.copy())
        obs.append(o)
        rewards.append(reward)
    qpos = np.asarray(qpos)
    qvel = np.asarray(qvel)
    obs = np.asarray(obs)
    rewards = np.asarray(rewards)
    done = bool(not np.isfinite(obs).all() or not np.isfinite(rewards).all())
    print(f"[stage3-mj] reset_obs={obs0.shape} step_obs={obs.shape[1:]} steps={args.steps} "
          f"reward_mean={rewards.mean():.6f} done={done}")
    if done:
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, qpos=qpos, qvel=qvel, observation=obs, reward=rewards, dt=m.opt.timestep)
    z = np.load(args.out, allow_pickle=False)
    ok = z["qpos"].shape == qpos.shape and np.allclose(z["reward"], rewards)
    print(f"[stage4-mj] wrote={args.out} qpos={z['qpos'].shape} obs={z['observation'].shape} reload_ok={ok}")
    print("[stage3-mj] DONE" if not done else "[stage3-mj] FAIL")
    print("[stage4-mj] DONE" if ok else "[stage4-mj] FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
