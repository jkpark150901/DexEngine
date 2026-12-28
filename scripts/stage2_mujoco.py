#!/usr/bin/env python3
"""MuJoCo-only Stage 2 preflight and rollout for an assembled robot scene.

This is the hardware-compatible path for machines without Isaac/RTX. It validates
the MJCF, optionally replays an ``npz`` qpos trajectory, and reports finite-state
and contact metrics. Placement search is deliberately a later layer; this command
first establishes a deterministic MuJoCo scene contract.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import mujoco
import numpy as np


def load_qpos(path: Path, nq: int) -> np.ndarray:
    z = np.load(path, allow_pickle=False)
    if "qpos" not in z:
        raise ValueError(f"{path}: expected qpos array")
    q = np.asarray(z["qpos"], dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != nq:
        raise ValueError(f"{path}: qpos shape {q.shape}, expected (T, {nq})")
    return q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, default=Path("assets/robots/rby1/mujoco/rby1_dg5f_s.xml"))
    ap.add_argument("--qpos", type=Path, help="optional NPZ containing qpos[T,nq]")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--settle-steps", type=int, default=0)
    ap.add_argument("--ctrl", type=float, default=0.0)
    ap.add_argument("--out", type=Path, help="save rollout qpos/qvel for web playback")
    ap.add_argument("--demo-motion", action="store_true", help="move one arm for a viewer smoke demo; not arm IK")
    args = ap.parse_args()

    scene = args.scene.resolve()
    old_cwd = Path.cwd()
    os.chdir(scene.parent)
    try:
        m = mujoco.MjModel.from_xml_path(scene.name)
    finally:
        os.chdir(old_cwd)
    d = mujoco.MjData(m)
    states, velocities = [], []
    print(f"[stage2-mj] scene={args.scene} nq={m.nq} nv={m.nv} nu={m.nu} bodies={m.nbody} geoms={m.ngeom}")

    if args.qpos:
        q = load_qpos(args.qpos, m.nq)
        print(f"[stage2-mj] replay_frames={len(q)}")
        for i, row in enumerate(q):
            d.qpos[:] = row
            d.qvel[:] = 0
            mujoco.mj_forward(m, d)
            states.append(d.qpos.copy())
            velocities.append(d.qvel.copy())
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.xpos).all():
                raise RuntimeError(f"non-finite state at frame {i}")
            for _ in range(max(0, args.settle_steps)):
                d.ctrl[:] = args.ctrl
                mujoco.mj_step(m, d)
        print(f"[stage2-mj] replay_ok final_time={d.time:.6f}")
    else:
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        d.ctrl[:] = args.ctrl
        demo_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_arm_3_act") if args.demo_motion else -1
        if args.demo_motion and demo_act < 0:
            raise RuntimeError("right_arm_3_act is missing")
        for i in range(max(0, args.steps)):
            if demo_act >= 0:
                d.ctrl[demo_act] = 0.35 * np.sin(2 * np.pi * i / args.steps)
            mujoco.mj_step(m, d)
            states.append(d.qpos.copy())
            velocities.append(d.qvel.copy())
        print(f"[stage2-mj] smoke_ok steps={args.steps} time={d.time:.6f}")

    contacts = int(d.ncon)
    max_pen = 0.0
    for i in range(d.ncon):
        max_pen = max(max_pen, max(0.0, -float(d.contact[i].dist)))
    print(f"[stage2-mj] contacts={contacts} max_penetration_m={max_pen:.6g} finite={np.isfinite(d.qpos).all()}")
    if not np.isfinite(d.qpos).all() or not np.isfinite(d.xpos).all():
        return 1
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, qpos=np.asarray(states), qvel=np.asarray(velocities), dt=m.opt.timestep)
        print(f"[stage2-mj] rollout={args.out} frames={len(states)} demo_motion={args.demo_motion}")
    print("[stage2-mj] DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
