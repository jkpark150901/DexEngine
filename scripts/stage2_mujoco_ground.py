#!/usr/bin/env python3
"""Ground a Stage-1 floating hand clip on RB-Y1 using MuJoCo kinematics.

The velocity stretch and speed verdict call DexEngine's own Stage-2 functions.
The output is a kinematic reference for playback, not a physics rollout.
"""
from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexengine.placement.coords.frames import RZ_CAP2SCENE
from dexengine.placement.gate.checks import speed_ratio
from dexengine.placement.gate.core import (
    GATE_GRASP_BAD_FRAC, GATE_GRASP_ERR_MM, GATE_GRASP_MIN_FRAMES,
    GATE_OBJ_MOVING_MPS, GATE_SPEED_MAX_MAX, GATE_SPEED_P99_MAX,
)
from dexengine.placement.retime import stretch, warp


def model(path: Path) -> mj.MjModel:
    path = path.resolve()
    old = Path.cwd()
    os.chdir(path.parent)
    try:
        return mj.MjModel.from_xml_path(path.name)
    finally:
        os.chdir(old)


def joint(m: mj.MjModel, name: str) -> tuple[int, int, int]:
    j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
    if j < 0:
        raise ValueError(f"missing joint {name}")
    return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), j


def arm_limits(urdf: Path, names: list[str]) -> np.ndarray:
    root = ET.parse(urdf).getroot()
    by_name = {j.get("name"): j for j in root.findall("joint")}
    return np.array([float(by_name[n].find("limit").get("velocity")) for n in names])


def solve(m: mj.MjModel, d: mj.MjData, site: int, qidx: np.ndarray, vidx: np.ndarray,
          limits: np.ndarray, target_p: np.ndarray, target_r: np.ndarray,
          starts: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
    """6D damped least squares with joint clipping and continuous seed selection."""
    jp = np.empty((3, m.nv))
    jr = np.empty((3, m.nv))
    best = (None, np.inf, np.inf, np.inf)
    for seed in starts:
        d.qpos[qidx] = seed
        for _ in range(100):
            mj.mj_forward(m, d)
            epos = target_p - d.site_xpos[site]
            er = (Rotation.from_matrix(target_r) *
                  Rotation.from_matrix(d.site_xmat[site].reshape(3, 3)).inv()).as_rotvec()
            if np.linalg.norm(epos) < .001 and np.linalg.norm(er) < np.deg2rad(.5):
                break
            mj.mj_jacSite(m, d, jp, jr, site)
            J = np.vstack((jp[:, vidx], jr[:, vidx]))
            e = np.r_[epos, er]
            dq = J.T @ np.linalg.solve(J @ J.T + np.diag([.01**2]*6), e)
            d.qpos[qidx] = np.clip(d.qpos[qidx] + np.clip(dq, -.15, .15), limits[:, 0], limits[:, 1])
        mj.mj_forward(m, d)
        pe = float(np.linalg.norm(target_p - d.site_xpos[site]))
        re = float(np.rad2deg((Rotation.from_matrix(target_r) *
                   Rotation.from_matrix(d.site_xmat[site].reshape(3, 3)).inv()).magnitude()))
        score = pe * 1000 + re
        if score < best[3]:
            best = (d.qpos[qidx].copy(), pe, re, score)
        if pe < .001 and re < .5:
            break
    return best[:3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path("data/dexcanvas_v01/processed/dexcanvas/dg5f_s/right/s02__cube1__09__003"))
    ap.add_argument("--scene", type=Path, default=Path("assets/robots/rby1/mujoco/rby1_dg5f_s_dexcanvas.xml"))
    ap.add_argument("--urdf", type=Path, default=Path("assets/robots/rby1/urdf/rby1a_model_v1.2.urdf"))
    ap.add_argument("--out", type=Path, default=Path("runs/mujoco_stage_web/stage2_grounded.npz"))
    ap.add_argument("--safety", type=float, default=stretch.SAFETY)
    ap.add_argument("--max-stretch", type=float, default=3.)
    ap.add_argument("--max-frames", type=int, default=0, help="debug prefix; 0 means whole sequence")
    ap.add_argument("--object-x", type=float, default=-.30, help="placement candidate for first object frame")
    ap.add_argument("--object-y", type=float, default=-.05)
    ap.add_argument("--yaw-deg", type=float, default=-90., help="placement rotation about the first object frame")
    args = ap.parse_args()
    src = model(args.source / "scene_eq.xml")
    dst = model(args.scene)
    sd, dd = mj.MjData(src), mj.MjData(dst)
    z = np.load(args.source / "0/trajectory_kinematic.npz")
    qsrc = z["qpos"][:args.max_frames or None]
    if len(qsrc) < 2:
        raise ValueError("at least two frames are required for retiming")
    names = [f"right_arm_{i}" for i in range(7)]
    qa, va, js = zip(*(joint(dst, n) for n in names))
    qa, va = np.array(qa), np.array(va)
    bounds = dst.jnt_range[list(js)]
    vmax = arm_limits(args.urdf, names)
    finger_names = [mj.mj_id2name(src, mj.mjtObj.mjOBJ_JOINT, j)
                    for j in range(src.njnt) if (mj.mj_id2name(src, mj.mjtObj.mjOBJ_JOINT, j) or '').startswith('right_joint_')]
    fs = np.array([joint(src, n)[0] for n in finger_names])
    fd = np.array([joint(dst, n)[0] for n in finger_names])
    # Read the applied hand speed cap from the same HandSpec owner used by Stage 2.
    from dexengine.placement.collision.hand_surface import finger_budget
    osrc = joint(src, "right_object_joint")[0]
    od = joint(dst, "dexcanvas_cube1")[0] if mj.mj_name2id(dst, mj.mjtObj.mjOBJ_JOINT, 'dexcanvas_cube1') >= 0 else dst.nq - 7
    sid_s = mj.mj_name2id(src, mj.mjtObj.mjOBJ_SITE, "right_palm")
    sid_d = mj.mj_name2id(dst, mj.mjtObj.mjOBJ_SITE, "right_palm")
    # Rz(-90) and one translation are applied to every wrist and object frame.
    scene_r = Rotation.from_euler('z', args.yaw_deg, degrees=True) * RZ_CAP2SCENE
    obj0 = scene_r.apply(qsrc[0, osrc:osrc+3])
    delta = np.array([args.object_x, args.object_y, .8]) - obj0
    out = np.repeat(dst.qpos0[None], len(qsrc), axis=0)
    # The inactive side uses the repository's parked arm and hand pose, not
    # MuJoCo's zero qpos (which folds its fingers through the torso).
    from dexengine.placement.collision.idle_arm import idle_qpos
    from dexengine.placement.collision.hand_surface import rest_finger_q, finger_names
    left_arm = np.array([joint(dst, f'left_arm_{i}')[0] for i in range(7)])
    left_finger = np.array([joint(dst, n)[0] for n in finger_names('dg5f_s', 'left')])
    out[:, left_arm] = idle_qpos('rby1', 'left')
    out[:, left_finger] = rest_finger_q('dg5f_s')
    errors = np.empty((len(qsrc), 2))
    prev = dst.qpos0[qa].copy()
    rng = np.random.default_rng(42)
    for t, row in enumerate(qsrc):
        sd.qpos[:] = row
        mj.mj_forward(src, sd)
        target_p = scene_r.apply(sd.site_xpos[sid_s]) + delta
        target_r = (scene_r * Rotation.from_matrix(sd.site_xmat[sid_s].reshape(3, 3))).as_matrix()
        dd.qpos[:] = out[t]
        dd.qpos[fd] = row[fs]
        starts = [prev, dst.qpos0[qa]]
        if t == 0:
            starts += [rng.uniform(bounds[:, 0], bounds[:, 1]) for _ in range(18)]
        q, pe, re = solve(dst, dd, sid_d, qa, va, bounds, target_p, target_r, starts)
        prev = q
        out[t, qa] = q
        out[t, fd] = row[fs]
        out[t, od:od+3] = scene_r.apply(row[osrc:osrc+3]) + delta
        out[t, od+3:od+7] = (scene_r * Rotation.from_quat(row[osrc+3:osrc+7], scalar_first=True)).as_quat(scalar_first=True)
        errors[t] = pe, re
        if t % 100 == 0:
            print(f"[IK] {t}/{len(qsrc)} pos={pe*1000:.1f}mm rot={re:.1f}deg", flush=True)
    budget = vmax * stretch.FRAME_DT
    fb = finger_budget('dg5f_s')
    if len(fb) != len(fd):
        raise ValueError(f"finger budget length {len(fb)} != joints {len(fd)}")
    floor = stretch.stretch_profile(out[:, fd], fb, args.safety)
    s = stretch.stretch_profile(out[:, qa], budget, args.safety, floor)
    total = float(s.mean())
    tau = np.r_[0., np.cumsum(s * stretch.FRAME_DT)]
    new_t = np.arange(int(np.ceil(tau[-1] / stretch.FRAME_DT)) + 1) * stretch.FRAME_DT
    new_t[-1] = min(new_t[-1], tau[-1])
    qr = warp._resample(out, tau, new_t, [(od+3, od+7)])
    er = np.column_stack([np.interp(new_t, tau, errors[:, k]) for k in range(2)])
    rp, rm, _, _, why = speed_ratio(qr[:, qa], budget, qr[:, fd], fb)
    moving = np.r_[False, np.linalg.norm(np.diff(qr[:, od:od+2], axis=0), axis=1) / stretch.FRAME_DT > GATE_OBJ_MOVING_MPS]
    contact_file = args.source / '0/contact_mano_right.npz'
    grasp_bad = None
    if contact_file.exists():
        c = np.load(contact_file)['contact'].any(axis=(1, 2)).astype(float)
        contact = np.interp(new_t, tau, c) >= .5
        mask = moving & contact
        grasp_bad = float((er[mask, 0] * 1000 > GATE_GRASP_ERR_MM).mean()) if mask.sum() >= GATE_GRASP_MIN_FRAMES else 0.
    ik_ok = bool(np.percentile(er[:, 0], 99) <= .03)
    gate = 'ERROR' if why or grasp_bad is None else 'PASS' if ik_ok and rp <= GATE_SPEED_P99_MAX and rm <= GATE_SPEED_MAX_MAX and grasp_bad <= GATE_GRASP_BAD_FRAC and total <= args.max_stretch else 'FAIL'
    report = dict(gate=gate, source_frames=len(qsrc), frames=len(qr), stretch=total,
                  speed_p99=rp, speed_max=rm, grasp_bad_fraction=grasp_bad, ik_ok=ik_ok,
                  object_xy=[args.object_x, args.object_y], yaw_deg=args.yaw_deg,
                  ik_pos_p99_mm=float(np.percentile(er[:, 0], 99)*1000),
                  ik_pos_max_mm=float(er[:, 0].max()*1000),
                  ik_rot_p99_deg=float(np.percentile(er[:, 1], 99)),
                  contact_labels=contact_file.exists(),
                  note='MuJoCo speed/grasp gate only; Isaac collision and placement guards are not evaluated')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, qpos=qr, dt=stretch.FRAME_DT, retime_tau=tau,
                        wrist_pos_error=er[:, 0], wrist_rot_error_deg=er[:, 1])
    args.out.with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if gate == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
