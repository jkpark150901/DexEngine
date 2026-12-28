#!/usr/bin/env python3
"""Signed-distance collision audit of a grounded Stage-2 MuJoCo reference.

Checks all saved poses, including hand proxy geoms whose collision masks are 0.
This audit does not replace DexEngine's URDF surface-ruler guard.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexengine.placement.collision.core import ARM_OVERLAP_MAX_MM, DESK_SURF_PEN_MM
from dexengine.placement.collision.torso import TORSO_OVERLAP_MAX_MM
from stage2_mujoco_ground import model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', type=Path, default=Path('assets/robots/rby1/mujoco/rby1_dg5f_s_dexcanvas.xml'))
    ap.add_argument('--trajectory', type=Path, default=Path('runs/mujoco_stage_web/stage2_grounded.npz'))
    ap.add_argument('--out', type=Path, default=Path('runs/mujoco_stage_web/stage2_collision_report.json'))
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--subdiv', type=int, default=8, help='samples per frame interval, including its left endpoint')
    a = ap.parse_args()
    if a.stride < 1 or a.subdiv < 1:
        ap.error('--stride and --subdiv must be >= 1')
    m = model(a.scene)
    d = mj.MjData(m)
    q = np.load(a.trajectory, allow_pickle=False)['qpos']
    if q.ndim != 2 or q.shape[1] != m.nq:
        raise ValueError(f'qpos shape {q.shape} != (T, {m.nq})')
    body = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) or '' for i in range(m.ngeom)]
    name = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, i) or f'geom#{i}' for i in range(m.ngeom)]
    def group(prefix, *, enabled=True):
        return [i for i, b in enumerate(body) if b.startswith(prefix) and (not enabled or m.geom_contype[i] != 0)]
    arms = {side: group(f'link_{side}_arm_') for side in ('right', 'left')}
    outer_arms = {side: [i for i in ids if int(body[i].rsplit('_', 1)[-1]) >= 3] for side, ids in arms.items()}
    hands = {side: [i for i, n in enumerate(name) if n.startswith(f'collision_hand_{side}_')] for side in ('right', 'left')}
    torso = group('link_torso_') + group('base')
    desk = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, 'desk_top')]
    obj = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, 'dexcanvas_cube1_geom')]
    if min(desk + obj) < 0 or not all(arms.values()) or not all(hands.values()) or not torso:
        raise ValueError('required collision geometry is missing')
    pairs = {}
    for side in ('right', 'left'):
        for suffix, left, right, limit in (
            ('arm_desk', arms[side], desk, DESK_SURF_PEN_MM),
            ('hand_desk', hands[side], desk, DESK_SURF_PEN_MM),
            ('arm_torso', outer_arms[side], torso, TORSO_OVERLAP_MAX_MM),
            ('hand_torso', hands[side], torso, TORSO_OVERLAP_MAX_MM),
            ('arm_object', arms[side], obj, DESK_SURF_PEN_MM),
            ('hand_object', hands[side], obj, None),
        ):
            pairs[f'{side}_{suffix}'] = (np.array([(i, j) for i in left for j in right], dtype=np.int32), limit)
    pairs['arm_arm'] = (np.array([(i, j) for i in arms['right'] for j in arms['left']], dtype=np.int32), ARM_OVERLAP_MAX_MM)
    pairs['object_desk'] = (np.array([(i, j) for i in obj for j in desk], dtype=np.int32), None)
    results = {key: {'max_penetration_mm': 0., 'frame': None, 'geoms': None,
                     'frames_over_limit': 0, 'frames_in_contact': 0, 'limit_mm': limit}
               for key, (_, limit) in pairs.items()}
    witness = np.empty(6)
    # Body radius is only a broad-phase rejection. The exact signed distance
    # comes from MuJoCo's geom query, including disabled contact geoms.
    checked = 0
    for t in range(0, len(q), a.stride):
      for sub in range(a.subdiv if t + a.stride < len(q) else 1):
        u = sub / a.subdiv
        right = min(t + a.stride, len(q) - 1)
        d.qpos[:] = (1 - u) * q[t] + u * q[right]
        for j in range(m.njnt):
            if m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
                continue
            adr = int(m.jnt_qposadr[j]) + 3
            q0, q1 = q[t, adr:adr+4], q[right, adr:adr+4]
            if np.dot(q0, q1) < 0:
                q1 = -q1
            quat = (1 - u) * q0 + u * q1
            d.qpos[adr:adr+4] = quat / np.linalg.norm(quat)
        d.qvel[:] = 0.
        mj.mj_forward(m, d)
        checked += 1
        for key, (ij, limit) in pairs.items():
            sep = np.linalg.norm(d.geom_xpos[ij[:, 0]] - d.geom_xpos[ij[:, 1]], axis=1)
            near = sep <= m.geom_rbound[ij[:, 0]] + m.geom_rbound[ij[:, 1]] + .002
            depth = 0.
            best = None
            for i, j in ij[near]:
                dist = mj.mj_geomDistance(m, d, int(i), int(j), .1, witness)
                if dist < 0 and -dist > depth:
                    depth, best = -float(dist), (int(i), int(j))
            r = results[key]
            if depth > 0:
                r['frames_in_contact'] += 1
            if limit is not None and depth * 1000 > limit:
                r['frames_over_limit'] += 1
            if depth * 1000 > r['max_penetration_mm']:
                r['max_penetration_mm'] = depth * 1000
                r['frame'] = round(t + u * a.stride, 4)
                r['geoms'] = [name[i] + ' (' + body[i] + ')' for i in best]
      if t % 100 == 0:
          print(f'[collision] {t}/{len(q)}', flush=True)
    verdict = 'FAIL' if any(r['frames_over_limit'] for r in results.values()) else 'PASS'
    report = {'verdict': verdict, 'frames': len(q), 'checked_frames': checked,
              'stride': a.stride, 'subdiv': a.subdiv,
              'note': 'MuJoCo signed-distance audit; not the canonical URDF surface-ruler gate',
              'groups': results}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
