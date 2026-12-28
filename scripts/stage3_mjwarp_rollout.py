#!/usr/bin/env python3
"""Roll out a trained MuJoCo-warp Stage 3 skrl checkpoint and save a qpos/qvel trajectory.

Builds the same policy network as ``scripts/stage3_mujoco_rl.py``, loads a saved
``agent_*.pt``/``best_agent.pt`` checkpoint into it, runs a single-world rollout on the
``MujocoWarpResidualEnv``, and writes ``qpos``/``qvel`` (shape ``(steps, nq)``/``(steps, nv)``)
to an npz in the same format ``scripts/view_stage1_mjviser.py`` already knows how to play back.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model

from dexengine.rl.mjwarp import terminations as _term
from dexengine.rl.mjwarp.env_mjwarp import MujocoWarpResidualEnv
from dexengine.rl.mjwarp.wrapper_gym import MujocoWarpWrapper


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, default=Path("assets/robots/rby1/mujoco/rby1_dg5f_s_dexcanvas.xml"))
    ap.add_argument("--reference-npz", type=Path, default=Path("runs/mujoco_stage_web/stage2_grounded.npz"))
    ap.add_argument("--agent-yaml", type=Path, default=Path("configs/rl/skrl_ppo.yaml"))
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=None, help="default: one full episode length")
    ap.add_argument("--out", type=Path, default=Path("runs/mujoco_stage_web/stage3_rollout.npz"))
    ap.add_argument("--ignore-termination", action="store_true",
                     help="keep stepping past terminated/truncated instead of stopping the rollout there")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    agent_cfg = yaml.safe_load(args.agent_yaml.read_text())
    policy_yaml = agent_cfg["models"]["policy"]
    value_yaml = agent_cfg["models"]["value"]

    if args.ignore_termination:
        # Keep the trajectory-length truncation (env_mjwarp's own phase>=episode_length check)
        # but disable the hand-tracking/velocity/NaN terminations so the rollout runs to episode_length
        # even once it has drifted off the reference, for visual inspection of the full attempt.
        _term.compute = lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    env = MujocoWarpResidualEnv(args.scene, args.reference_npz, nworld=1, device=args.device)
    wrapped = MujocoWarpWrapper(env)

    policy = gaussian_model(
        observation_space=wrapped.observation_space, action_space=wrapped.action_space, device=args.device,
        clip_actions=policy_yaml.get("clip_actions", False), clip_log_std=policy_yaml.get("clip_log_std", True),
        min_log_std=policy_yaml.get("min_log_std", -20.0), max_log_std=policy_yaml.get("max_log_std", 2.0),
        initial_log_std=policy_yaml.get("initial_log_std", -1.0), network=policy_yaml["network"],
        output=policy_yaml["output"],
    )
    value = deterministic_model(
        observation_space=wrapped.observation_space, action_space=wrapped.action_space, device=args.device,
        clip_actions=value_yaml.get("clip_actions", False), network=value_yaml["network"], output=value_yaml["output"],
    )
    state_preprocessor = RunningStandardScaler(size=wrapped.observation_space, device=args.device)
    value_preprocessor = RunningStandardScaler(size=1, device=args.device)

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    policy.load_state_dict(ckpt["policy"])
    value.load_state_dict(ckpt["value"])
    state_preprocessor.load_state_dict(ckpt["state_preprocessor"])
    value_preprocessor.load_state_dict(ckpt["value_preprocessor"])
    policy.to(args.device)
    state_preprocessor.to(args.device)
    policy.eval()

    steps = args.steps or env.episode_length
    obs, _ = wrapped.reset()
    qpos_log, qvel_log = [], []
    with torch.no_grad():
        for _ in range(steps):
            norm_obs = state_preprocessor(obs)
            actions, _, outputs = policy.act({"states": norm_obs}, role="policy")
            actions = outputs.get("mean_actions", actions)
            obs, _, terminated, truncated, _ = wrapped.step(actions)
            qpos_log.append(env.qpos[0].detach().cpu().numpy().copy())
            qvel_log.append(env.qvel[0].detach().cpu().numpy().copy())
            if bool(terminated[0]) or bool(truncated[0]):
                break

    qpos = np.asarray(qpos_log)
    qvel = np.asarray(qvel_log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, qpos=qpos, qvel=qvel)
    print(f"[stage3-mjwarp-rollout] steps={len(qpos)}/{steps} out={args.out} finite={np.isfinite(qpos).all()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
