#!/usr/bin/env python3
"""Stage 3 residual PPO training on the MuJoCo-warp batched env (no Isaac Lab/PhysX).

Mirrors ``scripts/stage3_rl.py``'s shape, but the physics engine is MuJoCo-warp
(``dexengine/rl/mjwarp/``) and the env/scene are a new, parallel path — see
``docs/dexcanvas_mujoco_stages.md`` for what is and is not ported from the Isaac Lab
Stage 3 stack. The PPO algorithm (``KLSafePPO``) and its hyperparameters
(``configs/rl/skrl_ppo.yaml``) are reused unchanged from that stack.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
import yaml
from skrl.agents.torch.ppo import PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.trainers.torch import SequentialTrainer
from skrl.utils.model_instantiators.torch import deterministic_model, gaussian_model

from dexengine.rl.mjwarp.env_mjwarp import MujocoWarpResidualEnv
from dexengine.rl.mjwarp.wrapper_gym import MujocoWarpWrapper
from dexengine.rl.train.klsafe_ppo import KLSafePPO


def build_agent_cfg(agent_params: dict, rollouts: int) -> dict:
    """``dexengine/rl/train/agent_build.py``'s ``_ppo_config_from_yaml`` field mapping, without the
    args_cli/bimanual/per-side-advantage overrides that module layers on top (out of scope here)."""
    cfg = PPO_DEFAULT_CONFIG.copy()
    cfg["rollouts"] = rollouts
    for key in (
        "learning_epochs", "mini_batches", "discount_factor", "learning_rate", "grad_norm_clip", "ratio_clip",
        "value_clip", "clip_predicted_values", "entropy_loss_scale", "value_loss_scale", "kl_threshold",
        "time_limit_bootstrap", "random_timesteps", "learning_starts",
    ):
        if key in agent_params:
            cfg[key] = agent_params[key]
    if "lambda" in agent_params:
        cfg["lambda"] = agent_params["lambda"]
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, default=Path("assets/robots/rby1/mujoco/rby1_dg5f_s_dexcanvas.xml"))
    ap.add_argument("--reference-npz", type=Path, default=Path("runs/mujoco_stage_web/stage2_grounded.npz"))
    ap.add_argument("--agent-yaml", type=Path, default=Path("configs/rl/skrl_ppo.yaml"))
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--max-iterations", type=int, default=200)
    ap.add_argument("--exp-name", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    agent_cfg = yaml.safe_load(args.agent_yaml.read_text())
    agent_params = agent_cfg.get("agent", {})
    rollouts = int(agent_params.get("rollouts", 32))

    env = MujocoWarpResidualEnv(args.scene, args.reference_npz, nworld=args.nworld, device=args.device)
    wrapped = MujocoWarpWrapper(env)
    print(f"[stage3-mjwarp] nworld={args.nworld} act_dim={env.act_dim} obs_dim={env.observation_space.shape[0]} "
          f"episode_length={env.episode_length}")

    policy_yaml = agent_cfg["models"]["policy"]
    value_yaml = agent_cfg["models"]["value"]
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

    ppo_cfg = build_agent_cfg(agent_params, rollouts)
    ppo_cfg["state_preprocessor"] = RunningStandardScaler
    ppo_cfg["state_preprocessor_kwargs"] = {"size": wrapped.observation_space, "device": args.device}
    ppo_cfg["value_preprocessor"] = RunningStandardScaler
    ppo_cfg["value_preprocessor_kwargs"] = {"size": 1, "device": args.device}

    exp_name = args.exp_name or f"dexcanvas_mujoco_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ppo_cfg["experiment"]["directory"] = "logs/skrl/dexengine_mujoco"
    ppo_cfg["experiment"]["experiment_name"] = exp_name
    ppo_cfg["experiment"]["write_interval"] = "auto"
    ppo_cfg["experiment"]["checkpoint_interval"] = "auto"

    memory = RandomMemory(memory_size=rollouts, num_envs=args.nworld, device=args.device)
    agent = KLSafePPO(
        models={"policy": policy, "value": value}, memory=memory, cfg=ppo_cfg,
        observation_space=wrapped.observation_space, action_space=wrapped.action_space, device=args.device,
    )

    trainer = SequentialTrainer(
        cfg={"timesteps": args.max_iterations * rollouts, "headless": True}, env=wrapped, agents=agent,
    )
    trainer.train()
    print(f"[stage3-mjwarp] DONE exp={exp_name} logs=logs/skrl/dexengine_mujoco/{exp_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
