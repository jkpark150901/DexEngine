"""Replay a Stage 1 IK or Stage 2 MuJoCo rollout in mjviser."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import viser
from mjviser import ViserMujocoScene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=Path(
        "data/dexcanvas_v01/processed/dexcanvas/dg5f_s/right/s02__cube1__09__003"
    ))
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--fps", type=float, default=50)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--title", default="Stage 1 playback")
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    scene_path = args.scene.resolve() if args.scene else args.task_dir.resolve() / "scene_eq.xml"
    trajectory_path = args.trajectory.resolve() if args.trajectory else args.task_dir.resolve() / "0/trajectory_kinematic.npz"
    old_cwd = Path.cwd()
    os.chdir(scene_path.parent)
    try:
        model = mujoco.MjModel.from_xml_path(scene_path.name)
    finally:
        os.chdir(old_cwd)
    with np.load(trajectory_path, allow_pickle=False) as archive:
        qpos = np.asarray(archive["qpos"][::args.stride], dtype=np.float64)
        qvel = (np.asarray(archive["qvel"][::args.stride], dtype=np.float64)
                if "qvel" in archive else np.zeros((len(qpos), model.nv)))
    if qpos.shape[1] != model.nq or qvel.shape != (len(qpos), model.nv):
        raise ValueError("trajectory and scene dimensions differ")

    data = mujoco.MjData(model)
    server = viser.ViserServer(host="0.0.0.0", port=args.port)
    viewer = ViserMujocoScene(server, model, num_envs=1)
    tabs = viewer.create_visualization_gui()
    with tabs.add_tab(args.title, icon=viser.Icon.PLAYER_PLAY):
        frame = server.gui.add_slider("Frame", min=0, max=len(qpos) - 1, step=1, initial_value=0)
        playing = server.gui.add_checkbox("Play", initial_value=True)
        label = server.gui.add_html("")

    def show(index: int) -> None:
        data.qpos[:] = qpos[index]
        data.qvel[:] = qvel[index]
        mujoco.mj_forward(model, data)
        viewer.update_from_mjdata(data)
        label.content = f"Frame {index + 1}/{len(qpos)} · {index / args.fps:.2f} s"

    @frame.on_update
    def _(_) -> None:
        show(int(frame.value))

    show(0)
    print(f"[stage1-view] http://0.0.0.0:{args.port} frames={len(qpos)} nq={model.nq}", flush=True)
    while True:
        if playing.value:
            frame.value = (int(frame.value) + 1) % len(qpos)
        time.sleep(1 / args.fps)


if __name__ == "__main__":
    main()
