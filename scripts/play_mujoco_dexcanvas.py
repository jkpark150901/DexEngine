"""Playback a saved DexCanvas MuJoCo policy and optionally save qpos rollout."""
from pathlib import Path
import argparse, os, numpy as np, mujoco, torch
from train_mujoco_dexcanvas import Policy

ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--scene',default=None); ap.add_argument('--steps',type=int,default=600); ap.add_argument('--out',default='runs/dexcanvas_v01_mujoco_ppo/playback.npz'); a=ap.parse_args()
c=torch.load(a.checkpoint,map_location='cpu'); scene=Path(a.scene or c['scene']).resolve(); old=Path.cwd(); os.chdir(scene.parent)
try: m=mujoco.MjModel.from_xml_path(scene.name)
finally: os.chdir(old)
d=mujoco.MjData(m); pol=Policy(c['obs_dim'],c['act_dim']); pol.load_state_dict(c['model']); pol.eval(); q=[]
for _ in range(a.steps):
    obs=torch.from_numpy(np.concatenate([d.qpos,d.qvel]).astype('float32')).unsqueeze(0)
    with torch.no_grad(): mu,_,_=pol(obs)
    d.ctrl[:]=torch.tanh(mu)[0].numpy(); mujoco.mj_step(m,d); q.append(d.qpos.copy())
Path(a.out).parent.mkdir(parents=True,exist_ok=True); np.savez(a.out,qpos=np.asarray(q),time=np.arange(a.steps)*m.opt.timestep)
print(f'[playback] steps={a.steps} final_time={d.time:.3f} out={a.out} finite={np.isfinite(q).all()}')
