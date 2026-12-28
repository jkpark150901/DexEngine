from pathlib import Path
import argparse, os, subprocess, numpy as np, mujoco, torch
from torch import nn
class Policy(nn.Module):
  def __init__(self,obs,act):
    super().__init__(); self.net=nn.Sequential(nn.Linear(obs,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh()); self.mu=nn.Linear(128,act); self.logstd=nn.Parameter(torch.full((act,),-1.5)); self.v=nn.Linear(128,1)
  def forward(self,x):
    h=self.net(x); mu=self.mu(h); return mu,self.logstd.expand_as(mu),self.v(h).squeeze(-1)

ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--out',default='runs/dexcanvas_v01_mujoco_ppo/playback_first_person.mp4'); ap.add_argument('--steps',type=int,default=600); ap.add_argument('--fps',type=int,default=30); ap.add_argument('--camera',default='right_track'); a=ap.parse_args()
c=torch.load(a.checkpoint,map_location='cpu'); scene=Path(c['scene']).resolve(); old=Path.cwd(); os.chdir(scene.parent)
try: m=mujoco.MjModel.from_xml_path(scene.name)
finally: os.chdir(old)
d=mujoco.MjData(m); pol=Policy(c['obs_dim'],c['act_dim']); pol.load_state_dict(c['model']); pol.eval(); renderer=mujoco.Renderer(m,height=600,width=800)
Path(a.out).parent.mkdir(parents=True,exist_ok=True); ff=subprocess.Popen(['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x600','-r',str(a.fps),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',a.out],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
  for _ in range(a.steps):
    obs=torch.from_numpy(np.concatenate([d.qpos,d.qvel]).astype('float32')).unsqueeze(0)
    with torch.no_grad(): mu,_,_=pol(obs)
    d.ctrl[:]=torch.tanh(mu)[0].numpy(); mujoco.mj_step(m,d); renderer.update_scene(d,camera=a.camera); ff.stdin.write(renderer.render().tobytes())
finally: ff.stdin.close(); ff.wait(); renderer.close()
print(f'[render] camera={a.camera} frames={a.steps} out={a.out} bytes={Path(a.out).stat().st_size}')
