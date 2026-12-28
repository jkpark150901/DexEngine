"""Free-camera Viser viewer driven by a MuJoCo playback policy."""
import argparse, time, os
from pathlib import Path
import numpy as np, mujoco, viser, torch
from torch import nn

class Policy(nn.Module):
    def __init__(self,obs,act):
        super().__init__(); self.net=nn.Sequential(nn.Linear(obs,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh()); self.mu=nn.Linear(128,act); self.logstd=nn.Parameter(torch.full((act,),-1.5)); self.v=nn.Linear(128,1)
    def forward(self,x):
        h=self.net(x); mu=self.mu(h); return mu,self.logstd.expand_as(mu),self.v(h).squeeze(-1)

ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',required=True); ap.add_argument('--port',type=int,default=8000); ap.add_argument('--steps',type=int,default=600); ap.add_argument('--fps',type=int,default=30); a=ap.parse_args()
c=torch.load(a.checkpoint,map_location='cpu'); scene=Path(c['scene']).resolve(); old=Path.cwd(); os.chdir(scene.parent)
try: m=mujoco.MjModel.from_xml_path(scene.name)
finally: os.chdir(old)
d=mujoco.MjData(m); pol=Policy(c['obs_dim'],c['act_dim']); pol.load_state_dict(c['model']); pol.eval(); server=viser.ViserServer(host='0.0.0.0',port=a.port)
server.scene.add_grid('/grid',plane='xz',width=4,height=4,cell_size=0.1)
frames=[]; markers=[]
for i in range(1,m.nbody):
    frames.append((m.body(i).name or f'body_{i}',server.scene.add_frame(f'/mujoco/{i}',show_axes=False,visible=True)))
    markers.append(server.scene.add_icosphere(f'/mujoco_marker/{i}',radius=0.025,color=(40,180,255),subdivisions=1,position=(0,0,0)))
print(f'[viser-mujoco] http://0.0.0.0:{a.port} bodies={len(frames)} free_camera=true',flush=True)
for _ in range(a.steps):
    obs=torch.from_numpy(np.concatenate([d.qpos,d.qvel]).astype('float32')).unsqueeze(0)
    with torch.no_grad(): mu,_,_=pol(obs)
    d.ctrl[:]=torch.tanh(mu)[0].numpy(); mujoco.mj_step(m,d)
    for i,(_,h) in enumerate(frames,1):
        h.position=d.xpos[i]; markers[i-1].position=d.xpos[i]
    time.sleep(1/a.fps)
while True: time.sleep(1)
