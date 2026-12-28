"""Small CPU PPO smoke trainer using an original DexCanvas v0.1 trajectory."""
from pathlib import Path
import argparse, os, numpy as np, mujoco, torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

class Policy(nn.Module):
    def __init__(self, obs, act):
        super().__init__(); self.net=nn.Sequential(nn.Linear(obs,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh())
        self.mu=nn.Linear(128,act); self.logstd=nn.Parameter(torch.full((act,),-1.5)); self.v=nn.Linear(128,1)
    def forward(self,x):
        h=self.net(x); mu=self.mu(h); return mu, self.logstd.expand_as(mu), self.v(h).squeeze(-1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--scene',default='assets/robots/rby1/mujoco/rby1_dg5f_s.xml'); ap.add_argument('--trajectory',required=True); ap.add_argument('--logdir',default='runs/dexcanvas_v01_mujoco'); ap.add_argument('--updates',type=int,default=4); ap.add_argument('--horizon',type=int,default=128); a=ap.parse_args()
    scene=Path(a.scene).resolve(); cwd=Path.cwd(); os.chdir(scene.parent)
    try: m=mujoco.MjModel.from_xml_path(scene.name)
    finally: os.chdir(cwd)
    d=mujoco.MjData(m); z=np.load(a.trajectory)
    target=np.asarray(z['qpos_wrist_right'],dtype=np.float32); target=np.pad(target,((0,0),(0,max(0,m.nq-7))))[:,:m.nq]
    obs_dim=m.nq+m.nv; act_dim=m.nu; pol=Policy(obs_dim,act_dim); opt=torch.optim.Adam(pol.parameters(),3e-4); writer=SummaryWriter(a.logdir)
    step=0; losses=[]
    for upd in range(a.updates):
        mujoco.mj_resetData(m,d); rows=[]; acts=[]; oldlp=[]; vals=[]; rews=[]
        for t in range(a.horizon):
            obs=np.concatenate([d.qpos,d.qvel]).astype(np.float32); x=torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad(): mu,ls,v=pol(x); dist=torch.distributions.Normal(mu,ls.exp()); act=dist.sample(); lp=dist.log_prob(act).sum(1)
            d.ctrl[:]=np.tanh(act.numpy()[0]); mujoco.mj_step(m,d); reward=-float(np.mean((d.qpos-target[(step+t)%len(target)])**2))-0.001*float(np.mean(d.ctrl**2))
            rows.append(obs); acts.append(act[0]); oldlp.append(lp[0]); vals.append(v[0]); rews.append(reward)
        X=torch.tensor(np.asarray(rows)); A=torch.stack(acts); OL=torch.stack(oldlp).detach(); V=torch.stack(vals).detach(); R=torch.tensor(rews,dtype=torch.float32); adv=R-V; adv=(adv-adv.mean())/(adv.std()+1e-6)
        mu,ls,v=pol(X); dist=torch.distributions.Normal(mu,ls.exp()); lp=dist.log_prob(A).sum(1); ratio=(lp-OL).exp(); loss=-(torch.min(ratio*adv,torch.clamp(ratio,.8,1.2)*adv)).mean()+.5*((v-R)**2).mean()-0.01*dist.entropy().sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
        meanr=float(R.mean()); writer.add_scalar('train/reward_mean',meanr,upd); writer.add_scalar('train/loss',float(loss),upd); writer.add_scalar('train/qpos_mse',float(np.mean((d.qpos-target[step%len(target)])**2)),upd); losses.append(meanr); step+=a.horizon
        print(f'[mujoco-train] update={upd} reward={meanr:.6f} loss={float(loss):.6f}',flush=True)
    writer.close(); ckpt=Path(a.logdir)/'policy.pt'; ckpt.parent.mkdir(parents=True,exist_ok=True); torch.save({'model':pol.state_dict(),'obs_dim':obs_dim,'act_dim':act_dim,'scene':str(scene)},ckpt)
    print(f'[mujoco-train] DONE logdir={a.logdir} checkpoint={ckpt} updates={a.updates} mean_reward={np.mean(losses):.6f}')
if __name__=='__main__': main()
