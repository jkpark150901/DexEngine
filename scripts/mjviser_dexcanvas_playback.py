import argparse,time,pickle,inspect
import numpy as np, pyarrow.parquet as pq, trimesh, viser, mujoco
from scipy import sparse  # noqa: F401; import before legacy chumpy aliases
from scipy.spatial.transform import Rotation
from mjviser import ViserMujocoScene

ap=argparse.ArgumentParser(); ap.add_argument('--parquet',default='data/dexcanvas_v01/raw/dexcanvas/data/mocap_ver0.1.parquet'); ap.add_argument('--task',default='s02__cube1__09__003'); ap.add_argument('--object',default='data/dexcanvas_v01/raw/dexcanvas/objects/cube1.stl'); ap.add_argument('--port',type=int,default=8000); ap.add_argument('--fps',type=float,default=30); a=ap.parse_args()
tab=pq.read_table(a.parquet,columns=['trajectory_meta_data','sequence_info']); rows=tab.to_pylist(); row=next(r for r in rows if '__'.join([r['trajectory_meta_data']['mocap_raw_data_source'][k] for k in ('operator','object','gesture','sequence')])==a.task); s=row['sequence_info']; hand=s['hand_joint']; verts=np.asarray(s['mano_model_output']['mesh_vertices'],float).reshape(-1,778,3); obj=np.asarray(s['object_info']['pose'],float); contacts=np.asarray(hand['cma_marks_position'],float).reshape(-1,21,3); ts=len(verts)
inspect.getargspec=inspect.getfullargspec
for name,value in {'bool':bool,'int':int,'float':float,'complex':complex,'object':object,'str':str,'unicode':str}.items(): setattr(np,name,value)
with open('third_party/dexcanvas/assets/mano/models/MANO_RIGHT.pkl','rb') as f: faces=np.asarray(pickle.load(f,encoding='latin1')['f'],dtype=np.int32)
om=trimesh.load(a.object,force='mesh'); ov=np.asarray(om.vertices,dtype=np.float32)*.001; of=np.asarray(om.faces,dtype=np.int32)
model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="data"><freejoint/><geom type="sphere" size=".001" mass="1"/></body></worldbody></mujoco>'); data=mujoco.MjData(model); server=viser.ViserServer(host='0.0.0.0',port=a.port); base=ViserMujocoScene(server,model,num_envs=1); hand_h=server.scene.add_mesh_simple('/MANO',verts[0],faces,color=(40,120,255),opacity=.9,side='double'); obj_h=server.scene.add_mesh_simple('/object',ov,of,color=(255,150,20),opacity=1.0); cp_h=server.scene.add_point_cloud('/cma_marks',contacts[0],(255,0,0),point_size=.008,point_shape='circle'); tabs=base.create_visualization_gui(); slider=server.gui.add_slider('Frame',min=0,max=ts-1,step=1,initial_value=0); play=server.gui.add_checkbox('Play',initial_value=True)
def render(i):
    rr=Rotation.from_rotvec(np.asarray(hand['rotation'][i])).as_matrix(); tt=np.asarray(hand['position'][i]); hand_h.vertices=verts[i]@rr.T+tt; obj_h.position=obj[i,:3]; obj_h.wxyz=Rotation.from_euler('xyz',obj[i,3:]).as_quat()[[3,0,1,2]]; cp_h.points=contacts[i]
render(0)
slider.on_update(lambda _: render(int(slider.value)))
print(f'[mjviser-dexcanvas] http://0.0.0.0:{a.port} frames={ts} mano_mesh=true object_mesh=true contacts=true',flush=True); i=0
while True:
    if play.value: i=(i+1)%ts; slider.value=i; render(i)
    time.sleep(1/a.fps)
