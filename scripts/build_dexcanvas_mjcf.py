from pathlib import Path
import xml.etree.ElementTree as ET
from dexengine.core import desk

root = Path('assets/robots/rby1/mujoco')
source_body = root / 'rby1_dg5f_s_body.xml'
object_body = root / 'rby1_dg5f_s_dexcanvas_body.xml'
scene = root / 'rby1_dg5f_s_dexcanvas.xml'
mesh = root / 'dexcanvas_cube1.obj'
mesh.write_bytes(Path('data/dexcanvas_v01/processed/processed/dexcanvas/assets/objects/cube1/visual.obj').read_bytes())

tree = ET.parse(source_body)
ET.SubElement(tree.getroot().find('asset'), 'mesh', name='dexcanvas_cube1', file='dexcanvas_cube1.obj')
world = tree.getroot().find('worldbody')
robot = next(body for body in world.findall('body') if body.get('name') == 'base')
robot.set('pos', '-0.70 0 0')  # RB-Y1 canonical base position.
top_x, half_x, half_y = desk.desk_top_for('dexcanvas')
ET.SubElement(world, 'geom', name='desk_top', type='box', pos=f'{top_x} 0 {desk.DESK_TOP_CENTER_Z}',
              size=f'{half_x} {half_y} {desk.DESK_TOP_THICK / 2}', rgba='0.50 0.35 0.21 1', friction='1 0.01 0.001')
for sx in (-1, 1):
    for sy in (-1, 1):
        ET.SubElement(world, 'geom', name=f'desk_leg_{sx}_{sy}', type='box',
                      pos=f'{top_x + sx * desk.DESK_LEG_DX} {sy * desk.DESK_LEG_DY} {desk.DESK_LEG_CENTER_Z}',
                      size=f'{desk.DESK_LEG_HALF} {desk.DESK_LEG_HALF} {desk.DESK_LEG_CENTER_Z}',
                      rgba='0.28 0.29 0.30 1')
# A visible first-frame tabletop candidate; reach/arm IK gate is still pending.
object_half_height = 0.04  # cube1 visual.obj bounds are [-0.04, 0.04] m.
body = ET.SubElement(world, 'body', name='dexcanvas_cube1', pos=f'-0.12 0 {desk.DESK_TOP_SURFACE_Z + object_half_height}')
ET.SubElement(body, 'freejoint')
ET.SubElement(body, 'geom', name='dexcanvas_cube1_geom', type='mesh', mesh='dexcanvas_cube1', rgba='0.8 0.35 0.08 1', contype='1', conaffinity='1')
tree.write(object_body, encoding='unicode')
model = (root / 'rby1_dg5f_s.xml').read_text()
model = model.replace('rby1_dg5f_s_body.xml', 'rby1_dg5f_s_dexcanvas_body.xml')
scene.write_text(model)
print(scene)
