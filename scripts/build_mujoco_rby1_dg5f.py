#!/usr/bin/env python3
"""Assemble the official RB-Y1 MuJoCo model with generated DG-5F-S hands."""
from pathlib import Path
import shutil
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / "assets/robots/rby1/mujoco"
HAND = ROOT / "assets/robots/hands/dg5f_s/mjcf"
OUT = ARM / "rby1_dg5f_s.xml"
RBY_OUT = ARM / "rby1_dg5f_s_body.xml"

def main():
    for side in ("right", "left"):
        shutil.copytree(HAND / "assets" / side, ARM / "dg5f_s" / side, dirs_exist_ok=True)
    # MuJoCo's include expansion happens after XML parsing, so the EE bodies
    # inside rby1.xml cannot be found through model_act.xml's XML tree. Create
    # small include fragments and splice them into the official files.
    for side in ("right", "left"):
        hroot = ET.parse(HAND / f"{side}.xml").getroot()
        assets = ET.Element("assets")
        for mesh in hroot.find("asset").findall("mesh"):
            mesh.set("file", f"dg5f_s/{side}/{mesh.get('file').split('/', 1)[-1]}")
            assets.append(mesh)
        ET.indent(assets, space="  ")
        (ARM / "dg5f_s" / f"{side}_assets.xml").write_text("\n".join(ET.tostring(x, encoding="unicode") for x in assets), encoding="utf-8")
        body = hroot.find("worldbody").find("body")
        # The standalone hand has a floating base. In the robot scene it is fixed
        # to the corresponding end-effector body, so retain only finger joints.
        for j in list(body.findall("joint")):
            body.remove(j)
        body.set("name", f"{side}_dg5f_s")
        # URDF mount joint is 0.1411 m below arm_6, not the stock EE_BODY.
        body.set("pos", "0 0 -0.1411")
        # Original merged URDF right_mount_joint/left_mount_joint uses
        # rpy=(pi, 0, pi), equivalent to quaternion (0, 0, 1, 0).
        # Keeping identity here mirrors the hand and reverses its palm axes.
        body.set("quat", "0 0 1 0")
        ET.indent(body, space="  ")
        (ARM / "dg5f_s" / f"{side}_body.xml").write_text(ET.tostring(body, encoding="unicode"), encoding="utf-8")
        act = ET.Element("actuators")
        for a in hroot.find("actuator").findall("position"):
            if not (a.get("joint", "").endswith(("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z"))):
                act.append(a)
        (ARM / "dg5f_s" / f"{side}_actuator.xml").write_text("\n".join(ET.tostring(x, encoding="unicode") for x in act), encoding="utf-8")

    rby = (ARM / "rby1_v1.1.xml").read_text(encoding="utf-8")
    # MuJoCo 3.4 rejects including the same fragment more than once. The
    # official model reuses wheel/end-effector fragments, so inline later
    # occurrences while keeping the first include intact.
    seen = set()
    def expand_duplicate(match):
        path = match.group(1)
        if path not in seen:
            seen.add(path)
            return match.group(0)
        text = (ARM / path.removeprefix("./")).read_text(encoding="utf-8")
        if text.lstrip().startswith("<mujoco"):
            node = ET.fromstring(text)
            return "\n".join(ET.tostring(child, encoding="unicode") for child in node)
        return text
    rby = re.sub(r'<include file="([^"]+)"\s*/>', expand_duplicate, rby)
    asset_text = "\n".join((ARM / "dg5f_s" / f"{s}_assets.xml").read_text(encoding="utf-8") for s in ("right", "left"))
    rby = rby.replace("  </asset>", asset_text + "\n  </asset>", 1)
    # The Isaac/URDF merge cuts the stock RB-Y1 gripper below arm_6. Do the
    # same here: EE_BODY and ee_finger_* must not coexist with the DG5F hand.
    rby_tree = ET.fromstring(rby)
    for side, letter in (("right", "R"), ("left", "L")):
        arm = next(b for b in rby_tree.iter("body") if b.get("name") == f"link_{side}_arm_6")
        for child in list(arm):
            if child.tag == "body" and child.get("name", "").startswith((f"EE_BODY_{letter}", f"ee_finger_{letter.lower()}")):
                arm.remove(child)
        arm.append(ET.fromstring((ARM / "dg5f_s" / f"{side}_body.xml").read_text(encoding="utf-8")))
    for equality in rby_tree.iter("equality"):
        for joint in list(equality):
            if joint.get("name") in ("right_finger", "left_finger"):
                equality.remove(joint)
    rby = ET.tostring(rby_tree, encoding="unicode")
    RBY_OUT.write_text(rby, encoding="utf-8")
    model = (ARM / "model_act.xml").read_text(encoding="utf-8")
    model = model.replace('    <include file="./rby1_v1.1.xml" />', '    <include file="./rby1_dg5f_s_body.xml" />')
    model = re.sub(r'^\s*<motor name="(?:right|left)_finger_act"[^>]*/>\s*$', '', model, flags=re.MULTILINE)
    act_text = "\n".join((ARM / "dg5f_s" / f"{s}_actuator.xml").read_text(encoding="utf-8") for s in ("right", "left"))
    model = model.replace("    </actuator>", act_text + "\n    </actuator>")
    OUT.write_text(model, encoding="utf-8")
    print(OUT)

if __name__ == "__main__":
    main()
