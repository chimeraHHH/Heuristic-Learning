"""Regenerate dex5s_pen.xml from Unitree's public Dex5-S pen-spinning repository.

Running the tests only needs the XML. Use this script to audit or rebuild it:

    git clone https://github.com/unitreerobotics/unitree_dex5s_pen_spin
    git -C unitree_dex5s_pen_spin checkout c94e1e8496f743f469d14475475166b14923747c
    pip install mujoco==3.15.0 mujoco-warp==3.15.0 newton==1.7.0 newton-usd-schemas \
        warp-lang==1.17.0 numpy==2.2.6 "usd-core>=25.5,<26.9" scipy trimesh
    python scene/build_from_unitree.py unitree_dex5s_pen_spin

Link frames, inertia and collision meshes come from the hand's USD file, drives and joint friction
from its system-identification file, contact settings from tasks/pen_spin/dex5s_profile.py.
Unitree imports the hand with Newton (commit 71eeba1) and simulates it in MuJoCo 3.15.0. This script
uses the Newton 1.7.0 release, which is made for the same MuJoCo version. The importer decides the
joint order, cuts each collision hull to 64 vertices and sets the joint-limit stiffness, so those
three are read from its output.
"""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import newton
import numpy as np
import warp as wp
from pxr import Usd, UsdGeom, UsdPhysics

LINKS = "/Dex5sRightHand/Links/"
PALM = "right_palm_link"
PALM_POS = (0.0, 0.0, 0.09455411270433244)  # FIXED_WRIST_POSE_W in config/constants.py
PALM_QUAT = (0.704416036605835, -0.06162841443029779, -0.06162841443029779, 0.7044160165996668)

# Sliding friction uses the nominal values in hand/parameters.py. See the README for the choice.
CLASSES = {
    "pad": dict(friction=(0.8, 0.005, 0.0001), solref=(0.010, 1.5), solimp=(0.9, 0.95, 0.001, 0.5, 2)),
    "metal": dict(friction=(0.3, 0.005, 0.0001), solref=(0.003, 1.0), solimp=(0.95, 0.99, 0.0001, 0.5, 2)),
}
PEN = dict(diameter=0.016, length=0.230, mass=0.035)


def text(values):
    """Shortest decimal form that reads back as the same double."""
    return " ".join(repr(float(v)) for v in np.ravel(values))


def quat(q):
    return np.array([q.GetReal(), *q.GetImaginary()], float)


def multiply(a, b):
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def rotate(q, v):
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, np.asarray(v, float), q / np.linalg.norm(q))
    return out


def import_with_newton(usd, sysid):
    """Return Newton's joint order, 64-vertex hulls in link frames and joint-limit solref."""
    wp.config.log_level = wp.LOG_WARNING
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    w, x, y, z = PALM_QUAT
    pose = wp.transform(wp.vec3(*PALM_POS), wp.quat(x, y, z, w))
    builder.add_usd(str(usd), xform=pose, enable_self_collisions=True, collapse_fixed_joints=False)
    for joint, label in enumerate(builder.joint_label):
        fit = sysid.get(label.rsplit("/", 1)[-1])
        if fit:
            dof = builder.joint_qd_start[joint]
            builder.joint_target_ke[dof] = fit["stiffness"]
            builder.joint_target_kd[dof] = fit["damping"]
            builder.joint_armature[dof] = fit["armature"]
            builder.joint_friction[dof] = fit["friction"]
            builder.joint_effort_limit[dof] = fit["effort_limit"]
    m = newton.solvers.SolverMuJoCo(builder.finalize(device="cpu"), use_mujoco_cpu=True).mj_model

    joints = [m.joint(i).name for i in range(m.njnt)]
    joints = [name[name.index("right_") :] for name in joints]
    solref = {name: m.jnt_solref[i].copy() for i, name in enumerate(joints)}
    hulls = {}
    for geom in range(m.ngeom):
        path = re.sub(r"_\d+$", "", m.geom(geom).name)  # Newton appends the shape index
        if "/Collisions/" not in path:
            continue
        mesh, turn = m.geom_dataid[geom], np.empty(9)
        start = m.mesh_vertadr[mesh]
        mujoco.mju_quat2Mat(turn, m.geom_quat[geom])
        vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
        hulls[path.split("/Links/")[1]] = vertices @ turn.reshape(3, 3).T + m.geom_pos[geom]
    return joints, hulls, solref


def add_link(xml, assets, stage, name, hulls):
    """Write one link's inertia and collision geometry into an existing body element."""
    prim = stage.GetPrimAtPath(LINKS + name)
    mass = UsdPhysics.MassAPI(prim)
    ET.SubElement(
        xml,
        "inertial",
        pos=text(mass.GetCenterOfMassAttr().Get()),
        quat=text(quat(mass.GetPrincipalAxesAttr().Get())),
        mass=text(mass.GetMassAttr().Get()),
        diaginertia=text(mass.GetDiagonalInertiaAttr().Get()),
    )
    for shape in Usd.PrimRange(prim):
        if not shape.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(shape.GetPath())[len(LINKS) :]
        geom = path.split("/Collisions/")[1].replace("/part_", "_")
        ET.SubElement(assets, "mesh", name=geom, inertia="convex", vertex=text(hulls[path]))
        element = ET.SubElement(xml, "geom", name=geom, mesh=geom)
        element.set("class", "pad" if "silicone" in geom else "metal")
        # The USD filters the metal palm shells against the thumb's yaw2 link only.
        if geom.startswith("right_palm_link"):
            element.set("contype", "2")
            element.set("conaffinity", "0")
        elif name == "right_thumb_yaw2_link":
            element.set("conaffinity", "1")


def build(repo):
    assets_dir = Path(repo) / "src/unitree_dex5s_pen_spin/assets"
    usd = assets_dir / "resources/dex5s_right/dex5s_right_hand.usd"
    rows = json.loads((assets_dir / "dex5s_sysid_v2.json").read_text())
    speed = rows["friction_transition_speed"]
    limits = {row["name"]: row["joint_limits_rad"] for row in rows["joints"]}
    sysid = {row["name"]: row["fitted"] for row in rows["joints"]}
    order, hulls, solref = import_with_newton(usd, sysid)
    stage = Usd.Stage.Open(str(usd))
    joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    assert sorted(order) == sorted(joints) == sorted(sysid)

    root = ET.Element("mujoco", model="dex5s_pen")
    root.append(ET.Comment(" Generated by build_from_unitree.py. Copyright notices: LICENSE in this folder. "))
    ET.SubElement(root, "compiler", angle="radian")
    option = ET.SubElement(root, "option", timestep="0.005", integrator="implicitfast", cone="elliptic")
    for key, value in dict(impratio=10, tolerance=1e-4, iterations=100, ls_iterations=50, ccd_iterations=35).items():
        option.set(key, str(value))
    ET.SubElement(option, "flag", multiccd="disable")
    defaults = ET.SubElement(root, "default")
    for name, contact in CLASSES.items():
        block = ET.SubElement(defaults, "default")
        block.set("class", name)
        ET.SubElement(
            block, "geom", type="mesh", mass="0", condim="6", contype="1", conaffinity="3",
            **{key: text(value) for key, value in contact.items()},
        )
    custom = ET.SubElement(root, "custom")
    moving = [sysid[name]["dynamic_friction"] for name in order]
    ET.SubElement(custom, "numeric", name="moving_friction", data=text(moving))
    ET.SubElement(custom, "numeric", name="friction_speed", data=text(speed))
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    contact = ET.SubElement(root, "contact")
    actuator = ET.SubElement(root, "actuator")

    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.01", contype="1", conaffinity="3")
    palm = ET.SubElement(world, "body", name=PALM, pos=text(PALM_POS), quat=text(PALM_QUAT), gravcomp="1")
    add_link(palm, assets, stage, PALM, hulls)
    bodies, filtered = {PALM: palm}, set()
    for name in order:
        joint, fit = joints[name], sysid[name]
        parent, child = (r.GetTargets()[0].name for r in (joint.GetBody0Rel(), joint.GetBody1Rel()))
        at_parent, at_child = (np.array(a.Get(), float) for a in (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr()))
        turn_parent, turn_child = (quat(a.Get()) for a in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()))
        turn = multiply(turn_parent, turn_child * (1, -1, -1, -1))
        axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
        body = ET.SubElement(
            bodies[parent], "body", name=child, pos=text(at_parent - rotate(turn, at_child)), quat=text(turn), gravcomp="1"
        )
        bodies[child] = body
        filtered.add(tuple(sorted((parent, child))))
        ET.SubElement(
            body, "joint", name=name, pos=text(at_child), axis=text(rotate(turn_child, axis)),
            limited="true", range=text(limits[name]), solreflimit=text(solref[name]),
            armature=text(fit["armature"]), damping=text(fit["viscous_friction"]), frictionloss=text(fit["friction"]),
            actuatorfrclimited="true", actuatorfrcrange=text((-fit["effort_limit"], fit["effort_limit"])),
        )
        add_link(body, assets, stage, child, hulls)
        # Position drives on even actuators, velocity damping on odd ones, as in the original scene.
        for kind, gain, bias in (
            ("position", fit["stiffness"], (0, -fit["stiffness"], 0)),
            ("velocity", fit["damping"], (0, 0, -fit["damping"])),
        ):
            ET.SubElement(
                actuator, "general", name=f"{name}_{kind}", joint=name, gaintype="fixed", biastype="affine",
                gainprm=text(gain), biasprm=text(bias),
            )
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI) and prim.GetParent().GetPath() == LINKS.rstrip("/"):
            for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                filtered.add(tuple(sorted((prim.GetName(), target.name))))
    for a, b in sorted(filtered):
        ET.SubElement(contact, "exclude", body1=a, body2=b)

    radius, half = PEN["diameter"] / 2, PEN["length"] / 2
    across = PEN["mass"] * (3 * radius**2 + PEN["length"] ** 2) / 12
    pen = ET.SubElement(world, "body", name="pen")
    ET.SubElement(pen, "freejoint", name="pen")
    ET.SubElement(
        pen, "inertial", pos="0 0 0", mass=text(PEN["mass"]), diaginertia=text((PEN["mass"] * radius**2 / 2, across, across))
    )
    # The pen's own friction is zero: MuJoCo takes the larger of the two, so the hand's value applies.
    ET.SubElement(
        pen, "geom", name="pen", type="cylinder", size=text((radius, half)), quat=text((np.sqrt(0.5), 0, np.sqrt(0.5), 0)),
        contype="1", conaffinity="3", friction="0 0 0", solref="0.01 1.5", solimp="0.9 0.95 0.001 0.5 2",
    )
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("unitree_repo", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("dex5s_pen.xml"))
    args = parser.parse_args()
    args.out.write_text(build(args.unitree_repo))
    print("wrote", args.out)
