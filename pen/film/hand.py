"""The hand as it looks: the visual meshes of Unitree's Dex5-S on the links and joints of scene/dex5s_pen.xml.

git clone https://github.com/unitreerobotics/unitree_dex5s_pen_spin
git -C unitree_dex5s_pen_spin checkout c94e1e8496f743f469d14475475166b14923747c
python pen/film/hand.py unitree_dex5s_pen_spin
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from record import CACHE, joint_names

USD = "src/unitree_dex5s_pen_spin/assets/resources/dex5s_right/dex5s_right_hand.usd"
SCENE = Path(__file__).resolve().parents[2] / "scene" / "dex5s_pen.xml"
MESHES = CACHE / "hand"
LIGHT = 0.055  # share of the faces that is kept for the field of 128 hands
MATERIALS = {
    "SilverGrayMetal": dict(rgba="0.80 0.81 0.84 1", metallic="1", roughness="0.30"),
    "BlackRubber": dict(rgba="0.030 0.031 0.036 1", metallic="0", roughness="0.55"),
    "barrel": dict(rgba="0.86 0.87 0.88 1", metallic="0", roughness="0.25"),
    "grip": dict(rgba="0.03 0.03 0.035 1", metallic="0", roughness="0.45"),
    "ring": dict(rgba="0.9 0.9 0.92 1", metallic="1", roughness="0.2"),
    "blue": dict(rgba="0.02 0.55 1 1", metallic="0", roughness="0.5", emission="1"),
    "orange": dict(rgba="1 0.25 0.02 1", metallic="0", roughness="0.5", emission="1"),
}


def write_obj(path, points, faces, normals=None, normal_faces=None):
    lines = [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in points]
    if normals is None:
        lines += [f"f {a} {b} {c}" for a, b, c in faces + 1]
    else:
        lines += [f"vn {x:.5f} {y:.5f} {z:.5f}" for x, y, z in normals]
        lines += [f"f {a}//{x} {b}//{y} {c}//{z}" for (a, b, c), (x, y, z) in zip(faces + 1, normal_faces + 1)]
    path.write_text("\n".join(lines) + "\n")


def simplify(points, faces):
    """The same shape with few faces; points that lie on each other are merged first."""
    import fast_simplification

    points, index = np.unique(points.astype(np.float32).round(6), axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces].astype(np.int32)
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (a != c)]
    target = max(60, int(len(faces) * LIGHT))
    return fast_simplification.simplify(points, faces, target_count=target) if target < len(faces) else (points, faces)


def export(clone):
    """Write every visual mesh in the coordinates of its link, once in full and once with few faces."""
    from pxr import Usd, UsdGeom, UsdShade

    stage, cache, parts = Usd.Stage.Open(str(Path(clone) / USD)), UsdGeom.XformCache(), {}
    for detail in ("full", "light"):
        (MESHES / detail).mkdir(parents=True, exist_ok=True)
    for link in stage.GetPrimAtPath("/Dex5sRightHand/Links").GetChildren():
        for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if prim.GetTypeName() != "Mesh" or "/Visuals/" not in str(prim.GetPath()):
                continue
            mesh, place = UsdGeom.Mesh(prim), np.array(cache.ComputeRelativeTransform(prim, link)[0])
            points = np.array(mesh.GetPointsAttr().Get(), float) @ place[:3, :3] + place[3, :3]
            normals = np.array(mesh.GetNormalsAttr().Get(), float) @ place[:3, :3]
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
            faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            per_corner = str(mesh.GetNormalsInterpolation()) == "faceVarying"
            normal_faces = np.arange(faces.size).reshape(-1, 3) if per_corner else faces
            assert len(normals) == (faces.size if per_corner else len(points))
            name = prim.GetName()
            write_obj(MESHES / "full" / f"{name}.obj", points, faces, normals, normal_faces)
            write_obj(MESHES / "light" / f"{name}.obj", *simplify(points, faces))
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            parts[name] = dict(link=link.GetName(), material=material.GetPath().name)
    (MESHES / "parts.json").write_text(json.dumps(parts, indent=1))
    print(len(parts), "meshes written to", MESHES)


def parts():
    if not (MESHES / "parts.json").exists():
        raise SystemExit(__doc__)
    return json.loads((MESHES / "parts.json").read_text())


def hand_xml(offset=(0, 0, 0), prefix=""):
    """The kinematic tree of the simulated hand with the visual meshes in place of the collision hulls."""
    palm = ET.parse(SCENE).getroot().find("worldbody/body[@name='right_palm_link']")
    for body in [palm, *palm.iter("body")]:
        for child in body.findall("geom") + body.findall("inertial"):
            body.remove(child)
        for joint in body.findall("joint"):
            keep = {key: joint.get(key) for key in ("name", "pos", "axis")}
            joint.attrib.clear()
            joint.attrib.update(keep, name=prefix + keep["name"])
        ET.SubElement(body, "inertial", pos="0 0 0", mass="0.01", diaginertia="1e-6 1e-6 1e-6")
        for mesh, part in parts().items():
            if part["link"] == body.get("name"):
                look = dict(mesh=mesh, material=part["material"], contype="0", conaffinity="0")
                ET.SubElement(body, "geom", type="mesh", **look)
        body.attrib.pop("gravcomp", None)
        body.set("name", prefix + body.get("name"))
    palm.set("pos", " ".join(str(float(a) + b) for a, b in zip(palm.get("pos").split(), offset)))
    return ET.tostring(palm, encoding="unicode")


def pen_xml(radius=0.008, half=0.115):
    """A white pen with black grips and a glowing cap at each end, lying along its own x axis."""

    def cylinder(r, length, x, material):
        return (
            f'<geom type="cylinder" size="{r} {length}" pos="{x} 0 0" zaxis="1 0 0" material="{material}" '
            'contype="0" conaffinity="0"/>'
        )

    geoms = cylinder(radius, half * 0.52, 0, "barrel")
    for side, cap in ((1, "blue"), (-1, "orange")):
        geoms += cylinder(radius * 0.985, half * 0.215, side * half * 0.735, "grip")
        geoms += cylinder(radius * 1.03, 0.0012, side * half * 0.52, "ring")
        geoms += cylinder(radius * 0.99, half * 0.022, side * half * 0.972, cap)
    inertia = '<inertial pos="0 0 0" mass=".035" diaginertia="1e-4 1e-4 1e-4"/>'
    return f'<body name="pen"><freejoint name="pen"/>{inertia}{geoms}</body>'


def model(offsets=((0, 0, 0),), detail="full", pen=False):
    """Hands at these places, and where the 22 joints of each lie in qpos, in the evaluator's order."""
    assets = "".join(
        f'<material name="{name}" {" ".join(f"{k}={chr(34)}{v}{chr(34)}" for k, v in look.items())}/>'
        for name, look in MATERIALS.items()
    )
    assets += "".join(f'<mesh name="{name}" file="{name}.obj" inertia="shell"/>' for name in parts())
    world = "".join(hand_xml(offset, f"hand{i}_") for i, offset in enumerate(offsets)) + (pen_xml() if pen else "")
    built = mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian" meshdir="{MESHES / detail}"/>'
        '<visual><map znear="0.02" zfar="20" shadowclip="1"/><quality shadowsize="4096"/></visual>'
        f"<asset>{assets}</asset><worldbody>{world}</worldbody></mujoco>"
    )
    names = joint_names()
    where = [[built.joint(f"hand{i}_{name}").qposadr[0] for name in names] for i in range(len(offsets))]
    return built, np.array(where)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    export(sys.argv[1])
