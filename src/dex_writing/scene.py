"""URDF kinematics with explicit MuJoCo collision and actuator models."""

import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

URDF = Path("xarm7_xhand/xarm7_xhand_right_hand.urdf")
PALM = "right_hand_link"
# Exact URDF distal meshes for load-bearing contact. Middle support
# falls on the side of its fixed distal cover, as verified in the mesh fit.
FINGERS = {
    "right_hand_thumb_rota_link2": "thumb",
    "right_hand_index_rota_link2": "index",
    "right_hand_midback_link2": "middle",
}
SHAFT_R = 0.0055
NIB_R = 0.00062


def digest(path):
    with open(path, "rb") as f:
        return sha256(f.read()).hexdigest()


def assets(cfg):
    local = "assets" / URDF
    if not local.is_file():
        local = Path(cfg["scene"]["asset_root"]) / URDF
    root = ET.parse(local)
    meshes = sorted({m.get("filename") for m in root.iter("mesh")})
    urdf = local
    if not all((local.parent / m).is_file() for m in meshes):
        urdf = Path(cfg["scene"]["asset_root"]) / URDF
        if digest(urdf) != digest(local):
            raise ValueError(f"URDF mismatch: {local}, {urdf}")
    missing = [str(urdf.parent / m) for m in meshes if not (urdf.parent / m).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    identity = {m: digest(urdf.parent / m) for m in meshes}
    return root, urdf.parent, {"urdf": digest(local), "meshes": identity}


def vec(x):
    return " ".join(map(str, x))


def quat(R):
    return np.roll(R.as_quat(), 1)


def pose(node):
    o = node.find("origin")
    if o is None:
        return {}
    rpy = np.fromstring(o.get("rpy", "0 0 0"), sep=" ")
    return {
        "pos": o.get("xyz", "0 0 0"),
        "quat": vec(quat(Rotation.from_euler("xyz", rpy))),
    }


def collisions(name, body, folder, meshbank):
    # Axes and extents measured in the link meshes. Distal pads are separate
    # to preserve their material properties and independent contact identities.
    def hull(kind, size, **pose):
        ET.SubElement(
            body,
            "geom",
            name=name + "_shell",
            type=kind,
            size=size,
            group="3",
            contype="1",
            conaffinity="1",
            **pose,
        )

    if name in FINGERS:
        return
    if name in (
        "right_hand_thumb_rota_link1",
        "right_hand_thumb_rotaback_link2",
        "right_hand_index_rotaback_link2",
        "right_hand_mid_link2",
    ):
        hull("mesh", "1", mesh=name + "_0")
    elif name.startswith("link"):
        import trimesh

        path = folder / "../xarm7/meshes/collision" / (name + ".obj")
        cache = Path(".cache") / (digest(path) + ".stl")
        trimesh.load_scene(path).to_geometry().convex_hull.export(cache)
        ET.SubElement(
            meshbank, "mesh", name=name + "_collision", file=str(cache.resolve())
        )
        hull("mesh", "1", mesh=name + "_collision")
        if name == "link7":
            ET.SubElement(
                body,
                "geom",
                name="mount_shell",
                type="cylinder",
                size=".0365 .004",
                pos="0 0 .003",
                group="3",
            )
    elif name == PALM:
        hull("box", ".042 .021 .047", pos="-.003 0 -.048")
    elif "back" in name or "tip" in name or "_ee_" in name:
        # Fixed covers and marker frames share the enclosing link proxy.
        return
    elif "thumb" in name:
        if "bend" in name:
            hull("capsule", ".009", fromto="0 0 0 .028 .007 0")
        elif name.endswith("1"):
            hull("capsule", ".013", fromto=".005 0 0 .050 0 0")
        else:
            hull("capsule", ".010", fromto="0 0 0 .029 0 0")
    elif "bend" in name:
        hull("capsule", ".0075", fromto="0 0 -.004 0 0 -.017")
    elif name.endswith("1"):
        hull("capsule", ".009", fromto="0 -.002 -.005 0 -.002 -.052")
    else:
        hull("capsule", ".0085", fromto="0 0 0 0 0 -.034")


def robot(xml, world, cfg):
    root, folder, _ = assets(cfg)
    meshbank = ET.SubElement(xml, "asset")
    motors = ET.SubElement(xml, "actuator")
    bodies = {}
    for link in root.iter("link"):
        name = link.get("name")
        joint = root.find(f".//joint/child[@link='{name}']/..")
        if joint is None:
            body = ET.SubElement(
                world, "body", name=name, pos=".84 0 0", quat="0 0 0 1"
            )
        else:
            parent = bodies[joint.find("parent").get("link")]
            body = ET.SubElement(parent, "body", name=name, **pose(joint))
            if joint.get("type") == "revolute":
                j = joint.get("name")
                hand = j.startswith("right")
                limit = joint.find("limit")
                effort = limit.get("effort")
                ET.SubElement(
                    body,
                    "joint",
                    name=j,
                    axis=joint.find("axis").get("xyz"),
                    range=limit.get("lower") + " " + limit.get("upper"),
                    damping=".015" if hand else joint.find("dynamics").get("damping"),
                    armature=".0002" if hand else ".04",
                )
                ET.SubElement(
                    motors, "motor", name=j, joint=j, ctrlrange=f"-{effort} {effort}"
                )
        bodies[name] = body
        mass = link.find("inertial")
        inertia = mass.find("inertia")
        ET.SubElement(
            body,
            "inertial",
            pos=mass.find("origin").get("xyz"),
            mass=mass.find("mass").get("value"),
            fullinertia=vec(
                [inertia.get("i" + ij) for ij in ("xx", "yy", "zz", "xy", "xz", "yz")]
            ),
        )
        for k, col in enumerate(link.findall("visual")):
            path = folder / col.find("geometry/mesh").get("filename")
            if path.suffix == ".glb":
                import trimesh

                cache = Path(".cache") / (digest(path) + ".stl")
                cache.parent.mkdir(exist_ok=True)
                # Rebuild from the hashed source, including all submeshes.
                trimesh.load_scene(path).to_geometry().export(cache)
                path = cache
            tag = f"{name}_{k}"
            ET.SubElement(meshbank, "mesh", name=tag, file=str(path.resolve()))
            color = link.find("visual/material/color")
            rgb = color.get("rgba") if color is not None else ".72 .77 .81 1"
            if rgb.startswith("0.055"):
                rgb = ".13 .16 .2 1"
            ET.SubElement(
                body,
                "geom",
                name=tag,
                type="mesh",
                mesh=tag,
                rgba=rgb,
                contype="0",
                conaffinity="0",
                **pose(col),
            )
        collisions(name, body, folder, meshbank)
        if name in FINGERS:
            pad = FINGERS[name]
            ET.SubElement(
                body,
                "geom",
                name=pad,
                mesh=name + "_0",
                type="mesh",
                rgba=".17 .22 .28 1",
                contype="1",
                conaffinity="1",
                group="3",
                condim="6",
                friction=vec(
                    [
                        cfg["scene"]["pad_friction"] if pad != "middle" else 0.62,
                        0.002,
                        0.0016,
                    ]
                ),
                solref=".002 1",
                solimp=".95 .99 .0004",
            )


def build(cfg):
    xml = ET.Element("mujoco")
    ET.SubElement(xml, "compiler", angle="radian", inertiafromgeom="auto")
    ET.SubElement(
        xml,
        "option",
        timestep=str(cfg["scene"]["dt"]),
        gravity="0 0 -9.81",
        integrator="implicitfast",
        cone="elliptic",
        impratio="100",
        iterations="50",
        tolerance="1e-11",
    )
    vis = ET.SubElement(xml, "visual")
    ET.SubElement(vis, "global", offwidth="960", offheight="720")
    ET.SubElement(vis, "map", znear=".002")
    ET.SubElement(
        vis,
        "headlight",
        ambient=".54 .54 .55",
        diffuse=".67 .67 .65",
        specular=".2 .2 .2",
    )
    ET.SubElement(vis, "rgba", haze=".12 .16 .21 1")
    ET.SubElement(
        ET.SubElement(xml, "asset"),
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".86 .88 .91",
        rgb2=".96 .96 .94",
        width="128",
        height="128",
    )
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        size="2 2 .1",
        rgba=".15 .19 .23 1",
        contype="1",
        conaffinity="1",
    )
    ET.SubElement(world, "light", pos=".15 -.3 .8", dir="-.25 .3 -1")
    if "rig_yaw" in cfg["scene"]:
        from . import compact

        compact.robot(xml, world, cfg)
    else:
        robot(xml, world, cfg)
    palm = world.find(f".//body[@name='{PALM}']")
    ET.SubElement(
        palm, "site", name="wrist", pos="0 0 0", size=".0001", rgba="0 0 0 0", group="3"
    )
    sensors = ET.SubElement(xml, "sensor")
    for kind in ("force", "torque"):
        ET.SubElement(sensors, kind, name="wrist_" + kind, site="wrist")
    origin = np.array(cfg["scene"]["origin_m"])
    ET.SubElement(
        world,
        "geom",
        type="box",
        name="desk",
        size=".19 .22 .073",
        pos=vec(origin - [0, 0, 0.077]),
        contype="1",
        conaffinity="1",
        rgba=".35 .31 .27 1",
    )
    ET.SubElement(
        world,
        "geom",
        type="box",
        name="page",
        size=".105 .148 .002",
        pos=vec(origin - [0, 0, 0.002]),
        contype="1",
        conaffinity="1",
        rgba=".93 .93 .9 1",
        priority="1",
        friction=".12 .00001 .00001",
        solref=".003 1",
        solimp=".65 .89 .0004",
    )
    pen = ET.SubElement(world, "body", name="pen")
    ET.SubElement(pen, "freejoint", name="free")
    ET.SubElement(
        pen,
        "geom",
        name="shaft",
        type="capsule",
        size=str(SHAFT_R),
        fromto="0 0 .014 0 0 .134",
        mass=".011",
        friction=".45 .0005 .0001",
        contype="1",
        conaffinity="1",
        solref=".002 1",
        solimp=".95 .99 .0004",
        rgba=".02 .42 .52 1",
    )
    ET.SubElement(
        pen,
        "geom",
        name="cone",
        type="capsule",
        size=".0018",
        fromto="0 0 .003 0 0 .014",
        mass=".001",
        contype="1",
        conaffinity="1",
        rgba=".3 .37 .4 1",
    )
    ET.SubElement(
        pen,
        "geom",
        name="nib",
        type="sphere",
        size=str(NIB_R),
        mass=".0001",
        contype="1",
        conaffinity="1",
        rgba=".05 .08 .1 1",
    )
    # The clip is part of the 11 g assembly. Its collision volume has
    # zero additional inertia and rotates with the free shaft.
    for name, kind, center, size in [
        ("clip", "box", ".0068 0 .105", ".00105 .0027 .0235"),
        ("clip_base", "box", ".0052 0 .126", ".00255 .0027 .0035"),
        ("clip_end", "sphere", ".006 0 .084", ".00185"),
    ]:
        ET.SubElement(
            pen,
            "geom",
            name=name,
            type=kind,
            pos=center,
            size=size,
            mass="0",
            friction=".45 .0005 .0001",
            rgba=".35 .48 .52 1",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if (
        model.nu != 19
        or model.nq != 26
        or not np.array_equal(model.actuator_trnid[:, 0], np.arange(19))
    ):
        raise ValueError("Unexpected joint mapping")
    return model


def contacts(m, d):
    ids = [m.geom(n).id for n in ("thumb", "index", "middle")]
    page, shaft, nib = [m.geom(n).id for n in ("page", "shaft", "nib")]
    grip = np.zeros(3)
    normals = np.zeros((3, 3))
    pos = np.zeros(3)
    force = 0.0
    hand_page = other = 0
    f = np.empty(6)
    for k, c in enumerate(d.contact):
        pair = {c.geom1, c.geom2}
        mj.mj_contactForce(m, d, k, f)
        if pair == {page, nib}:
            force = f[0]
            pos[:] = c.pos
        elif (
            page in pair
            and not pair.intersection((shaft, nib))
            and all(m.geom_bodyid[k] != m.geom_bodyid[shaft] for k in pair)
        ):
            hand_page += 1
        elif shaft in pair and (pad := next(iter(pair - {shaft}))) in ids:
            j = ids.index(pad)
            grip[j] += f[0]
            normals[j] += f[0] * c.frame[:3] * (1 if c.geom2 == shaft else -1)
        else:
            other += 1
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    return pos, force, grip, normals, hand_page, other


def shaft_depth(d):
    pen = d.body("pen")
    pads = np.array([d.geom(n).xpos for n in FINGERS.values()])
    return (pads - pen.xpos) @ pen.xmat.reshape(3, 3)[:, 2]


def sliding(m, d):
    """Tangential speed difference of the two material points, before integration."""
    speeds = np.zeros(3)
    J = np.empty((2, 3, m.nv))
    ids = [m.geom(n).id for n in FINGERS.values()]
    shaft = m.geom("shaft").id
    for c in d.contact:
        pair = {c.geom1, c.geom2}
        if shaft not in pair:
            continue
        pad = next(iter(pair - {shaft}))
        if pad not in ids:
            continue
        for jac, g in zip(J, [shaft, pad]):
            mj.mj_jac(m, d, jac, None, c.pos, m.geom_bodyid[g])
        speed = (J[0] - J[1]) @ d.qvel
        speeds[ids.index(pad)] = max(
            speeds[ids.index(pad)], np.linalg.norm(c.frame[3:].reshape(2, 3) @ speed)
        )
    return speeds
