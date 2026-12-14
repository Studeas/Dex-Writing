"""An asset-free 7 + 12 joint teaching rig built entirely from MuJoCo primitives.

Coordinates are design choices in millimetres at the nominal writing pose.
This is a generic approximation, not the vendor robot. Only the pads,
palm and free pen have collision volumes. Shell details are visual.
"""

from xml.etree.ElementTree import SubElement

import numpy as np
from scipy.spatial.transform import Rotation

from .scene import PALM, SHAFT_R, quat, vec

WHITE = ".86 .88 .92 1"
DARK = ".115 .14 .18 1"
CONTROL = {"omega": 110, "preload": 1.25, "indent": 0.000070, "finger_share": 0.1}
FIT = {
    "finger_rad": [0.6] * 8,
    "center_mm": [-48, 0, -73],
    "rotation_vector": [0, 0, 0],
    "reach_mm": 38,
    "tilt_deg": 31,
    "roll_deg": 0,
}


def robot(xml, world, cfg):
    motors = SubElement(xml, "actuator")

    def joint(parent, name, delta, axis, start, effort, arm=False):
        body = SubElement(parent, "body", name=name, pos=vec(np.array(delta) / 1000))
        SubElement(
            body,
            "joint",
            name=name,
            axis=vec(axis),
            ref=str(start),
            range=vec([start - 2, start + 2]),
            damping="0.3" if arm else ".015",
            armature=".04" if arm else ".00025",
        )
        SubElement(
            body,
            "inertial",
            mass="1" if arm else ".02",
            pos="0 0 0",
            diaginertia=".004 .004 .004" if arm else "1e-5 1e-5 1e-5",
        )
        SubElement(motors, "motor", joint=name, ctrlrange=f"-{effort} {effort}")
        return body

    def segment(parent, delta, radius, color=WHITE):
        SubElement(
            parent,
            "geom",
            type="capsule",
            size=str(radius / 1000),
            fromto="0 0 0 " + vec(np.array(delta) / 1000),
            rgba=color,
            contype="0",
            conaffinity="0",
        )

    rot = Rotation.from_euler("ZY", [cfg["scene"]["rig_yaw"], 31], degrees=True)
    origin = 1000 * np.array(cfg["scene"]["origin_m"])
    palm = origin + rot.apply([48, 0, 111])
    wrist = palm + rot.apply([40, 0, 40])
    x, y, z = np.eye(3)
    joints = [
        ([820, 0, 65], z, 0.03),
        ([820, 0, 175], y, -0.41),
        ([790, 0, 310], z, 0.04),
        ([740, 0, 460], y, 0.56),
        (wrist + [45, 0, 90], x, -0.1),
        (wrist + [25, 0, 45], y, 1.09),
        (wrist, z, 0.025),
    ]
    parent = world
    prev = np.zeros(3)
    for i, (p, axis, start) in enumerate(joints):
        parent = joint(parent, f"arm{i}", p - prev, axis, start, 90, True)
        target = joints[i + 1][0] if i < 6 else palm
        segment(parent, np.subtract(target, p), 29 if i < 5 else 22)
        SubElement(
            parent,
            "geom",
            type="sphere",
            size=".032" if i < 5 else ".024",
            rgba=DARK,
            contype="0",
            conaffinity="0",
        )
        prev = np.array(p)
    body = SubElement(
        parent, "body", name=PALM, pos=vec((palm - wrist) / 1000), quat=vec(quat(rot))
    )
    SubElement(
        body, "inertial", mass=".32", pos="0 0 0", diaginertia=".0003 .0003 .0003"
    )
    SubElement(
        body, "geom", type="box", size=".019 .037 .031", group="3", pos=".006 0 0"
    )
    for x_shift, radii, color in (
        (".003", ".024 .045 .04", DARK),
        (".009", ".025 .046 .04", WHITE),
    ):
        SubElement(
            body,
            "geom",
            type="ellipsoid",
            size=radii,
            pos=x_shift + " 0 0",
            rgba=color,
            contype="0",
            conaffinity="0",
        )
    # Three opposing soft contacts, spaced by 120 degrees, around a round shaft.
    radius = 0.007
    pad = (SHAFT_R + radius - 0.000015) * 1000
    fingers = [
        ("thumb", [[39, -29, 100], [8, -40, 82], [-10, -32, 59]], -120),
        ("index", [[32, 24, 98], [-8, 31, 90], [-23, 25, 61]], 120),
        ("middle", [[48, 6, 86], [39, 4, 51]], 0),
        ("ring", [[57, 24, 89], [65, 28, 55]], None),
        ("little", [[65, -13, 91], [78, -15, 66]], None),
    ]
    for j, (name, path, angle) in enumerate(fingers):
        link = body
        prev = np.array([48, 0, 111])
        if angle is not None:
            a = np.radians(angle)
            end = [pad * np.cos(a), pad * np.sin(a), 38]
        else:
            end = [48 + j * 3, path[-1][1], 52]
        segment(body, np.asarray(path[0]) - prev, 9, DARK)
        for i, p in enumerate(path):
            axis = ([z, y, x] if j < 2 else [y, z])[i]
            start = 0.6 if j < 3 else (1.50, 1.43, 1.58, 1.48)[2 * (j - 3) + i]
            link = joint(link, f"{name}{i}", p - prev, axis, start, 1.2)
            delta = np.subtract(path[i + 1] if i + 1 < len(path) else end, p)
            segment(link, delta, 7.4 if i == 0 else 6.2, WHITE if i == 0 else DARK)
            SubElement(
                link,
                "geom",
                type="sphere",
                size=".0082",
                rgba=DARK,
                contype="0",
                conaffinity="0",
            )
            if i and i + 1 < len(path):
                segment(link, delta * 0.73, 6.9, WHITE)
            prev = np.array(p)
        if angle is not None:
            SubElement(
                link,
                "geom",
                name=name,
                type="ellipsoid",
                size=vec([radius, radius, 0.009]),
                pos=vec(delta / 1000),
                rgba=DARK,
                condim="6",
                friction=vec([0.95, 0.004, 0.004]),
                solref=".002 1",
                solimp=".95 .99 .0004",
            )
