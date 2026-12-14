"""Small regressions for the free pen, camera projection and contact audit."""

from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from dex_writing import compact
from dex_writing.control import run_physics
from dex_writing.evaluate import audit_physics, config
from dex_writing.film import camera, clip_clearance
from dex_writing.scene import URDF, build, contacts
from dex_writing.study import probes


@pytest.fixture(scope="module")
def rig_config():
    cfg = config()
    roots = (Path("assets"), Path(cfg["scene"]["asset_root"]))
    if not any((root / URDF).is_file() for root in roots):
        # Align the built-in hand with the reference shaft in the motor test.
        cfg["scene"]["rig_yaw"] = 10.0
        cfg["control"] = compact.CONTROL
        cfg["grips"] = [compact.FIT]
    return cfg


@pytest.fixture(scope="module")
def robot(rig_config):
    return build(rig_config)


@pytest.fixture(scope="module")
def xarm_meshes(rig_config):
    if "rig_yaw" in rig_config["scene"]:
        pytest.skip("Optional xArm7 and XHand meshes are unavailable")


def test_orthographic_camera():
    view = camera(0, 90)
    assert np.allclose(view @ view.T, np.eye(3))
    assert np.linalg.det(view) == pytest.approx(1)


def test_collision_coverage(robot, rig_config):
    assert not robot.neq
    names = ["desk", "ground", "page", "thumb", "index", "middle", "clip", "nib"]
    if "rig_yaw" not in rig_config["scene"]:
        names.extend(["link3_shell", "link6_shell"])
    for name in names:
        geom = robot.geom(name)
        assert geom.contype[0] and geom.conaffinity[0]
    # A horizontal pen hits the outer desk or floor, never the page.
    for x, y, z in [(0.42, 0.18, 0.146), (0.07, 0.0, 0.0)]:
        d = mj.MjData(robot)
        d.qpos[19:] = [x, y, z + 0.005, 0.5**0.5, 0, 0.5**0.5, 0]
        mj.mj_forward(robot, d)
        pos, force, *_, unexpected = contacts(robot, d)
        assert unexpected and force == 0 and not pos.any()


def test_free_grip_motor_replay_and_contact_tampering(robot, rig_config):
    cfg = rig_config
    matrix = np.diag([0.005] * 3 + [1.0])
    matrix[:3, 3] = cfg["scene"]["origin_m"]
    ref = {
        "t": np.arange(9) * 0.04,
        "xy": np.zeros((9, 2)),
        "confidence": np.ones(9),
        "axis": np.tile([0.985, -0.174], (9, 1)),
        "axis_confidence": np.ones(9),
        "finger_confidence": np.ones((9, 3)),
        "grip_offset_d": np.zeros((9, 3, 2)),
        "aperture_d": np.ones(9),
        "contact": np.array([0, 0, 0, 1, 1, 1, 0, 0, 0], bool),
        "page_to_world": matrix,
    }
    a = run_physics(robot, ref, cfg["control"], cfg["grips"][0])
    if "rig_yaw" not in cfg["scene"]:
        assert probes(robot, a["qpos"][0])["index_middle"]
    assert a["force"].max() > 0.01 and not a["other"].any()
    audit_physics(robot, a, cfg)
    weight = robot.body_mass[robot.body("right_hand_link").id :].sum() * 9.81
    rest = (a["t"] > -0.04) & (a["t"] < 0)
    assert a["wrist_world"][rest, 2].mean() == pytest.approx(weight, abs=0.002)
    assert a["wrist"].shape == (len(a["t"]), 6)
    for key in [
        "pad_slip",
        "sliding",
        "depth",
        "other",
        "hand_page",
        "grip",
        "wrist",
        "wrist_world",
    ]:
        copy = a[key].copy()
        copy[50] += 1
        with pytest.raises(ValueError, match="Physics mismatch"):
            audit_physics(robot, a | {key: copy}, cfg)


def test_clip_vertex_inside_housing_fails(robot):
    body = np.tile(np.eye(4), (1, robot.nbody, 1, 1))
    shots = {
        "body": body,
        "time": [0],
        "pen": robot.body("pen").id,
        "clip": np.array(
            [
                np.r_[robot.geom(k).pos, robot.geom(k).size]
                for k in ("clip", "clip_base", "clip_end")
            ]
        ),
    }
    pack = {
        "parts": [(robot.body("right_hand_link").id, "graphite")],
        "v0": np.array([[0.0068, 0, 0.105]]),
    }
    with pytest.raises(ValueError, match="Clip crosses"):
        clip_clearance(pack, shots, robot)


@pytest.mark.usefixtures("xarm_meshes")
def test_original_hand_meshes_share_distal_collision_frame(robot):
    from dex_writing.scene import FINGERS, PALM

    on_hand = (robot.geom_bodyid >= robot.body(PALM).id) & (
        robot.geom_bodyid < robot.body("pen").id
    )
    assert not (robot.geom_type[on_hand] == mj.mjtGeom.mjGEOM_SPHERE).any()
    for name, pad in FINGERS.items():
        visible = robot.geom(name + "_0")
        contact = robot.geom(pad)
        assert contact.type[0] == mj.mjtGeom.mjGEOM_MESH
        assert contact.dataid[0] == visible.dataid[0]
        np.testing.assert_array_equal(contact.pos, visible.pos)
        np.testing.assert_array_equal(contact.quat, visible.quat)


def test_web_requires_crossing_between_grip_and_tail():
    from dex_writing.study import web_crossing

    pivots = np.array([[[-1, -1, 6], [-1, 1, 6], [1, -1, 6], [1, 1, 6]]], float) * 0.01
    report = web_crossing(pivots, 0.14, np.array([0.04]))
    assert report["min_tail_extension_mm"] == pytest.approx(80)
    for position in ([0.025, 0, 0], [0, 0, 0.09], [0, 0, -0.035]):
        with pytest.raises(ValueError, match="web"):
            web_crossing(pivots + position, 0.14, np.array([0.04]))


@pytest.mark.usefixtures("xarm_meshes")
def test_thumb_proximal_housing_cannot_support_barrel(robot):
    from dex_writing.study import pair_in_data, web_report

    hand = "right_hand_thumb_rota_link1"
    proxy = robot.geom(hand + "_shell")
    assert proxy.type[0] == mj.mjtGeom.mjGEOM_MESH
    assert proxy.dataid[0] == robot.geom(hand + "_0").dataid[0]
    d = mj.MjData(robot)
    mj.mj_fwdPosition(robot, d)
    # Force a non-tripod hit. The sensor audit must reject the mesh
    # intersection even if the candidate is missing valid grasp contacts.
    d.qpos[19:22] += d.geom(hand + "_0").xpos - d.geom("shaft").xpos
    mj.mj_forward(robot, d)
    assert pair_in_data(robot, d, "shaft", hand + "_shell")
    with pytest.raises(ValueError, match="Barrel intersects"):
        web_report(robot, {"qpos": d.qpos[None, :]})


def test_master_shows_original_and_only_measured_ink():
    from dex_writing.transfer import Transfer

    times = np.arange(4, dtype=float)
    points = np.array([[0, 0, 0], [0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], float)
    ref = {
        "t": times,
        "xy": points[:, :2],
        "contact": np.array([False, True, True, False]),
        "page_to_world": np.eye(4),
    }
    actual = {
        "t": times,
        "point": points,
        "force": np.array([0, 0, 0.2, 0]),
        "wrist_world": np.tile([0, 0, 11.0], (4, 1)),
    }
    layout = Transfer(
        ref, actual, config()["gates"], {"time": times, "index": np.arange(4)}
    )
    source = np.zeros((1920, 1080, 3), np.uint8)
    source[5:14, 3:9] = 140
    angles = [np.full((1080, 1920, 3), v, np.uint8) for v in (32, 64, 96)]

    def red_pixels(im):
        paper = im[980:1700, 2496:3776]
        return ((paper[:, :, 2] > 180) & (paper[:, :, 0] < 100)).sum()

    dry = layout.frame(1, source, angles)
    np.testing.assert_array_equal(dry[176:2096, 64:1144], source)
    assert (dry[320, 1540, 0], dry[340, 3000, 0], dry[1134, 1600, 0]) == (32, 64, 96)
    assert red_pixels(dry) == 0
    assert red_pixels(layout.frame(2, source, angles)) > 0
    assert red_pixels(layout.frame(3, source, angles)) > 0
