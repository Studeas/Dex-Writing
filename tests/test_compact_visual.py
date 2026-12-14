"""Check the studio mesh package against MuJoCo without starting Blender."""

import mujoco as mj
import numpy as np

from dex_writing import compact_visual, evaluate, scene


def test_compact_geometry_follows_mujoco(tmp_path):
    cfg = evaluate.config()
    cfg["scene"]["rig_yaw"] = 37.0
    m = scene.build(cfg)
    path = tmp_path / "geometry.npz"
    compact_visual.geometry(path, m)

    # Apply a non-default pose after export so a baked world transform fails.
    d = mj.MjData(m)
    d.qpos[:19] += np.linspace(-0.2, 0.3, 19)
    mj.mj_forward(m, d)
    visible = [
        i
        for i, body in enumerate(m.geom_bodyid)
        if body not in (0, m.body("pen").id) and m.geom_type[i] != mj.mjtGeom.mjGEOM_BOX
    ]
    with np.load(path) as pack:
        assert len(pack["parts"]) == len(visible) == 50
        for k, ((body, material), i) in enumerate(zip(pack["parts"], visible)):
            body = int(body)
            assert body == m.geom_bodyid[i]
            vertices, faces = pack[f"v{k}"], pack[f"f{k}"]
            assert vertices.dtype == np.float32 and faces.dtype == np.int32
            assert faces.shape[1] == 3
            assert faces.min() >= 0 and faces.max() < len(vertices)

            # Studio parents vertices to each link. Undo the complete geom
            # pose from MuJoCo to measure the surface in primitive coordinates.
            world = vertices @ d.xmat[body].reshape(3, 3).T + d.xpos[body]
            local = (world - d.geom_xpos[i]) @ d.geom_xmat[i].reshape(3, 3)
            size = m.geom_size[i]
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_ELLIPSOID:
                radii = size
            else:
                radii = np.full(3, size[0])
                if m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
                    local[:, 2] -= np.clip(local[:, 2], -size[1], size[1])
            np.testing.assert_allclose(
                np.linalg.norm(local / radii, axis=1), 1, atol=1e-6
            )
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE:
                assert material == "silver"
            elif m.geom_rgba[i, 0] > 0.8:
                assert material == "white"
            else:
                assert material == "graphite"


def test_compact_geometry_skips_hidden_visuals(tmp_path):
    cfg = evaluate.config()
    cfg["scene"]["rig_yaw"] = 0.0
    m = scene.build(cfg)
    m.geom_rgba[m.geom_bodyid == m.body("little0").id, 3] = 0
    path = tmp_path / "geometry.npz"
    compact_visual.geometry(path, m)
    with np.load(path) as pack:
        bodies = pack["parts"][:, 0].astype(int)
        assert m.body("little0").id not in bodies
        assert m.body("little1").id in bodies
