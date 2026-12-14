"""Export the generic MuJoCo rig in the same link-local format as film.geometry."""

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def geometry(path, m):
    """Tessellate the visible arm and hand in metres. Studio adds the pen and set."""
    root = m.body("arm0").id
    sphere = trimesh.creation.icosphere(subdivisions=4)
    parts = []
    arrays = {}
    for i, body in enumerate(m.geom_bodyid):
        # Group 3 is the hidden palm collision box. The three contact pads
        # have both a visual and a physical role and must stay in the render.
        if (
            m.body_rootid[body] != root
            or m.geom_group[i] >= 3
            or m.geom_rgba[i, 3] <= 0
        ):
            continue
        kind = m.geom_type[i]
        size = m.geom_size[i]
        material = "white" if m.geom_rgba[i, :3].mean() > 0.5 else "graphite"
        if kind == mj.mjtGeom.mjGEOM_CAPSULE:
            # Both use local +Z. MuJoCo stores half the distance between caps.
            mesh = trimesh.creation.capsule(
                radius=size[0], height=2 * size[1], count=(36, 72)
            )
            vertices, faces = mesh.vertices, mesh.faces
        elif kind == mj.mjtGeom.mjGEOM_SPHERE:
            vertices, faces = sphere.vertices * size[0], sphere.faces
            material = "silver"  # Joint bearings
        elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
            vertices, faces = sphere.vertices * size, sphere.faces
        else:
            raise ValueError(f"Unsupported generic hand geometry {i} (type {kind})")

        # Body poses from the replay are applied later, once per frame.
        rotation = Rotation.from_quat(m.geom_quat[i], scalar_first=True)
        k = len(parts)
        parts.append([body, material])
        arrays[f"v{k}"] = np.float32(rotation.apply(vertices) + m.geom_pos[i])
        arrays[f"f{k}"] = np.int32(faces)
    np.savez_compressed(path, parts=parts, **arrays)
