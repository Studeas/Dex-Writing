"""Blender 5.0 Cycles worker. All geometry is in millimetres in this file."""

import json
import os
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

S = bpy.context.scene
LINK = S.collection.objects.link
M = {}


def material(name, rgb, rough=0.4, metal=0.0, clear=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*rgb, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if clear:
        bs.inputs["Coat Weight"].default_value = 0.65
        bs.inputs["Transmission Weight"].default_value = 0.55
        bs.inputs["IOR"].default_value = 1.48
        blend = tree.nodes.new("ShaderNodeMixShader")
        blend.inputs[0].default_value = clear
        passthrough = tree.nodes.new("ShaderNodeBsdfTransparent")
        tree.links.new(bs.outputs[0], blend.inputs[1])
        tree.links.new(passthrough.outputs[0], blend.inputs[2])
        tree.links.new(blend.outputs[0], tree.nodes["Material Output"].inputs[0])
    if name in ("paper", "sleeve"):
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 9
        noise.inputs["Detail"].default_value = 2
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.18
        bump.inputs["Distance"].default_value = 0.027
        tc = tree.nodes.new("ShaderNodeTexCoord")
        tree.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    M[name] = mat


def palette():
    material("white", (0.71, 0.74, 0.75), 0.29, 0.08)
    material("silver", (0.36, 0.39, 0.42), 0.29, 0.75)
    material("graphite", (0.037, 0.045, 0.055), 0.37, 0.17)
    material("metal", (0.52, 0.56, 0.58), 0.18, 0.92)
    material("steel", (0.15, 0.16, 0.17), 0.25, 0.78)
    material("clear", (0.63, 0.70, 0.73), 0.10, 0.06, 0.77)
    material("sleeve", (0.35, 0.35, 0.33), 0.33, 0.02, 0.56)
    material("refill", (0.022, 0.023, 0.028), 0.27)
    material("ink", (0.008, 0.010, 0.018), 0.8)
    material("edge", (0.45, 0.44, 0.40), 0.78)
    material("paper", (0.84, 0.80, 0.69), 0.77)
    material("desk", (0.60, 0.57, 0.53), 0.53)
    material("ground", (0.57, 0.61, 0.62), 0.65)


def finish(obj, mat, parent=None, rounding=0):
    obj.data.materials.append(M[mat])
    obj.parent = parent
    if rounding:
        mod = obj.modifiers.new("Edge", "BEVEL")
        mod.width = rounding
        mod.segments = 4
    return obj


def mesh(mat, v, f, parent=None, smooth=False):
    data = bpy.data.meshes.new(mat)
    data.from_pydata(v, [], f)
    data.update()
    obj = bpy.data.objects.new(mat, data)
    LINK(obj)
    if smooth:
        data.shade_smooth()
        data.set_sharp_from_angle(angle=0.64)
    return finish(obj, mat, parent)


def block(mat, p, size, edge=0, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=p)
    obj = bpy.context.object
    obj.data.transform(Matrix.Diagonal((*size, 1)))
    return finish(obj, mat, parent, edge)


def ball(mat, p, r, parent):
    bpy.ops.mesh.primitive_uv_sphere_add(
        radius=r, segments=48, ring_count=32, location=p
    )
    obj = bpy.context.object
    obj.data.shade_smooth()
    return finish(obj, mat, parent)


def lathe(parent, mat, profile):
    n = 72
    a = np.arange(n) * 2 * np.pi / n
    v = [(r * x, r * y, z) for z, r in profile for x, y in zip(np.cos(a), np.sin(a))]
    f = [
        (j + k, j + (k + 1) % n, j + n + (k + 1) % n, j + n + k)
        for j in range(0, len(v) - n, n)
        for k in range(n)
    ]
    f.extend([tuple(reversed(range(n))), tuple(range(len(v) - n, len(v)))])
    mesh(mat, v, f, parent, True)


def pen(parent, clip):
    ball("steel", (0, 0, 0), 0.62, parent)
    lathe(
        parent,
        "metal",
        [
            (0.16, 0.52),
            (1.6, 0.69),
            (1.78, 1.05),
            (3, 1.15),
            (3.3, 1.67),
            (7.7, 2.52),
            (8.2, 2.58),
            (8.4, 2.39),
            (8.8, 2.39),
            (9, 2.8),
            (12.3, 3.8),
            (12.5, 3.65),
            (15, 4.7),
        ],
    )
    for z in [4.1, 5.1, 6.1]:
        r = 1.69 + 0.19 * (z - 3.3)
        lathe(parent, "steel", [(z, r), (z + 0.21, r + 0.05)])
    lathe(parent, "refill", [(12, 1.8), (14, 2.43), (85, 2.43), (86, 2.24)])
    lathe(parent, "white", [(85, 2.35), (114, 2.35), (118, 3.05), (133, 3.05)])
    lathe(
        parent,
        "sleeve",
        [
            (11, 3.8),
            (12, 4.65),
            (14, 5.38),
            (15, 5.5),
            (48, 5.5),
            (49, 5.38),
            (51, 5.38),
        ],
    )
    lathe(
        parent,
        "clear",
        [(50, 5.27), (64, 5.27), (65, 5.5), (130, 5.5), (132, 5.22), (134, 5.2)],
    )
    for z in np.arange(50, 65, 1.25):
        lathe(
            parent,
            "clear",
            [(z, 5.22), (z + 0.18, 5.45), (z + 0.53, 5.49), (z + 0.72, 5.22)],
        )
    for z in [14.4, 48.8, 64.9, 112, 130.3]:
        lathe(parent, "metal", [(z, 5.42), (z + 0.31, 5.43)])
    lathe(
        parent,
        "steel",
        [(132, 4.3), (134, 4.3), (134, 3.65), (138.4, 3.65), (139.4, 2.35)],
    )
    for part in clip[:2]:
        block("clear", part[:3], 2 * part[3:], 0.95, parent)
    ball("clear", clip[2, :3], clip[2, 3], parent)


def stage(origin):
    x, y, z = origin
    block("ground", (0, 0, -15), (12000, 12000, 30))
    block("desk", (x, y, z - 77), (380, 440, 146), 5)
    block("paper", (x, y, z - 2), (210, 296, 4), 0.38)
    # Thin edges distinguish stacked leaves.
    for depth in [0.35, 1.35, 2.35, 3.35]:
        block("edge", (x, y, z - depth), (210.01, 296.01, 0.035))
    for p, w, power, color in [
        ((-220, -530, 1120), 800, 17, (1, 0.91, 0.80)),
        ((1450, -340, 780), 650, 5, (0.78, 0.87, 1)),
        ((620, 710, 980), 620, 12, (1, 0.97, 0.94)),
        ((520, 2150, 1550), 1800, 16, (1, 0.96, 0.89)),
    ]:
        light = bpy.data.lights.new("Softbox", "AREA")
        light.shape = "DISK"
        light.size = w
        light.energy = power * 1e7
        light.color = color
        obj = bpy.data.objects.new("Softbox", light)
        LINK(obj)
        obj.location = p
        obj.rotation_euler = (
            (Vector(origin) - obj.location).to_track_quat("-Z", "Y").to_euler()
        )


def ink(data, pts, starts, z, r):
    data.splines.clear()
    if not len(pts):
        return
    for path in np.split(pts, np.flatnonzero(starts)[1:]):
        if len(path) == 1:
            path = np.repeat(path, 2, axis=0)
            path[1, 0] += 0.001
        # Simplify only within one uninterrupted run of loaded samples.
        length = np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
        keep = np.r_[
            0, np.flatnonzero(np.diff(np.floor(length / 0.04))) + 2, len(path) - 1
        ]
        xy = path[np.unique(keep)]
        spline = data.splines.new("POLY")
        spline.points.add(len(xy) - 1)
        spline.points.foreach_set(
            "co", np.c_[xy, np.full(len(xy), z), np.ones(len(xy))].astype("f").ravel()
        )
    data.bevel_depth = float(r)


def setup(samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global S, LINK
    S = bpy.context.scene
    LINK = S.collection.objects.link
    S.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    kind = "METAL" if sys.platform == "darwin" else "OPTIX"
    # Some packaged Blender builds omit a GPU backend entirely.
    try:
        prefs.compute_device_type = kind
        prefs.refresh_devices()
    except (TypeError, ValueError, RuntimeError):
        devices = []
    else:
        for device in prefs.devices:
            device.use = device.type == kind
        devices = [d.name for d in prefs.devices if d.use]
    S.cycles.device = "GPU" if devices else "CPU"
    S.cycles.use_denoising = True
    if devices and kind == "OPTIX":
        S.cycles.denoiser = "OPTIX"
    S.cycles.samples = int(samples)
    S.cycles.max_bounces = 5
    S.cycles.transparent_max_bounces = 18
    S.cycles.sample_clamp_indirect = 4
    S.cycles.use_animated_seed = False
    S.cycles.use_adaptive_sampling = False
    S.render.use_persistent_data = True
    S.render.resolution_x, S.render.resolution_y = 1920, 1080
    S.render.resolution_percentage = 100
    S.render.image_settings.file_format = "JPEG"
    S.render.image_settings.quality = 98
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - Medium High Contrast"
    S.view_settings.exposure = -2.83
    S.world = bpy.data.worlds.new("Daylight")
    S.world.use_nodes = True
    S.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.62,
        0.68,
        0.78,
        1,
    )
    S.world.node_tree.nodes["Background"].inputs[1].default_value = 1.28
    cam = bpy.data.cameras.new("Lens")
    cam.type = "ORTHO"
    cam.clip_end = 16000
    S.camera = bpy.data.objects.new("Camera", cam)
    LINK(S.camera)
    return {
        "blender": bpy.app.version_string,
        "engine": S.render.engine,
        "devices": devices,
        "backend": kind if devices else "CPU",
        "samples": int(samples),
        "denoise": S.cycles.denoiser,
    }


def main(path, request):
    with np.load(path / "shots.npz") as f:
        shots = dict(f)
    app = request == "app"
    meta = setup(shots["samples"])
    palette()
    stage(shots["origin"] * 1000)
    links = []
    for i in range(shots["body"].shape[1]):
        link = bpy.data.objects.new(str(i), None)
        LINK(link)
        links.append(link)
    with np.load(path / "geometry.npz") as pack:
        for k, (b, mat) in enumerate(pack["parts"]):
            vertices, faces = pack[f"v{k}"] * 1000, pack[f"f{k}"]
            if app:
                # Shared normals smooth the highlight across split CAD vertices.
                vertices, reverse = np.unique(vertices, axis=0, return_inverse=True)
                faces = reverse.reshape(-1)[faces]
            mesh(str(mat), vertices, faces, links[int(b)], True)
    barrel = links[int(shots["pen"])]
    pen(barrel, shots["clip"] * 1000)
    lines = bpy.data.curves.new("Loaded points", "CURVE")
    lines.dimensions = "3D"
    lines.bevel_resolution = 2
    lines.use_fill_caps = True
    drawing = bpy.data.objects.new("Trace", lines)
    LINK(drawing)
    finish(drawing, "ink")
    drawing.scale.z = 0.12
    drawing.location.z = shots["origin"][2] * 1000 + 0.009
    n = len(shots["time"])
    log = []
    views = ("side", "front", "tip")
    has_comparison = "grip_time" in shots
    total = n + 2 if has_comparison else n
    if app:
        views = ("side", "tip")
        meta["size"] = [[540, 576], [1080, 608]]
        S.cycles.max_bounces = 3
        S.cycles.transparent_max_bounces = 12
        if meta["backend"] == "METAL":
            S.cycles.denoiser = "OPENIMAGEDENOISE"
            S.cycles.denoising_use_gpu = True
            S.cycles.denoising_prefilter = "FAST"
            S.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            meta["denoise"] = S.cycles.denoiser
    indices = (
        range(total) if request in ("all", "app") else map(int, request.split(","))
    )
    for i in indices:
        start = time.time()
        for obj, T in zip(links, shots["body"][i]):
            T = T.copy()
            T[:3, 3] *= 1000
            obj.matrix_world = Matrix(T)
        end = int(shots["ink_count"][i]) if i < n else 0
        ink(
            lines,
            shots["points"][:end] * 1000,
            shots["breaks"][:end],
            0,
            shots["radius"],
        )
        for k, name in enumerate(views) if i < n else [(3, "")]:
            if app:
                S.render.resolution_x, S.render.resolution_y = meta["size"][k]
            tf = np.eye(4)
            tf[:3] = shots["cam"][k]
            tf[:3, 3] *= 1000
            S.camera.matrix_world = Matrix(tf)
            S.camera.data.ortho_scale = shots["width"][k] * 1000
            file = (
                f"{name}{i:04d}.jpg"
                if i < n
                else ("tip_only.jpg" if i == n else "joint.jpg")
            )
            S.render.filepath = str(path / file)
            bpy.ops.render.render(write_still=True)
        log.append([i, end, *[x / 1000 for x in barrel.matrix_world.translation]])
        print("Rendered", i, round(time.time() - start, 3), flush=True)
    if request == "all":
        command = [
            os.environ.get("FFMPEG", "ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "30",
            "-i",
            "{name}%04d.jpg",
            "-frames:v",
            str(n),
            "-an",
            "-threads",
            "6",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "{name}.mp4",
        ]
        for name in views:
            subprocess.run([x.format(name=name) for x in command], check=True, cwd=path)
        meta["encoder"] = subprocess.check_output(
            [command[0], "-version"], text=True
        ).splitlines()[0]
        meta["command"] = command[1:]
        meta["sha256"] = {
            f.name: sha256(f.read_bytes()).hexdigest()
            for f in [
                Path(__file__),
                path / "shots.npz",
                path / "geometry.npz",
                *(path / f"{v}.mp4" for v in views),
                *(
                    [path / "tip_only.jpg", path / "joint.jpg"]
                    if has_comparison
                    else []
                ),
            ]
        }
    (path / "cycles.json").write_text(json.dumps(dict(**meta, frames=log), indent=2))


if __name__ == "__main__":
    folder, frames = sys.argv[sys.argv.index("--") + 1 :]
    main(Path(folder).resolve(), frames)
