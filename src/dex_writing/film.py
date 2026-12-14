"""Ortho cameras and an immutable playback package for offline Cycles."""

from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .evaluate import require
from .scene import assets, pose
from .transfer import FONT, MASTER, VIEWS, audit_transfer, encode


def camera(az, el, bank=0):
    a, e, b = np.radians([az, el, bank])
    z = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    x = np.array([np.cos(a), np.sin(a), 0])
    y = np.cross(z, x)
    return np.stack([np.cos(b) * x + np.sin(b) * y, np.cos(b) * y - np.sin(b) * x, z])


def geometry(path, m, cfg):
    """Bake only fixed URDF visual offsets. Retain the GLB scene graph materials."""
    root, folder, _ = assets(cfg)
    parts = {}
    table = []
    for link in root.findall("link"):
        body = m.body(link.get("name")).id
        for vis in link.findall("visual"):
            src = folder / vis.find("geometry/mesh").get("filename")
            scene = trimesh.load_scene(src)
            base = pose(vis)
            xyz = np.fromstring(base.get("pos", "0 0 0"), sep=" ")
            R = Rotation.from_quat(
                np.roll(np.fromstring(base.get("quat", "1 0 0 0"), sep=" "), -1)
            )
            for node in scene.graph.nodes_geometry:
                tf, key = scene.graph[node]
                mesh = scene.geometry[key]
                if src.suffix.lower() == ".glb":
                    material = mesh.visual.material.name.lower()
                else:
                    material = (
                        "graphite"
                        if vis.find("material/color") is None
                        or vis.find("material/color").get("rgba").startswith("0.055")
                        else "white"
                    )
                vertices = trimesh.transform_points(mesh.vertices, tf)
                k = len(table)
                table.append([body, material])
                parts[f"v{k}"] = np.float32(R.apply(vertices) + xyz)
                parts[f"f{k}"] = np.int32(mesh.faces)
    np.savez_compressed(path, parts=table, **parts)


def storyboard(m, a, pair, cfg, count, ref):
    g = cfg["gates"]
    t = np.arange(count) / 30
    idx = (
        np.round((t - a["t"][0]) / m.opt.timestep).astype(int).clip(0, len(a["t"]) - 1)
    )
    tip = a["tip"][idx]
    origin = np.array(cfg["scene"]["origin_m"])
    d = mj.MjData(m)
    transforms = []
    cams = []
    widths = []
    # Fit once in the projected frame, including all dry transfers.
    axis = Rotation.from_quat(np.roll(a["qpos"][0, 22:], -1)).as_matrix()[:, 2]
    az = np.degrees(np.arctan2(axis[1], axis[0])) - 9
    macro_axis = camera(az - 4, 30)
    bank = np.degrees(np.arctan2(macro_axis[1, 0], macro_axis[0, 0]))
    macro = camera(az - 4, 30, max(0, bank - 4))
    bounds = (a["tip"] - origin) @ macro[:2].T
    mid = (bounds.max(0) + bounds.min(0)) / 2
    span = max(0.063, 1.19 * np.max(np.ptp(bounds, axis=0) * [1, 16 / 9]))

    def focus(x, y, z):
        return origin + Rotation.from_euler("z", az, degrees=True).apply([x, y, z])

    for view, width, target in [
        (camera(az + 5, 16), 0.358, focus(0.032, 0.015, 0.068)),
        (camera(az - 81, 24), 0.390, focus(0.04, 0.029, 0.062)),
        (macro, span, origin + mid @ macro[:2]),
        (camera(0, 90), 0.185, focus(0.025, 0, 0)),
    ]:
        cams.append(np.c_[view.T, target + view[2] * 1.8])
        widths.append(width)
    # Use the identical short trial clock and overhead view for both grips.
    poses = a["qpos"][idx]
    grip_time = None
    if pair is not None:
        old, joint = pair
        active = np.flatnonzero(joint["force"] >= g["load_n"])
        frame = active[len(active) // 2]
        # The middle of a fast first stroke may be a blurred ink front.
        # In that case choose the middle of the directly visible grip samples.
        observed = (
            (ref["stroke"] == 1) & ref["grip_visible"] & (ref["axis_confidence"] > 0)
        )
        if not observed[np.argmin(abs(ref["t"] - joint["t"][frame]))]:
            ts = ref["t"][observed]
            require(len(ts), "No visible grip during first stroke")
            frame = active[np.argmin(abs(joint["t"][active] - ts[len(ts) // 2]))]
        poses = np.vstack([poses, old["qpos"][frame], joint["qpos"][frame]])
        grip_time = joint["t"][frame]
    for i, qpos in enumerate(poses):
        d.qpos[:] = qpos
        mj.mj_forward(m, d)
        p = d.geom("nib").xpos.copy()
        if i < count:
            require(np.linalg.norm(p - tip[i]) < 1e-10, "Playback nib error")
        tf = np.tile(np.eye(4), (m.nbody, 1, 1))
        tf[:, :3, 3] = d.xpos
        tf[:, :3, :3] = d.xmat.reshape(-1, 3, 3)
        transforms.append(tf)
    wet = np.flatnonzero(a["force"] >= g["load_n"])
    return {
        "samples": cfg["film"]["samples"],
        "clip": np.array(
            [
                np.r_[m.geom(k).pos, m.geom(k).size]
                for k in ("clip", "clip_base", "clip_end")
            ]
        ),
        "radius": cfg["film"]["ink_radius_mm"],
        "index": idx,
        "time": t,
        "body": transforms,
        "cam": cams,
        "width": widths,
        "pen": m.body("pen").id,
        "tip": tip,
        "points": a["point"][wet, :2],
        "breaks": np.r_[True, np.diff(wet) > 1],
        "ink_count": np.searchsorted(wet, idx, side="right"),
        "origin": origin,
        **({"grip_time": grip_time} if pair is not None else {}),
    }


WORKER = Path(__file__).with_name("studio.py")


def label(im, words):
    from PIL import Image, ImageDraw, ImageFont

    pic = Image.fromarray(im[:, :, ::-1])
    draw = ImageDraw.Draw(pic)
    face = (
        ImageFont.truetype(str(FONT), 34)
        if FONT.exists()
        else ImageFont.load_default(size=34)
    )
    for x, y, title in words:
        draw.text((x, y), title, font=face, anchor="mm", fill=(54, 55, 53))
    return np.array(pic)[:, :, ::-1].copy()


def short_pair(folder):
    import json

    from .evaluate import snapshot

    choice = json.loads((folder / "study.json").read_text())["selected"]
    return [snapshot(folder / f"short-{j}.npz") for j in (4, choice)]


def grip_traces(pair, ref, load_n):
    """Compare early motion in absolute units without amplifying the poses."""
    import cv2 as cv

    from .transfer import label as caption

    base, joint = pair
    sel = joint["t"] >= -1e-9
    t = joint["t"][sel]
    end = t[-1]
    seen = (ref["t"] <= end) & (ref["axis_confidence"] > 0)
    u = ref["axis"][seen]
    observed = np.degrees(np.arctan2(-u[:, 1], u[:, 0]))

    def angle(a):
        q = a["qpos"][sel, 22:]
        axis = Rotation.from_quat(np.roll(q, -1, axis=1)).as_matrix()[:, :, 2]
        return np.degrees(np.arctan2(axis[:, 1], axis[:, 0]))

    def difference(key):
        delta = joint[key][sel, 7:19] - base[key][sel, 7:19]
        return np.max(np.abs(delta), axis=1)

    ink, gray, green, orange = (
        (59, 50, 42),
        (143, 119, 94),
        (111, 123, 0),
        (37, 99, 208),
    )
    im = np.full((408, 2040, 3), 253, np.uint8)
    caption(im, (40, 40), "First stroke and lift", 34, ink, True)
    for x, title, color in [
        (550, "Visible axis", orange),
        (810, "Tip only", gray),
        (1050, "Hand cues", green),
    ]:
        cv.circle(im, (x - 20, 40), 7, color, -1, cv.LINE_AA)
        caption(im, (x, 40), title, 27, color)
    caption(im, (2000, 40), "Shading shows loaded contact", 26, ink, align="right")
    for i, (title, series) in enumerate(
        [
            (
                "Barrel angle (deg)",
                [
                    (t, angle(base), gray),
                    (t, angle(joint), green),
                    (ref["t"][seen], observed, orange),
                ],
            ),
            (
                "Largest finger torque change (mN m)",
                [(t, 1000 * difference("ctrl"), green)],
            ),
            (
                "Largest finger angle change (deg)",
                [(t, np.degrees(difference("qpos")), green)],
            ),
        ]
    ):
        left, right = i * 680 + 104, i * 680 + 635
        caption(im, (i * 680 + 40, 105), title, 27, ink, True)
        top = max(y.max() for _, y, _ in series)
        bottom = min(y.min() for _, y, _ in series) if i == 0 else 0
        decimals = 3 if top - bottom < 1 else 2
        for row, value in [(156, top), (325, bottom)]:
            caption(
                im, (left - 12, row), f"{value:.{decimals}f}", 22, ink, align="right"
            )
            cv.line(im, (left, row), (right, row), (211, 209, 206), 1)
        for x, value in [(left, "0 s"), (right, f"{end:.2f} s")]:
            caption(im, (x, 366), value, 23, ink, align="center")
        abscissa = np.linspace(left, right, len(t)).round().astype(int)
        im[157:325, abscissa[joint["force"][sel] >= load_n]] = (240, 245, 241)
        for times, values, color in series:
            x = left + times * (right - left) / end
            y = 325 - (values - bottom) * 169 / max(top - bottom, 1e-9)
            points = np.int32(np.rint(np.c_[x, y]))
            if color == orange:
                for point in points:
                    cv.circle(im, point, 4, color, -1, cv.LINE_AA)
            else:
                cv.polylines(im, [points], False, color, 3, cv.LINE_AA)
    return im


def compare_grips(video, path, shots, ref, load_n):
    import cv2 as cv

    im = np.full((456, 2040, 3), 244, np.uint8)
    from .vision import frames, probe

    i = np.argmin(abs(ref["t"] - shots["grip_time"]))
    for j, frame in enumerate(frames(video, probe(video)[0])):
        if j == i:
            image = frame
    w = round(float(ref["diameter_px"]) * 7)
    center = ref["pixel"][i] + ref["axis"][i] * w * 0.28
    still = cv.getRectSubPix(image, (w, round(w * 382 / 680)), tuple(center))
    im[:382, :680] = cv.resize(still, (680, 382))
    for j, k in enumerate(["tip_only", "joint"], 1):
        im[:382, 680 * j : 680 * (j + 1)] = cv.resize(
            cv.imread(str(path / f"{k}.jpg")),
            (680, 382),
            interpolation=cv.INTER_AREA,
        )
    stills = label(
        im,
        [
            (340, 415, f"Video grip   /   {ref['t'][i]:.3f} s"),
            (1020, 415, "Tip only   /   free pen"),
            (1700, 415, "Hand cues   /   free pen"),
        ],
    )
    return np.vstack([stills, grip_traces(short_pair(path), ref, load_n)])


def render_film(folder, m, ref, a, cfg, count, video):
    import json
    import os
    import shutil
    import subprocess

    import cv2 as cv

    from .scene import digest

    shots = storyboard(m, a, short_pair(folder), cfg, count, ref)
    np.savez(folder / "shots.npz", **shots)
    geometry(folder / "geometry.npz", m, cfg)
    # A worker may have finished the exact same immutable scene offline.
    # No partial or stale cache is accepted. Default execution stays local.
    cache = os.environ.get("DEX_CYCLES_RESULT")
    if cache:
        for name in (
            "cycles.json",
            *(f"{v}.mp4" for v in VIEWS),
            "tip_only.jpg",
            "joint.jpg",
        ):
            shutil.copyfile(Path(cache) / name, folder / name)
    else:
        blender = (
            shutil.which("blender")
            or "/Applications/Blender.app/Contents/MacOS/Blender"
        )
        subprocess.run(
            [
                blender,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(WORKER),
                "--",
                str(folder),
                "all",
            ],
            check=True,
        )
    job = json.loads((folder / "cycles.json").read_text())
    from .evaluate import snapshot

    report = playback_report(
        folder, m, shots, snapshot(folder / "geometry.npz"), job, a, cfg
    )
    (folder / "playback.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, value in job["sha256"].items():
        require(
            value == digest(WORKER if name == "studio.py" else folder / name),
            f"Worker mismatch {name}",
        )
    cv.imwrite(
        str(folder / "grip_comparison.png"),
        compare_grips(video, folder, shots, ref, cfg["gates"]["load_n"]),
    )
    from .vision import probe

    encode(folder, video, probe(video)[0], ref, a, cfg["gates"], shots)
    cap = cv.VideoCapture(str(folder / "demo.mp4"))
    frames = []
    for i in [*np.linspace(0, count - 1, 11, dtype=int), count + 89]:
        cap.set(cv.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        require(ok, "Incomplete film")
        frames.append(cv.resize(img, (512, 288), interpolation=cv.INTER_AREA))
    cap.release()
    cv.imwrite(
        str(folder / "contact_sheet.png"),
        np.vstack([np.hstack(frames[i : i + 3]) for i in range(0, len(frames), 3)]),
    )


def inspect_video(path, n, size):
    import json
    import subprocess

    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )["streams"]
    require(
        len(streams) == 1 and streams[0]["codec_type"] == "video",
        "Unexpected audio or stream",
    )
    s = streams[0]
    require(
        (s["width"], s["height"]) == size
        and s["avg_frame_rate"] == "30/1"
        and int(s["nb_frames"]) == n
        and abs(float(s["duration"]) - n / 30) < 1e-4,
        f"Video format or duration {path}",
    )
    ts = np.fromstring(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            text=True,
        ),
        sep="\n",
    )
    require(
        len(ts) == n and np.allclose(ts, np.arange(n) / 30, rtol=0, atol=1e-6),
        "Video clock mismatch",
    )


def audit_film(folder, m, ref, cfg, a, stream, video):
    import json

    import cv2 as cv

    from .evaluate import check_files, finite, snapshot
    from .scene import digest

    count = round(float(stream["duration"]) * 30)
    inspect_video(folder / "demo.mp4", count + 90, MASTER)
    inspect_video(folder / "diagnostics.mp4", count + 90, (1600, 900))
    for v in VIEWS:
        inspect_video(folder / f"{v}.mp4", count, (1920, 1080))
    shots = snapshot(folder / "shots.npz")
    finite(shots)
    desired = storyboard(m, a, short_pair(folder), cfg, count, ref)
    require(
        set(desired) == set(shots)
        and all(np.array_equal(val, shots[k]) for k, val in desired.items()),
        "Inconsistent playback FK or ink",
    )
    meta = json.loads((folder / "cycles.json").read_text())
    require(
        playback_report(
            folder, m, shots, snapshot(folder / "geometry.npz"), meta, a, cfg
        )
        == json.loads((folder / "playback.json").read_text()),
        "Invalid playback report",
    )
    hashes = meta["sha256"]
    require(hashes.pop("studio.py") == digest(WORKER), "Changed studio")
    check_files(
        folder,
        hashes,
        [
            "geometry.npz",
            "shots.npz",
            *(f"{v}.mp4" for v in VIEWS),
            "tip_only.jpg",
            "joint.jpg",
        ],
    )
    require(
        meta["engine"] == "CYCLES" and meta["samples"] == cfg["film"]["samples"],
        "Renderer mismatch",
    )
    log = np.asarray(meta["frames"])
    require(
        log.shape == (count + 2, 5)
        and np.array_equal(log[:, 0], np.arange(count + 2))
        and np.array_equal(log[:, 1], np.r_[shots["ink_count"], 0, 0])
        and np.allclose(
            log[:, 2:], shots["body"][:, int(shots["pen"]), :3, 3], atol=1e-7, rtol=0
        ),
        "Cycles tip or ink mismatch",
    )
    clock = np.load(folder / "diagnostic_clock.npy", allow_pickle=False)
    times = ref["t"]
    from .render import source_indices

    ids = source_indices(times, count)
    size = stream["width"], stream["height"]
    if stream["rotation"] % 180:
        size = size[::-1]
    inspect_video(folder / "overlay.mp4", count, size)
    physics = [int(np.abs(a["t"] - t).argmin()) for t in times[ids]]
    require(np.array_equal(clock, np.c_[ids, physics]), "Diagnostic timing mismatch")
    audit_dashboard(folder, m, ref, cfg, a, clock)
    require(
        np.array_equal(
            compare_grips(video, folder, shots, ref, cfg["gates"]["load_n"]),
            cv.imread(str(folder / "grip_comparison.png")),
        ),
        "Grip comparison mismatch",
    )
    audit_transfer(folder, video, stream, ref, a, cfg["gates"], shots)


def clip_clearance(pack, shots, m):
    """Minimum hand vertex gap over the film. The boxes bound the rounded clip."""
    from .scene import PALM

    body = np.asarray(shots["body"])[: len(shots["time"])]
    inverse = np.linalg.inv(body[:, int(shots["pen"])])
    clip = shots["clip"]
    gap = np.inf
    for i, (link, _) in enumerate(pack["parts"]):
        if int(link) < m.body(PALM).id:
            continue
        rel = inverse @ body[:, int(link)]
        v = pack[f"v{i}"].astype(float)
        for transform in rel:
            xyz = v @ transform[:3, :3].T + transform[:3, 3]
            # Cull using a bound around the entire clip along the barrel.
            near = xyz[
                (xyz[:, 2] > 0.070)
                & (abs(xyz[:, 0]) < 0.016)
                & (abs(xyz[:, 1]) < 0.016)
            ]
            if not len(near):
                continue
            for box in clip[:2]:
                gap = min(gap, np.max(abs(near - box[:3]) - box[3:], axis=1).min())
            gap = min(
                gap, np.linalg.norm(near - clip[2, :3], axis=1).min() - clip[2, 3]
            )
    require(np.isfinite(gap) and gap > 0, "Clip crosses hand mesh")
    return float(gap)


def visible_ink(path, shots, a, g):
    """Sample the decoded nib view at actual stroke positions, before and after."""
    import cv2 as cv

    from .evaluate import arc, ink_groups

    cap = cv.VideoCapture(str(path))
    try:
        gray = []
        for i in [0, len(shots["time"]) - 1]:
            cap.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            require(ok, "Missing macro frame")
            gray.append(cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(float))
    finally:
        cap.release()
    diff = gray[0] - gray[1]
    transform = np.asarray(shots["cam"])[VIEWS.index("tip")]
    width = shots["width"][VIEWS.index("tip")]
    medians = []
    for group in ink_groups(a["t"], a["force"], g):
        points = arc(a["point"][group, :2])
        center = np.column_stack(
            (points, np.full(len(points), shots["origin"][2] + 0.000009))
        )
        uv = (center - transform[:, 3]) @ transform[:, :2]
        px = np.rint(uv / width * [1920, -1920] + [960, 540]).astype(int)
        require(((px >= 0) & (px < [1920, 1080])).all(), "Ink outside macro view")
        medians.append(float(np.median(diff[px[:, 1], px[:, 0]])))
    require(medians and min(medians) > 0, "No visible darkening at a measured stroke")
    return medians


def playback_report(folder, m, shots, pack, job, a, cfg):
    frames = np.asarray(job["frames"])[: len(shots["time"])]
    error = np.linalg.norm(frames[:, 2:] - shots["tip"], axis=1)
    down = a["force"][shots["index"]] >= cfg["gates"]["load_n"]
    # Camera transforms are per view, with no frame dimension.
    T = np.asarray(shots["cam"])[:3]
    centered = shots["tip"][None, :, :] - T[:, None, :, 3]
    uv = centered @ T[:, :, :2]
    pixels = uv / np.asarray(shots["width"])[:3, None, None] * [1920, -1920] + [
        960,
        540,
    ]
    margin = np.minimum(pixels, [1920, 1080] - pixels).min(axis=(1, 2))
    require((margin > 0).all(), "Nib left camera")
    return {
        "macro_median_gray_drop_per_stroke": visible_ink(
            folder / "tip.mp4", shots, a, cfg["gates"]
        ),
        "clip_vertex_gap_m": clip_clearance(pack, shots, m),
        "max_down_tip_error_m": float(error[down].max()),
        "max_lift_tip_error_m": float(error[~down].max()),
        "fixed_view_min_margin_px": dict(zip(VIEWS, margin.tolist())),
        "cut_frames": [],
    }


def audit_dashboard(folder, m, ref, cfg, a, ids):
    """Compare decoded robot panels against FK at wet, dry and completion frames."""
    import cv2 as cv

    from .render import H, W, X, Y, robot_view

    cap = cv.VideoCapture(str(folder / "diagnostics.mp4"))
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    d = mj.MjData(m)
    with mj.Renderer(m, height=H, width=W) as renderer:
        for i in np.unique(
            np.r_[
                np.linspace(0, len(ids) - 1, 10, dtype=int),
                np.flatnonzero(np.diff(ref["contact"][ids[:, 0]])),
            ]
        ):
            cap.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            require(ok, "Diagnostic decode")
            idx, k = ids[i]
            now = ref["t"][idx]
            target = robot_view(
                m,
                d,
                renderer,
                cam,
                a,
                k,
                cfg["gates"],
                ref["page_to_world"][:3, 3],
                now,
            )
            view = frame[Y : Y + H, X[1] : X[1] + W]
            require(
                max(cv.mean(cv.absdiff(view, target))) < 6, "Dashboard not synchronized"
            )
    cap.release()
