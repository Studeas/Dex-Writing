"""Small local film. Both video panels and the contact trace use the same clock."""

import subprocess

import cv2 as cv
import mujoco as mj
import numpy as np

from . import evaluate, render, vision

INK = (50, 36, 24)
BLUE = (230, 76, 33)


def fit_crop(shape, points, aspect=1):
    h, w = shape[:2]
    lo, hi = points.min(0), points.max(0)
    extent = max((hi[0] - lo[0]) / aspect, hi[1] - lo[1])
    height = int(min(h, w / aspect, max(0.52 * min(w, h), 1.55 * extent)))
    width = int(height * aspect)
    x, y = ((lo + hi) / 2).astype(int)
    left = np.clip(x - width // 2, 0, w - width)
    top = np.clip(y - height // 2, 0, h - height)
    return np.s_[top : top + height, left : left + width]


def draw_trace(image, points, mask, color, width):
    for i, j in vision.spans(mask):
        coords = points[i:j]
        cv.polylines(image, [coords], False, color, width, cv.LINE_AA)
        cv.circle(image, coords[0], width // 2, color, -1, cv.LINE_AA)


def preview(path, video, meta, ref, model, a, cfg, mode, name):
    from . import ReplayError

    count = int(np.ceil(ref["t"][-1] * 30)) + 1
    times = np.arange(count) / 30
    sources = render.source_indices(ref["t"], count)
    steps = np.searchsorted((a["t"][1:] + a["t"][:-1]) / 2, times)
    frames = vision.frames(video, meta)
    points = ref["pixel"][ref["contact"]]
    if "shaft_px" in ref:
        points = ref["shaft_px"].reshape(-1, 2)
    points = points * ref.get("display_scale", 1)
    origin = ref["page_to_world"][:3, 3]
    wet = a["force"] >= cfg["gates"]["load_n"]
    projected = evaluate.page_xy(ref, a["point"])
    span = np.ptp(ref["xy"][ref["contact"]], axis=0)
    scale = min(956 / max(span[0], 0.01), 208 / max(span[1], 0.01))

    def panel(xy):
        return np.rint(xy * [scale, -scale] + [538, 681]).astype(np.int32)

    target, ink = panel(ref["xy"]), panel(projected)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    axis = ref["axis"][ref["axis_confidence"] > 0]
    yaw = np.median(np.arctan2(-axis[:, 1], axis[:, 0]))
    cam.azimuth = 78 + np.degrees(yaw)
    cam.elevation = -24
    cam.lookat[:] = origin + [0.027 * np.cos(yaw), 0.027 * np.sin(yaw), 0.063]
    cam.distance = 0.295
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    opt.geomgroup[3] = 0
    d = mj.MjData(model)
    model.geom("ground").rgba[:] = [0.87, 0.88, 0.9, 1]
    model.geom("desk").rgba[:] = [0.72, 0.68, 0.61, 1]
    model.geom("shaft").rgba[:] = [0.11, 0.2, 0.35, 1]
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.42
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1080x810",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    canvas = np.full((810, 1080, 3), (246, 248, 250), np.uint8)

    def tag(x, text):
        w = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.57, 1)[0][0]
        cv.rectangle(canvas, (x + 16, 16), (x + 42 + w, 54), INK, -1)
        cv.putText(
            canvas,
            text,
            (x + 29, 41),
            cv.FONT_HERSHEY_SIMPLEX,
            0.57,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )

    try:
        renderer = mj.Renderer(model, height=540, width=540, max_geom=4000)
    except Exception as exc:
        raise ReplayError(
            "MuJoCo needs an OpenGL display. On Linux with a GPU try MUJOCO_GL=egl."
        ) from exc
    with renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        last = -1
        for source, k in zip(sources, steps):
            while last < source:
                frame = next(frames)
                last += 1
                if last == 0:
                    crop = fit_crop(frame.shape, points)
            canvas[:540, :540] = cv.resize(
                frame[crop], (540, 540), interpolation=cv.INTER_AREA
            )
            d.qpos[:] = a["qpos"][k]
            mj.mj_forward(model, d)
            renderer.update_scene(d, camera=cam, scene_option=opt)
            render.draw_ink(renderer.scene, a, k, cfg["gates"])
            canvas[:540, 540:] = renderer.render()[:, :, ::-1]
            canvas[540:] = (246, 248, 250)
            caption = "Estimated motion" if mode == "motion" else "Visible ink"
            tag(0, "Edited lettering" if "design" in ref else caption)
            tag(540, "MuJoCo / " + name)
            draw_trace(
                canvas,
                target[: source + 1],
                ref["contact"][: source + 1],
                (209, 204, 198),
                8,
            )
            draw_trace(canvas, ink[: k + 1], wet[: k + 1], BLUE, 4)
            cv.putText(
                canvas,
                "Simulated ink",
                (24, 574),
                cv.FONT_HERSHEY_SIMPLEX,
                0.62,
                BLUE,
                1,
                cv.LINE_AA,
            )
            encoder.stdin.write(canvas.tobytes())
        # Drain any frames after the final rounded display timestamp.
        for _ in frames:
            pass
        encoder.stdin.close()
        if encoder.wait():
            raise ReplayError(
                "Couldn't export the movie. Check that FFmpeg includes libx264."
            )
