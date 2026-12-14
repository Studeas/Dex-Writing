"""Portrait Studio cut. Source, camera views and tip load share a 30 fps clock."""

import subprocess

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import ReplayError, film, render, vision
from .preview import fit_crop
from .transfer import face, label

PAPER = (246, 248, 249)
NAVY = (53, 36, 17)
BLUE = (223, 69, 30)


def pictures(folder, i):
    views = []
    for name, shape in (("side", (576, 540)), ("tip", (608, 1080))):
        image = cv.imread(str(folder / f"{name}{i:04d}.jpg"))
        if image is None or image.shape[:2] != shape:
            raise ReplayError(
                "A Blender frame is missing or incomplete. Please render again."
            )
        views.append(image)
    return views


def badge(image, x, title):
    w = round(face(24, True).getlength(title)) + 42
    tile = image[24:74, x : x + w]
    layer = tile.copy()
    cv.rectangle(layer, (8, 0), (w - 9, 49), PAPER, -1)
    cv.rectangle(layer, (0, 8), (w - 1, 41), PAPER, -1)
    for u in (8, w - 9):
        for v in (8, 41):
            cv.circle(layer, (u, v), 8, PAPER, -1, cv.LINE_AA)
    cv.addWeighted(layer, 0.93, tile, 0.07, 0, tile)
    label(image, (x + 20, 49), title, 24, NAVY, True)


def pressure(a, times):
    # The small smoothing window reduces sensor chatter for display only.
    raw = gaussian_filter1d(a["force"], 0.002 / np.median(np.diff(a["t"])))
    values = np.interp(times, a["t"], raw)
    ceiling = max(0.28, 1.04 * values.max())
    xy = np.column_stack(
        (np.linspace(260, 1030, len(times)), 1310 - 92 * values / ceiling)
    )
    return np.rint(xy).astype(np.int32), values


def plot(image, points, value):
    for y in (1218, 1264, 1310):
        cv.line(image, (260, y), (1030, y), (218, 219, 216), 1, cv.LINE_AA)
    cv.polylines(image, [points], False, BLUE, 3, cv.LINE_AA)
    x, y = points[-1]
    cv.line(image, (x, 1210), (x, 1310), BLUE, 1, cv.LINE_AA)
    cv.circle(image, (x, y), 10, PAPER, -1, cv.LINE_AA)
    cv.circle(image, (x, y), 6, BLUE, -1, cv.LINE_AA)
    label(image, (44, 1239), "Tip force", 26, (125, 105, 89), True)
    label(image, (44, 1290), f"{value:.2f} N", 42, NAVY)


def compose(folder, studio, video, meta, ref, a, mode, rig, times):
    indices = render.source_indices(ref["t"], len(times))
    stream = vision.frames(video, meta)
    canvas = np.full((1350, 1080, 3), PAPER, np.uint8)
    pts = ref["pixel"][ref["contact"]]
    if "shaft_px" in ref:
        pts = ref["shaft_px"].reshape(-1, 2)
    pts = pts * ref.get("display_scale", 1.0)
    curve, force = pressure(a, times)
    path = folder / "demo.mp4"
    temp = folder / "encoding.mp4"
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
        "1080x1350",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p,setsar=1",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        last = -1
        for i, source in enumerate(indices):
            while last < source:
                frame = next(stream)
                last += 1
                if last == 0:
                    crop = fit_crop(frame.shape, pts, 538 / 576)
            hand, tip = pictures(studio, i)
            canvas[:576, :538] = cv.resize(
                frame[crop], (538, 576), interpolation=cv.INTER_AREA
            )
            canvas[:576, 542:] = hand[:, 1:-1]
            canvas[580:1188] = tip
            canvas[1188:] = PAPER
            caption = "Estimated motion" if mode == "motion" else "Visible ink"
            badge(canvas, 24, "Edited lettering" if "design" in ref else caption)
            badge(canvas, 566, rig + "  /  MuJoCo")
            plot(canvas, curve[: i + 1], force[i])
            encoder.stdin.write(canvas.tobytes())
        for _ in stream:
            pass
        encoder.stdin.close()
        if encoder.wait():
            raise ReplayError(
                "Couldn't export the movie. Check that FFmpeg includes libx264."
            )
    film.inspect_video(temp, len(times), (1080, 1350))
    temp.replace(path)
