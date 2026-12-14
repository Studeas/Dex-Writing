"""Synchronize the upright source, fixed views and independent force channels."""

import subprocess
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evaluate import ink_groups, page_xy, require
from .render import MP4_CLOCK, detail, overlay, path, source_indices
from .vision import frames, project, spans

FONT = Path("/System/Library/Fonts/HelveticaNeue.ttc")
VIEWS = ("side", "front", "tip")
MASTER = (3840, 2160)
# BGR, all labels drawn on the same ink-dark background.
BG = (33, 25, 18)
FG = (242, 245, 246)
MUTED = (190, 177, 160)
RULE = (74, 62, 49)
BLUE = (255, 195, 115)
RED = (111, 144, 255)
GREEN = (186, 218, 112)
LEFT, RIGHT = 1578, 3748
MAP = np.array([[1090.0, 0, 640], [0, -1090.0, 360], [0, 0, 1.0]])
PANELS = ((1184, 176), (2496, 176), (1184, 980))


@lru_cache(maxsize=32)
def face(size, bold):
    if FONT.exists():
        return ImageFont.truetype(str(FONT), size, index=int(bold))
    return ImageFont.load_default(size=size)


def label(im, xy, text, size, color=FG, bold=False, align="left"):
    """Antialiased, centered vertically. Render only the small label rectangle."""
    font = face(size, bold)
    w = round(font.getlength(text)) + 10
    h = 2 * size
    x, y = xy
    x -= {"left": 5, "center": w // 2, "right": w - 5}[align]
    y -= size
    tile = Image.fromarray(im[y : y + h, x : x + w])
    ImageDraw.Draw(tile).text((5, size), text, font=font, anchor="lm", fill=color)
    im[y : y + h, x : x + w] = np.asarray(tile)


def timeline(ref, a, g):
    """Two independent event strips and two unfiltered time series, in N."""
    layer = np.full((452, 2592, 3), BG, np.uint8)
    lo, hi = LEFT - 1184, RIGHT - 1184

    def at(t):
        return np.int32(np.rint(lo + (hi - lo) * t / ref["t"][-1]))

    for sec in range(int(ref["t"][-1]) + 1):
        x = at(sec)
        cv.line(layer, (x, 30), (x, 374), RULE, 2)
        label(layer, (x, 408), f"{sec}s", 28, MUTED, align="center")
    for y, tag, color, down, times in [
        (52, "Video contact", BLUE, ref["contact"], ref["t"]),
        (100, "Nib contact", RED, a["force"] >= g["load_n"], a["t"]),
    ]:
        label(layer, (5, y), tag, 34, color, True)
        cv.line(layer, (lo, y), (hi, y), RULE, 2)
        for number, (i, j) in enumerate(spans(down), 1):
            start, end = at(times[[i, j - 1]])
            cv.rectangle(layer, (start, y - 16), (end, y + 16), color, -1)
            if times is ref["t"]:
                label(
                    layer, ((start + end) // 2, y), str(number), 27, BG, True, "center"
                )
    # Separate scales keep the measured nib force visible next to hand weight.
    valid = a["t"] >= -1e-8
    for top, bottom, tag, color, values, vmin, vmax in [
        (
            142,
            230,
            "Nib force",
            RED,
            a["force"],
            0.0,
            max(0.35, np.ceil(a["force"].max() * 20) / 20 + 0.05),
        ),
        (
            258,
            374,
            "Wrist Fz",
            GREEN,
            a["wrist_world"][:, 2],
            min(8.5, np.floor(a["wrist_world"][valid, 2].min())),
            max(13.5, np.ceil(a["wrist_world"][valid, 2].max())),
        ),
    ]:
        label(layer, (5, top + 17), tag, 34, color, True)
        for y, v in [(top, vmax), (bottom, vmin)]:
            label(layer, (lo - 24, y), f"{v:g}", 27, MUTED, align="right")
            cv.line(layer, (lo, y), (hi, y), RULE, 2)
        series = values[valid]
        require(series.min() >= vmin and series.max() <= vmax, "Signal outside chart")
        y = bottom - (series - vmin) * (bottom - top) / (vmax - vmin)
        cv.polylines(
            layer,
            [np.c_[at(a["t"][valid]), np.rint(y)].astype(np.int32)],
            False,
            color,
            4,
            cv.LINE_AA,
        )
    return layer


class Transfer:
    """One clock for the motor state, deposited ink and the force cursor."""

    def __init__(self, ref, a, g, shots):
        self.ref, self.a, self.shots = ref, a, shots
        self.xy = page_xy(ref, a["point"])
        self.loaded = a["force"] >= g["load_n"]
        self.starts = np.array(
            [group[0] for group in ink_groups(a["t"], a["force"], g)]
        )
        im = np.full((2160, 3840, 3), BG, np.uint8)
        label(im, (64, 60), "Handwriting transfer", 58, FG, True)
        label(
            im,
            (1184, 60),
            "xArm7   /   Right XHand   /   MuJoCo   /   Free pen",
            39,
            MUTED,
        )
        cv.line(im, (64, 109), (3776, 109), RULE, 2)
        for x, y, title in [
            (64, 141, "Human demonstration"),
            (1184, 141, "XHand   /   Side"),
            (2496, 141, "XHand   /   Front"),
            (1184, 937, "Nib close-up"),
            (2496, 937, "Stroke transfer"),
        ]:
            label(im, (x, y), title, 37, FG, True)
        for x, title, color in [
            (3060, "Extracted path", BLUE),
            (3474, "Simulated ink", RED),
        ]:
            cv.line(im, (x - 76, 937), (x - 22, 937), color, 9, cv.LINE_AA)
            label(im, (x, 937), title, 34, color)
        paper = im[980:1700, 2496:3776]
        paper[:] = (242, 247, 249)
        self.ids = np.searchsorted((ref["t"][1:] + ref["t"][:-1]) / 2, shots["time"])
        self.chart = timeline(ref, a, g)
        im[1700:2152, 1184:3776] = self.chart
        self.dimmed = cv.addWeighted(
            self.chart, 0.38, np.full_like(self.chart, BG), 0.62, 0
        )
        self.base = im

    def frame(self, i, human, views):
        im = self.base.copy()
        j = self.ids[i]
        if human.shape[:2] == (1920, 1080):
            im[176:2096, 64:1144] = human
        else:
            ref = self.ref
            im[176:784, 64:1144] = cv.resize(
                human, (1080, 608), interpolation=cv.INTER_AREA
            )
            label(im, (64, 850), "Writing hand", 37, FG, True)
            mode = ["Unknown", "Nib visible", "Estimated", "Ink front"][
                ref["nib_status"][j]
            ]
            label(im, (1144, 850), mode, 35, MUTED, align="right")
            im[896:1504, 64:1144] = detail(overlay(human, ref, j), ref, j, 1080, 608)
            label(im, (64, 1585), "Source observations", 37, FG, True)
            cv.line(im, (64, 1630), (1144, 1630), RULE, 2)
            for r, (name, value) in enumerate(
                [
                    ("Source time", f"{ref['t'][j]:.3f} s"),
                    ("Nib confidence", f"{ref['confidence'][j]:.2f}"),
                    (
                        "Thumb and index",
                        "Visible" if ref["grip_visible"][j] else "Partial or hidden",
                    ),
                    (
                        "Contact estimate",
                        "Uncertain"
                        if ref["contact_state"][j] < 0
                        else ("Down" if ref["contact"][j] else "Up"),
                    ),
                    ("Simulation span", f"{ref['page_to_world'][0, 0] * 1000:g} mm"),
                ]
            ):
                y = 1690 + 89 * r
                label(im, (64, y), name, 35, MUTED)
                label(im, (1144, y), value, 35, FG, align="right")
        for (x, y), frame in zip(PANELS, views, strict=True):
            require(
                frame is not None and frame.shape == (1080, 1920, 3),
                "Missing fixed view",
            )
            im[y : y + 720, x : x + 1280] = cv.resize(
                frame, (1280, 720), interpolation=cv.INTER_AREA
            )
        k = self.shots["index"][i]
        now = self.shots["time"][i]
        ref = self.ref
        n = self.starts.searchsorted(k, side="right")
        down = self.loaded[k]
        label(
            im, (2496, 60), f"Stroke   {n:02d} / {len(self.starts):02d}", 41, FG, True
        )
        color = RED if down else MUTED
        cv.circle(im, (3078, 60), 12, color, -1, cv.LINE_AA)
        label(im, (3110, 60), "Pen down" if down else "Pen up", 41, color, True)
        label(im, (3776, 60), f"{now:05.2f} s", 41, FG, align="right")

        # Different widths reveal errors between the two coincident trajectories.
        paper = im[980:1700, 2496:3776]
        path(
            paper, ref["xy"][: j + 1], ref["contact"][: j + 1], (199, 109, 25), 17, MAP
        )
        path(paper, self.xy[: k + 1], self.loaded[: k + 1], (48, 68, 227), 8, MAP)
        if down:
            cursor = project(MAP, self.xy[k]).round().astype(int)
            cv.circle(paper, cursor, 21, (46, 65, 194), 4, cv.LINE_AA)

        x = min(RIGHT, round(LEFT + (RIGHT - LEFT) * now / ref["t"][-1]))
        im[1728:2080, x : RIGHT + 1] = self.dimmed[28:380, x - 1184 : RIGHT - 1184 + 1]
        cv.line(im, (x, 1728), (x, 2080), FG, 4, cv.LINE_AA)
        for y, value in [
            (1911, self.a["force"][k]),
            (2028, self.a["wrist_world"][k, 2]),
        ]:
            label(im, (1189, y), f"{value:.3f} N", 36)
        return im


def sequence(folder, video, stream, ref, a, g, shots, check_overlay=False):
    """Decode each original frame exactly once and keep the last frame for 3 s."""
    times = shots["time"]
    ids = source_indices(ref["t"], len(times))
    require(
        np.array_equal(np.unique(ids), np.arange(len(ref["t"])))
        and np.max(abs(times - ref["t"][ids])) <= np.diff(ref["t"]).max(),
        "Source clock gap",
    )
    layout = Transfer(ref, a, g, shots)
    readers = [cv.VideoCapture(str(folder / f"{v}.mp4")) for v in VIEWS]
    marks = cv.VideoCapture(str(folder / "overlay.mp4")) if check_overlay else None
    try:
        source = frames(video, stream)
        for i, j in enumerate(ids):
            if not i or ids[i - 1] != j:
                human = next(source)
                if check_overlay:
                    marked = overlay(human, ref, j)
            if check_overlay:
                ok, actual = marks.read()
                require(ok, "Missing overlay frame")
                residual = cv.absdiff(actual, marked)
                require(
                    max(cv.mean(residual)) < 5
                    and max(cv.mean(residual[12:72, 12:765])) < 12,
                    "Overlay differs from source measurements",
                )
            frame = layout.frame(i, human, [r.read()[1] for r in readers])
            yield frame
        require(next(source, None) is None, "Extra source frames")
        require(not any(r.read()[0] for r in readers), "Extra view frames")
    finally:
        if marks is not None:
            marks.release()
        for r in readers:
            r.release()
    for _ in range(90):
        yield frame


def encode(folder, video, stream, ref, a, g, shots):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "3840x2160",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        *MP4_CLOCK,
        str(folder / "demo.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for im in sequence(folder, video, stream, ref, a, g, shots):
            encoder.stdin.write(memoryview(im))
        encoder.stdin.close()
        require(encoder.wait() == 0, "Master encoding failed")
    cv.imwrite(str(folder / "hold.png"), im)


def audit_transfer(folder, video, stream, ref, a, g, shots):
    """Rebuild the four video panels, chart, cursor and ink from scratch."""
    cap = cv.VideoCapture(str(folder / "demo.mp4"))
    try:
        for target in sequence(
            folder, video, stream, ref, a, g, shots, check_overlay=True
        ):
            ok, frame = cap.read()
            require(ok, "Short master")
            delta = cv.absdiff(frame, target)
            for x, y, w, h in [
                (64, 176, 1080, 1920),
                *((x, y, 1280, 720) for x, y in PANELS),
                (2496, 980, 1280, 720),
                (1184, 1700, 2592, 452),
                (64, 0, 3712, 176),
            ]:
                require(
                    max(cv.mean(delta[y : y + h, x : x + w])) < 4,
                    "Master differs from source or trace",
                )
        require(not cap.read()[0], "Long master")
        require(
            np.array_equal(target, cv.imread(str(folder / "hold.png"))), "Stale hold"
        )
    finally:
        cap.release()
