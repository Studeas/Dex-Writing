"""Synchronize upright source frames, saved dynamics and measured ink."""

import itertools
import subprocess

import cv2 as cv
import mujoco as mj
import numpy as np

from .evaluate import page_xy
from .vision import frames, probe, project, spans

BG = (37, 27, 19)
FG = (242, 246, 248)
MUTED = (188, 174, 155)
PAPER = (245, 249, 250)
BLUE = (217, 113, 36)
CORAL = (55, 75, 227)
TEAL = (179, 214, 99)
LIGHT_BLUE = (255, 191, 121)
LIGHT_CORAL = (102, 132, 255)
X = (44, 556, 1068)
W, H = 488, 428
Y = 153
MAP = np.array([[422.0, 0, 244], [0, -422.0, 214], [0, 0, 1.0]])
# Use integral frame durations in both MP4 clocks, including the last sample.
MP4_CLOCK = ("-movie_timescale", "30000", "-video_track_timescale", "30000")


def text(im, s, x, y, color=FG, size=0.63, width=1):
    cv.putText(im, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, width, cv.LINE_AA)


def sheet():
    panel = np.full((H, W, 3), PAPER, np.uint8)
    return panel


def path(panel, points, loaded, color, width, M=MAP):
    # Break the polyline at every dry sample, including sub-debounce gaps.
    for a, b in spans(loaded):
        pts = np.rint(project(M, points[a:b]) * 16).astype(np.int32)
        cv.polylines(panel, [pts], False, color, width, cv.LINE_AA, 4)
        if b == a + 1:
            cv.circle(panel, pts[0], 8 * width, color, -1, cv.LINE_AA, 4)


def header(title, grasp):
    image = np.full((900, 1600, 3), BG, np.uint8)
    text(image, title, 44, 65, FG, 1.25, 2)
    text(image, "xArm7   /   Right XHand   /   MuJoCo", 938, 61, MUTED, 0.68, 1)
    text(image, grasp.upper() + " PEN", 1392, 61, TEAL, 0.66, 2)
    cv.line(image, (44, 91), (1555, 91), (75, 64, 54), 1)
    return image


def panel(im, i, title, sub, content, color=FG):
    x = X[i]
    text(im, title, x, 133, color, 0.74, 2)
    im[Y : Y + H, x : x + W] = content
    text(im, sub, x, Y + H + 38, MUTED, 0.57)


def timeline(im, ref, a, g, now):
    left, right = 160, 1554

    def coord(t):
        return np.int32(left + (right - left) * t / ref["t"][-1])

    for y, name, data, color in [
        (705, "Reference", ref, LIGHT_BLUE),
        (744, "Contact", a, LIGHT_CORAL),
    ]:
        text(im, name, 44, y + 6, FG, 0.54)
        cv.line(im, (left, y), (right, y), (82, 64, 50), 1)
        down = data["contact"] if data is ref else data["force"] >= g["load_n"]
        for k, (i, j) in enumerate(spans(down), 1):
            start, end = coord(data["t"][[i, j - 1]])
            cv.rectangle(im, (start, y - 7), (end, y + 7), color, -1)
            if data is ref:
                text(im, str(k), int((start + end) / 2) - 5, y - 20, color, 0.52)
    text(im, "Force (N)", 44, 809, FG, 0.54)
    t = a["t"]
    good = t >= 0
    graph = np.c_[coord(t[good]), 819 - 96 * a["force"][good]]
    cv.polylines(im, [np.int32(graph)], False, LIGHT_CORAL, 1, cv.LINE_AA)
    for i in range(int(ref["t"][-1]) + 1):
        x = coord(i)
        text(im, f"{i}s", x - 8, 857, MUTED, 0.47)
    if now is not None:
        x = coord(now)
        cv.line(im, (x, 659), (x, 828), FG, 2, cv.LINE_AA)


def comparison(ref, a, metrics, g):
    s = metrics["trace"]
    num = lambda x: f"{x:.4f}" if x is not None else "n/a"
    title = "Stroke comparison" if metrics["passed"] else "Incomplete replay"
    im = header(title + "   /   " + str(s["actual"]) + " contacts", metrics["grasp"])
    registered = cv.warpPerspective(
        ref["after"],
        MAP @ np.linalg.inv(ref["page_to_raster"]),
        (W, H),
        borderValue=244,
    )
    panel(
        im,
        0,
        "Recorded ink",
        f"Page fit   {metrics['source']['registration_median_px']:.2f} px   /   median",
        cv.cvtColor(registered, cv.COLOR_GRAY2BGR),
    )
    target, ink = sheet(), sheet()
    path(target, ref["xy"], ref["contact"], BLUE, 5)
    path(ink, page_xy(ref, a["point"]), a["force"] >= g["load_n"], CORAL, 5)
    panel(
        im,
        1,
        "Recovered strokes",
        f"{s['reference']} strokes   /   assumed {1000 * ref['page_to_world'][0, 0]:g} mm span",
        target,
        LIGHT_BLUE,
    )
    panel(
        im,
        2,
        "Simulated ink",
        f"RMSE  {num(s['rmse_mm'])}    P95  {num(s['p95_mm'])} mm",
        ink,
        LIGHT_CORAL,
    )
    timeline(im, ref, a, g, None)
    return im


def event_image(ref, grasp):
    # Time ramp in the page frame plus a per-event reprojected contact sheet.
    im = np.full((1190, 1600, 3), BG, np.uint8)
    text(im, "Recovered events   /   " + grasp + " pen", 44, 63, FG, 1.15, 2)
    text(
        im,
        "Circle = start     |     Fine gray = travel     |     Violet to yellow = time",
        44,
        106,
        MUTED,
        0.62,
    )
    M = np.array([[935.0, 0, 550], [0, -935.0, 430], [0, 0, 1.0]])
    page = cv.warpPerspective(
        ref["after"],
        M @ np.linalg.inv(ref["page_to_raster"]),
        (1100, 860),
        borderMode=cv.BORDER_REPLICATE,
    )
    page = cv.cvtColor(page, cv.COLOR_GRAY2BGR)
    pts = project(M, ref["xy"]).round().astype(int)
    ramp = cv.applyColorMap(
        np.arange(256, dtype=np.uint8).reshape(-1, 1), cv.COLORMAP_PLASMA
    )
    for i, (p, q) in enumerate(itertools.pairwise(pts)):
        if not ref["contact"][i] or not ref["contact"][i + 1]:
            cv.line(page, p, q, (183, 183, 183), 1, cv.LINE_AA)
        else:
            c = tuple(map(int, ramp[int(255 * ref["t"][i] / ref["t"][-1]), 0]))
            cv.line(page, p, q, c, 5, cv.LINE_AA)
    labels = []
    for k, (a, b) in enumerate(spans(ref["contact"]), 1):
        x, y = pts[a]
        cv.circle(page, (x, y), 9, BG, 2, cv.LINE_AA)
        pt = np.array([x - 30, y - 12])
        if any(np.linalg.norm(pt - used) < 30 for used in labels):
            pt[1] -= 28
        labels.append(pt)
        text(page, str(k), *pt, BG, 0.77, 2)
        text(
            im,
            f"{k:02d}     {ref['t'][a]:5.3f} - {ref['t'][b - 1]:5.3f} s",
            1180,
            200 + 65 * k,
            FG,
            0.65,
        )
    im[147:1007, 44:1144] = page
    text(im, "Contact intervals", 1180, 195, TEAL, 0.72, 2)
    text(
        im,
        "Gray segments show projected pen-up travel. See the overlay for uncertain and unknown intervals.",
        44,
        1073,
        MUTED,
        0.65,
    )
    text(
        im,
        "Shaded regions in the source are not simulated ink. Times use the first displayed video frame as zero.",
        44,
        1124,
        MUTED,
        0.65,
    )
    return im


def draw_ink(scene, a, k, g):
    # Additional visual geometry only, after update_scene. Endpoints are
    # actual contact points. Never feed these decorations to MuJoCo dynamics.
    for l, r in spans(a["force"][: k + 1] >= g["load_n"]):
        pts = a["point"][l:r:40].copy()
        pts = np.vstack([pts, a["point"][r - 1]])
        pts[:, 2] += 0.00008
        for p, q in itertools.pairwise(pts):
            if scene.ngeom >= scene.maxgeom:
                raise ValueError("Render geometry capacity exceeded")
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom,
                mj.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                p,
                np.eye(3).ravel(),
                np.array([0.78, 0.09, 0.04, 1], np.float32),
            )
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.00016, p, q)
            scene.ngeom += 1


def robot_view(m, d, renderer, cam, a, k, g, origin, time):
    d.qpos[:] = a["qpos"][k]
    mj.mj_forward(m, d)
    cam.lookat[:] = origin + [0.035, 0.015, 0.068]
    cam.azimuth = 82
    cam.elevation = -21
    cam.distance = 0.275
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    opt.geomgroup[3] = 0
    renderer.update_scene(d, camera=cam, scene_option=opt)
    draw_ink(renderer.scene, a, k, g)
    return renderer.render()[:, :, ::-1]


def overlay(frame, ref, i):
    """Original image with only time-available deposits and visible hand cues."""
    im = frame.copy()
    T = ref["page_to_pixel"][i]
    path(im, ref["xy"][: i + 1], ref["contact"][: i + 1], (220, 128, 16), 2, T)
    status = int(ref["nib_status"][i])
    uncertain = ref["contact_state"][i] < 0
    color = (0, 155, 255) if uncertain else (55, 55, 213)
    p = ref["pixel"][i]
    if status:
        if ref["axis_confidence"][i] > 0:
            cv.line(
                im,
                np.int32(p),
                np.int32(p + ref["axis"][i] * ref["diameter_px"] * 5),
                (156, 74, 40),
                3,
                cv.LINE_AA,
            )
        cv.circle(im, np.int32(p), 12, color, 3, cv.LINE_AA)
    start = np.searchsorted(ref["t"], ref["t"][i] - 0.24)
    for j, c in enumerate([(212, 50, 165), (64, 178, 15), (255, 160, 0)]):
        if not ref["finger_confidence"][i, j]:
            continue
        path(
            im,
            ref["finger_page"][start : i + 1, j],
            ref["finger_confidence"][start : i + 1, j] > 0,
            c,
            3,
            T,
        )
        q = np.int32(ref["finger_px"][i, j])
        cv.circle(im, q, 10, (255, 255, 255), -1, cv.LINE_AA)
        cv.circle(im, q, 8, c, -1, cv.LINE_AA)
        text(im, "TIM"[j], *(q + [10, -8]), c, 0.72, 2)
    if ref["wrist_visible"][i]:
        cv.circle(im, np.int32(ref["wrist_px"][i]), 13, TEAL, 4, cv.LINE_AA)
    mode = ["unknown", "nib", "estimated", "ink front"][status]
    state = "uncertain" if uncertain else ("down" if ref["contact"][i] else "up")
    cv.rectangle(im, (12, 12), (765, 72), BG, -1)
    text(
        im,
        f"{ref['t'][i]:05.2f} s  /  {mode}  /  {state}  /  confidence {ref['confidence'][i]:.2f}",
        28,
        51,
        LIGHT_CORAL if uncertain else FG,
        0.82,
        2,
    )
    return im


def detail(frame, ref, i, width, height):
    span = round(ref["diameter_px"] * 6)
    center = ref["pixel"][i] + ref["axis"][i] * span * 0.23
    size = np.array([span, round(span * height / width)]).clip(max=frame.shape[1::-1])
    center = np.clip(center, size / 2, np.array(frame.shape[1::-1]) - size / 2)
    return cv.resize(
        cv.getRectSubPix(frame, tuple(size), tuple(center)),
        (width, height),
        interpolation=cv.INTER_CUBIC,
    )


def source_indices(times, count):
    return np.searchsorted((times[1:] + times[:-1]) * 0.5, np.arange(count) / 30)


def render(folder, video, m, ref, a, metrics, cfg):
    g = cfg["gates"]
    final = comparison(ref, a, metrics, g)
    cv.imwrite(str(folder / "comparison.png"), final)
    cv.imwrite(str(folder / "events.png"), event_image(ref, metrics["grasp"]))
    meta, ts = probe(video)
    base = header("Handwriting replay", metrics["grasp"])
    xy = page_xy(ref, a["point"])
    cursor = page_xy(ref, a["tip"])
    loads = a["force"] >= g["load_n"]
    origin = ref["page_to_world"][:3, 3]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1600x900",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        *MP4_CLOCK,
        str(folder / "diagnostics.mp4"),
    ]
    clock = []
    ids = source_indices(ts, round(float(meta["duration"]) * 30))
    size = meta["width"], meta["height"]
    if meta["rotation"] % 180:
        size = size[::-1]
    cmd2 = cmd.copy()
    cmd2[cmd2.index("1600x900")] = f"{size[0]}x{size[1]}"
    cmd2[-1] = str(folder / "overlay.mp4")
    with (
        mj.Renderer(m, height=H, width=W) as renderer,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
        subprocess.Popen(cmd2, stdin=subprocess.PIPE) as extra,
    ):
        written = 0
        for i, frame in enumerate(frames(video, meta)):
            now = ts[i]
            k = int(np.abs(a["t"] - now).argmin())
            im = base.copy()
            annotated = overlay(frame, ref, i)
            human = detail(annotated, ref, i, W, H)
            state = (
                "uncertain"
                if ref["contact_state"][i] < 0
                else ("down" if ref["contact"][i] else "up")
            )
            panel(
                im,
                0,
                "Human   /   video",
                f"{now:05.2f} s    Pen {state}    Confidence {ref['confidence'][i]:.2f}",
                human,
            )
            sim = robot_view(m, d, renderer, cam, a, k, g, origin, now)
            panel(
                im,
                1,
                "Robot   /   free grasp",
                f"Nib  {a['force'][k]:.2f} N     Min. grip  {a['grip'][k].min():.2f} N",
                sim,
            )
            ink = sheet()
            path(ink, ref["xy"][: i + 1], ref["contact"][: i + 1], BLUE, 9)
            path(ink, xy[: k + 1], loads[: k + 1], CORAL, 4)
            x, y = np.rint(project(MAP, cursor[k])).astype(int)
            if y < 10:
                cv.arrowedLine(ink, (x, 39), (x, 7), BG, 2, cv.LINE_AA, tipLength=0.3)
            else:
                cv.circle(ink, (x, y), 9, CORAL if loads[k] else BG, 2, cv.LINE_AA)
            panel(im, 2, "Ink   /   top view", "", ink)
            text(im, "Reference", X[2], 619, LIGHT_BLUE, 0.62, 2)
            text(im, "Loaded nib", X[2] + 165, 619, LIGHT_CORAL, 0.62, 2)
            timeline(im, ref, a, g, now)
            stop = np.searchsorted(ids, i, side="right")
            while written < stop:
                extra.stdin.write(annotated.tobytes())
                clock.append((i, k))
                enc.stdin.write(im.tobytes())
                written += 1
        for _ in range(90):
            enc.stdin.write(final.tobytes())
        extra.stdin.close()
        if extra.wait():
            raise RuntimeError("Overlay encoding failed")
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("FFmpeg encoding failed")
    np.save(folder / "diagnostic_clock.npy", np.array(clock))
