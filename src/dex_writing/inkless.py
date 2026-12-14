"""Conservative shaft extrapolation for an oblique, cropped notebook video.

This measures two barrel features, never a directly witnessed ink mask.
All proposed contacts are uncertain. The camera and barrel priors describe
a cyan-labelled retractable pen in a landscape, right-handed close-up.
"""

import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft

from .vision import LOCAL_INPUT, probe, project, spans, upright


def _rectify(frame):
    """Seed the shaft with its cyan collar and angular median of dark marks."""
    b, g, r = cv.split(frame[::3, ::3])
    mask = (cv.subtract(b, r) > 10) & (r > 100) & (g > 135) & (cv.subtract(g, r) > 4)
    mask[:107] = False
    n, _, s, c = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2 or s[1:, -1].max() < 40:
        return None
    p = c[s[1:, -1].argmax() + 1] * 3
    x, y = np.rint(p).astype(int)
    if x < 390 or y < 210 or x + 211 > frame.shape[1]:
        return None
    patch = frame[y - 210 : y + 391, x - 390 : x + 211]
    g = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    hp = cv.subtract(cv.GaussianBlur(g, (21, 21), 5), g)
    j, i = np.where((hp > 25) & (g < 128))
    dx, dy = i - 390, j - 210
    keep = (np.hypot(dx, dy) > 70) & (np.hypot(dx, dy) < 380) & (dx * dy < 0)
    if keep.sum() < 100:
        return None
    angle = np.median(np.arctan2(dy[keep], -dx[keep]) % np.pi)
    u, v = np.cos(angle), np.sin(angle)
    transform = np.array(
        [[-u, v, p[0] + 300 * u - 100 * v], [v, u, p[1] - 300 * v - 100 * u]]
    )
    section = cv.warpAffine(
        frame, transform, (830, 200), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    return cv.cvtColor(section, cv.COLOR_BGR2GRAY), transform


def _match(image, template, x, y, w, h):
    """Subpixel normalized correlation inside a bounded search box."""
    ox = x - w - template.shape[1] // 2
    oy = y - h - template.shape[0] // 2
    search = image[
        oy : oy + 2 * h + template.shape[0], ox : ox + 2 * w + template.shape[1]
    ]
    r = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
    _, q, _, (j, i) = cv.minMaxLoc(r)

    def sub(a, b, c):
        return 0.5 * (c - a) / max(1e-8, 2 * b - a - c)

    dx = sub(*r[i, j - 1 : j + 2]) if 0 < j < r.shape[1] - 1 else 0
    dy = sub(*r[i - 1 : i + 2, j]) if 0 < i < r.shape[0] - 1 else 0
    return [x - w + j + dx, y - h + i + dy, q]


def _landmark(patches, seed, search, size):
    """Use a dark cylinder prior once, then register to the median appearance."""
    smooth = [cv.GaussianBlur(p, (7, 7), 2) for p in patches]
    coarse = [_match(p, seed, *search) for p in smooth]
    examples = [
        cv.getRectSubPix(p, size, (float(x), float(y)))
        for p, (x, y, q) in zip(patches, coarse)
        if q > 0.66
    ]
    if len(examples) < 3:
        raise ValueError("Barrel landmark not supported")
    template = cv.GaussianBlur(np.median(examples, 0).astype(np.uint8), (7, 7), 2)
    return np.array([_match(p, template, *search) for p in smooth])


def _shaft(patches, maps, t):
    button = np.full((64, 60), 230, np.uint8)
    button[12:52, 11:49] = 50
    button[19:25, 11:49] = 150
    refill = np.full((70, 86), 190, np.uint8)
    refill[13:57, 11:74] = 68
    refill[19:22, 11:74] = 138
    refill[:, 78:] = 146
    refill[:, :11] = 235
    a = _landmark(patches, button, (125, 102, 28, 56), (68, 68))
    b = _landmark(patches, refill, (608, 105, 73, 54), (114, 85))

    def upright(point):
        return np.einsum("nij,nj->ni", maps, np.c_[point[:, :2], np.ones(len(t))])

    top, base = upright(a), upright(b)
    length = np.linalg.norm(base - top, axis=1)
    good = (
        (b[:, 1] > 57)
        & (a[:, 2] > 0.52)
        & (b[:, 2] > 0.69)
        & (length > 420)
        & (length < 550)
    )
    good &= abs(length - gaussian_filter1d(length, 2)) < 22
    if good.mean() < 0.75:
        raise ValueError("Insufficient sustained button and refill observations")
    for values in [*top.T, *base.T]:
        values[~good] = np.interp(t[~good], t[good], values[good])
    return np.stack([base, top], axis=1), np.minimum(a[:, 2], b[:, 2]) * good


def _scratch(video, t):
    """Upper-band friction relative to the background. Discard the waveform."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        *LOCAL_INPUT,
        "-i",
        str(video),
        "-t",
        str(t[-1] + 0.10),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-f",
        "f32le",
        "-",
    ]
    audio = subprocess.run(cmd, capture_output=True, check=False)
    if audio.returncode or len(audio.stdout) < 1920:
        return None
    waveform = np.frombuffer(audio.stdout, "<f4")
    if np.max(np.abs(waveform)) < 1e-5:
        return None
    _, ts, fft = stft(waveform, fs=24000, nperseg=480, noverlap=240)
    # The upper band is absent in some low-pass or narrowband encodings.
    if np.max(abs(fft[220:235])) < 1e-7:
        return None
    power = 20 * np.log10(np.abs(fft) + 1e-9)
    power -= np.median(power, axis=1, keepdims=True)
    out = np.zeros(len(t))
    for i, time in enumerate(t):
        local = power[:, abs(ts - time) < 0.017]
        if local.size:
            out[i] = np.percentile(local[220:235], 75) - 0.37 * np.median(
                local[100:210]
            )
    return out if np.sum(out > 6) >= 2 else None


def _events(t, xy, quality, scratch):
    speed = np.linalg.norm(np.gradient(xy, t, axis=0), axis=1) / 30
    eligible = (speed < 15) & (quality > 0)
    strong = (scratch > 6) if scratch is not None else (speed > 3)
    events = []
    for i, j in spans(strong & eligible):
        if (
            events
            and t[i] - t[events[-1][1] - 1] < 0.175
            and eligible[events[-1][1] : i].all()
        ):
            events[-1][1] = j
        else:
            events.append([i, j])
    down = np.zeros(len(t), bool)
    for i, j in events:
        if j - i < 2 or speed[i:j].max() < 3:
            continue
        # A fading scratch can end before the reversal or include a single
        # lift transient. Snap boundaries to the nearby velocity minima.
        while i and speed[i - 1] < speed[i] and speed[i] > 1.5:
            i -= 1
        while j < len(t) and speed[j] < speed[j - 1] and speed[j - 1] > 2:
            j += 1
        while j > i + 2 and speed[j - 1] > speed[j - 2] and speed[j - 2] < 5:
            j -= 1
        down[i:j] = True
    down[[0, -1]] = False
    if not down.any():
        raise ValueError("No supported writing motion")
    return down


def _cropped(video, meta, t, cfg):
    cap = cv.VideoCapture(str(video))
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
    patches, matrices, corner = [], [], []
    scale = None
    try:
        while cap.grab():
            ok, f = cap.retrieve()
            if not ok:
                raise ValueError("Incomplete video")
            f = upright(f, meta["rotation"])
            if f.shape[1] * 9 != f.shape[0] * 16:
                raise ValueError("Expected landscape close-up")
            scale = f.shape[1] / 1920
            if scale != 1:
                f = cv.resize(f, (1920, 1080))
            result = _rectify(f)
            if result is None:
                if not patches:
                    raise ValueError("No cyan collar")
                result = np.zeros((200, 830), np.uint8), np.zeros((2, 3))
            p, m = result
            patches.append(p)
            matrices.append(m)
            g = cv.cvtColor(f[730:1080, :500], cv.COLOR_BGR2GRAY)
            if not corner:
                template = g[90:280, 80:260].copy()
                if template.std() < 5:
                    raise ValueError("Notebook corner not visible")
            corner.append(_match(g, template, 170, 185, 60, 68))
    finally:
        cap.release()
    if len(t) != len(patches) or len(t) < 12:
        raise ValueError("Bad frame count")
    shaft, quality = _shaft(patches, np.stack(matrices), t)
    corner = np.array(corner)
    if np.percentile(corner[:, 2], 10) < 0.75:
        raise ValueError("Notebook corner lost")
    shift = corner[:, :2] - corner[0, :2]
    axis = shaft[:, 1] - shaft[:, 0]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    # Apparent button-to-tip / button-to-refill ratio from exposed tapers.
    pixel = shaft[:, 1] + 1.96 * (shaft[:, 0] - shaft[:, 1])
    raw = pixel - shift
    xy = gaussian_filter1d(raw, 0.82, axis=0)
    scratch = _scratch(video, t)
    down = _events(t, xy, quality, scratch)
    # Approximate desk foreshortening and skew about the notebook binding.
    basis = np.array([[1, -0.18, 0], [-0.11 * 1.4, -1.4, 0], [0, 0, 1.0]])
    return _reference(
        t,
        cfg,
        xy,
        down,
        pixel,
        shift,
        scale,
        axis,
        quality,
        shaft,
        basis,
        corner[:, 2],
        scratch,
    )


def _reference(
    t,
    cfg,
    xy,
    down,
    pixel,
    shift,
    scale,
    axis,
    quality,
    shaft,
    basis,
    registration,
    scratch,
):
    raw = pixel - shift
    p = project(basis, xy)[down]
    extent = np.ptp(p, axis=0).max()
    if not np.isfinite(extent) or extent < 8:
        raise ValueError("Insufficient movement")
    normalize = np.eye(3)
    normalize[:2, 2] = -0.5 * (p.min(0) + p.max(0))
    normalize[:2] /= extent
    to_page = normalize @ basis
    local = np.tile(np.diag([scale, scale, 1.0]), (len(t), 1, 1))
    local[:, :2, 2] = shift * scale
    world = np.diag([cfg["scene"]["span_m"]] * 3 + [1.0])
    world[:3, 3] = cfg["scene"]["origin_m"]
    strokes = np.zeros(len(t), int)
    for k, (i, j) in enumerate(spans(down), 1):
        strokes[i:j] = k
    empty = np.zeros((len(t), 3, 2))
    return {
        "t": t,
        "xy": project(to_page, xy),
        "raw": project(to_page, raw),
        "pixel": pixel * scale,
        "shaft_px": shaft * scale,
        "axis": axis,
        "axis_confidence": quality,
        "contact": down,
        "stroke": strokes,
        "nib_status": np.full(len(t), 2),
        "contact_state": np.full(len(t), -1),
        "confidence": 0.45 * quality,
        "page_to_world": world,
        "page_to_pixel": local @ np.linalg.inv(to_page),
        "local_to_pixel": local,
        "shift_px": shift * scale,
        "registration_score": registration,
        "scale_source": np.array("assumed common span"),
        "audio_available": np.array(scratch is not None),
        "scratch_db": scratch if scratch is not None else np.zeros(len(t)),
        "finger_confidence": np.zeros((len(t), 3)),
        "grip_offset_d": empty,
        "aperture_d": np.zeros(len(t)),
    }


def cropped_view(meta):
    """The barrel landmarks are calibrated only for a landscape 16:9 frame."""
    return meta["width"] * 9 == meta["height"] * 16 and meta["rotation"] % 180 == 0


def extract(video: Path, cfg: dict, *, source=None) -> dict:
    """Validate the local media format before opening either vision backend."""
    video = Path(video).resolve(strict=True)
    meta, t = probe(video) if source is None else source
    if len(t) < 6:
        raise ValueError("Insufficient motion frames")
    if cropped_view(meta):
        try:
            return _cropped(video, meta, t, cfg)
        except ValueError:
            pass
    return visible_tip(video, meta, t, cfg)


def visible_tip(video, meta, t, cfg):
    from . import exposed

    # For a clear first-frame nib, assume a fixed frontal page. This model
    # observes the moving tip and assumes the initial shaft heading persists.
    pixel, axis, quality, width, scale = exposed.track(video, meta, t)
    xy = gaussian_filter1d(pixel, 1.0, axis=0)
    down = exposed.events(t, xy, quality, width)
    segment = np.stack([pixel, pixel + axis * width * 1.5], axis=1)
    ref = _reference(
        t,
        cfg,
        xy,
        down,
        pixel,
        np.zeros_like(xy),
        scale,
        axis,
        quality,
        segment,
        np.diag([1.0, -1.0, 1.0]),
        np.zeros(len(t)),
        None,
    )
    ref["nib_status"] = np.where(quality > 0, 1, 2)
    return ref
