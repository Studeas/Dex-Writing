"""Opt-in, hand-authored lettering for the Feel Good example.

The film uses these Bézier centerlines in the observed stroke order. Its
geometric target is an artistic edit, separate from the motion estimate.
"""

import numpy as np

from . import ReplayError
from .vision import spans

# Extend these strokes into the adjacent lifts to round tight turns.
# Both offsets are in source frames, with the stop index exclusive.
_PADDING = (
    (-1, 2),
    (-2, 2),
    (-2, 2),
    (-2, 1),
    (0, 2),
    (-5, 5),
    (-3, 0),
    (-1, 0),
    (0, 1),
    (-3, 4),
    (-3, 5),
    (-2, 1),
    (0, 3),
)


def _stroke(x, y, *cubics):
    start = (x, y)
    t = np.linspace(0, 1, 161)[1:, None]
    a = 1 - t
    basis = np.hstack((a**3, 3 * a * a * t, 3 * a * t * t, t**3))
    parts = [np.array([start])]
    for curve in cubics:
        points = np.array([*start, *curve], dtype=float).reshape(4, 2)
        parts.append(basis @ points)
        start = points[-1]
    return np.vstack(parts)


def _paths():
    # The design grid has an x height of 82 units. Keep each join tangent.
    marks = [
        # F
        _stroke(1, 128, (-1, 152, 30, 166, 67, 164), (110, 162, 136, 148, 172, 168)),
        _stroke(69, 164, (56, 105, 76, 23, 41, 1), (27, -8, 7, -4, 2, 12)),
        _stroke(32, 77, (59, 88, 84, 82, 113, 90)),
        # e + e
        _stroke(
            106,
            25,
            (136, 34, 180, 41, 180, 66),
            (180, 92, 122, 85, 121, 38),
            (120, -14, 165, -6, 205, 23),
        ),
        _stroke(
            205,
            23,
            (224, 37, 284, 40, 284, 67),
            (284, 94, 227, 88, 226, 39),
            (225, -11, 287, -6, 313, 36),
        ),
        # l
        _stroke(
            313,
            36,
            (354, 97, 374, 169, 348, 169),
            (325, 169, 319, 101, 323, 49),
            (326, -6, 359, -16, 392, 27),
        ),
        # G
        _stroke(
            621,
            125,
            (625, 148, 606, 168, 577, 168),
            (528, 168, 488, 121, 488, 67),
            (488, -13, 571, -23, 606.4, 37),
        ),
        _stroke(552, 63, (571, 70, 598, 66, 635, 73)),
        _stroke(609, 69, (606, 38, 603, 14, 617, -4)),
        # o + o
        _stroke(
            691,
            82,
            (668, 82, 650, 63, 650, 34),
            (650, 14, 661, -1, 680, -1),
            (704, -1, 720, 23, 720, 48),
            (720, 69, 707, 82, 691, 82),
            (675, 82, 677, 30, 770, 76),
        ),
        _stroke(
            795,
            83,
            (770, 83, 753, 64, 753, 35),
            (753, 14, 763, 0, 783, 0),
            (808, 0, 824, 24, 824, 49),
            (824, 70, 811, 83, 795, 83),
            (779, 83, 781, 31, 873, 74),
        ),
        # d
        _stroke(
            925.1, 67, (906, 101, 856, 77, 856, 32), (856, -16, 912, -13, 926.6, 39)
        ),
        _stroke(931, 168, (923, 118, 924, 64, 927, 35), (932, -12, 964, -10, 994, 30)),
    ]
    for p in marks:
        p[:, 0] += 0.325 * p[:, 1]
    xy = np.vstack(marks)
    center = 0.5 * (xy.min(0) + xy.max(0))
    width = np.ptp(xy[:, 0])
    return [(p - center) / width for p in marks]


def _sample(path, count):
    """Move along arc length with short cosine ramps at both ends."""
    u = np.linspace(0, 1, count)
    v = np.minimum(1, np.minimum(u, 1 - u) / 0.115)
    speed = 0.5 - 0.5 * np.cos(v * np.pi)
    distance = np.r_[0, np.cumsum((speed[:-1] + speed[1:]) / 2)]
    distance /= distance[-1]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    arc /= arc[-1]
    return np.column_stack([np.interp(distance, arc, c) for c in path.T])


def restyle(ref):
    """Build the film's 60 Hz simulation target from the bundled 30 fps clip."""
    source_t = ref["t"]
    windows = spans(ref["contact"])
    if len(windows) != len(_PADDING) or not np.allclose(
        source_t, np.arange(len(source_t)) / 30, atol=1 / 60
    ):
        raise ReplayError(
            "The Feel Good lettering needs its original recording and 13 strokes."
        )

    # Double the sample density for the loops. Each last contact is inclusive.
    frames = windows + _PADDING
    starts, stops = 2 * frames[:, 0], 2 * (frames[:, 1] - 1)
    t = np.arange(2 * len(source_t) - 1) / 60
    if (
        starts[0] <= 0
        or stops[-1] >= len(t) - 1
        or (stops <= starts).any()
        or (starts[1:] <= stops[:-1] + 1).any()
    ):
        raise ReplayError("The Feel Good timing leaves too little room for a pen lift.")

    xy = np.zeros((len(t), 2))
    stroke = np.zeros(len(t), dtype=np.int32)
    for k, (i, j, path) in enumerate(zip(starts, stops, _paths(), strict=True), 1):
        xy[i : j + 1] = _sample(path, j - i + 1)
        stroke[i : j + 1] = k

    # Smooth the dry moves between strokes, including approach and withdrawal.
    xy[0] = xy[starts[0]] + [-0.042, 0.049]
    xy[-1] = xy[stops[-1]] + [0.069, 0.183]
    for k, (i, j) in enumerate(zip(np.r_[0, stops], np.r_[starts, len(t) - 1])):
        u = np.linspace(0, 1, j - i + 1)
        q = (u * u * u * (10 - 15 * u + 6 * u * u))[:, None]
        xy[i : j + 1] = (1 - q) * xy[i] + q * xy[j]
        if j - i > 15:
            amplitude = 0.009 if k in (4, 5, 10, 11) else 0.022
            xy[i : j + 1, 1] += np.sin(np.pi * q.ravel()) * amplitude

    # The cropped clip provides a shaft axis but no reliable fingertip offsets.
    axis = np.column_stack([np.interp(t, source_t, c) for c in ref["axis"].T])
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    return {
        "t": t,
        "xy": xy,
        "contact": stroke > 0,
        "stroke": stroke,
        "axis": axis,
        "axis_confidence": np.interp(t, source_t, ref["axis_confidence"]),
        "finger_confidence": np.zeros((len(t), 3)),
        "grip_offset_d": np.zeros((len(t), 3, 2)),
        "aperture_d": np.zeros(len(t)),
        "page_to_world": ref["page_to_world"].copy(),
        "design": np.array(
            "Edited monoline strokes after recognition, source order and axis."
        ),
    }


def for_display(ref, target):
    """Keep the human crop and its original frame clock in both renderers."""
    t = target["t"]
    idx = np.searchsorted((t[:-1] + t[1:]) / 2, ref["t"])
    return {
        "t": ref["t"],
        "pixel": ref["pixel"],
        "shaft_px": ref["shaft_px"],
        "page_to_world": target["page_to_world"],
        "design": target["design"],
        **{
            key: target[key][idx]
            for key in ("xy", "contact", "stroke", "axis", "axis_confidence")
        },
    }
