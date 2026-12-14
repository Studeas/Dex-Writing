"""Image-plane grip witnesses. A covered distal pad has no 3-D observation."""

import cv2 as cv
import numpy as np

from .vision import project


def coordination(ref):
    """Derived observations in the registered page frame at the original PTS."""
    both = ref["grip_visible"]
    grip = ref["finger_page"][:, :2].mean(axis=1)
    palm = ref["palm_page"]
    wrist = ref["wrist_page"]
    palm_visible = np.any(ref["palm_px"] != 0, axis=1)
    wrist_visible = ref["wrist_visible"]
    thumb_index = ref["finger_confidence"][:, :2]
    # The angular change is undefined at a lift or on a stationary sample.
    segment = np.diff(ref["xy"], axis=0)
    direction = np.arctan2(segment[:, 1], segment[:, 0])
    valid = (np.linalg.norm(segment, axis=1) > 1e-6) & (
        ref["contact"][1:] & ref["contact"][:-1]
    )
    turn = np.r_[False, valid[1:] & valid[:-1], False]
    angle = np.r_[0, np.diff(np.unwrap(direction)), 0]
    palm_vector = palm - ref["raw"]
    palm_vector /= np.maximum(np.linalg.norm(palm_vector, axis=1, keepdims=True), 1e-9)
    weight = thumb_index.max(axis=1) * ref["confidence"]
    return {
        "t": ref["t"],
        "grip_page": grip * both[:, None],
        "grip_confidence": thumb_index.min(axis=1) * ref["confidence"],
        "nib_from_grip_page": (ref["raw"] - grip) * both[:, None],
        "palm_direction_page": palm_vector * palm_visible[:, None],
        "palm_visible": palm_visible,
        "palm_confidence": weight * palm_visible,
        "wrist_from_grip_page": (wrist - grip) * (both & wrist_visible)[:, None],
        "wrist_confidence": weight * wrist_visible,
        "turn_rad": angle * turn,
        "turn_visible": turn,
        "lift": np.r_[False, ref["contact"][:-1] & ~ref["contact"][1:]],
    }


def barrel(frame, tip, colored):
    # Fit the exposed run of neutral material beyond the grip. Only use
    # directions toward the writing hand. Ignore the separate sheet holder.
    b, g, r = cv.split(frame[::3, ::3])
    metal = (cv.subtract(r, b) < (14 if colored else 16)) & (
        g < (105 if colored else 165)
    )
    yy, xx = np.where(metal)
    dx, dy = xx * 3 - tip[0], yy * 3 - tip[1]
    angle = np.arctan2(dy, dx)
    rho = np.hypot(dx, dy)
    keep = (rho > 280) & (rho < 850) & (dx > 130) & (angle > -0.48) & (angle < 1.27)
    if keep.sum() < 240:
        return 0.0, 0.0, 0.0
    theta = np.median(angle[keep])
    keep &= abs(angle - theta) < 0.18
    if keep.sum() < 220:
        return 0.0, 0.0, 0.0
    theta = np.median(angle[keep])
    cross = rho[keep] * np.sin(angle[keep] - theta)
    width = np.ptp(np.percentile(cross, [3, 97]))
    return theta, width, min(1, keep.sum() / 1300) * max(0, 1 - np.std(cross) / 115)


def skin_points(frame, tip, u, D, colored):
    # In barrel coordinates the opposing silhouettes surround the shaft.
    # Locate the leading visible skin edges, never the unseen contact points.
    v = np.array([-u[1], u[0]])
    scale = 32
    a, b = np.meshgrid(np.arange(0, 6, 1 / scale), np.arange(-3, 3, 1 / scale))
    xy = tip + (a[:, :, None] * u + b[:, :, None] * v) * D
    patch = cv.remap(frame, xy.astype(np.float32), None, cv.INTER_LINEAR)
    blue, green, red = cv.split(patch)
    warm = cv.subtract(red, blue)
    if colored:
        skin = (
            (warm > 51)
            & (green > 83)
            & (cv.subtract(red, green) > 35)
            & (cv.subtract(green, blue) > 9)
        )
    else:
        skin = (warm > 18) & (green > 65) & (red > 110)
    skin = cv.morphologyEx(np.uint8(skin), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    skin = cv.erode(skin, np.ones((5, 5), np.uint8)) > 0
    points = np.zeros((3, 2))
    confidence = np.zeros(3)

    def leading(j, zone, quality):
        idx = skin & zone
        if not idx.any():
            return
        left = a[idx].min()
        at = idx & (a <= left + 0.19)
        if at.sum() < 16 or left > 4.7:
            return
        points[j] = xy[at].mean(0)
        confidence[j] = quality

    if colored:
        leading(0, (b > -0.06) & (b < 1.22) & (a > 0.87), 0.85)
        # The shadow is warm as well. Move inside the bright rim.
        skin = (
            (warm > 50) & (green > 105) & (red > 175) & (cv.subtract(green, blue) > 11)
        )
        skin = cv.erode(np.uint8(skin), np.ones((7, 7), np.uint8)) > 0
        leading(1, (b < -0.7) & (b > -1.45) & (a > 1.48), 0.62)
        # The far-side pad is usually hidden by the other fingers.
    else:
        leading(0, (b > -0.58) & (b < 0.22), 0.9)
        leading(1, (b < -0.94) & (b > -1.5), 0.56)
        # Only mark a third pad when a skin island appears below the
        # thumb with a paper gap in front of the curled fingers.
        count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(skin))
        for k in range(1, count):
            island = labels == k
            if (
                a[island].min() < 2.8
                and stats[k, 4] > 85
                and b[island].min() > 0.25
                and b[island].min() < 1.5
            ):
                leading(2, island, 0.46)
                break
    return points, confidence


def observe(fs, pixel, status, maps, colored, t):
    n = len(fs)
    data = np.array(
        [
            barrel(f, q, colored) if s in (1, 3) else (0, 0, 0)
            for f, q, s in zip(fs, pixel, status)
        ]
    )
    theta, width, quality = data.T
    good = (quality > 0.24) & (width > 22) & (width < 165)
    D = float(np.median(width[good]))
    good &= (abs(theta - np.median(theta[good])) < (0.95 if colored else 0.32)) & (
        abs(width - D) < 0.48 * D
    )
    if good.sum() < 0.25 * n:
        raise ValueError("No sustained interaction with a shaft")
    quality[~good] = 0
    angle = np.interp(t, t[good], theta[good])
    axis = np.c_[np.cos(angle), np.sin(angle)]
    fingers = np.zeros((n, 3, 2))
    score = np.zeros((n, 3))
    palm = np.zeros((n, 2))
    wrist = np.zeros_like(palm)
    for i, (f, q, u) in enumerate(zip(fs, pixel, axis)):
        if status[i] != 1:
            continue
        fingers[i], score[i] = skin_points(f, q, u, D, colored)
        # Palm heading from the centroid of the connected writing-side
        # silhouette. Wrist is a forearm section only where it enters view.
        b, g, r = cv.split(f[::5, ::5])
        warm = cv.subtract(r, b)
        mask = (warm > (38 if colored else 21)) & (g > 89) & (r > 119)
        _, lab, stats, c = cv.connectedComponentsWithStats(np.uint8(mask))
        pts = np.int32(fingers[i][score[i] > 0] / 5)
        if not len(pts):
            continue
        ids = lab[pts[:, 1], pts[:, 0]]
        ids = ids[(ids > 0) & (stats[ids, 4] > 300)]
        if not len(ids):
            continue
        k = ids[0]
        palm[i] = c[k] * 5
        bottom = np.where(lab[-4] == k)[0]
        if len(bottom) > 18 and bottom[0] > 0 and bottom[-1] < lab.shape[1] - 1:
            wrist[i] = [np.median(bottom) * 5, (len(lab) - 4) * 5]
    offset = fingers - pixel[:, None]
    local = np.stack([axis, np.c_[-axis[:, 1], axis[:, 0]]], axis=-1)
    rel = (offset @ local) / D
    rel[score == 0] = 0
    both = (score[:, :2] > 0).all(1)
    aperture = np.linalg.norm(rel[:, 0] - rel[:, 1], axis=1) * both

    def on_page(points):
        out = np.array([project(np.linalg.inv(h), p) for h, p in zip(maps, points)])
        out[(points == 0).all(-1)] = 0
        return out

    vec = palm - pixel
    heading = vec / np.maximum(1, np.linalg.norm(vec, axis=1)[:, None])
    heading[palm[:, 0] == 0] = 0
    return {
        "finger_px": fingers,
        "finger_page": on_page(fingers),
        "finger_confidence": score,
        "grip_offset_d": rel,
        "aperture_d": aperture,
        "grip_visible": both,
        "palm_direction": heading,
        "palm_px": palm,
        "palm_page": on_page(palm),
        "wrist_px": wrist,
        "wrist_page": on_page(wrist),
        "wrist_visible": wrist[:, 0] > 0,
        "axis": axis,
        "axis_confidence": quality,
        "shaft_width_px": width,
        "diameter_px": np.array(D),
    }
