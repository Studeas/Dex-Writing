"""Motion fallback for a visible dark nib on light paper in a fixed view.

Initialize on an unobstructed tip. Match the first view at multiple scales,
then choose the sequence jointly. Check the resulting motion with independent
forward/backward optical flow. No recognition or character templates.
"""

import cv2 as cv
import numpy as np

from .vision import frames, gray, spans


def _seed(image):
    """Locate a dark taper whose distal end is surrounded by light paper."""
    mask = cv.morphologyEx(
        np.uint8(image < 173),
        cv.MORPH_CLOSE,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)),
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    seeds = []
    for k, (x, y, w, h, count) in enumerate(stats[1:], 1):
        if count < 45 or max(w, h) < 18 or count > 0.16 * mask.size:
            continue
        points = np.column_stack(np.where(labels[y : y + h, x : x + w] == k))[
            :, ::-1
        ] + [x, y]
        center = points.mean(0)
        rel = points - center
        eig, vectors = np.linalg.eigh(rel.T @ rel)
        if eig[1] < 1.8 * eig[0]:
            continue
        axis = vectors[:, -1]
        if axis[0] < 0:
            axis = -axis
        d = rel @ axis
        cross = rel @ np.array([-axis[1], axis[0]])
        width = np.ptp(np.percentile(cross, [2, 98]))
        length = np.ptp(d)
        if not 5 <= width <= 60 or length < 1.65 * width:
            continue
        tip = points[d <= np.percentile(d, 0.1) + 2].mean(0)
        if np.min(np.minimum(tip, np.array(image.shape)[::-1] - tip)) < width * 2:
            continue
        # Reject interior texture and bright reflections on the shaft.
        yy, xx = np.mgrid[-2:2:0.1, -2:2:0.1]
        p = tip + np.stack([xx, yy], axis=-1) * width
        ring = cv.remap(image, p.astype(np.float32), None, cv.INTER_LINEAR)
        clear = (xx * axis[0] + yy * axis[1] < -0.20) & (np.hypot(xx, yy) < 1.8)
        paper = np.mean(ring[clear] > 201)
        if paper < 0.75:
            continue
        near = cross[d < d.min() + 0.5 * width]
        taper = 1 - np.ptp(near) / width
        score = paper + 0.35 * taper + 0.15 * min(1, length / (width * 3))
        seeds.append((score, tip, axis, width))
    if not seeds:
        raise ValueError("Start with a clear dark nib pointing left on pale paper")
    return max(seeds, key=lambda row: row[0])[1:]


def _peaks(image, templates, d):
    # Normalize position to the apex, irrespective of foreshortening.
    cols = image.shape[1] - max(t.shape[1] for t in templates)
    response = np.maximum.reduce(
        [cv.matchTemplate(image, t, cv.TM_CCOEFF_NORMED)[:, :cols] for t in templates]
    )

    def patch(field, x, y):
        h, w = response.shape
        return field[y : y + h, x : x + w]

    contrast = cv.blur(cv.absdiff(image, cv.GaussianBlur(image, (7, 7), 1.6)), (14, 8))
    darkness = cv.erode(image, np.ones((5, 7), np.uint8))
    response -= 0.25 * np.clip(2.4 - patch(contrast, d + 4, d).astype(float), 0, 2.4)
    response -= 0.012 * np.clip(patch(darkness, 6, d).astype(float) - 195, 0, 48)
    maxima = cv.dilate(response, np.ones((11, 11), np.uint8))
    y, x = np.where(response == maxima)
    ids = np.argsort(response[y, x])[-15:]
    x, y = x[ids], y[ids]
    return np.c_[x + 4, y + d], response[y, x]


def _sequence(records, start):
    """Global backtracking allows short blurred intervals without template drift."""
    history = []
    for points, quality in records:
        cost = -quality
        if history:
            prev, old, _, _ = history[-1]
            ds2 = np.sum((prev[:, None] - points[None]) ** 2, axis=2)
            jump = old[:, None] + np.sqrt(1 + 0.0008 * ds2) - 1 + 0.000035 * ds2
            cost += jump.min(0)
            link = jump.argmin(0)
        else:
            cost += np.linalg.norm(points - start, axis=1) / 10
            link = np.zeros(len(points), int)
        history.append((points, cost, link, quality))
    j = history[-1][1].argmin()
    path = []
    for points, _, link, quality in reversed(history):
        path.append([*points[j], quality[j]])
        j = link[j]
    return np.array(path[::-1]).T


def _flow(previous, current, tip, axis, width):
    """Measure displacement without selecting any correlation peaks."""
    offsets = np.array(
        [[0, 0], [0.3, 0], [0.7, 0.2], [0.7, -0.2], [1.0, 0], [1.3, 0.25], [1.3, -0.25]]
    )
    normal = np.array([-axis[1], axis[0]])
    anchors = np.float32(tip + width * (offsets @ np.array([axis, normal])))
    kwargs = {"winSize": (25, 25), "maxLevel": 2}
    p, ok, _ = cv.calcOpticalFlowPyrLK(previous, current, anchors, None, **kwargs)
    q, back, _ = cv.calcOpticalFlowPyrLK(current, previous, p, None, **kwargs)
    valid = (
        (ok.ravel() > 0)
        & (back.ravel() > 0)
        & (np.linalg.norm(q - anchors, axis=1) < 2)
    )
    if valid.sum() < 3:
        return None
    return np.median((p - anchors)[valid], axis=0)


def _view(frame):
    height, width = frame.shape[:2]
    if min(height, width) < 80 or max(height, width) > 4 * min(height, width):
        raise ValueError("Unsupported page view")
    size = np.rint(np.array([width, height]) * 720 / min(width, height)).astype(int)
    image = cv.resize(frame, size, interpolation=cv.INTER_AREA)
    b, _, r = cv.split(image)
    g = gray(image)
    g[cv.subtract(r, b) > 14] = 233
    return g


def track(video, meta, t):
    records = []
    # Keep only a search window at working resolution. The template stays
    # fixed to avoid following a fingertip or an old mark after an occlusion.
    samples = []
    for i, f in enumerate(frames(video, meta)):
        image = _view(f)
        if not i:
            scale = min(f.shape[:2]) / 720
            seed, u, width = _seed(image)
            x, y = np.rint(seed).astype(int)
            d = round(np.clip(0.76 * width, 7, 32))
            initial = image[y - d : y + d, x - 4 : x + 2 * d]
            if initial.std() < 6:
                raise ValueError("Low contrast at the tip")
            templates = [
                cv.resize(initial, (round(s * initial.shape[1]), 2 * d))
                for s in [1.0, 0.77, 0.58]
            ]
            left, top = max(0, x - 160), max(0, y - 200)
            origin = np.array([left, top])
            roi = np.s_[top : y + 300, left : x + 340]
        crop = image[roi].copy()
        records.append(_peaks(crop, templates, d))
        if i % 6 == 0:
            previous = crop
        if i % 6 == 1:
            samples.append((i, previous, crop))
    if len(records) != len(t):
        raise ValueError("Missing source frames")
    x, y, quality = _sequence(records, seed - origin)
    points = np.c_[x, y]
    good = quality > 0.42
    if good.mean() < 0.8 or not good[0] or any(b - a > 6 for a, b in spans(~good)):
        raise ValueError("Lost the exposed nib")
    errors = []
    for i, prev, cur in samples:
        flow = _flow(prev, cur, points[i - 1], u, width)
        if flow is not None:
            errors.append(np.linalg.norm(points[i] - points[i - 1] - flow))
    if len(errors) < 0.5 * len(samples) or np.median(errors) > max(3.0, width * 0.25):
        raise ValueError("Inconsistent local tip motion")
    for col in points.T:
        col[~good] = np.interp(t[~good], t[good], col[good])
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.max(step) > 105 or np.ptp(points, axis=0).max() < max(22, 1.5 * width):
        raise ValueError("Insufficient continuous writing motion")
    # Reject a track pinned against an edge of the search area. Clipping
    # can otherwise resemble perfectly stationary contact.
    if np.mean((points[:, 0] <= 5) | (points[:, 1] <= d)) > 0.1:
        raise ValueError("Pen left the search window")
    point = points + origin
    return point, np.tile(u, (len(t), 1)), np.clip(quality, 0, 1) * good, width, scale


def events(t, point, quality, width):
    """Quiet recordings use movement bouts. Lifts and pauses are ambiguous."""
    speed = np.linalg.norm(np.gradient(point, t, axis=0), axis=1)
    moving = (speed > max(8, 0.6 * width)) & (quality > 0)
    if moving.sum() < 3:
        raise ValueError("No clear tip motion")
    limit = max(80, 2.4 * np.median(speed[moving]))
    active = moving & (speed <= limit)
    for a, b in spans(~active):
        if a and b < len(t) and t[b] - t[a - 1] < 0.15 and np.max(speed[a:b]) < limit:
            active[a:b] = True
    active[[0, -1]] = False
    for a, b in spans(active):
        if b - a < 3 or np.ptp(point[a:b], axis=0).max() < 0.4 * width:
            active[a:b] = False
    if not active.any():
        raise ValueError("Insufficient pen motion")
    return active
