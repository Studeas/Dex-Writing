"""Video-only paper, nib and persistent ink measurements at source PTS."""

import json
import subprocess

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

LOCAL_INPUT = [
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
]


def probe(video):
    fields = "frame=best_effort_timestamp_time:stream=width,height,duration,codec_name,pix_fmt,color_transfer:stream_side_data=rotation"
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                *LOCAL_INPUT,
                "-select_streams",
                "v:0",
                "-show_entries",
                fields,
                "-of",
                "json",
                str(video),
            ]
        )
    )
    stream = meta["streams"][0]
    pts = np.array([float(f["best_effort_timestamp_time"]) for f in meta["frames"]])
    if not np.all(np.diff(pts) > 0):
        raise ValueError("Non-monotone frame timestamps")
    stream["rotation"] = next(
        (s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0
    )
    return stream, pts - pts[0]


def upright(frame, rotation):
    if rotation % 90:
        raise ValueError("Expected quarter turns")
    return np.ascontiguousarray(np.rot90(frame, rotation // 90))


def frames(video, meta):
    shape = meta["height"], meta["width"], 3
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        *LOCAL_INPUT,
        "-noautorotate",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        try:
            while buf := p.stdout.read(int(np.prod(shape))):
                yield upright(
                    np.frombuffer(buf, np.uint8).reshape(shape), meta["rotation"]
                )
        except GeneratorExit:
            # A detector can reject the very first frame. Stop our decoder
            # before closing the pipe so it does not report a spurious error.
            if p.poll() is None:
                p.kill()
                p.wait()
            raise
        if p.wait():
            raise ValueError("Failed video decode")


def project(H, xy):
    p = np.asarray(xy, dtype=float)
    a = p @ H[:2, :2].T + H[:2, 2]
    return a / (p @ H[2, :2] + H[2, 2])[..., None]


def dots(gray, roi):
    x, y, r, b = roi
    g = gray[y:b, x:r]
    hp = cv.subtract(cv.GaussianBlur(g, (13, 13), 3), g)
    _n, _labels, stats, pts = cv.connectedComponentsWithStats(
        ((hp >= 9) & (g > 145)).astype("uint8")
    )
    w, h, area = stats[:, 2:].T
    return pts[(area >= 4) & (area <= 38) & (w <= 8) & (h <= 8) & (abs(w - h) <= 3)] + [
        x,
        y,
    ]


def register(pts, previous, pitch):
    # Keep the integer index of each dot from the previous frame.
    if previous is None:
        p = np.array(pitch) * [1, -1]
        anchor = np.array([430, 500])
        # A nearby isolated blob can be the nib itself. Pick a phase
        # supported by the neighborhood, even if the central dot is hidden.
        near = pts[np.argsort(np.linalg.norm(pts - anchor, axis=1))[:60]]
        for base in near:
            delta = (near - base) / p
            if (np.linalg.norm(delta - np.round(delta), axis=1) < 0.20).sum() >= 24:
                base = base - p * np.round((base - anchor) / p)
                break
        else:
            raise ValueError("No consistent lattice phase")
        previous = np.array([[p[0], 0, base[0]], [0, p[1], base[1]], [0, 0, 1]])
        phases = [0.33, 0.22, 0.12, 0.08]
    else:
        phases = [0.39, 0.14, 0.08]
    H = previous
    for radius in phases:
        uv = project(np.linalg.inv(H), pts)
        indices = np.round(uv)
        keep = np.linalg.norm(uv - indices, axis=1) < radius
        if keep.sum() < 32:
            raise ValueError("Insufficient lattice support")
        H = cv.findHomography(indices[keep], pts[keep], cv.RANSAC, 2.1)[0]
    residual = np.linalg.norm(
        project(np.linalg.inv(H), pts[keep]) - indices[keep], axis=1
    )
    return H, np.median(residual), keep.sum()


def difference_mask(before, after):
    hp = cv.subtract(cv.GaussianBlur(after, (11, 11), 3), after)
    mask = (cv.subtract(before, after) > 38) & (hp > 21) & (after < 200)
    return mask


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def edge(f):
    b, g, r = cv.split(f)
    skin = cv.blur(cv.subtract(r, b), (9, 9))
    contours, _ = cv.findContours(
        np.uint8((skin > 21) & (g < 209) & (r > 115)),
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        raise ValueError("No visible hand")
    c = max(contours, key=cv.contourArea).reshape(-1, 2)
    x = c[:, 0].min()
    y = np.median(c[c[:, 0] < x + 5, 1])
    return int(x), int(y)


def gray(f):
    return cv.cvtColor(f, cv.COLOR_BGR2GRAY)


def crop(f, at, wh):
    return cv.getRectSubPix(f, wh, tuple(map(float, at)))


def init(f):
    x, y = edge(f)
    g = gray(f)
    band = g[y - 120 : y + 160, x - 190 : x - 10]
    yy, xx = np.where(band < 175)
    if not len(xx):
        raise ValueError("No initial ink tip")
    left = xx.min()
    return x - 190 + left, y - 120 + round(np.median(yy[xx <= left + 1]))


def neutral_tip(fs):
    x, y = init(fs[0])
    tpl = gray(fs[0])[y - 20 : y + 15, x - 5 : x + 44]
    if not tpl.size:
        raise ValueError("No initial ink tip")
    ts = [cv.resize(tpl, (w, 35)) for w in (38, 47, 63)]
    edges = [edge(f) for f in fs]
    crops = [gray(crop(f, (x - 65, y), (300, 440))) for f, (x, y) in zip(fs, edges)]
    for loop in range(2):
        costs = []
        for im, (x, y) in zip(crops, edges):
            score = np.maximum.reduce(
                [cv.matchTemplate(im, t, cv.TM_CCOEFF_NORMED)[:, :235] for t in ts]
            )
            score -= 0.22 * np.maximum(
                2.0
                - cv.blur(cv.absdiff(im, cv.GaussianBlur(im, (9, 9), 2)), (20, 14))[
                    18:424, 25:260
                ],
                0,
            )
            score -= 0.02 * np.maximum(
                cv.erode(im, np.ones((9, 11), np.uint8))[20:426, 9:244].astype(float)
                - 173,
                0,
            )
            score[:, 208:] = -1
            yy, xx = np.where(cv.dilate(score, np.ones((11, 11), np.uint8)) == score)
            idx = np.argsort(score[yy, xx])[-18:]
            yy, xx = yy[idx], xx[idx]
            pts = np.c_[xx + x - 210, yy + y - 200]
            cost = -score[yy, xx]
            idx = np.zeros(len(pts), int)
            if costs:
                old, prev, *_ = costs[-1]
                ds = np.linalg.norm(pts[:, None] - old, axis=2)
                trans = prev + np.minimum(0.000085 * ds**2, 0.6)
                cost = cost + trans.min(1)
                idx = trans.argmin(1)
            costs.append((pts, cost, idx, score[yy, xx]))
        j = cost.argmin()
        P = []
        for pts, cost, idx, s in reversed(costs):
            P.append([*pts[j], s[j]])
            j = idx[j]
        P = np.array(P[::-1])
        near = np.array([gray(crop(f, p[:2], (91, 71))) for f, p in zip(fs, P)])
        shadow = near[:, 46:56, 58:68].mean((1, 2))
        apex = near[:, 35:39, 45:52].min((1, 2))
        ts.append(np.median(near[shadow < 195, 15:50, 40:85], 0).astype(np.uint8))
    return P, shadow, apex, near, np.array(edges)


def signal(f, red):
    b, g, r = cv.split(f)
    if red:
        return ((cv.subtract(r, g) > 49) & (r > 165) & (cv.subtract(g, b) < 12)).astype(
            "uint8"
        ) * 255
    G = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
    return (
        (G < 169)
        & (cv.subtract(r, b) < 19)
        & (cv.blur(G, (19, 19)) > 193)
        & (cv.subtract(cv.GaussianBlur(G, (11, 11), 3), G) > 38)
    ).astype("uint8") * 255


def motion(masks, red):
    h, w = masks[-1].shape
    # fit translation to proximity field, using local rather than global correlation to preserve identity
    dist = cv.distanceTransform(255 - masks[-1], cv.DIST_L2, 5)
    est = np.zeros(2)
    vel = np.zeros(2)
    out = []
    for i in reversed(range(len(masks))):
        m = masks[i]
        p = cv.findNonZero(m)
        pts = p.reshape(-1, 2) if p is not None else np.zeros((0, 2), int)
        pts = pts[:: max(1, len(pts) // 1200)]
        pred = est + vel
        step = round(min(w, h) / 140)
        delta = np.mgrid[-step : step + 1, -step : step + 1].reshape(2, -1).T
        x, y = (pts[:, None, :] - np.rint(pred).astype(int) - delta).transpose(2, 0, 1)
        errs = dist[y.clip(0, h - 1), x.clip(0, w - 1)]
        sd = 5 if red else 1.8
        weight = np.exp(-0.5 * (errs / sd) ** 2).sum(0)
        cost = weight - 0.002 * np.sum(delta**2, axis=1) * max(70, weight.max())
        idx = cost.argmax()
        support = weight[idx]
        if support > 15:
            est = np.rint(pred) + delta[idx]
            vel = 0.7 * vel + 0.3 * (est - pred + vel)
        else:
            est = pred
            vel *= 1 if red else 0.85
        out.append(
            [*est, support, len(pts), np.median(errs[:, idx]) if len(pts) else 0]
        )
    return np.array(out[::-1])


def brush_tip(f):
    b, g, r = cv.split(f)
    tip = (
        (cv.subtract(r, g) > 52)
        & (r < 169)
        & (g < 105)
        & (b < 104)
        & (cv.subtract(g, b) < 18)
    )
    _n, l, st, _c = cv.connectedComponentsWithStats(tip.astype("uint8"))
    idx = np.where((st[:, 4] > 220) & (st[:, 4] < 3000) & (st[:, 2] > 26))[0]
    if not len(idx):
        return [-1, -1, 0, 0]
    k = idx[0]
    x, y, w, h, area = st[k]
    yy, xx = np.where(l[y : y + h, x : x + w] == k)
    v = np.array([xx, yy])
    _eig, V = np.linalg.eigh(np.cov(v))
    u = V[:, -1] * np.sign(V[0, -1])
    d = u @ v
    return [
        x + xx[d < d.min() + 4].mean(),
        y + yy[d < d.min() + 4].mean(),
        area,
        np.degrees(np.arctan2(u[1], u[0])),
    ]


def boundary(f):
    """Upper and lateral paper edges when the sheet is outlined by a cool surround."""
    b, g, r = cv.split(f)
    m = cv.morphologyEx(
        np.uint8(cv.subtract(g, r) > 12) * 255,
        cv.MORPH_CLOSE,
        np.ones((13, 13), np.uint8),
    )
    lines = cv.HoughLinesP(
        cv.Canny(m, 20, 80), 1, np.pi / 720, 100, minLineLength=135, maxLineGap=100
    )
    result = np.zeros((2, 3))
    if lines is not None:
        for a, b, c, d in lines.reshape(-1, 4).tolist():
            if c - a < 100:
                continue
            slope = (d - b) / (c - a)
            for j, (low, high) in enumerate([(-0.53, -0.38), (0.8, 1.1)]):
                if low < slope < high and c - a > result[j, 2]:
                    result[j] = slope, b - slope * a, c - a
    return result


def correct(stack):
    small = [
        cv.resize(a, None, fx=0.35, fy=0.35, interpolation=cv.INTER_AREA) for a in stack
    ]
    A = np.eye(2, 3, dtype=np.float32)
    out = []
    for i in reversed(range(len(stack))):
        s = small[i]
        pred = A.copy()
        stable = cv.warpAffine(
            s, A, s.shape[::-1], flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
        )
        overlap = cv.dilate(stable, np.ones((11, 11), np.uint8))
        final = small[-1].copy()
        final[overlap == 0] = 0
        if cv.countNonZero(final) > cv.countNonZero(small[-1]) * 0.25:
            try:
                c, B = cv.findTransformECC(
                    final, s, pred, cv.MOTION_AFFINE, (3, 30, 0.0001), None, 5
                )
                if np.max(abs(B[:, :2] - A[:, :2])) < 0.035 and c > 0.5:
                    A = B
            except cv.error:
                pass
        out.append(A.copy())
    out = gaussian_filter1d(np.array(out[::-1]), 2, axis=0)
    out[:, :, 2] /= 0.35
    return out


def registration(fs, masks, red, t):
    data = motion(masks, red)
    n = len(fs)
    edges = np.zeros((n, 2, 3))
    if red:
        edges = np.array([boundary(f) for f in fs])
    else:
        for i, f in enumerate(fs):
            # Binding runs along the dark side of the near-white page.
            g = gray(f)
            profile = np.median(g[::12, : g.shape[1] // 10], 0).astype(float)
            edges[i, 0] = [
                1,
                np.argmax(np.diff(gaussian_filter1d(profile, 3))),
                np.ptp(profile),
            ]
            col = np.median(
                g[: g.shape[0] // 15, g.shape[1] // 8 : g.shape[1] // 2 : 8], 1
            ).astype(float)
            edges[i, 1] = [0, np.argmax(np.diff(col)), np.diff(col).max()]
    ok = data[:, 2] > max(15, 0.10 * data[:, 2].max())
    if ok.sum() < n * 0.2:
        raise ValueError("Insufficient stable page features")
    shift = data[:, :2].copy()
    stationary = np.percentile(np.linalg.norm(shift[ok], axis=1), 90)
    if stationary < 1.5:
        shift[:] = 0
    elif red:
        # A smooth pan. Check against the motion of the paper corner.
        idx = np.where(np.all(edges[:, :, 2] > 0, axis=1))[0]
        a, b = edges[idx, :, :2].transpose(1, 2, 0)
        cx = (b[1] - a[1]) / (a[0] - b[0])
        cy = cx * a[0] + a[1]
        good = ok & (t > t[-1] * 0.2)
        if len(idx) > 5:
            speed = np.median(np.diff(cx) / np.diff(t[idx]))
            if abs(speed - np.polyfit(t[good], shift[good, 0], 1)[0]) > 100:
                raise ValueError("Page pan conflicts with boundary")
        for j in range(2):
            shift[:, j] = np.polyval(np.polyfit(t[good], shift[good, j], 2), t)
        if len(idx) > 5:
            k = idx[idx >= np.flatnonzero(ok)[0]][0]
            for j, v in enumerate([cx, cy]):
                fit = np.polyval(np.polyfit(t[idx], v, 1), t)
                shift[:k, j] = shift[k, j] + fit[:k] - fit[k]
    else:
        # During the blank lead-in the cropped binding constrains only X.
        k = np.flatnonzero(ok)[0]
        binding = gaussian_filter1d(edges[:, 0, 1], 2)
        shift[:k, 0] = shift[k, 0] + binding[:k] - binding[k]
        shift = gaussian_filter1d(shift, 0.62, axis=0)
    H = np.tile(np.eye(3), (n, 1, 1))
    H[:, :2, 2] = shift
    if red and stationary >= 1.5:
        initial = [
            cv.warpAffine(
                m,
                h[:2],
                (m.shape[1], m.shape[0]),
                flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP,
            )
            for m, h in zip(masks, H)
        ]
        A = correct(initial)
        H[:, :2, :2] = A[:, :, :2]
        H[:, :2, 2] += A[:, :, 2]
        del initial
    # Verify stable support separately, excluding the changing front and occluders.
    final = masks[-1]
    dist = cv.distanceTransform(255 - final, cv.DIST_L2, 5)
    residual = np.zeros(n)
    support = np.zeros(n, int)
    for i in range(1, n):
        offset = np.rint(shift[i] - shift[i - 1]).astype(int)
        v = cv.warpAffine(
            masks[i - 1],
            np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]),
            final.shape[::-1],
        )
        y, x = np.where(masks[i] & v)
        x, y = np.rint(project(np.linalg.inv(H[i]), np.c_[x, y])).astype(int).T
        valid = (x >= 0) & (x < dist.shape[1]) & (y >= 0) & (y < dist.shape[0])
        r = dist[y[valid], x[valid]]
        close = r[r < (0.02 if red else 0.006) * min(final.shape)]
        if len(close):
            residual[i] = np.sqrt(np.mean(close**2))
            support[i] = len(close)
    confidence = np.minimum(1, support / (0.12 * max(1, support.max()))) * np.exp(
        -residual / (10 if red else 3)
    )
    return {
        "shift_px": shift,
        "local_to_pixel": H,
        "boundary": edges,
        "stationary_p90_px": np.array(stationary),
        "reg_support": support,
        "reg_error_px": residual,
        "reg_confidence": confidence,
    }


def components(m, minimum):
    _, lab, stats, _ = cv.connectedComponentsWithStats(m.astype(np.uint8))
    good = stats[:, 4] >= minimum
    good[0] = False
    return good[lab]


def ink_evidence(masks, shift, red):
    """No tracked tip, event labels or simulation data enter this computation."""
    h, w = masks[-1].shape
    # Retain late, stable observations and earlier sustained reveals behind a hand.
    vote = np.zeros((h, w), np.uint16)
    aligned = []
    for m, T in zip(masks, shift):
        a = cv.warpAffine(
            m, T[:2], (w, h), flags=cv.INTER_NEAREST | cv.WARP_INVERSE_MAP
        )
        aligned.append(a)
    n = len(masks)
    for a in aligned[-round(n * 0.1) :]:
        vote += a > 0
    check = vote >= round(0.045 * n)
    if red:
        total = np.sum([a > 0 for a in aligned], axis=0, dtype=np.uint16)
        check |= total >= round(0.035 * n)
    check = components(check, 100 if red else 6)
    x, y, w, h = cv.boundingRect(np.uint8(check))
    pad = round(0.12 * max(w, h))
    origin = np.maximum([0, 0], [x - pad, y - pad])
    l, u = origin
    stack = np.array([a[u : y + h + pad, l : x + w + pad] for a in aligned])
    check = check[u : y + h + pad, l : x + w + pad]
    return stack, check, origin


def fronts(stack, check):
    # Keep only first reveals, excluding pen-colored transients near the barrel.
    seen = np.zeros(check.shape, np.uint8)
    growth = np.zeros(len(stack))
    front = np.zeros((len(stack), 2))
    for i, a in enumerate(stack):
        fresh = (
            (a > 0)
            & (cv.dilate(seen, np.ones((11, 11), np.uint8)) == 0)
            & (cv.dilate(np.uint8(check), np.ones((35, 35), np.uint8)) > 0)
        )
        n, l, stats, _c = cv.connectedComponentsWithStats(np.uint8(fresh))
        if n > 1:
            k = stats[1:, 4].argmax() + 1
            growth[i] = stats[k, 4]
            region = np.argwhere(l == k)[:, ::-1]
            if i and seen.any():
                x, y, w, h, _ = stats[k]
                x0, y0 = max(x - w - 60, 0), max(y - h - 60, 0)
                distance = cv.distanceTransform(
                    255 - seen[y0 : y + 2 * h + 60, x0 : x + 2 * w + 60], cv.DIST_L2, 3
                )
                scores = distance[region[:, 1] - y0, region[:, 0] - x0]
                region = region[scores >= np.max(scores) - 3]
            front[i] = region.mean(0)
        if growth[i] > 18:
            seen |= a
    return front, growth


def growth_at(stack, pos, check, r):
    """Measure local novelty and later confirmation, independent of line direction."""
    out = []
    for i, (x, y) in enumerate(np.int32(pos.round())):
        if x < r or y < r or x + r >= stack.shape[2] or y + r >= stack.shape[1]:
            out.append([0, 0])
            continue
        band = stack[:, y - r : y + r, x - r : x + r] > 0
        past = band[: max(0, i - 1)].sum(0) >= 2
        future = band[i + 1 : i + 9].sum(0) >= 2
        late = check[y - r : y + r, x - r : x + r]
        out.append([(future & ~past & late).sum(), (band[i] & ~past & late).sum()])
    return np.array(out).T


def bridge(down, allowed, max_gap):
    for a, b in spans(~down):
        if a and b < len(down) and b - a <= max_gap and np.all(allowed[a:b]):
            down[a:b] = True


def dark_events(fs, stack, check, offset):
    P, shadow, apex, _, _ = neutral_tip(fs)
    raw = P[:, :2] + [2, -2] - offset
    dt = cv.distanceTransform(np.uint8(~check), cv.DIST_L2, 5)
    x, y = np.int32(raw.round()).T
    distance = dt[y.clip(0, len(dt) - 1), x.clip(0, dt.shape[1] - 1)]
    future, fresh = growth_at(stack, raw, check, 7)
    down = (distance < 6) & (shadow < 186) & (apex < 150)
    bridge(down, (distance < 6) & (shadow < 186), 2)
    bridge(down, (apex < 100) & (P[:, 2] < 0.75), 1)
    xy = raw.copy()
    conf = P[:, 2].clip(0, 1)
    conf[abs(shadow - 186) < 2] *= 0.7
    status = np.ones(len(raw), np.int8)
    for a, b in spans(down):
        if not (future[a:b] > 0).any():
            down[a:b] = False
            continue
        for i in range(a, b):
            if shadow[i] >= 186:
                xy[i] = (raw[i - 1] + raw[i + 1]) * 0.5
                status[i] = 2
                continue
            # Local centroid only. Preserve projected travel and stop at lifts.
            yy, xx = np.where(check[y[i] - 6 : y[i] + 7, x[i] - 6 : x[i] + 7])
            if len(xx):
                d = np.c_[xx, yy] - 6
                xy[i] += 0.84 * np.average(
                    d, axis=0, weights=np.exp(-np.sum(d * d, axis=1) / 12)
                )
        xy[a:b] = gaussian_filter1d(xy[a:b], 0.56, axis=0, mode="nearest")
    return {
        "xy": xy,
        "raw": raw,
        "contact": down,
        "confidence": conf,
        "nib_status": status,
        "growth": future,
        "fresh": fresh,
        "apex": apex,
        "shadow": shadow,
    }


def colored_events(fs, stack, check, maps, origin, t):
    tips = np.array([brush_tip(f) for f in fs])
    raw = (
        np.array([project(np.linalg.inv(h), q) for h, q in zip(maps, tips[:, :2])])
        - origin
    )
    front, area = fronts(stack, check)
    visible = (tips[:, 3] > 0) & (tips[:, 2] > 0)
    future, fresh = growth_at(stack, raw, check, 16)
    # Fast passages leave a long, narrow connected increment even when
    # the brush is motion-blurred. Use its distal end through crossings.
    moving = (area > 180) & (~visible | (np.linalg.norm(front - raw, axis=1) < 60))
    bridge(moving, area > 25, 2)
    use = moving & (~visible | (tips[:, 2] < 350))
    raw[use] = front[use]
    status = visible.astype(np.int8)
    status[use] = 3
    down = (visible & (fresh >= 105) & (future >= 100)) | moving
    bridge(down, visible & (future > 60), 2)
    bridge(down, (status > 0) & (future > 20), 1)
    # Include the approach reversal on the existing line for retraces.
    for a, b in spans(down.copy()):
        if b - a < 2 and not (fresh[a:b] >= 250).any():
            down[a:b] = False
            continue
        if a > 0 and visible[a - 1]:
            start = a - 1
            while (
                start > max(0, a - 4)
                and visible[start - 1]
                and future[start - 1] > 40
                and raw[start - 1, 1] < raw[start, 1]
                and not down[start - 1]
            ):
                start -= 1
            down[start:a] = True
        if (
            b - a >= 3
            and visible[b - 1]
            and area[b - 1] < 20
            and np.linalg.norm(raw[b - 1] - raw[b - 2]) > 38
            and (raw[b - 1] - raw[b - 2]) @ (raw[b - 2] - raw[b - 3]) < 0
        ):
            down[b - 1] = False
    # Complete only a short, supported exit in the direction of the
    # observed advancing front. The return is unknown and remains dry.
    for a, b in spans(down.copy()):
        if b - a < 3 or b >= len(t) or status[b] != 0:
            continue
        delta = raw[b - 1] - raw[b - 3]
        speed = np.linalg.norm(delta) / 2
        if (
            speed < 60
            or project(maps[b - 1], raw[b - 1] + origin)[0] < 0.90 * fs[0].shape[1]
        ):
            continue
        candidates = np.argwhere(check)[:, ::-1]
        cand = candidates[candidates[:, 0] > raw[b - 1, 0] + 2]
        if not len(cand):
            continue
        end = cand[:, 0].max()
        steps = int(np.ceil((end - raw[b - 1, 0]) / speed))
        if steps > 3 or np.any(status[b : b + steps]):
            raise ValueError("Unresolved exit")
        for j, x in enumerate(np.linspace(raw[b - 1, 0], end, steps + 1)[1:]):
            near = cand[abs(cand[:, 0] - x) <= 5]
            if not len(near):
                raise ValueError("No revealed ink")
            raw[b + j] = near.mean(0)
            down[b + j] = True
            status[b + j] = 2
    # Reacquire a thin foreshortened brush from a nearby reliable
    # detection. Do not extend a stroke on this weak evidence.
    for i in np.flatnonzero((status == 0) & ~down):
        if i == 0 or status[i - 1] != 1:
            continue
        b, g, r = cv.split(fs[i])
        color = (
            (cv.subtract(r, g) > 52)
            & (r < 179)
            & (g < 125)
            & (b < 111)
            & (cv.subtract(g, b) < 18)
        )
        _, _, stats, _ = cv.connectedComponentsWithStats(np.uint8(color))
        for x, y, w, h, size in stats[1:]:
            if size < 150 or w < 28 or h > w:
                continue
            candidate = project(np.linalg.inv(maps[i]), [x, y + h / 2]) - origin
            if np.linalg.norm(candidate - raw[i - 1]) < 100:
                raw[i] = candidate
                status[i] = 1
                break
    # Missing dry samples have a planned transfer, no claimed observation.
    known = status != 0
    if not known.any():
        raise ValueError("No confirmed ink contact")
    for v in raw.T:
        v[~known] = np.interp(t[~known], t[known], v[known])
    xy = raw.copy()
    for a, b in spans(down):
        for i in range(a, b):
            x, y = np.rint(raw[i]).astype(int)
            yy, xx = np.where(check[y - 24 : y + 25, x - 24 : x + 25])
            if len(xx):
                d = np.c_[xx, yy] - 24
                xy[i] += 0.82 * np.average(
                    d, axis=0, weights=np.exp(-np.sum(d * d, axis=1) / 170)
                )
    conf = np.where(
        status == 1,
        np.clip(tips[:, 2] / 880, 0.55, 0.97),
        np.where(status == 3, 0.68, np.where(status == 2, 0.38, 0)),
    )
    return {
        "xy": xy,
        "raw": raw,
        "contact": down,
        "confidence": conf,
        "nib_status": status,
        "growth": np.maximum(future, np.where(use, area, 0)),
        "fresh": fresh,
        "brush": tips,
        "front_area": area,
    }


def recover(fs, t, cfg):
    from .hand import observe

    if len(fs) != len(t):
        raise ValueError("Decode and timestamp counts differ")
    red = bool(
        np.median(
            [np.count_nonzero(signal(f, True)) for f in fs[-max(1, len(t) // 10) :: 3]]
        )
        > 0.001 * np.prod(fs[0].shape[:2])
    )
    masks = [signal(f, red) for f in fs]
    page = registration(fs, masks, red, t)
    H = page["local_to_pixel"]
    stack, check, origin = ink_evidence(masks, H, red)
    del masks
    if not check.size:
        raise ValueError("Empty ink evidence")
    if red:
        obs = colored_events(fs, stack, check, H, origin, t)
    else:
        obs = dark_events(fs, stack, check, page["shift_px"] + origin)
    down = obs["contact"]
    pts = obs["xy"][down]
    if not len(pts):
        raise ValueError("No confirmed ink contact")
    scale = np.ptp(pts, axis=0).max()
    if scale == 0:
        raise ValueError("No confirmed ink contact")
    center = 0.5 * (pts.min(0) + pts.max(0))
    raster = np.array([[scale, 0, center[0]], [0, -scale, center[1]], [0, 0, 1]])
    local = raster.copy()
    local[:2, 2] += origin
    maps = H @ local
    world = np.diag([cfg["scene"]["span_m"]] * 3 + [1.0])
    world[:3, 3] = cfg["scene"]["origin_m"]
    ids = np.zeros(len(t), int)
    for i, (a, b) in enumerate(spans(down), 1):
        ids[a:b] = i
    for key in ("raw", "xy"):
        obs[key] = project(np.linalg.inv(raster), obs[key])
    pixel = np.array([project(h, p) for h, p in zip(maps, obs["raw"])])
    hand = observe(fs, pixel, obs["nib_status"], maps, red, t)
    uncertain = (obs["confidence"] < 0.65) | (obs["nib_status"] != 1)
    return dict(
        t=t,
        pixel=pixel,
        stroke=ids,
        contact_state=np.where(uncertain, -1, down.astype(int)),
        page_to_pixel=maps,
        page_to_world=world,
        page_to_raster=raster,
        check=check,
        after=np.uint8(~check) * 244,
        scale_source=np.array("assumed common span"),
        color_ink=np.array(red),
        **obs,
        **hand,
        **page,
    )


def extract(video, cfg):
    meta, t = probe(video)
    return recover(list(frames(video, meta)), t, cfg)


def suppress(f):
    """Stress copy only. Flatten cool exterior texture and small pale print."""
    b, g, r = cv.split(f)
    copy = f.copy()
    cool = cv.subtract(g, r) > 12
    if cool.mean() > 0.025:
        outside = cv.morphologyEx(
            np.uint8(cool), cv.MORPH_CLOSE, np.ones((13, 13), np.uint8)
        )
        inside = cv.erode(outside, np.ones((9, 9), np.uint8))
        copy[inside > 0] = (130, 155, 65)
    else:
        # Fill small low-contrast print only on unobstructed bright paper.
        G = gray(f)
        smooth = cv.morphologyEx(G, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        m = (
            (cv.erode(G, np.ones((13, 13), np.uint8)) > 167)
            & (cv.subtract(r, b) < 18)
            & (smooth > 201)
        )
        delta = np.where(m, cv.subtract(smooth, G), 0)
        copy = cv.add(copy, cv.merge([delta] * 3))
    return copy
