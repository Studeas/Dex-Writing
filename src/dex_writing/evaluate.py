"""Independent measurements. No controller outputs are used as ink."""

import itertools
import json
import platform
import subprocess
import sys
import tomllib
from pathlib import Path

import cv2 as cv
import mujoco as mj
import numpy as np
import scipy
import trimesh
from scipy.spatial import cKDTree

from .scene import PALM, assets, build, contacts, digest, shaft_depth, sliding
from .vision import probe, project, spans

CONFIG = Path("configs/demo.toml")
FILES = (
    "reference.npz",
    "coordination.npz",
    "actual.npz",
    "metrics.json",
    "comparison.png",
    "demo.mp4",
    "events.png",
    "diagnostics.mp4",
    "overlay.mp4",
    "diagnostic_clock.npy",
    "grip_comparison.png",
    "cycles.json",
    "shots.npz",
    "geometry.npz",
    "side.mp4",
    "front.mp4",
    "tip.mp4",
    "wrist.csv",
    "tip_only.jpg",
    "joint.jpg",
    "short-4.npz",
    "suppressed.npz",
    "suppression.json",
    "hold.png",
    "contact_sheet.png",
    "study.json",
    "motion.json",
    "playback.json",
    "short-0.npz",
    "short-1.npz",
    "short-2.npz",
    "short-3.npz",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def config():
    return tomllib.loads(CONFIG.read_text())


def provenance(video, cfg):
    import PIL

    from .transfer import FONT

    stream, t = probe(video)
    sources = [
        *sorted(Path(__file__).parent.glob("*.py")),
        Path("uv.lock"),
        Path("pyproject.toml"),
    ]
    return {
        "video": str(video.resolve()),
        "font_sha256": digest(FONT) if FONT.exists() else None,
        "video_sha256": digest(video),
        "stream": stream,
        "frames": len(t),
        "config_sha256": digest(CONFIG),
        "config": cfg,
        "assets": assets(cfg)[2],
        "seed": 0,
        "code": {f.name: digest(f) for f in sources},
        "grasp": "free",
        "versions": {
            "python": sys.version.split()[0],
            "pillow": PIL.__version__,
            "platform": platform.machine(),
            "numpy": np.__version__,
            "mujoco": mj.__version__,
            "opencv": cv.__version__,
            "scipy": scipy.__version__,
            "trimesh": trimesh.__version__,
            "ffmpeg": subprocess.check_output(
                ["ffmpeg", "-version"], text=True
            ).splitlines()[0],
        },
    }


def finite(arrays):
    for name, value in arrays.items():
        a = np.asarray(value)
        if a.dtype.kind != "U":
            require(np.isfinite(a).all(), f"Non-finite {name}")


def centerline(mask):
    """Zhang-Suen thinning. Endpoints and isolated dots survive both passes."""
    im = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for odd in (False, True):
            adj = [
                im[:-2, 1:-1],
                im[:-2, 2:],
                im[1:-1, 2:],
                im[2:, 2:],
                im[2:, 1:-1],
                im[2:, :-2],
                im[1:-1, :-2],
                im[:-2, :-2],
            ]
            count = sum(adj)
            rises = sum((1 - a) * b for a, b in zip(adj, adj[1:] + adj[:1]))
            n, e, s, w = adj[::2]
            protect = (n * e * w + n * s * w) if odd else (n * e * s + e * s * w)
            mid = im[1:-1, 1:-1]
            erase = (
                (mid == 1) & (count >= 2) & (count <= 6) & (rises == 1) & (protect == 0)
            )
            if erase.any():
                changed = True
                mid[erase] = 0
        if not changed:
            return im[1:-1, 1:-1].astype(bool)


def source_score(ref, g, actual=None):
    mm = ref["page_to_world"][0, 0] * 1000
    radius = g["ink_radius_mm"] / mm
    pos, down = (
        (ref["xy"], ref["contact"])
        if actual is None
        else (page_xy(ref, actual["point"]), actual["force"] >= g["load_n"])
    )
    line = np.zeros_like(ref["check"], dtype=np.uint8)
    for a, b in spans(down):
        pts = np.rint(project(ref["page_to_raster"], pos[a:b])).astype(np.int32)
        cv.polylines(line, [pts], False, 1, 1)
        cv.circle(line, pts[0], 0, 1, -1)
    inv = np.linalg.inv(ref["page_to_raster"])
    mask = centerline(ref["check"])
    proposed, observed = [project(inv, np.argwhere(m)[:, ::-1]) for m in (line, mask)]
    require(len(observed) and len(proposed), "Empty ink evidence")
    tree = cKDTree(observed)
    distances = tree.query(proposed)[0]
    precision = np.mean(distances <= radius)
    missed = cKDTree(proposed).query(observed)[0] > radius
    recall = 1 - np.mean(missed)
    # Even high aggregate recall can hide a completely missed short mark.
    _, labels = cv.connectedComponents(ref["check"].astype(np.uint8))
    groups = labels[mask]
    missing = [int(i) for i in np.unique(groups) if missed[groups == i].all()]
    low = ref["confidence"] < 0.65
    uncertain = ref["xy"][low & ref["contact"]]
    uncertain_max = tree.query(uncertain)[0].max(initial=0.0)
    intervals = [[float(ref["t"][a]), float(ref["t"][b - 1])] for a, b in spans(low)]
    unsupported = [
        int(k)
        for k in range(1, int(ref["stroke"].max()) + 1)
        if not ((ref["stroke"] == k) & (~low) & (ref["growth"] > 0)).any()
    ]
    ok = (
        precision >= g["precision"]
        and recall >= g["recall"]
        and not (missing or unsupported)
        and uncertain_max <= radius
    )
    return {
        "precision": float(precision),
        "uncertain_max_normalized": float(uncertain_max),
        "observed_pixels": len(observed),
        "proposed_pixels": len(proposed),
        "p95_normalized": float(np.percentile(distances, 95)),
        "recall": float(recall),
        "missing_components": missing,
        "unsupported": unsupported,
        "p95_mm": float(np.percentile(distances, 95) * mm),
        "registration_median_px": float(
            np.median(ref["reg_error_px"][ref["reg_support"] > 0])
        ),
        "registration_unsupported_frames": int(np.sum(ref["reg_support"] == 0)),
        "registration_stationary_p90_px": float(ref["stationary_p90_px"]),
        "registration_model": "affine"
        if np.ptp(ref["local_to_pixel"][:, 0, 1])
        else "translation",
        "low_confidence_s": intervals,
        "low_confidence_down": int(np.sum(low & ref["contact"])),
        "passed": bool(ok),
    }


def ink_groups(t, force, g):
    """Partition only loaded sample indices, without filling dry samples."""
    ids = np.flatnonzero(force >= g["load_n"])
    if not ids.size:
        return []
    dt = np.median(np.diff(t))
    return np.split(
        ids, np.flatnonzero(np.diff(t[ids]) > dt + g["debounce_s"] + 1e-10) + 1
    )


def arc(points):
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if dist[-1] == 0:
        return np.repeat(points[:1], 100, axis=0)
    return np.array(
        [np.interp(np.linspace(0, dist[-1], 100), dist, col) for col in points.T]
    ).T


def compare(ref, t, xy, groups, g):
    mm = ref["page_to_world"][0, 0] * 1000 if "page_to_world" in ref else 1.0
    target = spans(ref["contact"])
    errors = []
    aligned = []
    rows = []
    for i, ((a, b), ids) in enumerate(zip(target, groups), 1):
        times = ref["t"][a:b]
        p, q = ref["xy"][a:b], xy[ids]
        p, q = p * mm, q * mm
        x, y = arc(p), arc(q)
        e = np.linalg.norm(x - y, axis=1)
        errors.extend(e)
        direct = np.mean(e**2)
        ordered = direct <= np.mean(np.sum((x - y[::-1]) ** 2, axis=1)) + 1e-12
        diff = t[ids[[0, -1]]] - times[[0, -1]]
        synced = np.stack([np.interp(t[ids], times, col) for col in p.T], axis=1)
        aligned.extend(np.sum((synced - q) ** 2, axis=1))
        rows.append(
            {
                "stroke": i,
                "reference_s": times[[0, -1]].tolist(),
                "measured_s": t[ids[[0, -1]]].tolist(),
                "boundary_s": float(abs(diff).max()),
                "rmse_mm": float(np.sqrt(direct)),
                "p95_mm": float(np.percentile(e, 95)),
                "ordered": bool(ordered),
            }
        )
    rmse = float(np.sqrt(np.mean(np.square(errors)))) if errors else None
    p95 = float(np.percentile(errors, 95)) if errors else None
    boundary = max((r["boundary_s"] for r in rows), default=None)
    matched = bool(
        rows
        and len(target) == len(groups)
        and all(r["ordered"] for r in rows)
        and boundary <= g["boundary_s"]
    )
    return {
        "reference": len(target),
        "actual": len(groups),
        "strokes": rows,
        "boundary_s": boundary,
        "worst": max(rows, key=lambda r: r["rmse_mm"])["stroke"] if rows else None,
        "rmse_mm": rmse,
        "p95_mm": p95,
        "time_rmse_mm": float(np.sqrt(np.mean(aligned))) if aligned else None,
        "matched": matched,
        "passed": bool(matched and rmse <= g["rmse_mm"] and p95 <= g["p95_mm"]),
    }


def page_xy(ref, point):
    M = ref["page_to_world"]
    return (point[:, :2] - M[:2, 3]) @ np.linalg.inv(M[:2, :2]).T


def wrist_record(a):
    """Unfiltered joint_eef wrench plus page-normal support in newtons."""
    t = a["t"]
    support = a["wrist_world"][:, 2]
    rest = float(support[(t >= -0.06) & (t < 0)].mean())
    return np.column_stack((t, a["wrist"], support, rest - support, a["force"]))


WRIST_HEADER = "time_s,wrist_fx_n,wrist_fy_n,wrist_fz_n,wrist_tx_nm,wrist_ty_nm,wrist_tz_nm,world_support_fz_n,rest_minus_support_n,nib_normal_n"


def score(m, ref, a, cfg, *, motion_only=False):
    finite(ref)
    finite(a)
    g = cfg["gates"]
    t = a["t"]
    dt = cfg["scene"]["dt"]
    expected = np.arange(-round(0.25 / dt), round(ref["t"][-1] / dt) + 1) * dt
    require(
        t.shape == expected.shape and np.allclose(t, expected, rtol=0, atol=1e-9),
        "Incomplete clock",
    )
    require(np.array_equal(a["qpos"][:, 19:22], a["tip"]), "Nib and free body disagree")
    loaded = a["force"] >= g["load_n"]
    groups = ink_groups(t, a["force"], g)
    shape = compare(ref, t, page_xy(ref, a["point"]), groups, g)
    normals = a["normals"]
    opposing = ((normals[:, 0, None, :] * normals[:, 1:]).sum(-1) < 0).all(1)
    grip = (a["grip"] >= g["grip_n"]).all(1) & opposing
    slip = np.linalg.norm(a["tip"] - a["virtual"], axis=1)
    q = a["qpos"][:, :19]
    lo, hi = m.jnt_range[:19].T
    violation = max(0.0, float(np.max(np.maximum(lo - q, q - hi))))
    loaded_force = a["force"][loaded]
    support = a["wrist_world"][:, 2]
    active = support[t >= 0]
    physical = {
        "wrist_rest_fz_n": float(support[(t >= -0.06) & (t < 0)].mean()),
        "wrist_fz_range_n": [float(active.min()), float(active.max())],
        "grip_fraction": float(grip.mean()),
        "grip_loss_s": float((~grip).sum() * dt),
        "min_grip_n": a["grip"].min(0).tolist(),
        "peak_slip_mm": float(1000 * slip.max()),
        "joint_violation_rad": violation,
        "hand_page": int(a["hand_page"].sum()),
        "other_contacts": int(a["other"].sum()),
        "mean_force_n": float(loaded_force.mean()) if loaded.any() else 0.0,
        "peak_force_n": float(a["force"].max()),
        "duration_s": float(t[-1]),
        "samples": len(t),
        "peak_penetration_mm": float(-1000 * a["depth"].min()),
        "peak_axial_shift_mm": (1000 * abs(a["pad_slip"]).max(0)).tolist(),
        "integrated_pad_slide_mm": (a["sliding"].sum(0) * dt * 1000).tolist(),
        "peak_grip_n": a["grip"].max(0).tolist(),
        "max_torque_fraction": float(
            np.max(abs(a["requested"]) / m.actuator_ctrlrange[:, 1])
        ),
        "saturation_ticks": int(
            (abs(a["requested"]) >= m.actuator_ctrlrange[:, 1]).any(1).sum()
        ),
        "raw_contacts": len(spans(loaded)),
    }
    physical["passed"] = bool(
        grip.all()
        and slip.max() <= g["slip_m"]
        and loaded.any()
        and violation <= g["joint_rad"]
        and not (a["hand_page"].any() or a["other"].any())
        and m.neq == 0
        and m.joint("free").type[0] == mj.mjtJoint.mjJNT_FREE
    )
    if motion_only:
        # Motion alone cannot validate the recovered path against source ink.
        source = deposited = {"passed": None, "reason": "No visible ink comparison"}
    else:
        source = source_score(ref, g)
        deposited = source_score(ref, g, a) if loaded.any() else {"passed": False}
    physical["dry_gaps"] = dry_gaps(ref, a, cfg)
    physical["passed"] &= all(row["passed"] for row in physical["dry_gaps"])
    return {
        "grasp": "free",
        "source": source,
        "deposited": deposited,
        "trace": shape,
        "physics": physical,
        "passed": physical["passed"]
        and shape["passed"]
        and (motion_only or (source["passed"] and deposited["passed"])),
    }


def audit_physics(m, a, cfg):
    """Replay the recorded motors from a single initial state, including settle."""
    d = mj.MjData(m)
    d.qpos[:] = a["qpos"][0]
    mj.mj_forward(m, d)
    body = d.body(PALM)
    local = body.xmat.reshape(3, 3).T @ (d.body("pen").xpos - body.xpos)
    require(
        np.allclose(local, a["local"], atol=1e-8, rtol=0), "Invalid grasp transform"
    )
    depth0 = shaft_depth(d)
    history = []
    for cmd in a["ctrl"]:
        d.ctrl[:] = cmd
        mj.mj_step1(m, d)
        virtual = body.xpos + body.xmat.reshape(3, 3) @ local
        state = (d.qpos.copy(), d.qvel.copy(), virtual)
        pad = shaft_depth(d) - depth0
        speed = sliding(m, d)
        mj.mj_step2(m, d)
        history.append(
            (
                *state,
                *contacts(m, d),
                pad,
                min((c.dist for c in d.contact), default=0.0),
                speed,
                d.sensordata.copy(),
                body.xmat.reshape(3, 3) @ d.sensordata[:3],
            )
        )
    require(not d.warning.number.any(), "MuJoCo warnings")
    keys = [
        "qpos",
        "qvel",
        "virtual",
        "point",
        "force",
        "grip",
        "normals",
        "hand_page",
        "other",
        "pad_slip",
        "depth",
        "sliding",
        "wrist",
        "wrist_world",
    ]
    for key, values in zip(keys, zip(*history)):
        actual = np.asarray(values)
        require(
            a[key].shape == actual.shape
            and np.allclose(actual, a[key], rtol=0, atol=1e-8),
            f"Physics mismatch: {key}",
        )
    require(
        a["ctrl"].shape == (len(a["t"]), 19)
        and np.array_equal(a["tip"], a["qpos"][:, 19:22])
        and np.array_equal(np.clip(a["requested"], *m.actuator_ctrlrange.T), a["ctrl"])
        and (np.abs(a["ctrl"]) <= m.actuator_ctrlrange[:, 1]).all(),
        "Invalid commands",
    )
    require(abs(d.time - len(a["t"]) * cfg["scene"]["dt"]) < 1e-8, "Simulation reset")


def snapshot(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def audit_reference(ref, t, cfg):
    finite(ref)
    require(np.array_equal(t, ref["t"]), "Source timestamps changed")
    n = len(t)
    for key in (
        "contact",
        "contact_state",
        "stroke",
        "growth",
        "fresh",
        "confidence",
        "nib_status",
        "axis_confidence",
        "grip_visible",
        "aperture_d",
        "reg_error_px",
        "reg_support",
        "reg_confidence",
        "wrist_visible",
    ):
        require(ref[key].shape == (n,), f"Incomplete {key}")
    for key in (
        "axis",
        "raw",
        "pixel",
        "xy",
        "palm_direction",
        "wrist_px",
        "wrist_page",
        "palm_page",
        "palm_px",
    ):
        require(ref[key].shape == (n, 2), f"Incomplete {key}")
    for key in ("finger_page", "finger_px", "grip_offset_d"):
        require(ref[key].shape == (n, 3, 2), f"Incomplete {key}")
    for key in ("confidence", "axis_confidence", "finger_confidence", "reg_confidence"):
        require(((ref[key] >= 0) & (ref[key] <= 1)).all(), f"Invalid {key}")
    down = ref["contact"]
    require(
        down.dtype == bool and down.any() and not down[[0, -1]].any(),
        "Incomplete contact evidence",
    )
    require(
        np.isin(ref["nib_status"], [0, 1, 2, 3]).all()
        and (ref["nib_status"][down] > 0).all(),
        "Unknown loaded nib",
    )
    uncertain = (ref["confidence"] < 0.65) | (ref["nib_status"] != 1)
    require(
        np.array_equal(ref["contact_state"], np.where(uncertain, -1, down.astype(int)))
        and not ref["confidence"][ref["nib_status"] == 0].any(),
        "Inconsistent observation status",
    )
    require(
        np.mean(ref["grip_visible"]) > 0.25
        and np.mean(ref["axis_confidence"] > 0) > 0.25
        and ref["diameter_px"] > 0,
        "Insufficient hand evidence",
    )
    require(
        ref["finger_confidence"].shape == (n, 3)
        and np.array_equal(
            ref["grip_visible"], (ref["finger_confidence"][:, :2] > 0).all(1)
        )
        and np.array_equal(ref["wrist_visible"], ref["wrist_px"][:, 0] > 0),
        "Invalid grip visibility",
    )
    require(
        (ref["reg_support"] > 0).mean() > 0.5 and (ref["reg_error_px"] >= 0).all(),
        "Unsupported registration",
    )
    H = ref["page_to_pixel"]
    require(
        H.shape == (n, 3, 3) and (np.abs(np.linalg.det(H)) > 1e-6).all(),
        "Singular registration",
    )
    require(
        np.allclose([project(h, q) for h, q in zip(H, ref["raw"])], ref["pixel"]),
        "Bad projection",
    )
    raster = ref["page_to_raster"]
    page = np.linalg.solve(ref["local_to_pixel"], H)
    offset = page - raster
    require(
        raster[0, 0] > 0
        and np.array_equal(raster[:2, :2], np.diag([raster[0, 0], -raster[0, 0]]))
        and np.array_equal(raster[2], [0, 0, 1])
        and np.allclose(offset, offset[0], rtol=0, atol=1e-8)
        and np.allclose(offset[0, :, :2], 0)
        and np.allclose(offset[0, :, 2], np.rint(offset[0, :, 2])),
        "Inconsistent page maps",
    )
    for name in ("finger", "wrist", "palm"):
        px = ref[name + "_px"]
        valid = np.any(px != 0, axis=-1)
        projection = np.array([project(h, p) for h, p in zip(H, ref[name + "_page"])])
        require(np.allclose(projection[valid], px[valid]), "Hand registration mismatch")
    u = ref["axis"]
    axes = np.stack([u, np.c_[-u[:, 1], u[:, 0]]], axis=-1)
    rel = (ref["finger_px"] - ref["pixel"][:, None]) @ axes / ref["diameter_px"]
    rel[ref["finger_confidence"] == 0] = 0
    require(
        np.allclose(ref["grip_offset_d"], rel)
        and np.allclose(
            ref["aperture_d"],
            np.linalg.norm(rel[:, 0] - rel[:, 1], axis=1) * ref["grip_visible"],
        ),
        "Invalid grip observations",
    )
    require(
        np.allclose(np.linalg.norm(ref["axis"], axis=1), 1), "Invalid barrel direction"
    )
    M = np.diag([cfg["scene"]["span_m"]] * 3 + [1.0])
    M[:3, 3] = cfg["scene"]["origin_m"]
    require(
        np.array_equal(ref["page_to_world"], M)
        and ref["scale_source"].item() == "assumed common span",
        "Changed placement",
    )
    pts = ref["xy"][down]
    require(
        np.isclose(np.ptp(pts, axis=0).max(), 1)
        and np.allclose(pts.min(0) + pts.max(0), 0),
        "Changed extent",
    )
    require(
        np.array_equal(ref["after"], np.uint8(~ref["check"]) * 244),
        "Check mask mismatch",
    )
    ids = np.zeros(n, int)
    for i, (a, b) in enumerate(spans(down), 1):
        ids[a:b] = i
        require((ref["growth"][a:b] > 0).any(), "No growth")
        require(
            all(j - k <= 3 for k, j in spans(ref["nib_status"][a:b] == 2)),
            "Unresolved gap",
        )
    require(np.array_equal(ids, ref["stroke"]), "Bad stroke sequence")


def dry_gaps(ref, a, cfg):
    intervals = spans(ref["contact"])
    rows = []
    for left, right in itertools.pairwise(intervals):
        t0, t1 = ref["t"][[left[1] - 1, right[0]]]
        if a["t"][-1] < (t0 + t1) / 2:
            break
        where = abs(a["t"] - (t0 + t1) / 2) < (t1 - t0) * 0.15
        height = float(a["tip"][where, 2].min() - ref["page_to_world"][2, 3])
        peak = float(a["force"][where].max())
        rows.append(
            {
                "center_s": float((t0 + t1) / 2),
                "min_center_height_m": height,
                "peak_n": peak,
                "passed": bool(height > 0.001 and peak < cfg["gates"]["load_n"]),
            }
        )
    return rows


def suppression_report(ref, test, cfg):
    g = cfg["gates"]
    s = source_score(test, g)
    a, b = (spans(x["contact"]) for x in [ref, test])
    require(a.shape == b.shape, "Pattern suppression changed stroke count")
    times = ref["t"]
    dt = float(np.max(abs(times[a] - times[b])))
    scale = 1000 * cfg["scene"]["span_m"]
    d = np.linalg.norm(ref["xy"] - test["xy"], axis=1) * scale
    arc_err = [
        np.linalg.norm(arc(ref["xy"][i:j]) - arc(test["xy"][u:v]), axis=1) * scale
        for (i, j), (u, v) in zip(a, b)
    ]
    return {
        "events": len(a),
        "boundary_s": dt,
        "changed_frames": int(np.sum(ref["stroke"] != test["stroke"])),
        "path_p95_mm": float(np.percentile(d, 95)),
        "path_p95_normalized": float(np.percentile(d, 95) / scale),
        "grip_frames": [int(x["grip_visible"].sum()) for x in (ref, test)],
        "valid_registration_frames": [
            int((x["reg_support"] > 0).sum()) for x in (ref, test)
        ],
        "max_mm": float(d.max()),
        "ordered_arc_rmse_mm": float(np.sqrt(np.mean(np.square(arc_err)))),
        "mask": s,
        "passed": bool(
            s["passed"]
            and dt <= g["boundary_s"]
            and np.sqrt(np.mean(np.square(arc_err))) <= g["rmse_mm"]
            and np.percentile(arc_err, 95) <= g["p95_mm"]
        ),
    }


def check_files(folder, hashes, names):
    require(set(hashes) == set(names), "Incomplete evidence inventory")
    for key in names:
        require(digest(folder / key) == hashes[key], f"Stale evidence: {key}")


def verify(folder):
    run = json.loads((folder / "run.json").read_text())
    cfg = config()
    video = Path(run["inputs"]["video"])
    require(run["inputs"] == provenance(video, cfg), "Stale inputs or configuration")
    check_files(folder, run["files"], FILES)
    require(
        run["reference_sha256"] == run["files"]["reference.npz"],
        "Reference changed during replay",
    )
    require(run["assumptions"] and all(run["assumptions"]), "Missing assumptions")
    for name in ("comparison.png", "events.png"):
        require(cv.imread(str(folder / name)) is not None, f"Unreadable {name}")
    from .film import audit_film
    from .hand import coordination
    from .study import audit_study

    ref = snapshot(folder / "reference.npz")
    audit_reference(ref, probe(video)[1], cfg)
    stored = snapshot(folder / "coordination.npz")
    require(
        all(
            np.array_equal(value, stored[key])
            for key, value in coordination(ref).items()
        ),
        "Inconsistent registered hand motion",
    )
    test = snapshot(folder / "suppressed.npz")
    audit_reference(test, ref["t"], cfg)
    stress = suppression_report(ref, test, cfg)
    require(
        stress["passed"]
        and stress == json.loads((folder / "suppression.json").read_text()),
        "Pattern suppression failed",
    )
    m = build(cfg)
    trials = run["trials"]
    require(
        1 <= len(trials) <= 4 and run["selected"] in range(len(trials)),
        "Bad trial selection",
    )
    for i, trial in enumerate(trials):
        path = folder / f"trial-{i}"
        check_files(path, trial["files"], ("metrics.json", "actual.npz"))
        metrics = score(m, ref, snapshot(path / "actual.npz"), cfg)
        require(
            trial["passed"] == metrics["passed"] and trial["reason"],
            "Invalid trial log",
        )
        require(
            set(trial["params"]) == set(cfg["control"]), "Incomplete trial parameters"
        )
        finite(trial["params"])
        if i == 0:
            require(trial["params"] == cfg["control"], "Invalid baseline")
        require(
            metrics == json.loads((path / "metrics.json").read_text()),
            "Inconsistent trial",
        )
    selected = trials[run["selected"]]
    for name, value in selected["files"].items():
        require(run["files"][name] == value, "Selected trial mismatch")
    actual = snapshot(folder / "actual.npz")
    audit_physics(m, actual, cfg)
    audit_study(folder, m, ref, cfg, actual)
    with (folder / "wrist.csv").open() as f:
        require(
            f.readline().strip() == WRIST_HEADER
            and np.array_equal(np.loadtxt(f, delimiter=","), wrist_record(actual)),
            "Wrist data mismatch",
        )
    audit_film(folder, m, ref, cfg, actual, run["inputs"]["stream"], video)
    result = score(m, ref, actual, cfg)
    require(
        result == json.loads((folder / "metrics.json").read_text()), "Scores differ"
    )
    return result
