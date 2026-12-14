"""Video-only grip measurements and controlled, independently replayed trials."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .evaluate import ink_groups, require
from .scene import FINGERS, PALM, SHAFT_R, build, contacts, quat
from .vision import spans


def witnesses(m, q):
    """Fixed overhead view, +Y up. Shaft-facing distal surfaces in barrel diameters."""
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_fwdPosition(m, d)
    u = d.body("pen").xmat.reshape(3, 3)[:2, 2].copy()
    u /= np.linalg.norm(u)
    v = np.array([u[1], -u[0]])
    offsets = []
    for name in FINGERS.values():
        g = d.geom(name)
        k = m.geom_dataid[g.id]
        start = m.mesh_vertadr[k]
        points = (
            m.mesh_vert[start : start + m.mesh_vertnum[k]] @ g.xmat.reshape(3, 3).T
            + g.xpos
            - q[19:22]
        )
        projected = points[:, :2] @ np.stack([u, v], axis=1) / (2 * SHAFT_R)
        # The leading vertex of a curled mesh may belong to the joint
        # housing. Use the pad patch within 2 mm of the shaft surface.
        radial = np.linalg.norm(
            (points @ d.body("pen").xmat.reshape(3, 3))[:, :2], axis=1
        )
        offsets.append(projected[radial < radial.min() + 0.002].mean(0))
    return np.array(offsets), np.arctan2(u[1], u[0])


def projection(m, q, ref):
    observed = ref["grip_offset_d"][ref["grip_visible"], :2]
    target = np.median(observed, axis=0)
    predicted, angle = witnesses(m, q)
    errors = np.linalg.norm(predicted[:2] - target, axis=1)
    aperture = np.linalg.norm(predicted[0] - predicted[1])
    gap = abs(aperture - np.median(ref["aperture_d"][ref["grip_visible"]]))
    return {
        "target_d": target.tolist(),
        "predicted_d": predicted.tolist(),
        "axis_deg": float(np.degrees(angle)),
        "error_d": errors.tolist(),
        "aperture_error_d": float(gap),
        "loss": float(errors.sum() + gap),
    }


def tracking(m, a, ref):
    ids = np.where(ref["t"] <= a["t"][-1] + m.opt.timestep)[0]
    ticks = (
        np.rint((ref["t"][ids] - a["t"][0]) / m.opt.timestep)
        .astype(int)
        .clip(max=len(a["t"]) - 1)
    )
    offsets, theta = zip(*(witnesses(m, q) for q in a["qpos"][ticks]))
    offsets = np.asarray(offsets)
    visible = ref["finger_confidence"][ids] > 0
    axis = ref["axis"][ids]
    err = np.asarray(theta) - np.arctan2(-axis[:, 1], axis[:, 0])
    good = ref["axis_confidence"][ids] > 0
    both = ref["grip_visible"][ids]
    require(any(both) and any(good), "No visible grip for comparison")
    delta = offsets - ref["grip_offset_d"][ids]
    gap = np.linalg.norm(offsets[:, 0] - offsets[:, 1], axis=1) - ref["aperture_d"][ids]

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    def vector(x):
        return rms(np.linalg.norm(x, axis=-1))

    down = ref["contact"][ids]
    goal = ref["xy"][ids] @ ref["page_to_world"][:2, :2].T + ref["page_to_world"][:2, 3]
    tip = 1000 * (a["tip"][ticks, :2] - goal)
    return {
        "view": "fixed overhead XY",
        "frames": len(ids),
        "visible_frames": visible.sum(0).tolist(),
        "grip_coverage": float(both.mean()),
        "axis_coverage": float(good.mean()),
        "wrist_frames": int(ref["wrist_visible"][ids].sum()),
        "palm_frames": int((ref["palm_px"][ids, 0] != 0).sum()),
        "grip_frames": int(both.sum()),
        "loaded_grip_frames": int((both & down).sum()),
        "axis_frames": int(good.sum()),
        "nib_frames_by_status": np.bincount(
            ref["nib_status"][ids], minlength=4
        ).tolist(),
        "uncertain_frames": int((ref["contact_state"][ids] < 0).sum()),
        "max_frame_interval_s": float(np.diff(ref["t"][ids]).max()),
        "finger_rmse_d": vector(delta[visible]),
        "by_finger_d": [
            vector(d[v]) if v.any() else None
            for d, v in zip(delta.transpose(1, 0, 2), visible.T)
        ],
        "grip_rmse_d": rms(gap[both]),
        "axis_rmse_deg": rms(np.degrees(err[good])),
        "relative_finger_rmse_d": vector(delta[both, :2] - delta[both, :2][0]),
        "relative_grip_rmse_d": rms(gap[both] - gap[both][0]),
        "relative_axis_rmse_deg": rms(np.degrees(err[good] - err[good][0])),
        "tip_rmse_mm": vector(tip[down]),
        "all_tip_rmse_mm": vector(tip),
        "finger_excursion_deg": float(
            np.degrees(np.ptp(a["qpos"][:, 7:19], axis=0)).max()
        ),
    }


def short_end(ref):
    (_, b), (c, _) = spans(ref["contact"])[:2]
    return float(0.35 * ref["t"][b - 1] + 0.65 * ref["t"][c])


def probes(m, q):
    # Independent initial conditions. Nothing is released or reset in the replay.
    d = mj.MjData(m)
    d.qpos[:19] = q[:19]
    d.qpos[19:] = np.r_[
        0.42, 0.18, 0.23, quat(Rotation.from_euler("y", 90, degrees=True))
    ]
    for _ in range(round(0.325 / m.opt.timestep)):
        mj.mj_step1(m, d)
        d.ctrl[:] = np.clip(
            d.qfrc_bias[:19] + 5 * (q[:19] - d.qpos[:19]) - 0.06 * d.qvel[:19],
            *m.actuator_ctrlrange.T,
        )
        mj.mj_step2(m, d)
    z = float(d.body("pen").xpos[2])
    require(
        0.15 < z < 0.153
        and pair_in_data(m, d, "shaft", "desk")
        and not d.warning.number.any(),
        "Drop failed",
    )
    require(contacts(m, d)[1] == 0, "Desk ink")
    test = mj.MjData(m)
    test.qpos[:7] = q[:7]
    test.qpos[19:] = d.qpos[19:]
    for angle, expected in [(0, False), (-0.07, True)]:
        test.qpos[10] = angle
        mj.mj_forward(m, test)
        require(
            pair_in_data(m, test, "index", "middle") == expected, "Finger probe failed"
        )
    require(
        contacts(m, test)[-1] > 0 and contacts(m, test)[1] == 0,
        "Missed non-writing contact",
    )
    return {"release_m": 0.23, "landed_m": z, "shaft_desk": True, "index_middle": True}


def pair_in_data(m, d, a, b):
    return any({c.geom1, c.geom2} == {m.geom(a).id, m.geom(b).id} for c in d.contact)


def short_metrics(m, a, ref, cfg):
    g = cfg["gates"]
    groups = ink_groups(a["t"], a["force"], g)
    (first, last), (next_start, _) = spans(ref["contact"])[:2]
    t0, t1 = ref["t"][[last - 1, next_start]]
    dry = abs(a["t"] - 0.5 * (t0 + t1)) < 0.10 * (t1 - t0)
    drift = np.linalg.norm(a["tip"] - a["virtual"], axis=1)
    k = np.argmin(abs(a["t"] - ref["t"][first]))
    match = projection(m, a["qpos"][k], ref)
    boundaries = [[float(a["t"][s[0]]), float(a["t"][s[-1]])] for s in groups]
    wet = a["force"] >= g["load_n"]
    good = (
        len(groups) == 1
        and np.max(abs(np.array(boundaries[0]) - ref["t"][[first, last - 1]]))
        <= g["boundary_s"]
        and not wet[dry].any()
        and a["tip"][dry, 2].min() > ref["page_to_world"][2, 3] + 0.001
        and not (a["hand_page"].any() or a["other"].any())
        and a["grip"].min() >= g["grip_n"]
        and drift.max() <= g["slip_m"]
        and np.max(abs(a["requested"]) / m.actuator_ctrlrange[:, 1]) < 1
    )
    return {
        "projection": match,
        "tracking": tracking(m, a, ref),
        "passed": bool(good),
        "events_s": boundaries,
        "dry_loaded": int(wet[dry].sum()),
        "peak_drift_mm": float(drift.max() * 1000),
        "peak_force_n": float(a["force"].max()),
        "mean_force_n": float(a["force"][wet].mean()) if wet.any() else 0.0,
        "peak_pad_shift_mm": float(abs(a["pad_slip"]).max() * 1000),
        "grip_min_n": float(a["grip"].min()),
        "effort": float(np.max(abs(a["requested"]) / m.actuator_ctrlrange[:, 1])),
    }


def choose(rows):
    # Prefer low drift on the short task while penalizing projected mismatches.
    return min(
        (i for i, r in enumerate(rows) if r["passed"]),
        key=lambda i: rows[i]["peak_drift_mm"] + 0.12 * rows[i]["projection"]["loss"],
    )


def experiment(folder, m, ref, cfg, simulate):
    rows = []
    for fit in cfg["grips"]:
        a = simulate(m, ref, cfg["control"], fit, short_end(ref))
        np.savez(folder / f"short-{len(rows)}.npz", **a)
        rows.append(short_metrics(m, a, ref, cfg))
    pick = choose(rows)
    with np.load(folder / f"short-{pick}.npz") as f:
        observed = probes(m, f["qpos"][0])
    for key, val in [("dt", cfg["scene"]["dt"] / 2), ("pad_friction", 0.70)]:
        modified = cfg | {"scene": cfg["scene"] | {key: val}}
        model = build(modified)
        a = simulate(model, ref, cfg["control"], cfg["grips"][pick], short_end(ref))
        np.savez(folder / f"short-{len(rows)}.npz", **a)
        rows.append(short_metrics(model, a, ref, modified))
        require(rows[-1]["passed"], f"Sensitivity failure for {key}")
    tip = simulate(
        m, ref, cfg["control"], cfg["grips"][pick], short_end(ref), cues=False
    )
    np.savez(folder / "short-4.npz", **tip)
    rows.append(short_metrics(m, tip, ref, cfg))
    from .evaluate import snapshot

    joint = snapshot(folder / f"short-{pick}.npz")
    return {
        "probes": observed,
        "selected": pick,
        "tests": rows,
        "order": ["grip 0", "grip 1", "half timestep", "pad friction 0.70", "tip only"],
        "ablation": ablation(joint, tip),
    }


def ablation(joint, tip):
    require(
        np.array_equal(joint["qpos"][0], tip["qpos"][0])
        and np.array_equal(joint["goals"], tip["goals"]),
        "Mismatched ablation",
    )

    def change(key, part):
        return float(abs(joint[key][:, part] - tip[key][:, part]).max())

    out = {
        "arm_torque_Nm": change("ctrl", slice(7)),
        "finger_torque_Nm": change("ctrl", slice(7, 19)),
        "finger_target_rad": change("hand_target", slice(None)),
        "finger_motion_rad": change("qpos", slice(7, 19)),
        "arm_motion_rad": change("qpos", slice(7)),
    }
    require(min(out.values()) > 1e-7, "Hand cues have no effect")
    return out


def motion(m, a, g):
    """Excursions measured in the palm frame for complete loaded and dry phases."""
    from .scene import PALM
    from .vision import spans

    d = mj.MjData(m)
    relative = []
    start = np.argmin(abs(a["t"]))
    for q in a["qpos"][start:]:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        p = d.body(PALM)
        relative.append(p.xmat.reshape(3, 3).T @ (q[19:22] - p.xpos))
    xyz = np.array(relative) * 1000
    q = np.degrees(a["qpos"][start:, 7:19])
    down = a["force"][start:] >= g["load_n"]
    phases = []
    for loaded in (True, False):
        for i, j in spans(down == loaded):
            phases.append(
                {
                    "loaded": loaded,
                    "start": float(a["t"][start + i]),
                    "stop": float(a["t"][start + j - 1]),
                    "excursion_deg": np.ptp(q[i:j], axis=0).tolist(),
                    "tip_range_mm": np.ptp(xyz[i:j], axis=0).tolist(),
                    "tip_path_mm": float(
                        np.linalg.norm(np.diff(xyz[i:j], axis=0), axis=1).sum()
                    ),
                }
            )
    return {
        "excursion_deg": np.ptp(q, axis=0).tolist(),
        "tip_range_mm": np.ptp(xyz, axis=0).tolist(),
        "phases": sorted(phases, key=lambda p: p["start"]),
    }


def web_crossing(landmarks, tail, farthest_contact):
    """Intersect the barrel axis with the patch between thumb and index links.

    Each row contains their proximal and distal pivots in the pen frame.
    s runs along both links. u runs from thumb to index. Solve x=y=0.
    """
    a, b, c, d = np.moveaxis(landmarks, 1, 0)
    su = np.tile([0.5, 0.5], (len(a), 1))
    for _ in range(8):
        s, u = su.T[:, :, None]
        v = a + s * (b - a)
        w = c + s * (d - c)
        p = v + u * (w - v)
        jac = np.stack(((1 - u) * (b - a) + u * (d - c), w - v), axis=-1)[:, :2]
        su -= np.linalg.solve(jac, p[:, :2, None])[:, :, 0]
    z = p[:, 2]
    require(
        np.max(abs(p[:, :2])) < 1e-8
        and np.all((su > 0) & (su < 1))
        and np.all((farthest_contact < z) & (z < tail)),
        "Shaft misses thumb-index web",
    )
    return {
        "samples": len(su),
        "along_links_range": [float(su[:, 0].min()), float(su[:, 0].max())],
        "thumb_to_index_range": [float(su[:, 1].min()), float(su[:, 1].max())],
        "height_from_nib_mm": [float(1000 * z.min()), float(1000 * z.max())],
        "min_tail_extension_mm": float(1000 * (tail - z.max())),
        "max_contact_height_mm": float(1000 * max(farthest_contact)),
    }


def web_report(m, a):
    """Check all solution times, including settle, using the actual contacts."""
    d = mj.MjData(m)
    links = [
        m.body(f"right_hand_{name}_rota_link{i}").id
        for name in ("thumb", "index")
        for i in (1, 2)
    ]
    shaft = m.geom("shaft")
    ids = {m.geom(name).id for name in FINGERS.values()}
    tail = shaft.pos[2] + sum(shaft.size[:2])
    # Check convex hulls of the actual hand visuals independently of
    # the faster proxy shapes. Only three named distal surfaces may touch.
    free_surfaces = [
        i
        for i in range(m.ngeom)
        if m.geom_group[i] == 0
        and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
        and m.body(m.geom_bodyid[i]).name.startswith("right_hand_")
        and m.body(m.geom_bodyid[i]).name not in FINGERS
    ]
    require(free_surfaces, "No non-gripping meshes")
    gaps = np.full(len(free_surfaces), 0.1)
    landmarks = []
    last = []
    pen = d.body("pen")
    for q in a["qpos"]:
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        for j, geom in enumerate(free_surfaces):
            gap = mj.mj_geomDistance(m, d, geom, shaft.id, gaps[j], None)
            if gap < gaps[j]:
                require(gap > 0, f"Barrel intersects {m.geom(geom).name}")
                gaps[j] = gap
        R = pen.xmat.reshape(3, 3)
        landmarks.append((d.xpos[links] - pen.xpos) @ R)
        contact = [
            (c.pos - pen.xpos) @ R[:, 2]
            for c in d.contact
            if shaft.id in (c.geom1, c.geom2) and ids.intersection((c.geom1, c.geom2))
        ]
        require(contact, "Missing tripod contact")
        last.append(max(contact))
    opening = web_crossing(np.asarray(landmarks), tail, np.asarray(last))
    opening["non_grip_shaft_gap_mm"] = {
        m.geom(i).name: float(g * 1000) for i, g in zip(free_surfaces, gaps)
    }
    return opening


def report(m, ref, a, cfg):
    return {
        "web": web_report(m, a),
        "tracking": tracking(m, a, ref),
        "selected": motion(m, a, cfg["gates"]),
        "target_excursion_deg": np.degrees(np.ptp(a["hand_target"], axis=0)).tolist(),
        "controlled_local_range_mm": (np.ptp(a["micro"], axis=0) * 1000).tolist(),
        "pen_mass_kg": float(m.body("pen").mass[0]),
        "center_m": m.body("pen").ipos.tolist(),
        "principal_kg_m2": m.body("pen").inertia.tolist(),
    }


def audit_study(folder, m, ref, cfg, actual):
    import json

    from .evaluate import audit_physics, finite, snapshot

    data = json.loads((folder / "study.json").read_text())
    require(
        report(m, ref, actual, cfg) == json.loads((folder / "motion.json").read_text()),
        "Motion report mismatch",
    )
    tests = data["tests"]
    require(
        len(tests) == 5 and choose(tests[:2]) == data["selected"],
        "Bad candidate selection",
    )
    require(data["probes"] == probes(m, actual["qpos"][0]), "Failed physical probes")
    for j, delta in enumerate(
        [{}, {}, {"dt": cfg["scene"]["dt"] / 2}, {"pad_friction": 0.7}, {}]
    ):
        variant = cfg | {"scene": cfg["scene"] | delta}
        model = build(variant) if delta else m
        sample = snapshot(folder / f"short-{j}.npz")
        finite(sample)
        dt = model.opt.timestep
        clock = np.arange(-round(0.25 / dt), round(short_end(ref) / dt) + 1) * dt
        require(np.allclose(sample["t"], clock, atol=1e-9, rtol=0), "Short test clock")
        require(
            short_metrics(model, sample, ref, variant) == tests[j],
            "Invalid short trace",
        )
        if j == data["selected"] or j >= 2:
            require(
                tests[j]["passed"]
                and np.allclose(
                    sample["qpos"][0], actual["qpos"][0], rtol=0, atol=1e-6
                ),
                "Wrong short grip",
            )
        audit_physics(model, sample, variant)
    joint = snapshot(folder / f"short-{data['selected']}.npz")
    require(ablation(joint, sample) == data["ablation"], "Ablation mismatch")
    # Compare only the early gesture. Short and complete planners have
    # different end conditions, which affect the final approach to the lift.
    start = np.searchsorted(joint["t"], 0)
    stop = np.searchsorted(joint["t"], short_end(ref) * 0.6)
    for key in ("hand_target", "qpos"):
        # Commands start at zero. The physical state includes settling.
        window = slice(0, stop - start) if key == "hand_target" else slice(start, stop)
        values = actual[key][window]
        require(
            np.linalg.norm(values - joint[key][window])
            < np.linalg.norm(values - sample[key][window]),
            "Full replay does not follow hand cues",
        )


def mesh_clearance(m, d):
    """Minimum hand visual vertex height and distance to the shaft capsule."""
    z = np.inf
    dist = np.inf
    pen = d.body("pen")
    for i, k in enumerate(m.geom_dataid):
        if k < 0 or m.geom_group[i] == 3 or m.geom_bodyid[i] < m.body(PALM).id:
            continue
        g = d.geom(i)
        start = m.mesh_vertadr[k]
        v = m.mesh_vert[start : start + m.mesh_vertnum[k]]
        p = v @ g.xmat.reshape(3, 3).T + g.xpos - pen.xpos
        z = min(z, p[:, 2].min())
        x = p @ pen.xmat.reshape(3, 3)
        x[:, 2] -= np.clip(x[:, 2], 0.014, 0.134)
        dist = min(dist, np.linalg.norm(x, axis=1).min() - SHAFT_R)
    return float(z), float(dist)
