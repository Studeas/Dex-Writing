"""Plan in page coordinates. Drive only motor torques in the rollout."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import NIB_R, PALM, quat


def tripod(m, ref, fit):
    """Place the static fit for the three distal meshes in the palm frame."""
    state = np.r_[fit["finger_rad"], fit["center_mm"], fit["rotation_vector"]]
    basis = Rotation.from_rotvec(state[11:]).as_matrix()
    local = (state[8:11] - fit["reach_mm"] * basis[:, 2]) * 0.001
    axis = ref["axis"][ref["axis_confidence"] > 0]
    yaw = np.degrees(np.median(np.arctan2(-axis[:, 1], axis[:, 0])))
    barrel = Rotation.from_euler(
        "ZYZ", [yaw, fit["tilt_deg"], fit["roll_deg"]], degrees=True
    )
    hand = np.r_[state[:8], 1.50, 1.43, 1.58, 1.48]
    return hand, local, barrel.as_matrix() @ basis.T, barrel


def ik(m, d, goal, R, local, steps=10):
    body = d.body(PALM)
    J = np.zeros((6, m.nv))
    home = np.array([0.0, 0.2, 0.0, 1.9, 0.0, 1.65, 0.0])
    q = d.qpos[:7]
    lo, hi = m.jnt_range[:7].T
    for _ in range(steps):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        A = body.xmat.reshape(3, 3)
        pos = body.xpos + A @ local
        err = np.r_[goal - pos, 0.12 * Rotation.from_matrix(R @ A.T).as_rotvec()]
        if np.linalg.norm(err) < 1e-8:
            break
        mj.mj_jac(m, d, J[:3], J[3:], pos, body.id)
        J[3:] *= 0.12
        j = J[:, :7]
        pinv = j.T @ np.linalg.solve(j @ j.T + 1e-7 * np.eye(6), np.eye(6))
        bias = (
            0.01 * (home - q)
            + np.maximum(0.15 + lo - q, 0)
            - np.maximum(0.15 + q - hi, 0)
        )
        dq = pinv @ err + (np.eye(7) - pinv @ j) @ bias * (steps > 10)
        q[:] = np.clip(q + dq / max(1, np.linalg.norm(dq) / 0.3), lo + 0.03, hi - 0.03)
    if np.linalg.norm(err) > 1e-5:
        raise ValueError(f"Unreachable nib pose: {err}, joints: {q}")
    return q.copy()


def initial(m, ref, goal, fit):
    hand, local, R, barrel = tripod(m, ref, fit)
    d = mj.MjData(m)
    d.qpos[:7] = [0.03, -0.41, 0.04, 0.56, -0.1, 1.09, 0.025]
    d.qpos[7:19] = hand
    ik(m, d, goal, R, local, 80)
    d.qpos[19:] = np.r_[goal, quat(barrel)]
    mj.mj_forward(m, d)
    return d, R, local


def trajectory(ref, t, indent):
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    ts, xy, down = ref["t"], ref["xy"], ref["contact"]
    edges = np.flatnonzero(np.diff(np.r_[False, down, False])).reshape(-1, 2)
    transform = ref["page_to_world"]
    path = xy @ transform[:2, :2].T + transform[:2, 3]
    z = transform[2, 3] + NIB_R
    t = np.clip(t, ts[0], ts[-1])
    goal = np.full((len(t), 3), np.nan)
    goal[:, 2] = z - indent
    for a, b in edges:
        mask = (t >= ts[a]) & (t <= ts[b - 1])
        goal[mask, :2] = (
            PchipInterpolator(ts[a:b], path[a:b])(t[mask]) if b > a + 1 else path[a]
        )
    for a, b in zip(np.r_[0, edges[:, 1] - 1], np.r_[edges[:, 0], len(ts) - 1]):
        mask = (t >= ts[a]) & (t <= ts[b])
        duration = ts[b] - ts[a]
        ramp = min(0.08, duration * 0.38)
        tt = t[mask]
        # Hold contact XY during release/approach, preserving measured
        # pen-up travel inside the gap.
        u = (tt - ts[a]) if a else np.full(len(tt), ramp)
        v = (ts[b] - tt) if b < len(ts) - 1 else np.full(len(tt), ramp)
        lift = np.clip(np.minimum(u, v) / ramp, 0, 1)
        goal[mask, 2] += (0.002 + indent) * (0.5 - 0.5 * np.cos(lift * np.pi))
        knots = ts[a : b + 1].copy()
        knots[0] += 0.016 if a else 0
        knots[-1] -= 0.016 if b < len(ts) - 1 else 0
        goal[mask, :2] = PchipInterpolator(knots, path[a : b + 1])(
            np.clip(tt, *knots[[0, -1]])
        )
    if not np.isfinite(goal).all():
        raise ValueError("Uncovered trajectory samples")
    return gaussian_filter1d(goal, 0.0105 / (t[1] - t[0]), axis=0, mode="nearest")


def grip_map(m, d):
    """Linearized rolling constraint at the three material contact points."""
    J = np.zeros((3, m.nv))
    F = []
    G = []
    normals = []
    for name in ("thumb", "index", "middle"):
        g = d.geom(name)
        c = next(
            c for c in d.contact if {g.id, m.geom("shaft").id} == {c.geom1, c.geom2}
        )
        mj.mj_jac(m, d, J, None, c.pos, m.geom_bodyid[g.id])
        F.append(J[:, 7:15].copy())
        x, y, z = c.pos - d.body("pen").xpos
        G.append(np.c_[np.eye(3), [[0, z, -y], [-z, 0, x], [y, -x, 0]]])
        normals.append(c.frame[:3] * (1 if c.geom1 == g.id else -1))
    G, F = np.vstack(G), np.vstack(F)
    # Closest internal preload with zero net wrench on the shaft.
    forces = (np.eye(9) - G @ np.linalg.pinv(G)) @ np.ravel(normals)
    load = np.zeros((19, 3))
    for j in range(3):
        part = slice(3 * j, 3 * j + 3)
        load[7:15, j] = F[part].T @ forces[part]
    # At contact J dq = d_tip + d_angle x radius. Penalize joint travel
    # and rotation while allowing fingertip rolling about the shaft.
    B = np.c_[F, -G[:, 3:]]
    motion = np.linalg.solve(
        B.T @ B + np.diag([0.000003] * 8 + [0.000005] * 3), B.T @ G[:, :3]
    )
    return load, motion


def articulation(ref, t, goals, motion, cues):
    from scipy.ndimage import gaussian_filter1d

    dt = t[1] - t[0]
    # Share the local component of the writing gesture with the fingers.
    # Gross moves stay with the arm. The lift contribution is upward.
    short = gaussian_filter1d(goals, 0.045 / dt, axis=0, mode="nearest")
    center = gaussian_filter1d(goals, 0.18 / dt, axis=0, mode="nearest")
    micro = short - center
    micro[:, :2] *= 0.38
    # Assign longer pen-up transfers to the arm so fingers stay centered.
    travel = np.linalg.norm(short[:, :2] - center[:, :2], axis=1)
    micro[:, :2] /= 1 + (travel[:, None] / 0.0038) ** 2
    micro[:, 2] = 0.23 * (short[:, 2] - goals[0, 2])
    micro *= np.minimum(1, 0.0011 / np.maximum(np.linalg.norm(micro, axis=1), 1e-8))[
        :, None
    ]
    micro *= np.minimum(1, t[:, None] / 0.25)
    # Preserve the same tip plan, priors and grasp in the ablation.
    yaw = tilt = np.zeros_like(t)
    if cues:

        def cue(signal, weight, base=None):
            w = np.interp(t, ref["t"], weight)
            value = np.interp(t, ref["t"], signal)
            norm = gaussian_filter1d(w, 0.11 / dt)
            mean = gaussian_filter1d(value * w, 0.11 / dt) / np.maximum(norm, 0.001)
            return gaussian_filter1d(
                (mean - (mean[0] if base is None else base)) * norm, 0.065 / dt
            ) * np.minimum(1, t / 0.20)

        axis = ref["axis"]
        angle = np.arctan2(-axis[:, 1], axis[:, 0])
        yaw = (
            0.56
            * 0.17
            * np.tanh(
                cue(
                    angle,
                    ref["axis_confidence"],
                    np.median(angle[ref["axis_confidence"] > 0]),
                )
                / 0.17
            )
        )
        weight = ref["finger_confidence"][:, :2].min(1)
        opening = cue(ref["aperture_d"], weight)
        tilt = 0.024 * 0.55 * np.tanh(opening / 0.55)
        along, across = ref["grip_offset_d"][:, :2].mean(1).T
        # Roll the tripod toward the observed change of tip relative
        # to grip. Small increments preserve the web/contact constraints.
        u = np.array([np.cos(np.median(angle)), np.sin(np.median(angle))])
        move = -np.outer(cue(along, weight), u) + np.outer(
            cue(across, weight), [-u[1], u[0]]
        )
        micro[:, :2] += 0.00065 * 0.38 * np.tanh(move / 0.38)
    turn = Rotation.from_euler("ZY", np.c_[yaw, tilt])
    delta = micro @ motion.T
    return delta[:, :8], turn.as_matrix(), micro


def run_physics(m, ref, params, fit, stop=None, cues=True):
    from scipy.interpolate import CubicSpline

    from .scene import contacts, shaft_depth, sliding

    dt = m.opt.timestep
    duration = stop or ref["t"][-1]
    settle = round(0.25 / dt)
    t = np.arange(round(duration / dt) + 1) * dt
    goals = trajectory(ref, t, params["indent"])
    d, R, local = initial(m, ref, goals[0], fit)
    hold = d.qpos[7:19].copy()
    load, motion = grip_map(m, d)
    finger, turn, micro = articulation(ref, t, goals, motion, cues)
    # Shorter rolling travel on the procedural rig's small round pads.
    finger *= params.get("finger_share", 1.0)
    micro *= params.get("finger_share", 1.0)
    hand = np.tile(hold, (len(t), 1))
    hand[:, :8] += finger
    speed = np.gradient(hand, dt, axis=0)
    pad_z = np.zeros(3)
    measured = np.ones(3) * params["preload"]
    normal = 0.0
    # Kinematic planning uses separate scratch data.
    plan = mj.MjData(m)
    plan.qpos[:] = d.qpos
    knots = np.rint(np.linspace(0, len(t) - 1, round(duration / 0.008) + 1)).astype(int)
    qs = np.array(
        [ik(m, plan, goals[i] - turn[i] @ micro[i], turn[i] @ R, local) for i in knots]
    )
    spl = CubicSpline(t[knots], qs, bc_type="clamped")
    q, dq, ddq = [spl(t, k) for k in range(3)]
    logs = []
    body = d.body(PALM)
    pen = d.body("pen")
    # The monitor uses the achieved start transform, independent of IK residual.
    measured_local = body.xmat.reshape(3, 3).T @ (pen.xpos - body.xpos)
    J = np.zeros((6, m.nv))
    mass = np.empty((m.nv, m.nv))
    omega = params["omega"]
    for i in range(-settle, len(t)):
        k = max(i, 0)
        mj.mj_step1(m, d)
        tip = pen.xpos
        virtual = body.xpos + body.xmat.reshape(3, 3) @ local
        mj.mj_jac(m, d, J[:3], J[3:], virtual, body.id)
        mj.mj_fullM(m, d, mass)
        # Inverse dynamics with measured tip correction and lower normal
        # stiffness. The load at the page deflects the servo.
        j = J[:, :7]
        pinv = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), np.eye(6))
        err = q[k] - d.qpos[:7]
        rel = virtual - tip
        correction = rel + turn[k] @ micro[k]
        correction[2] -= 0.06 * (goals[k, 2] - tip[2])
        if goals[k, 2] < ref["page_to_world"][2, 3] + NIB_R:
            correction[2] += np.clip((normal - 0.28) * 0.000016, -0.00001, 0.00001)
        acc = omega**2 * (err + pinv[:, :3] @ correction) - 2 * omega * d.qvel[:7]
        if i >= 0:
            acc += ddq[k] + 2 * omega * dq[k]
        depth = shaft_depth(d)
        speed_slip = sliding(m, d)
        if i == -settle:
            pad_z = depth.copy()
        slip = depth - pad_z
        squeeze = (
            params["preload"]
            + 0.08 * (params["preload"] - measured)
            + np.minimum(0.12, 180 * abs(slip))
        )
        torque = (
            d.qfrc_bias[:19]
            - d.qfrc_passive[:19]
            + mass[:19, :7] @ acc
            + load @ squeeze
        )
        torque[7:] += 25 * (hand[k] - d.qpos[7:19]) + 0.22 * (speed[k] - d.qvel[7:19])
        d.ctrl[:] = np.clip(torque, *m.actuator_ctrlrange.T)
        state = (
            d.time - settle * dt,
            d.qpos.copy(),
            d.qvel.copy(),
            d.ctrl.copy(),
            tip.copy(),
            body.xpos + body.xmat.reshape(3, 3) @ measured_local,
        )
        mj.mj_step2(m, d)
        obs = contacts(m, d)
        normal += dt / 0.008 * (obs[1] - normal)
        measured += dt / 0.012 * (obs[2] - measured)
        logs.append(
            (
                *state,
                *obs,
                slip,
                min((c.dist for c in d.contact), default=0.0),
                torque,
                speed_slip,
                d.sensordata.copy(),
                body.xmat.reshape(3, 3) @ d.sensordata[:3],
            )
        )
    if np.any(d.warning.number):
        raise RuntimeError(f"MuJoCo warnings: {d.warning.number}")
    keys = [
        "t",
        "qpos",
        "qvel",
        "ctrl",
        "tip",
        "virtual",
        "point",
        "force",
        "grip",
        "normals",
        "hand_page",
        "other",
        "pad_slip",
        "depth",
        "requested",
        "sliding",
        "wrist",
        "wrist_world",
    ]
    return dict(
        zip(keys, map(np.array, zip(*logs))),
        goals=goals,
        local=measured_local,
        hand_target=hand,
        micro=micro,
    )


def screen(m, ref, cfg):
    """Check the static shortlist against nearby static reach and roll choices."""
    from .study import mesh_clearance, projection

    rows = []
    for j, fit in enumerate(cfg["grips"]):
        for reach, tilt, roll in [
            (56, 32, 90),
            (34, 42, 196),
            (36, 41, 212),
            (fit["reach_mm"], fit["tilt_deg"], fit["roll_deg"]),
            (42, 45, 215),
        ]:
            params = fit | {"reach_mm": reach, "tilt_deg": tilt, "roll_deg": roll}
            row = {"family": j, "pose": params}
            rows.append(row)
            try:
                d, _, _ = initial(
                    m, ref, ref["page_to_world"][:3, 3] + [0, 0, NIB_R], params
                )
            except ValueError:
                row["reason"] = "IK failed"
                continue
            row["pairs"] = [
                [m.geom(c.geom1).name, m.geom(c.geom2).name] for c in d.contact
            ]
            row["projection"] = projection(m, d.qpos, ref)
            height, gap = mesh_clearance(m, d)
            row.update(height_from_nib_m=height, shaft_gap_m=gap)
            row["reason"] = "short test" if params == fit else "static comparison only"
            if (
                height < 0.002
                or gap < -0.0001
                or any(
                    not (
                        ("shaft" in pair and set(pair) & {"index", "thumb", "middle"})
                        or set(pair) == {"page", "nib"}
                    )
                    for pair in row["pairs"]
                )
            ):
                row["reason"] = "insufficient clearance"
                if params == fit:
                    raise ValueError("Invalid shortlist posture")
    return rows
