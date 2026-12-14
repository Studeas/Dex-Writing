"""Render the verified MuJoCo rollout as two fixed Blender Cycles views."""

import json
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

from . import ReplayError, film
from .blender import available, blender
from .montage import compose
from .scene import digest


def select(renderer):
    if renderer not in {"auto", "studio", "quick"}:
        raise ReplayError("Choose Blender Studio or Quick preview.")
    if renderer == "auto":
        return "studio" if available() else "quick"
    if renderer == "studio" and not available():
        raise ReplayError("Install Blender or select Quick preview.")
    return renderer


def prepare(folder, model, ref, a, cfg, name):
    """Use measured body poses and contact points, including dry travel."""
    n = int(np.ceil(ref["t"][-1] * 30)) + 1
    s = film.storyboard(model, a, None, cfg, n, ref)
    axis = Rotation.from_quat(a["qpos"][0, 22:], scalar_first=True).as_matrix()[:, 2]
    yaw = np.degrees(np.arctan2(axis[1], axis[0]))
    origin = s["origin"]
    side = film.camera(yaw - 5, 19)
    focus = origin + Rotation.from_euler("z", yaw, degrees=True).apply(
        [0.035, 0.015, 0.067]
    )
    # The hand panel is portrait. Ortho width represents the longer dimension.
    size = max(0.212, 2.4 * abs((a["tip"] - focus) @ side[:2].T * [576 / 540, 1]).max())
    # Fit only the ink and ordinary lifts in the macro shot. Long, high
    # excursions after a stroke may leave this view, as in a real close-up.
    close = film.camera(0, 52)
    wet = a["point"][a["force"] >= cfg["gates"]["load_n"]]
    projected = (wet - origin) @ close[:2].T
    low, high = projected.min(0), projected.max(0)
    scale = max(0.052, 1.36 * np.max((high - low) * [1, 1080 / 608]))
    center = origin + ((low + high) * 0.5 + [0, 0.038 * scale]) @ close[:2]
    s["cam"] = np.array(
        [np.c_[v.T, c + v[2] * 1.8] for v, c in ((side, focus), (close, center))]
    )
    s["width"] = np.array([size, scale])
    s["samples"] = 6
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "shots.npz", **s)
    if name == "Generic hand":
        from .compact_visual import geometry

        geometry(folder / "geometry.npz", model)
    else:
        film.geometry(folder / "geometry.npz", model, cfg)
    return s


def worker(folder, shots, progress):
    n = len(shots["time"])
    exe = blender()
    if not exe:
        raise ReplayError(
            "Blender was not found. Choose Quick preview or install Blender."
        )
    start = time.monotonic()
    args = [
        exe,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(film.WORKER.resolve()),
        "--",
        str(folder.resolve()),
        "app",
    ]
    with (
        (folder / "blender.log").open("w") as log,
        subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as process,
    ):
        try:
            for line in process.stdout:
                log.write(line)
                if line.startswith("Rendered "):
                    done = int(line.split()[1]) + 1
                    message = f"Blender Studio · {done} / {n} frames"
                    if done >= 4 and done < n:
                        remaining = (time.monotonic() - start) * (n - done) / done
                        message += (
                            f" · about {round(remaining / 60)} min left"
                            if remaining > 75
                            else f" · about {round(remaining)} s left"
                        )
                    progress(message)
                    log.flush()
        except BaseException:
            process.terminate()
            raise
        if process.wait():
            raise ReplayError(
                "Blender stopped. See blender.log in the run folder or select Quick preview."
            )
    return verify_frames(folder, shots)


def verify_frames(folder, shots):
    n = len(shots["time"])
    receipt = json.loads((folder / "cycles.json").read_text())
    log = np.asarray(receipt["frames"])
    if not (
        receipt["engine"] == "CYCLES"
        and log.shape == (n, 5)
        and np.array_equal(log[:, 0], np.arange(n))
        and np.array_equal(log[:, 1], shots["ink_count"])
        and np.allclose(log[:, 2:], shots["tip"], rtol=0, atol=1e-6)
    ):
        raise ReplayError(
            "The rendered pen did not match the simulation. Please render again."
        )
    return receipt


def inputs(folder):
    """Visuals depend on the entire recorded pose, ink and camera sequence."""
    return {
        "worker": digest(film.WORKER),
        "geometry": digest(folder / "geometry.npz"),
        "shots": digest(folder / "shots.npz"),
    }


def frame_hashes(folder, n):
    return {
        f"{view}{i:04d}.jpg": digest(folder / f"{view}{i:04d}.jpg")
        for i in range(n)
        for view in ("side", "tip")
    }


def seal(folder, shots):
    receipt = verify_frames(folder, shots)
    record = {
        "inputs": inputs(folder),
        "images": frame_hashes(folder, len(shots["time"])),
        "blender": receipt["blender"],
        "engine": receipt["engine"],
    }
    (folder / "verified.json").write_text(json.dumps(record, indent=2))
    return record


def reuse(folder, shots):
    # Search only local Studio runs. Never reuse a human frame, a final
    # composite, or a folder with an incomplete or changed camera sequence.
    expected = inputs(folder)
    for manifest in sorted(
        folder.parent.parent.glob("*/studio/verified.json"), reverse=True
    ):
        candidate = manifest.parent
        if (
            candidate == folder
            or candidate.is_symlink()
            or candidate.parent.is_symlink()
        ):
            continue
        try:
            record = json.loads(manifest.read_text())
            if record["inputs"] != expected or inputs(candidate) != expected:
                continue
            verify_frames(candidate, shots)
            if record["images"] == frame_hashes(candidate, len(shots["time"])):
                return candidate
        except (OSError, ValueError, KeyError, TypeError, ReplayError):
            continue
    return None


def render_studio(folder, video, meta, ref, model, a, cfg, mode, name, progress):
    progress("Preparing the hand, pen and paper for Blender Studio…")
    work = folder / "studio"
    shots = prepare(work, model, ref, a, cfg, name)
    source = reuse(work, shots)
    if source is None:
        progress("Blender Studio is starting. Rendering can take several minutes.")
        worker(work, shots, progress)
        seal(work, shots)
        source = work
    else:
        progress("Reusing verified Blender views for this motion…")
    progress("Combining the recording, grip and tip close-up…")
    compose(folder, source, video, meta, ref, a, mode, name, shots["time"])
    report = {
        "renderer": "Blender Cycles",
        "frames": len(shots["time"]),
        "source_run": source.parent.name,
        "reused": source != work,
        "render_inputs": inputs(work),
        "video_sha256": digest(folder / "demo.mp4"),
    }
    (folder / "render.json").write_text(json.dumps(report, indent=2))
