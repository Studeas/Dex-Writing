"""One recording in, one independently checked local MuJoCo replay out."""

import json
import shutil
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from . import ReplayError, compact, control, evaluate, scene, vision

# Identify the recording by content only for the explicitly requested artwork.
# Ordinary tracking never depends on a filename, a digest or a known word.
FEEL_GOOD_SHA256 = "179de400efb83509f0ad7345f149d735a0ccc73de33a55189146e1701c0b7d53"


def inspect_clip(video):
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise ReplayError("Install FFmpeg with ffprobe, then restart Dex Writing.")
    try:
        meta, t = vision.probe(video)
        seconds = max(t[-1], float(meta.get("duration", 0)))
    except (ValueError, IndexError, KeyError, subprocess.SubprocessError) as exc:
        raise ReplayError(
            "Couldn't read the clip. Try exporting it as an MP4."
        ) from exc
    if not (0.5 <= seconds <= 30.05 and 6 <= len(t) <= 60.1 * seconds + 1):
        raise ReplayError("Choose a 0.5–30 second clip at up to 60 frames per second.")
    if meta["width"] * meta["height"] > 1920 * 1080:
        raise ReplayError("Please export the video at 1080p or smaller.")
    return meta, t


def check_motion(ref, t, cfg):
    evaluate.finite(ref)
    down = ref["contact"]
    evaluate.require(np.array_equal(t, ref["t"]), "Source clock changed")
    evaluate.require(
        down.dtype == bool
        and down.shape == t.shape
        and not (down[0] or down[-1])
        and down.sum() >= 3,
        "No plausible pen contact",
    )
    evaluate.require(ref["xy"].shape == (len(t), 2), "Missing positions")
    span = np.ptp(ref["xy"][down], axis=0).max()
    evaluate.require(np.isclose(span, 1, atol=0.02), "Unexpected writing span")
    world = np.diag([cfg["scene"]["span_m"]] * 3 + [1.0])
    world[:3, 3] = cfg["scene"]["origin_m"]
    evaluate.require(np.allclose(ref["page_to_world"], world), "Page frame changed")
    evaluate.require(np.any(ref["axis_confidence"] > 0), "No clear shaft")


def ink_frames(video, meta, t):
    # Bound the working set for long or high-frame-rate recordings.
    ratio = min(1.0, (850_000_000 / (meta["width"] * meta["height"] * len(t))) ** 0.5)
    for frame in vision.frames(video, meta):
        if ratio < 1:
            frame = cv.resize(
                frame, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA
            )
        yield frame


def _visible_ink(video, meta, t, cfg):
    frames = list(ink_frames(video, meta, t))
    ref = vision.recover(frames, t, cfg)
    h, w = frames[0].shape[:2]
    del frames
    evaluate.audit_reference(ref, t, cfg)
    evaluate.require(
        evaluate.source_score(ref, cfg["gates"])["passed"], "Weak ink evidence"
    )
    shape = [meta["width"], meta["height"]]
    if meta["rotation"] % 180:
        shape.reverse()
    ref["display_scale"] = np.asarray(shape) / [w, h]
    return ref


def _guidance(reason):
    """Only known evidence failures belong in the terminal or saved diagnostics."""
    match reason:
        case "Start with a clear dark nib pointing left on pale paper":
            return (
                "Couldn't find a dark pen tip in the first frame.",
                (
                    "Widen the shot to include the whole page. Start with the dark tip "
                    "pointing left on light paper."
                ),
            )
        case "Low contrast at the tip":
            return "The tip blends into the page.", "Use a dark tip on pale paper."
        case (
            "Lost the exposed nib"
            | "Pen left the search window"
            | "Unresolved exit"
            | "Unresolved gap"
        ):
            return (
                "Lost track of the tip.",
                "Keep the tip in frame throughout each stroke.",
            )
        case "Inconsistent local tip motion":
            return (
                "The tip moved inconsistently between frames.",
                "Steady the camera and write more slowly.",
            )
        case (
            "No supported writing motion"
            | "Insufficient movement"
            | "Insufficient continuous writing motion"
            | "No clear tip motion"
            | "Insufficient pen motion"
            | "No plausible pen contact"
        ):
            return (
                "Couldn't confirm continuous writing motion.",
                "Record a complete stroke at a steady pace.",
            )
        case (
            "No cyan collar"
            | "Barrel landmark not supported"
            | "Insufficient sustained button and refill observations"
        ):
            return (
                "Couldn't track the cropped pen's markings.",
                "Keep the tip in view instead.",
            )
        case (
            "Insufficient stable page features"
            | "Page pan conflicts with boundary"
            | "Unsupported registration"
            | "Singular registration"
            | "Notebook corner lost"
            | "Notebook corner not visible"
        ):
            return (
                "Couldn't align the page across frames.",
                "Keep the camera still and a page corner visible.",
            )
        case (
            "No sustained interaction with a shaft"
            | "Insufficient hand evidence"
            | "No clear shaft"
            | "No visible hand"
        ):
            return (
                "Couldn't track the grip.",
                "Keep your fingers and the pen shaft visible.",
            )
        case "Incomplete contact evidence":
            return (
                "Couldn't verify the start and end of the strokes.",
                "Pause with the pen raised before and after writing.",
            )
        case (
            "No confirmed ink contact"
            | "No revealed ink"
            | "Weak ink evidence"
            | "Empty ink evidence"
            | "No growth"
        ):
            return (
                "Couldn't confirm new ink.",
                "Use dark ink and uncover the finished writing before the clip ends.",
            )
        case "No initial ink tip" | "Unknown loaded nib":
            return (
                "Couldn't locate the tip while writing.",
                "Show the pen tip and the writing area together.",
            )
        case (
            "Bad frame count"
            | "Missing source frames"
            | "Failed video decode"
            | "Decode and timestamp counts differ"
            | "Incomplete video"
            | "Expected quarter turns"
            | "Unsupported page view"
        ):
            return (
                "Couldn't read the full view.",
                "Export a steady, upright MP4 at standard dimensions.",
            )
    return None


def extract(video, mode, t, cfg, progress, meta, *, folder=None):
    from . import inkless

    if mode not in ("auto", "ink", "motion"):
        raise ReplayError("Choose Auto, Ink or Motion.")
    cv.setRNGSeed(0)
    attempts = []

    def attempt(method, tracker):
        try:
            ref = tracker(video, meta, t, cfg)
            if method != "ink":
                check_motion(ref, t, cfg)
            return ref
        except ValueError as exc:
            check = str(exc)
            guidance = _guidance(check)
            if guidance is None:
                raise
            reason, tip = guidance
            attempts.append(
                {
                    "method": method,
                    "status": "failed",
                    "check": check,
                    "reason": reason,
                    "suggestion": tip,
                }
            )

    # Preserve a valid cropped-pen estimate in case ink verification fails.
    # No need to decode and match the entire shaft twice.
    cropped = None
    if mode != "ink":
        if inkless.cropped_view(meta):
            progress("Checking the visible pen shaft…")
            cropped = attempt("cropped_shaft", inkless._cropped)
            if cropped is not None:
                below = cropped["pixel"][cropped["contact"], 1] >= meta["height"]
                if mode == "motion" or below.mean() > 0.8:
                    return cropped, "motion"
        else:
            attempts.append(
                {
                    "method": "cropped_shaft",
                    "status": "skipped",
                    "reason": "The cropped pen model requires a 16:9 landscape view.",
                }
            )

    if mode != "motion":
        progress("Looking for new ink on the page…")
        ref = attempt("ink", _visible_ink)
        if ref is not None:
            return ref, "ink"
        if cropped is not None:
            return cropped, "motion"

    if mode != "ink":
        progress("Estimating the path from pen motion…")
        ref = attempt("visible_tip", inkless.visible_tip)
        if ref is not None:
            return ref, "motion"

    last = attempts[-1]
    reasons = dict.fromkeys(
        a["reason"] for a in attempts if a["method"] != "cropped_shaft"
    )
    message = " ".join([*reasons, last["suggestion"]])
    if folder is not None:
        report = {
            "mode": mode,
            "frames": len(t),
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "rotation": int(meta["rotation"]),
            "attempts": attempts,
            "message": message,
        }
        (folder / "tracking.json").write_text(json.dumps(report, indent=2) + "\n")
    raise ReplayError(message)


def rig(ref, cfg):
    local = Path("assets") / scene.URDF
    sibling = Path(cfg["scene"]["asset_root"]) / scene.URDF
    if local.is_file() or sibling.is_file():
        try:
            return scene.build(cfg), cfg["grips"][0], cfg["control"], "xArm7 + XHand"
        except FileNotFoundError:
            pass  # An incomplete local asset pack can still use the teaching rig.
    axis = ref["axis"][ref["axis_confidence"] > 0]
    yaw = np.degrees(np.median(np.arctan2(-axis[:, 1], axis[:, 0])))
    basic = cfg | {"scene": cfg["scene"] | {"rig_yaw": float(yaw)}}
    return scene.build(basic), compact.FIT, compact.CONTROL, "Generic hand"


def simulate(folder, ref, mode, cfg, progress):
    from .__main__ import correction

    model, fit, params, rig_name = rig(ref, cfg)
    progress(f"Simulating {rig_name} in MuJoCo…")
    trials = []
    for i in range(3):
        if i:
            progress("Refining the grip and checking contact…")
        try:
            a = control.run_physics(model, ref, params, fit)
        except (ValueError, StopIteration, RuntimeError) as exc:
            raise ReplayError(
                "This pose was out of reach. Try a clear, steady view from above."
            ) from exc
        score = evaluate.score(model, ref, a, cfg, motion_only=mode == "motion")
        trials.append({"control": params, "result": score})
        data = dict(rig=rig_name, mode=mode, trials=trials, **score)
        if "design" in ref:
            data["target"] = ref["design"].item()
        (folder / "metrics.json").write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )
        if score["passed"]:
            np.savez(folder / "actual.npz", **a)
            progress("Verifying the pen and paper contacts…")
            evaluate.audit_physics(model, evaluate.snapshot(folder / "actual.npz"), cfg)
            return model, a, rig_name, score
        proposed = correction(score, cfg, params)
        if proposed is None:
            break
        _, params = proposed
    raise ReplayError(
        "The simulated pen couldn't follow this path reliably. Try a slower, steadier take."
    )


def replay(
    video: Path,
    folder: Path,
    mode="auto",
    progress=print,
    renderer="auto",
    *,
    lettering=False,
):
    from . import cinema
    from .preview import preview

    if lettering and (mode == "ink" or scene.digest(video) != FEEL_GOOD_SHA256):
        raise ReplayError(
            "Use --lettering only with examples/feel-good.mov in auto or motion mode."
        )
    renderer = cinema.select(renderer)

    folder.mkdir(parents=True, exist_ok=True)
    cfg = evaluate.config()
    progress("Reading your recording…")
    meta, t = inspect_clip(video)
    ref, mode = extract(video, mode, t, cfg, progress, meta, folder=folder)
    np.savez(folder / "reference.npz", **ref)
    target = ref
    if lettering:
        from .lettering import for_display, restyle

        if mode != "motion" or "shaft_px" not in ref:
            raise ReplayError(
                "Could not recover the timing for the Feel Good lettering."
            )
        progress("Applying the edited Feel Good curves to the detected strokes…")
        target = restyle(ref)
        np.savez(folder / "target.npz", **target)
        ref = for_display(ref, target)
    model, a, name, score = simulate(folder, target, mode, cfg, progress)
    try:
        if renderer == "studio":
            cinema.render_studio(
                folder, video, meta, ref, model, a, cfg, mode, name, progress
            )
        else:
            progress("Rendering a MuJoCo Quick preview…")
            preview(folder / "demo.mp4", video, meta, ref, model, a, cfg, mode, name)
    except BrokenPipeError as exc:
        raise ReplayError("Export failed. Check that FFmpeg includes libx264.") from exc
    n = score["trace"]["actual"]
    unit = "stroke" if n == 1 else "strokes"
    source = "Estimated from motion" if mode == "motion" else "Tracked from visible ink"
    if lettering:
        source = "Edited Feel Good lettering"
    return {
        "video": "demo.mp4",
        "renderer": renderer,
        "message": f"{source} · {name} · {n} simulated {unit}",
        "simulated": True,
    }
