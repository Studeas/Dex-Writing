"""One local replay, or independent verification of a saved run."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from . import evaluate, scene, vision


def recording(explicit=None):
    if explicit:
        return Path(explicit).resolve(strict=True)
    candidates = [Path("human_videos/书写.MOV"), Path("human-writing.MOV")]
    candidates.extend(
        p
        for p in sorted(Path("human_videos").glob("*"))
        if p.suffix.lower() in {".mov", ".mp4", ".m4v", ".avi", ".mkv"}
    )
    unique = {}
    for p in dict.fromkeys(candidates):
        if p.is_file():
            unique.setdefault(scene.digest(p), p)
    if len(unique) != 1:
        raise ValueError(
            f"Choose a local recording with --video PATH. Candidates: {list(unique.values())}"
        )
    return next(iter(unique.values()))


def fresh():
    root = Path("runs")
    root.mkdir(exist_ok=True)
    n = max([int(p.name) for p in root.iterdir() if p.name.isdigit()], default=0)
    while True:
        n += 1
        folder = root / f"{n:03}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def correction(result, cfg, params):
    p = result["physics"]
    if result["source"]["passed"] is False:
        return None
    if p["grip_loss_s"]:
        return "Increase preload after grip loss", dict(
            params, preload=params["preload"] * 1.2
        )
    if p["peak_slip_mm"] > cfg["gates"]["slip_m"] * 1000:
        return "Reduce indentation to limit drift under page load", dict(
            params, indent=params["indent"] * 0.9
        )
    if not result["trace"]["matched"]:
        return "Increase indentation to sustain contact", dict(
            params, indent=params["indent"] * 1.08
        )
    return "Increase bandwidth for tracking error", dict(
        params, omega=params["omega"] * 1.1
    )


def rank(result):
    trace = result["trace"]
    error = trace["rmse_mm"]
    return (
        result["passed"],
        result["physics"]["passed"],
        trace["matched"],
        -abs(trace["actual"] - trace["reference"]),
        -error if error is not None else -np.inf,
    )


def summary(result):
    p = result["physics"]
    s = result["trace"]
    print(
        "PASS" if result["passed"] else "FAIL",
        f"free pen, {s['actual']}/{s['reference']} strokes, RMSE {s['rmse_mm']} mm,",
        f"P95 {s['p95_mm']} mm, max drift {p['peak_slip_mm']:.4f} mm",
        flush=True,
    )


def demo(video):
    from . import film, hand, study
    from .control import run_physics, screen
    from .render import render

    folder = fresh()
    print(folder.resolve(), flush=True)
    print(f"uv run --locked python -m dex_writing verify {folder}", flush=True)
    cfg = evaluate.config()
    cv.setRNGSeed(0)
    print("Registering paper and tracking nib, grip and ink", flush=True)
    source_hash = scene.digest(video)
    ref = vision.extract(video, cfg)
    np.savez(folder / "reference.npz", **ref)
    meta, t = vision.probe(video)
    evaluate.audit_reference(ref, t, cfg)
    np.savez(folder / "coordination.npz", **hand.coordination(ref))
    print("Repeating perception without printed texture", flush=True)
    cv.setRNGSeed(0)
    test = vision.recover(
        [vision.suppress(f) for f in vision.frames(video, meta)], t, cfg
    )
    np.savez(folder / "suppressed.npz", **test)
    evaluate.audit_reference(test, t, cfg)
    stress = evaluate.suppression_report(ref, test, cfg)
    write(folder / "suppression.json", stress)
    evaluate.require(
        stress["passed"] and evaluate.source_score(ref, cfg["gates"])["passed"],
        "Perception failed",
    )
    run = {
        "inputs": evaluate.provenance(video, cfg),
        "reference_sha256": scene.digest(folder / "reference.npz"),
        "trials": [],
        "assumptions": [
            f"Assumed {cfg['scene']['span_m'] * 1000:g} mm span. Travel XY projected onto the page.",
            "Two mm lifts and absolute pen inclination are assumed.",
            "Video silhouettes only. Depth, hidden joints and human loads are unknown.",
            "Cropped boundaries limit calibration. Unknown dry travel uses an interpolated command.",
            "Wrist force is the simulated joint_eef support along world +Z, including weight and inertia.",
            "Free tripod initialized on the original distal mesh hulls, with middle-side support.",
        ],
    }
    write(folder / "run.json", run)
    evaluate.require(
        source_hash == run["inputs"]["video_sha256"], "Video changed during extraction"
    )
    model = scene.build(cfg)
    print("Testing mesh fits, sensitivity and tip-only ablation", flush=True)
    screen_rows = screen(model, ref, cfg)
    evidence = study.experiment(folder, model, ref, cfg, run_physics)
    write(folder / "study.json", dict(**evidence, static=screen_rows))
    fit = cfg["grips"][evidence["selected"]]
    reason, params = (
        "Baseline with short-tested free grip " + str(evidence["selected"]),
        cfg["control"],
    )
    best = None
    for i in range(4):
        print(f"Trial {i} - {reason}", flush=True)
        path = folder / f"trial-{i}"
        path.mkdir()
        a = run_physics(model, ref, params, fit)
        np.savez(path / "actual.npz", **a)
        result = evaluate.score(model, ref, a, cfg)
        write(path / "metrics.json", result)
        summary(result)
        run["trials"].append(
            {
                "reason": reason,
                "params": params,
                "passed": result["passed"],
                "files": {
                    name: scene.digest(path / name)
                    for name in ("actual.npz", "metrics.json")
                },
            }
        )
        if best is None or rank(result) > rank(best):
            run["selected"] = i
            best = result
            for name in ("actual.npz", "metrics.json"):
                shutil.copyfile(path / name, folder / name)
        write(folder / "run.json", run)
        if result["passed"] or not (change := correction(result, cfg, params)):
            break
        reason, params = change
    print("Rendering selected trial", run["selected"], flush=True)
    a = evaluate.snapshot(folder / "actual.npz")
    write(folder / "motion.json", study.report(model, ref, a, cfg))
    render(folder, video, model, ref, a, best, cfg)
    count = round(float(run["inputs"]["stream"]["duration"]) * 30)
    np.savetxt(
        folder / "wrist.csv",
        evaluate.wrist_record(a),
        delimiter=",",
        header=evaluate.WRIST_HEADER,
        comments="",
    )
    film.render_film(folder, model, ref, a, cfg, count, video)
    print("Auditing the recorded motors, ink and films", flush=True)
    run["files"] = {name: scene.digest(folder / name) for name in evaluate.FILES}
    write(folder / "run.json", run)
    return evaluate.verify(folder)


def main():
    parser = argparse.ArgumentParser(prog="dex-writing")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("demo")
    replay.add_argument(
        "--headless", action="store_true", help="Render off screen (default)"
    )
    replay.add_argument("--video", type=Path)
    commands.add_parser("verify").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        result = evaluate.verify(args.folder)
    else:
        result = demo(recording(args.video))
    summary(result)
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
