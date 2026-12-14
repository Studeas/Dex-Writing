"""Exercise the same extraction path as demo, with no lattice or grid settings."""

from pathlib import Path

import numpy as np
import pytest

from dex_writing import evaluate, replay, vision
from dex_writing.render import source_indices
from dex_writing.study import ablation


@pytest.mark.parametrize(
    "filename, mode, frames, strokes",
    [
        ("shuxie.mov", "ink", 332, 9),
        ("feel-good.mov", "motion", 388, 13),
    ],
)
def test_video_alone_without_lattice(filename, mode, frames, strokes, monkeypatch):
    def prohibited(*args, **kwargs):
        raise AssertionError("Grid used in primary extraction")

    monkeypatch.setattr(vision, "dots", prohibited)
    monkeypatch.setattr(vision, "register", prohibited)
    full = evaluate.config()
    cfg = {
        "scene": {k: full["scene"][k] for k in ("span_m", "origin_m")},
        "gates": full["gates"],
    }
    video = Path("examples") / filename
    meta, t = replay.inspect_clip(video)
    assert len(t) == frames
    ref, selected = replay.extract(video, "auto", t, cfg, lambda _: None, meta)
    assert selected == mode
    assert len(vision.spans(ref["contact"])) == strokes
    np.testing.assert_array_equal(ref["t"], t)
    indices = source_indices(t, round(float(meta["duration"]) * 30))
    np.testing.assert_array_equal(indices, np.arange(frames))

    if mode == "motion":
        # Only the shaft is visible. Scratch audio helps infer the pen lifts.
        assert ref["audio_available"]
        assert np.all(ref["contact_state"] == -1)
        assert (ref["pixel"][ref["contact"], 1] >= meta["height"]).mean() > 0.8
        return

    evaluate.audit_reference(ref, t, cfg)
    assert evaluate.source_score(ref, cfg["gates"])["passed"]
    for key in ("stroke", "grip_visible", "page_to_pixel", "reg_support"):
        with pytest.raises(ValueError):
            evaluate.audit_reference(ref | {key: np.zeros_like(ref[key])}, t, cfg)


def test_source_clock_uses_nearest_pts():
    times = np.array([0.0, 0.042, 0.083, 0.125, 0.167, 0.209])
    ids = source_indices(times, 7)
    expected = abs(times[:, None] - np.arange(7) / 30).argmin(0)
    np.testing.assert_array_equal(ids, expected)


def test_pattern_suppression_preserves_ink_and_boundary():
    paper = np.full((100, 100, 3), 230, np.uint8)
    paper[25:27, 25:27] = 181
    paper[50:53, 30:80] = 40
    clean = vision.suppress(paper)
    assert clean[25, 25, 0] == 230
    np.testing.assert_array_equal(clean[50:53], paper[50:53])
    paper[:30] = (125, 171, 85)
    paper[15:17] = 232
    paper[65:70, 20:60] = (60, 54, 205)
    clean = vision.suppress(paper)
    np.testing.assert_array_equal(clean[15], clean[12])
    np.testing.assert_array_equal(clean[28:], paper[28:])


def test_identical_cues_or_changed_tip_target_fail_ablation():
    a = {k: np.zeros((3, 19)) for k in ("ctrl", "qpos", "hand_target", "goals")}
    with pytest.raises(ValueError, match="no effect"):
        ablation(a, a)
    with pytest.raises(ValueError, match="Mismatched"):
        ablation(a, a | {"goals": a["goals"] + 0.01})


@pytest.mark.parametrize("count", [184, 422])
def test_fractional_second_mp4_clock(count, tmp_path):
    import subprocess

    from dex_writing.film import inspect_video
    from dex_writing.render import MP4_CLOCK

    movie = tmp_path / "timing.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=64x64:rate=30",
            "-frames:v",
            str(count),
            "-an",
            "-c:v",
            "libx264",
            *MP4_CLOCK,
            str(movie),
        ],
        check=True,
    )
    inspect_video(movie, count, (64, 64))
