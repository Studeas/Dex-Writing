"""Exercise input checks and the built-in free pen model."""

import json

import numpy as np
import pytest

from dex_writing import ReplayError, evaluate, replay


def reference(cfg):
    t = np.arange(49) / 30
    down = (t > 0.15) & (t < 1.45)
    x = np.clip((t - t[down][0]) / np.ptp(t[down]), 0, 1)
    x = 0.5 - 0.5 * np.cos(np.pi * x)
    world = np.diag([cfg["scene"]["span_m"]] * 3 + [1.0])
    world[:3, 3] = cfg["scene"]["origin_m"]
    return {
        "xy": np.column_stack((x - 0.5, 0.1 * np.sin(2 * np.pi * x))),
        "t": t,
        "contact": down,
        "page_to_world": world,
        "axis": np.tile([0.8, -0.6], (len(t), 1)),
        "axis_confidence": np.ones_like(t),
        "finger_confidence": np.zeros((len(t), 3)),
        "grip_offset_d": np.zeros((len(t), 3, 2)),
        "aperture_d": np.zeros_like(t),
    }


def test_clean_checkout_replays_loaded_stroke(tmp_path, monkeypatch):
    cfg = evaluate.config()
    monkeypatch.chdir(tmp_path)
    cfg["scene"]["asset_root"] = "missing"
    ref = reference(cfg)
    replay.check_motion(ref, ref["t"], cfg)
    model, actual, name, score = replay.simulate(
        tmp_path, ref, "motion", cfg, lambda _: None
    )
    assert name == "Generic hand"
    assert model.neq == 0 and model.nu == 19
    assert score["passed"] and score["trace"]["actual"] == 1
    assert score["source"]["passed"] is None
    assert score["deposited"]["passed"] is None
    assert actual["force"].max() > 0.01
    assert json.loads((tmp_path / "metrics.json").read_text())["mode"] == "motion"
    actual["force"][100] += 1
    with pytest.raises(ValueError, match="Physics mismatch"):
        evaluate.audit_physics(model, actual, cfg)


@pytest.mark.parametrize("defect", ["blank", "invalid", "missing", "scale"])
def test_reject_unusable_motion(defect):
    cfg = evaluate.config()
    ref = reference(cfg)
    if defect == "blank":
        ref["contact"][:] = False
    elif defect == "invalid":
        ref["xy"][21, 0] = np.nan
    elif defect == "missing":
        ref["axis_confidence"][:] = 0
    else:
        ref["page_to_world"][0, 0] *= 2
    with pytest.raises(ValueError):
        replay.check_motion(ref, ref["t"], cfg)


def test_guidance_on_unreadable_clip(tmp_path):
    clip = tmp_path / "empty.mov"
    clip.write_bytes(b"not a movie")
    with pytest.raises(ReplayError, match="MP4"):
        replay.inspect_clip(clip)
