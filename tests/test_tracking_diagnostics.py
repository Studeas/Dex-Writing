"""Diagnose missing evidence without retaining a user's recording."""

import json

import numpy as np
import pytest

from dex_writing import ReplayError, evaluate, exposed, inkless, replay, vision


def track(folder, mode="auto", *, landscape=False):
    meta = {"width": 640, "height": 360 if landscape else 480, "rotation": 0}
    t = np.arange(16) / 30
    return replay.extract(
        folder / "private-name.mov",
        mode,
        t,
        evaluate.config(),
        lambda _: None,
        meta,
        folder=folder,
    )


def test_blank_clip_reports_each_method_without_recording_media(tmp_path, monkeypatch):
    def blank(*_):
        return iter([np.full((480, 640, 3), 245, np.uint8)] * 16)

    monkeypatch.setattr(replay, "ink_frames", blank)
    monkeypatch.setattr(exposed, "frames", blank)
    with pytest.raises(ReplayError, match="first frame") as exc:
        track(tmp_path)
    assert "page" in str(exc.value) and "widen" in str(exc.value).lower()
    text = (tmp_path / "tracking.json").read_text()
    report = json.loads(text)
    assert report["message"] == str(exc.value)
    assert "private-name" not in text and str(tmp_path) not in text
    assert [(a["method"], a["status"]) for a in report["attempts"]] == [
        ("cropped_shaft", "skipped"),
        ("ink", "failed"),
        ("visible_tip", "failed"),
    ]
    assert "16:9" in report["attempts"][0]["reason"]
    assert list(tmp_path.iterdir()) == [tmp_path / "tracking.json"]


def test_missing_hand_and_tip_are_explicit_evidence_failures():
    frame = np.full((480, 640, 3), 245, np.uint8)
    with pytest.raises(ValueError, match="No visible hand"):
        vision.edge(frame)
    frame[160:270, 360:510] = (90, 140, 190)
    with pytest.raises(ValueError, match="No initial ink tip"):
        vision.init(frame)


def test_forced_ink_failure_does_not_claim_a_tip_check(tmp_path, monkeypatch):
    frame = np.full((360, 640, 3), 245, np.uint8)
    frame[160:170, 160:420] = (40, 40, 220)
    monkeypatch.setattr(replay, "ink_frames", lambda *_: iter([frame] * 16))
    monkeypatch.setattr(vision, "brush_tip", lambda _: [-1, -1, 0, 0])
    monkeypatch.setattr(vision, "fronts", lambda *_: (np.zeros((16, 2)), np.zeros(16)))
    with pytest.raises(ReplayError, match="new ink") as exc:
        track(tmp_path, "ink", landscape=True)
    assert "first frame" not in str(exc.value)
    report = json.loads((tmp_path / "tracking.json").read_text())
    assert [a["method"] for a in report["attempts"]] == ["ink"]
    assert report["attempts"][0]["check"] == "No confirmed ink contact"


def test_lost_tip_and_unsupported_shaft_have_separate_reasons(tmp_path, monkeypatch):
    def no_collar(*_):
        raise ValueError("No cyan collar")

    def lost(*_):
        raise ValueError("Lost the exposed nib")

    monkeypatch.setattr(inkless, "_cropped", no_collar)
    monkeypatch.setattr(inkless, "visible_tip", lost)
    with pytest.raises(ReplayError, match="Lost track") as exc:
        track(tmp_path, "motion", landscape=True)
    assert "first frame" not in str(exc.value)
    report = json.loads((tmp_path / "tracking.json").read_text())
    assert [a["method"] for a in report["attempts"]] == ["cropped_shaft", "visible_tip"]
    assert all(a["status"] == "failed" for a in report["attempts"])
    assert report["attempts"][0]["reason"] != report["attempts"][1]["reason"]


def test_auto_reuses_valid_shaft_estimate_after_ink_rejection(tmp_path, monkeypatch):
    calls = []

    def shaft(video, meta, t, cfg):
        calls.append("shaft")
        xy = np.column_stack((np.linspace(0, 1, len(t)), np.zeros_like(t)))
        return inkless._reference(
            t,
            cfg,
            xy * 100,
            (t > 0) & (t < t[-1]),
            xy * 100,
            np.zeros_like(xy),
            1,
            np.tile([1, 0], (len(t), 1)),
            np.ones_like(t),
            np.stack((xy, xy + 1), axis=1),
            np.eye(3),
            np.ones_like(t),
            None,
        )

    def no_ink(*_):
        calls.append("ink")
        raise ValueError("No confirmed ink contact")

    monkeypatch.setattr(inkless, "_cropped", shaft)
    monkeypatch.setattr(replay, "_visible_ink", no_ink)
    _, mode = track(tmp_path, landscape=True)
    assert mode == "motion"
    assert calls == ["shaft", "ink"]
    assert not (tmp_path / "tracking.json").exists()


@pytest.mark.parametrize("error", [ValueError, IndexError, KeyError])
def test_unexpected_errors_propagate_without_saving_raw_details(
    tmp_path, monkeypatch, error
):
    def broken(*_):
        raise error("private implementation detail")

    monkeypatch.setattr(replay, "_visible_ink", broken)
    with pytest.raises(error, match="private implementation detail") as exc:
        track(tmp_path)
    assert not isinstance(exc.value, ReplayError)
    assert not (tmp_path / "tracking.json").exists()
