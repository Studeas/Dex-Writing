"""No private recordings are needed for these geometric and timing checks."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from dex_writing import exposed, inkless
from dex_writing.vision import project, spans


def pen(t):
    """A silent, unlabelled taper with a textured grip on a blank page."""
    frame = np.full((720, 900, 3), 242, np.uint8)
    tip = np.array([200 + int(85 * t), 348 + int(58 * np.sin(4 * t))])
    hull = tip + [[0, 0], [32, -19], [152, -58], [157, -42], [31, 3]]
    cv.fillConvexPoly(frame, hull, (55, 45, 35))
    for k in [40, 48, 56]:
        a = tip + [k, -24 - (k - 40) // 3]
        cv.line(frame, a, a + [5, 23], (180, 145, 110), 3)
    return frame, tip


def test_unlabelled_pen_motion_without_ink(tmp_path, monkeypatch):
    video = tmp_path / "silent.mp4"
    video.touch()
    cfg = {"scene": {"origin_m": [0.42, 0, 0.15], "span_m": 0.038}}
    t = np.linspace(0, 1, 30)
    meta = {"height": 720, "width": 900, "rotation": 0}
    monkeypatch.setattr(inkless, "probe", lambda _: (meta, t))
    monkeypatch.setattr(exposed, "frames", lambda *_: (pen(s)[0] for s in t))
    r = inkless.extract(video, cfg)
    expected = np.array([pen(s)[1] for s in t])
    assert np.linalg.norm(r["pixel"] - expected, axis=1).max() < 4
    assert np.all(r["contact_state"] == -1)
    assert not r["audio_available"]
    assert spans(r["contact"]).tolist() == [[1, len(t) - 1]]
    assert np.allclose(
        [project(h, p) for h, p in zip(r["page_to_pixel"], r["raw"])], r["pixel"]
    )


def test_stationary_pen_and_blank_page_are_rejected(monkeypatch):
    with pytest.raises(ValueError, match="clear dark nib"):
        exposed._seed(np.full((720, 900), 255, np.uint8))
    t = np.arange(12) / 30
    monkeypatch.setattr(exposed, "frames", lambda *_: (pen(0)[0] for _ in t))
    with pytest.raises(ValueError, match="continuous writing"):
        exposed.track(None, None, t)


def test_silent_audio_track(monkeypatch):
    def silent(cmd, **kwargs):
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        return SimpleNamespace(returncode=0, stdout=np.zeros(24000, "<f4").tobytes())

    monkeypatch.setattr(inkless.subprocess, "run", silent)
    assert inkless._scratch("input.mp4", np.arange(30) / 30) is None


def test_gaps_and_impulses_are_not_continuous_contact():
    t = np.arange(40) / 32
    p = np.c_[np.arange(40) * 6, np.zeros(40)]
    quality = np.ones(40)
    scratch = np.zeros(40)
    scratch[[1, 36]] = 14
    scratch[7:14] = 9
    scratch[23:31] = 9
    assert spans(inkless._events(t, p, quality, scratch)).tolist() == [
        [7, 14],
        [23, 31],
    ]
    assert inkless._events(t, p, quality, None).any()
    with pytest.raises(ValueError, match="supported writing"):
        inkless._events(t, np.zeros_like(p), quality, scratch)


def test_exposed_track_requires_flow_agreement(monkeypatch):
    t = np.linspace(0, 1, 12)
    monkeypatch.setattr(exposed, "frames", lambda *_: (pen(s)[0] for s in t))
    monkeypatch.setattr(exposed, "_flow", lambda *_: np.array([-30.0, 52.0]))
    with pytest.raises(ValueError, match="Inconsistent local tip motion"):
        exposed.track(None, None, t)


def test_corner_translation_and_template_bounds():
    rng = np.random.default_rng(126)
    patch = rng.integers(25, 231, (43, 47), dtype=np.uint8)
    frame = np.full((200, 220), 212, np.uint8)
    frame[84:127, 97:144] = patch
    x, y, q = inkless._match(frame, patch, 105, 98, 26, 25)
    assert np.isclose(q, 1)
    assert np.allclose([x, y], [120, 105], atol=0.05)
    assert inkless._rectify(np.full((1080, 1920, 3), 233, np.uint8)) is None
