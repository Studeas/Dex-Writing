"""Studio consumes the measured replay and only reuses an exact camera match."""

import json

import cv2 as cv
import numpy as np
import pytest

from dex_writing import ReplayError, blender, cinema, montage


def test_auto_requires_available_blender(monkeypatch):
    monkeypatch.setattr(cinema, "available", lambda: True)
    assert cinema.select("auto") == "studio"
    assert cinema.select("quick") == "quick"
    monkeypatch.setattr(cinema, "available", lambda: False)
    assert cinema.select("auto") == "quick"
    with pytest.raises(ReplayError, match="Install Blender"):
        cinema.select("studio")
    with pytest.raises(ReplayError, match="Choose"):
        cinema.select("unknown")


def test_explicit_blender_path(monkeypatch, tmp_path):
    binary = tmp_path / "Fake Blender"
    monkeypatch.setenv("BLENDER", str(binary))
    assert not blender.available()
    binary.touch(mode=0o755)
    assert blender.blender() == str(binary)


def studio_run(path):
    path.mkdir(parents=True)
    shots = {
        "time": np.array([0.0]),
        "ink_count": np.array([2]),
        "tip": np.array([[0.43, 0.01, 0.15]]),
    }
    np.savez(path / "shots.npz", **shots)
    np.savez(path / "geometry.npz", v0=[1, 2, 3])
    receipt = {
        "engine": "CYCLES",
        "blender": "5.0.1",
        "frames": [[0, 2, 0.43, 0.01, 0.15]],
    }
    (path / "cycles.json").write_text(json.dumps(receipt))
    for name, dim in (("side", (576, 540)), ("tip", (608, 1080))):
        assert cv.imwrite(
            str(path / f"{name}0000.jpg"), np.full((*dim, 3), 150, np.uint8)
        )
    return shots


@pytest.mark.parametrize(
    "change",
    [
        "geometry.npz",
        "shots.npz",
        "side0000.jpg",
        "tip0000.jpg",
        "cycles.json",
        "verified.json",
    ],
)
def test_tampered_or_missing_cache_never_used(tmp_path, change):
    first = tmp_path / "previous" / "studio"
    current = tmp_path / "now" / "studio"
    shots = studio_run(first)
    studio_run(current)
    cinema.seal(first, shots)
    assert cinema.reuse(current, shots) == first
    (first / change).write_bytes(b"damaged")
    assert cinema.reuse(current, shots) is None
    (first / change).unlink()
    assert cinema.reuse(current, shots) is None


def test_reject_motion_or_contact_disagreement(tmp_path):
    folder = tmp_path / "run" / "studio"
    shots = studio_run(folder)
    for field, value in (("ink_count", [3]), ("tip", [[0.420, 0, 0.150]])):
        with pytest.raises(ReplayError, match="did not match"):
            cinema.seal(folder, shots | {field: np.asarray(value)})
    assert not (folder / "verified.json").exists()


def test_montage_checks_both_camera_views(tmp_path):
    folder = tmp_path / "run" / "studio"
    studio_run(folder)
    side, tip = montage.pictures(folder, 0)
    assert side.shape == (576, 540, 3)
    assert tip.shape == (608, 1080, 3)
    (folder / "tip0000.jpg").unlink()
    with pytest.raises(ReplayError, match="incomplete"):
        montage.pictures(folder, 0)


def test_pressure_timeline_excludes_pre_roll():
    t = np.arange(-500, 2001) / 2000
    a = {"t": t, "force": np.where((t >= 0.25) & (t < 0.75), 0.2, 0)}
    points, values = montage.pressure(a, np.array([0, 0.5, 1.0]))
    assert np.allclose(values, [0, 0.2, 0])
    assert points[0, 1] == points[-1, 1] > points[1, 1]
