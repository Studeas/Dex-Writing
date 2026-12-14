import numpy as np
import pytest

from dex_writing.__main__ import recording
from dex_writing.vision import difference_mask, project, register, upright


def test_rotation_applied_once():
    frame = np.array([[1, 2, 3], [4, 5, 6]])
    assert upright(frame, -90).tolist() == [[4, 1], [5, 2], [6, 3]]
    assert np.array_equal(upright(upright(frame, -90), 90), frame)
    assert np.array_equal(upright(frame, 0), frame)
    with pytest.raises(ValueError):
        upright(frame, 45)


def test_lattice_follows_multiple_cells_under_partial_occlusion():
    rng = np.random.default_rng(42)
    grid = np.mgrid[-7:8, -6:7].reshape(2, -1).T
    H = None
    for i in range(24):
        truth = np.array(
            [[42.0, 0.4, 430 + 5 * i], [0.5, -36.0, 500 - 3 * i], [0.0001, 0, 1]]
        )
        pixels = project(truth, grid)
        good = rng.random(len(grid)) > 0.25
        detections = np.vstack(
            [
                pixels[good] + rng.normal(0, 0.3, pixels[good].shape),
                rng.uniform(100, 800, (30, 2)),
            ]
        )
        H, e, _ = register(detections, H, [42, 36])
        assert e < 0.02
        assert np.linalg.norm(H[:2, 2] - truth[:2, 2]) < 0.3
        assert np.allclose(project(np.linalg.inv(H), project(H, grid)), grid)
    with pytest.raises(ValueError):
        register(detections[:4], H, [42, 36])


def test_printed_dots_and_diffuse_shadow_do_not_count():
    before = np.full((64, 64), 231, np.uint8)
    before[8, 8] = 140
    after = before.copy()
    after[34:36, 20:44] = 40
    after[50:60] -= 30
    mask = difference_mask(before, after)
    assert mask[34, 26] and not mask[8, 8] and not mask[50:].any()


def test_selection_by_hash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "human_videos"
    root.mkdir()
    original = root / "书写.MOV"
    original.write_bytes(b"clip")
    (tmp_path / "human-writing.MOV").write_bytes(b"clip")
    assert recording().resolve() == original
    extra = root / "other.mp4"
    extra.write_bytes(b"other")
    with pytest.raises(ValueError, match="other.mp4"):
        recording()
    assert recording(extra) == extra
