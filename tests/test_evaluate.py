import numpy as np
import pytest

from dex_writing.evaluate import (
    arc,
    centerline,
    check_files,
    compare,
    config,
    finite,
    ink_groups,
)
from dex_writing.scene import digest

G = config()["gates"]


def test_lift_dry_samples_and_isolated_dot():
    t = np.arange(20) * 0.0005
    force = np.zeros(20)
    force[[1, 2, 4, 12]] = 0.15
    groups = ink_groups(t, force, G)
    assert [g.tolist() for g in groups] == [[1, 2, 4], [12]]
    assert np.array_equal(arc(np.array([[0.2, 0.9]])), np.tile([0.2, 0.9], (100, 1)))
    mask = np.eye(3, dtype=bool) * False
    mask[1, 1] = True
    assert np.array_equal(centerline(mask), mask)


def test_reversed_short_stroke_missing_extra_and_late():
    t = np.arange(5) * 0.05
    xy = np.array([[0, 0], [0.04, 0], [0, 0], [1, 1], [1, 1]])
    ref = {"t": t, "xy": xy, "contact": np.array([1, 1, 0, 1, 0], bool)}
    groups = [np.array([0, 1]), np.array([3])]
    assert compare(ref, t, xy, groups, G)["passed"]
    assert not compare(ref, t, xy[[1, 0, 2, 3, 4]], groups, G)["passed"]
    assert not compare(ref, t, xy, groups[:-1], G)["passed"]
    assert not compare(ref, t, xy, groups + [np.array([4])], G)["passed"]
    assert not compare(ref, t + 0.101, xy, groups, G)["passed"]
    assert not compare(ref, t, xy, [np.arange(4)], G)["passed"]


def test_stale_missing_and_nonfinite(tmp_path):
    p = tmp_path / "reference.npz"
    p.write_bytes(b"original")
    hashes = {p.name: digest(p)}
    check_files(tmp_path, hashes, [p.name])
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Stale"):
        check_files(tmp_path, hashes, [p.name])
    with pytest.raises(ValueError, match="Incomplete"):
        check_files(tmp_path, hashes, [p.name, "actual.npz"])
    p.unlink()
    with pytest.raises(FileNotFoundError):
        check_files(tmp_path, hashes, [p.name])
    with pytest.raises(ValueError, match="Non-finite"):
        finite({"qpos": np.array([0, np.nan])})
