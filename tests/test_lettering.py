"""The authored demo uses a separate control clock and keeps the original video."""

import numpy as np
import pytest

from dex_writing import ReplayError, lettering
from dex_writing.render import source_indices
from dex_writing.vision import spans


def motion():
    i = np.arange(388)
    t = i / 30 + 0.002 * np.sin(i)
    return {
        "t": t,
        "contact": (i % 28 < 12) & (i >= 28),
        "axis": np.column_stack([np.cos(t), np.sin(t)]),
        "axis_confidence": np.ones(len(t)),
        "page_to_world": np.eye(4),
        "pixel": np.zeros((len(t), 2)),
        "shaft_px": np.zeros((len(t), 2, 2)),
    }


def test_display_uses_original_clock_and_edited_guide():
    source = motion()
    original = {key: a.copy() for key, a in source.items()}
    target = lettering.restyle(source)
    view = lettering.for_display(source, target)
    for key, value in original.items():
        np.testing.assert_array_equal(source[key], value)
    np.testing.assert_allclose(np.diff(target["t"]), 1 / 60)
    np.testing.assert_allclose(np.linalg.norm(target["axis"], axis=1), 1)
    np.testing.assert_array_equal(view["t"], source["t"])
    np.testing.assert_array_equal(view["shaft_px"], source["shaft_px"])
    np.testing.assert_array_equal(view["xy"], target["xy"][::2])
    np.testing.assert_array_equal(view["stroke"], target["stroke"][::2])
    np.testing.assert_array_equal(source_indices(view["t"], 388), np.arange(388))
    starts, stops = spans(view["contact"]).T
    np.testing.assert_array_equal(view["stroke"][starts], np.arange(1, 14))
    assert np.all(starts[1:] > stops[:-1])
    assert (starts[0], stops[0]) == (27, 42)
    np.testing.assert_allclose(
        np.ptp(target["xy"][target["contact"], 0]), 1, atol=0.001
    )


def test_reject_incompatible_strokes_clock_or_lifts():
    source = motion()
    with pytest.raises(ReplayError, match="13 strokes"):
        lettering.restyle(source | {"t": source["t"] * 2})
    source["contact"][40:55] = True
    with pytest.raises(ReplayError, match="pen lift"):
        lettering.restyle(source)
    source["contact"][:] = False
    with pytest.raises(ReplayError, match="13 strokes"):
        lettering.restyle(source)
