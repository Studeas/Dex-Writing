import mujoco as mj
import numpy as np
import pytest

from dex_writing.control import trajectory
from dex_writing.scene import contacts


@pytest.fixture
def model():
    return mj.MjModel.from_xml_string("""
    <mujoco>
    <worldbody>
      <geom name="page" type="plane" size="1 1 .01"/>
      <geom name="thumb" size=".01" pos="1 1 1"/>
      <geom name="index" size=".01" pos="1 2 1"/>
      <geom name="middle" size=".01" pos="1 3 1"/>
      <body>
        <freejoint/>
        <geom name="shaft" type="capsule" size=".005" fromto="0 0 .02 0 0 .10"/>
        <geom name="nib" size=".001"/>
      </body>
    </worldbody>
    </mujoco>""")


def test_loaded_nib_only(model):
    d = mj.MjData(model)
    for z, wet in [(0.00101, False), (0.00096, True), (0.003, False)]:
        d.qpos[2] = z
        mj.mj_forward(model, d)
        pos, force, *_ = contacts(model, d)
        assert bool(force > 0) == wet
        if not wet:
            assert not pos.any()
    d.qpos[2] = 0.1049
    d.qpos[3:] = [0, 1, 0, 0]
    mj.mj_forward(model, d)
    assert d.ncon and contacts(model, d)[1] == 0


def test_release_and_last_timestamp_roundoff():
    ref = {
        "t": np.arange(8) * 0.04,
        "contact": np.array([0, 1, 1, 0, 0, 1, 1, 0], bool),
        "xy": np.c_[np.arange(8) * 0.001, np.zeros(8)],
        "page_to_world": np.eye(4),
    }
    t = np.linspace(0, np.nextafter(ref["t"][-1], 1.0), 561)
    goal = trajectory(ref, t, 0.000075)
    assert goal[270, 2] - goal[120, 2] > 0.0018
    assert np.allclose(goal[-1, :2], [0.007, 0], atol=0.0002)
