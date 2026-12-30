"""Center camera metadata should match the public camera name at both resolutions."""

import numpy as np
import pytest

from stretch4_mujoco.datamodels.status_stretch_camera import StatusStretchCameras
from stretch4_mujoco.enums.stretch_cameras import StretchCameras
from stretch4_mujoco.stretch_mujoco_simulator import StretchMujocoSimulator
from stretch4_mujoco.stretch4_mujoco_simulator import Stretch4MujocoSimulator


@pytest.mark.parametrize("low_res", [True, False])
@pytest.mark.parametrize("render_time", [0.0, 1.1, None])
def test_center_frame_keeps_its_render_time(monkeypatch, low_res, render_time):
    center = StretchCameras.cam_nav_rgb_se4_center
    source = StretchCameras.cam_nav_rgb_se4_center_low_rez if low_res else center
    left = StretchCameras.cam_nav_rgb_se4_left
    batch = StatusStretchCameras(time=1.2, fps=30)
    pixels = np.zeros((2, 3, 3), dtype=np.uint8)
    batch.set_camera_data(source, pixels)
    batch.camera_times[left.name] = batch.time
    if render_time is not None:
        batch.camera_times[source.name] = render_time

    monkeypatch.setattr(StretchMujocoSimulator, "pull_camera_data", lambda self: batch)
    sim = Stretch4MujocoSimulator.__new__(Stretch4MujocoSimulator)
    result = sim.pull_camera_data()

    assert result.cam_nav_rgb_se4_center is pixels
    assert result.get_camera_time(center) == (1.2 if render_time is None else render_time)
    assert result.get_camera_time(left) == 1.2
    assert StretchCameras.cam_nav_rgb_se4_center_low_rez.name not in result.camera_times
