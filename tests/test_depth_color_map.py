import cv2
import numpy as np
import pytest

from stretch4_mujoco.datamodels.status_stretch_camera import StatusStretchCameras
from stretch4_mujoco.enums.stretch_cameras import StretchCameras
from stretch4_mujoco.utils import get_depth_color_map


@pytest.mark.parametrize("depth", [0.0, 2.0, np.nan, np.inf])
def test_uniform_camera_depth_has_a_stable_color(depth):
    frame = np.full((2, 3), depth, dtype=np.float32)
    cameras = StatusStretchCameras(time=0, fps=30, cam_gripper_depth=frame)

    with np.errstate(invalid="raise", divide="raise"):
        colors = cameras.get_camera_data(
            StretchCameras.cam_gripper_depth, auto_rotate=False, use_depth_color_map=True
        )

    expected = cv2.applyColorMap(np.zeros(frame.shape, dtype=np.uint8), cv2.COLORMAP_JET)
    np.testing.assert_array_equal(colors, expected)


def test_invalid_pixels_do_not_hide_the_finite_depth_range():
    depth = np.array([[1, 2, 3], [np.nan, np.inf, -np.inf]], dtype=np.float32)
    original = depth.copy()
    with np.errstate(invalid="raise", divide="raise"):
        colors = get_depth_color_map(depth, cv2.COLORMAP_HOT)

    expected = np.array([[255, 127, 0], [0, 0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(colors, cv2.applyColorMap(expected, cv2.COLORMAP_HOT))
    np.testing.assert_array_equal(depth, original)
