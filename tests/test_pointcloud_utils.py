import numpy as np

from stretch4_mujoco.pointcloud_utils import depth_to_point_cloud


def test_depth_uses_column_and_row_of_principal_point():
    depth = np.array([[4.0, 0.0, np.inf, np.nan], [0.0, -1.0, 2.0, 6.0]])

    points = depth_to_point_cloud(depth, fx=2.0, fy=4.0, cx=2.0, cy=1.0)

    # Pixel (column 2, row 1) lies on the optical axis.
    np.testing.assert_allclose(points, [[-4.0, -1.0, 4.0], [0.0, 0.0, 2.0], [3.0, 0.0, 6.0]])
