from stretch4_mujoco.datamodels.status_stretch_joints import BaseStatus, StatusStretchJoints
from stretch4_mujoco.enums.actuators import Actuators


def test_base_velocity_survives_status_round_trip():
    status = StatusStretchJoints.default()
    status.base.x_vel = 0.25
    status.base.y_vel = -0.5
    status.base.theta_vel = 0.75

    for snapshot in (status.copy(), StatusStretchJoints.from_dict(status.to_dict())):
        assert Actuators.base_translate_y.get_velocity_relative(snapshot) == (0.25, -0.5, 0.75)


def test_base_velocity_defaults_for_older_status():
    status = StatusStretchJoints.default()
    assert Actuators.base_rotate.get_velocity_relative(status) == (0, 0, 0)
    data = status.to_dict()
    data["base"].pop("y_vel", None)
    assert StatusStretchJoints.from_dict(data).base.y_vel == 0.0

    # Existing positional arguments still describe the three activity flags.
    base = BaseStatus(1, 2, 3, 4, 5, True, False, True)
    assert (base.active_translate_x, base.active_translate_y, base.active_rotate) == (True, False, True)
    assert base.y_vel == 0.0
