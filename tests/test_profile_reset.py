import pytest

from stretch4_mujoco.trapezoidal_profile import TrapezoidalProfile


@pytest.mark.parametrize("velocity", [-1.0, 1.0])
def test_hard_reset_cancels_pending_velocity(velocity):
    profile = TrapezoidalProfile(max_vel=1.0, max_accel=2.0)
    profile.set_target_velocity(velocity)
    profile.update(0.1)
    assert profile.is_moving()

    profile.set_position(0.5)
    assert profile.is_settled
    for _ in range(5):
        assert profile.update(0.1) == 0.5
        assert not profile.is_moving()

    profile.set_target_velocity(-velocity)
    assert profile.update(0.1) == pytest.approx(0.5 - velocity * 0.02)


def test_reset_in_position_mode_stays_settled():
    profile = TrapezoidalProfile()
    profile.set_target_position(1.0)
    profile.update(0.1)
    profile.set_position(0.25)
    assert profile.update(0.1) == 0.25
    assert profile.is_settled
