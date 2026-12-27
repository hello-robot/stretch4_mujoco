import numpy as np
import pytest

from stretch4_mujoco.trapezoidal_profile import TrapezoidalSetpointLimiter


@pytest.mark.parametrize("values", [[3.0], [3.0, 4.0, 5.0], [[3.0], [4.0]]])
@pytest.mark.parametrize("operation", ["reset", "step"])
def test_bad_joint_vector_does_not_change_any_profile(values, operation):
    limiter = TrapezoidalSetpointLimiter([1, 2], [2, 4])
    reference = TrapezoidalSetpointLimiter([1, 2], [2, 4])
    for controller in (limiter, reference):
        controller.reset([0.5, -0.5])
        controller.step([1, 2], 0.1)

    with pytest.raises(ValueError, match="shape"):
        if operation == "reset":
            limiter.reset(values)
        else:
            limiter.step(values, 0.1)

    np.testing.assert_array_equal(limiter.position, reference.position)
    np.testing.assert_array_equal(limiter.step([1, 2], 0.1), reference.step([1, 2], 0.1))


def test_limits_must_be_vectors():
    with pytest.raises(ValueError, match="shape"):
        TrapezoidalSetpointLimiter([[1], [2]], [[2], [4]])


def test_single_joint_still_accepts_scalars():
    limiter = TrapezoidalSetpointLimiter(1, 2)
    limiter.reset(0.5)
    np.testing.assert_allclose(limiter.step(1, 0.1), [0.51])
