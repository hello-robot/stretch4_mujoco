from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from stretch4_mujoco.mujoco_robot import MujocoRobot
    from stretch4_mujoco.safe_motions.motion_overrides import MotionOverrides


class SafeMotion:
    """Base class for all safe motions.

    The sim counterpart of `stretch4_body.behavior.safe_motions.SafeMotion`. One
    difference in where it sits in the loop: on the robot a safe motion runs
    *before* `push_command()` and overrides the subsystem state that is about to
    be pushed, because the motor mode it sets then latches in firmware. The sim
    has no firmware to latch anything, so a safe motion runs *after*
    `push_command()` and overrides `mjdata.ctrl` directly -- it still gets the
    last word before the physics step, and re-asserting itself every cycle is
    what stands in for the latch.

    Subclasses implement `step()`, returning whether they are overriding motion,
    and take their actions through `self.overrides` so that two safe motions
    wanting the same joint stopped do not undo each other.
    """

    def __init__(
        self,
        name: str,
        robot: "MujocoRobot",
        overrides: "MotionOverrides",
    ):
        """
        Bind a safe motion to the robot it guards and read its params.

        Args:
            name: The safe motion's name, which keys its params in the robot settings.
            robot: The robot whose motion this restricts.
            overrides: The override actions shared by the robot's safe motions.
        """
        self.name = name
        self.robot = robot
        self.overrides = overrides
        self.params: dict[str, Any] = robot.robot_settings.get(name, {})
        self.status: dict[str, Any] = {}

    @property
    def dt(self) -> float:
        """One control interval, the period a safe motion is stepped at."""
        return 1.0 / self.robot.control_rate_hz

    def step(self) -> bool:
        """Run one control cycle.

        Returns:
            Whether this safe motion is currently overriding commanded motion.
        """
        raise NotImplementedError
