"""
Two Stretch 4 robots side by side at the table, teleoperated one at a time.

Robot 1 is the simulator itself and robot 2 comes from `sim.get_robot(1)`. Both
are full simulator handles, so anything you can do to one robot you can do to
either:

    sim = Stretch4MujocoSimulator(additional_robot_poses=[RobotPose(...)])
    sim.start()
    robot_1 = sim
    robot_2 = sim.get_robot(1)
    robot_1.home()
    robot_2.home()

Control starts on robot 1. Switch robots with Tab (--keyboard) or RT + D-pad
right (--gamepad). The robot you are driving has green eyes.

Camera and lidar data are only simulated for robot 1, so --imagery shows
robot 1's cameras whichever robot is being driven.

Usage:
    python -m examples.dual_robot --keyboard
    python -m examples.dual_robot --gamepad
    python -m examples.dual_robot --gamepad --parallel_gripper
"""

import time

import click

from examples.rerun_utils import RerunLogger
from stretch4_mujoco.multi_robot import RobotPose
from stretch4_mujoco.sim_teleop import GamepadTeleop, KeyboardTeleop, print_keyboard_help
from stretch4_mujoco.stretch4_mujoco_simulator import Stretch4MujocoSimulator

# Both robots face the table in the default scene (models/table.xml, centred at
# y = -1 with its near edge at y = -0.5), so their arms reach out over it. A yaw
# of -90 degrees turns the base's +x, which is where Stretch 4's arm extends,
# towards -y.
FACE_TABLE_QUAT = [0.70710678, 0.0, 0.0, -0.70710678]
ROBOT_1_TRANSLATION = [-0.25, 0.1, 0.0]
ROBOT_2_POSE = RobotPose(translation=[0.45, 0.1, 0.0], rotation_quat=FACE_TABLE_QUAT)

ACTIVE_EYES = (0.10, 0.90, 0.35)


def show_active_robot(robots: list[Stretch4MujocoSimulator], active: int) -> None:
    """
    Light the eyes of the robot being driven green, and the others their default violet.

    Args:
        robots: Every robot in the scene.
        active: The position of the driven robot in `robots`.

    Returns:
        None.
    """
    for position, robot in enumerate(robots):
        robot.set_led_ring(ACTIVE_EYES if position == active else None)


@click.command()
@click.option("--keyboard", "use_keyboard", is_flag=True, help="Drive the robots from the keyboard.")
@click.option("--gamepad", "use_gamepad", is_flag=True, help="Drive the robots from a gamepad.")
@click.option(
    "--parallel_gripper",
    is_flag=True,
    help="Use the parallel gripper (PG4) instead of the standard Stretch 4 gripper (SG4).",
)
@click.option("--headless", is_flag=True, help="Run without the Mujoco viewer (gamepad only).")
@click.option("--imagery", is_flag=True, help="Show robot 1's cameras in Rerun.")
def main(
    use_keyboard: bool,
    use_gamepad: bool,
    parallel_gripper: bool,
    headless: bool,
    imagery: bool,
) -> None:
    """
    Teleoperate two Stretch 4 robots at a table, switching between them.

    \f
    Args:
        use_keyboard: Drive the robots from the keyboard; Tab switches robot.
        use_gamepad: Drive the robots from a gamepad; RT + D-pad right switches robot.
        parallel_gripper: Fit both robots with the parallel gripper (PG4).
        headless: Run without the Mujoco viewer. Only with --gamepad, since the
            keyboard listener needs a display.
        imagery: Show robot 1's cameras in Rerun.

    Returns:
        None.
    """
    if use_keyboard == use_gamepad:
        raise click.UsageError("Pass exactly one of --keyboard or --gamepad.")
    if headless and use_keyboard:
        raise click.UsageError("--headless is only available with --gamepad.")

    tool_name = Stretch4MujocoSimulator.PARALLEL_GRIPPER_TOOL_NAME if parallel_gripper else None
    cameras_to_use = Stretch4MujocoSimulator.get_rgb_cameras() if imagery else []

    rerun_logger = RerunLogger()
    if imagery:
        rerun_logger.init_rerun(False, cameras_to_use=cameras_to_use)

    sim = Stretch4MujocoSimulator(
        cameras_to_use=cameras_to_use,
        camera_hz=15.0,
        tool_name=tool_name,
        start_translation=ROBOT_1_TRANSLATION,
        start_rotation_quat=FACE_TABLE_QUAT,
        additional_robot_poses=[ROBOT_2_POSE],
    )

    teleop: KeyboardTeleop | GamepadTeleop | None = None
    try:
        sim.start(headless=headless)

        robot_1 = sim
        robot_2 = sim.get_robot(1)

        # start() already homes every robot; shown here as the per-robot API.
        robot_1.home()
        robot_2.home()

        robots = [robot_1, robot_2]
        show_active_robot(robots, 0)

        def on_robot_switched(position: int, robot: Stretch4MujocoSimulator) -> None:
            """
            Show which robot now has control.

            Args:
                position: The new robot's position in `robots`.
                robot: The new robot's handle.

            Returns:
                None.
            """
            show_active_robot(robots, position)

        if use_keyboard:
            print_keyboard_help()
            teleop = KeyboardTeleop(
                robot_1, robots=robots, on_robot_switched=on_robot_switched
            )
        else:
            click.secho("RT + D-pad right switches robot.", fg="yellow")
            teleop = GamepadTeleop(robot_1, robots=robots, on_robot_switched=on_robot_switched)
        teleop.start()

        click.secho("Controlling robot 1.", fg="cyan")

        while sim.is_running():
            if imagery:
                rerun_logger.update_camera_images(sim.pull_camera_data())
            time.sleep(1.0 / 15.0)

    except KeyboardInterrupt:
        pass
    except ConnectionError:
        # Ctrl+C stops the sim from its signal handler, which can land between
        # two pulls of one loop iteration.
        if sim.is_running():
            raise
    finally:
        rerun_logger.stop()
        if teleop is not None:
            teleop.stop()
        sim.stop()


if __name__ == "__main__":
    main()
