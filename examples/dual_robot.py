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

Rerun shows the lidar point cloud (and line sensors) of the robot being driven,
in that robot's base frame; pass --no_lidar to skip it. --imagery adds its
cameras. A robot's lidar and cameras are only rendered once they have been
shown, i.e. once that robot has been driven.

Usage:
    python -m examples.dual_robot --keyboard
    python -m examples.dual_robot --gamepad
    python -m examples.dual_robot --gamepad --parallel_gripper
"""

import time

import click

from examples.rerun_utils import RerunLogger
from stretch4_mujoco.multi_robot import RobotPose
from stretch4_mujoco.sim_teleop import (
    GamepadTeleop,
    KeyboardTeleop,
    highlight_active_robot,
    print_keyboard_help,
)
from stretch4_mujoco.stretch4_mujoco_simulator import Stretch4MujocoSimulator

# Both robots face the table in the default scene (models/table.xml, centred at
# y = -1 with its near edge at y = -0.5), so their arms reach out over it. A yaw
# of -90 degrees turns the base's +x, which is where Stretch 4's arm extends,
# towards -y.
FACE_TABLE_QUAT = [0.70710678, 0.0, 0.0, -0.70710678]
ROBOT_1_TRANSLATION = [-0.25, 0.1, 0.0]
ROBOT_2_POSE = RobotPose(translation=[0.45, 0.1, 0.0], rotation_quat=FACE_TABLE_QUAT)

@click.command()
@click.option("--keyboard", "use_keyboard", is_flag=True, help="Drive the robots from the keyboard.")
@click.option("--gamepad", "use_gamepad", is_flag=True, help="Drive the robots from a gamepad.")
@click.option(
    "--parallel_gripper",
    is_flag=True,
    help="Use the parallel gripper (PG4) instead of the standard Stretch 4 gripper (SG4).",
)
@click.option("--headless", is_flag=True, help="Run without the Mujoco viewer (gamepad only).")
@click.option("--imagery", is_flag=True, help="Show the driven robot's cameras in Rerun.")
@click.option(
    "--lidar/--no_lidar",
    default=True,
    help="Show the driven robot's lidar point cloud in Rerun. On by default.",
)
def main(
    use_keyboard: bool,
    use_gamepad: bool,
    parallel_gripper: bool,
    headless: bool,
    imagery: bool,
    lidar: bool,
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
        imagery: Show the driven robot's cameras in Rerun.
        lidar: Show the driven robot's lidar and line sensor point clouds in Rerun.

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
    if imagery or lidar:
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
        highlight_active_robot(robots, 0)
        # The robot whose cameras and lidar are shown, kept in step with the teleop.
        active_robot = [robot_1]

        def on_robot_switched(position: int, robot: Stretch4MujocoSimulator) -> None:
            """
            Show which robot now has control, and show its cameras and lidar.

            Args:
                position: The new robot's position in `robots`.
                robot: The new robot's handle.

            Returns:
                None.
            """
            highlight_active_robot(robots, position)
            active_robot[0] = robot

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
            robot = active_robot[0]
            if imagery:
                rerun_logger.update_camera_images(robot.pull_camera_data())
            if lidar:
                rerun_logger.update_pointcloud_viz(
                    {
                        **robot.pull_lidar_points(),
                        **{f"line_{name}": points for name, points in robot.pull_line_sensor_points().items()},
                    },
                    "world/lidar_points",
                )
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
