import tempfile
import time

import click
import numpy as np
from mujoco._structs import MjModel
from stretch4_urdf import get_urdf

import stretch4_mujoco.utils as utils
from stretch4_mujoco.datamodels.status_command import CommandBaseVelocity, CommandLedRing
from stretch4_mujoco.datamodels.status_stretch_camera import StatusStretchCameras
from stretch4_mujoco.enums.actuators import Actuators
from stretch4_mujoco.enums.led_ring import LED_RING_DEFAULT_RGBA, LedRingAnimation
from stretch4_mujoco.enums.stretch_cameras import StretchCameras
from stretch4_mujoco.mujoco_server import MujocoServerProxies
from stretch4_mujoco.multi_robot import RobotPose, count_robots
from stretch4_mujoco.stretch_mujoco_simulator import StretchMujocoSimulator
from stretch4_mujoco.utils import block_until_check_succeeds, require_connection



class Stretch4MujocoSimulator(StretchMujocoSimulator):
    """
    Stretch Mujoco Simulator class for interfacing with the Mujoco Server.

    Calling `start()` will spawn a new process that runs `MujocoServer` and the simulator.

    You can specify `start(headless=True)` to run the simulation without a GUI.

    Data from the MujocoServer is sent to StretchMujocoSimulator using proxies.

    Use `pull_status()` and `pull_camera_data()` to access simulation data.
    """

    # stretch4_urdf tool name for the parallel gripper (PG4), to pass as `tool_name`.
    PARALLEL_GRIPPER_TOOL_NAME = "eoa_wrist_dw4_tool_pg4"

    def __init__(
        self,
        scene_xml_path: str | None = None,
        model: MjModel | None = None,
        camera_hz: float = 30,
        cameras_to_use: list[StretchCameras] = [],
        start_translation: list | None = None,
        start_rotation_quat: list | None = None,
        use_full_center_camera_resolution: bool = False,
        tool_name: str | None = None,
        additional_robot_poses: list[RobotPose] | None = None,
    ) -> None:
        """
        Set up a Stretch 4 simulation, optionally with several robots in the scene.

        Every robot is built with the same tool. The `gripper` actuator keeps the
        same units for either gripper, see `config.robot_settings_se4_pg4`.

        Args:
            scene_xml_path: Path to the scene XML, or None for the default scene.
            model: A prebuilt model to simulate instead of `scene_xml_path`. It
                already has its tool baked in, so pass the same `tool_name` that
                the model was generated with.
            camera_hz: Rate to render robot 0's cameras at.
            cameras_to_use: Robot 0's cameras to render. Empty renders them all.
            start_translation: Robot 0's spawn translation, or None to keep the scene's.
            start_rotation_quat: Robot 0's spawn orientation, or None to keep the scene's.
            use_full_center_camera_resolution: Render the center head camera at
                full resolution instead of the low-resolution stand-in.
            tool_name: The stretch4_urdf tool to build the robots with, e.g.
                `PARALLEL_GRIPPER_TOOL_NAME` for the parallel gripper (PG4). None
                uses the standard Stretch 4 gripper (SG4).
            additional_robot_poses: Spawn poses of further robots to add to the
                scene next to robot 0. Use `get_robot(index)` to control them;
                robot `i` is spawned at `additional_robot_poses[i - 1]`. Needs a
                scene XML that includes a robot, not a prebuilt `model`. A
                prebuilt `model` that already holds several robots (named as
                `multi_robot.attach_robot()` names them) gets a handle for each
                without this.

        Raises:
            ValueError: If `additional_robot_poses` is combined with `model`.
        """
        additional_robot_poses = list(additional_robot_poses or [])
        if additional_robot_poses and model is not None:
            raise ValueError(
                "Additional robots are attached to a scene XML at start(); they cannot be "
                "added to a prebuilt model. Pass scene_xml_path instead."
            )

        if model is None and scene_xml_path is None:
            # if no scene or model is provided, use the se4 default
            scene_xml_path = self.get_scene_xml_path()

        if not cameras_to_use:
            cameras_to_use = self.get_all_cameras()

        if not use_full_center_camera_resolution:
            cameras_to_use = [
                StretchCameras.cam_nav_rgb_se4_center_low_rez
                if cam == StretchCameras.cam_nav_rgb_se4_center
                else cam
                for cam in cameras_to_use
            ]

        super().__init__(
            scene_xml_path=scene_xml_path,
            model=model,
            camera_hz=camera_hz,
            cameras_to_use=cameras_to_use,
            start_translation=start_translation,
            start_rotation_quat=start_rotation_quat,
            tool_name=tool_name,
        )

        # Dynamically generate the MJCF so it's ready for any scene that includes it.
        # The server only loads it on `start()`.
        self.get_robot_xml_path(urdf_path=self.urdf_path)

        # A prebuilt model may already hold several robots, e.g. one built with
        # `multi_robot.attach_robot()`; each gets a handle like an attached one.
        num_additional_robots = (
            len(additional_robot_poses) if model is None else max(count_robots(model) - 1, 0)
        )
        self._additional_robot_poses = additional_robot_poses
        self._additional_robot_proxies = [
            MujocoServerProxies.default(self._manager) for _ in range(num_additional_robots)
        ]

        joint_positions = {
            "wrist_yaw": 0.0,
            "wrist_pitch": 0.0,
            "wrist_roll": 0.0,
            "lift": 0.0,
            "arm": 0.0,
            "head_pan": 0.0,
            "head_tilt": 0.0,
        }

        self.T_base_left = self.urdf_model.get_transform(joint_positions, "lidar_left_link")
        self.T_base_right = self.urdf_model.get_transform(joint_positions, "lidar_right_link")

    @require_connection
    def set_led_ring(
        self,
        color: tuple[float, float, float] | None = None,
        animation: LedRingAnimation | str = LedRingAnimation.solid,
        period_s: float = 2.0,
        alpha: float = 1.0,
    ) -> None:
        """
        Set the colour and animation of the LED rings around the head cameras.

        The rings are purely visual -- nothing in the physics reads them.

        Args:
            color: (r, g, b) in 0..1. None keeps the robot's default violet.
            animation: `LedRingAnimation.solid` holds the colour,
                `pulse` fades it in and out, `blink` switches it on and off,
                and `off` turns the rings dark.
            period_s: seconds for one cycle of `pulse` or `blink`, in sim time.
            alpha: opacity of the rings, 0..1.

        Example::

            sim.set_led_ring((0.0, 1.0, 0.4), LedRingAnimation.pulse, period_s=1.5)
        """
        if color is None:
            color = LED_RING_DEFAULT_RGBA[:3]
        if len(color) != 3:
            raise ValueError(f"color must be (r, g, b), got {color!r}")
        if period_s <= 0:
            raise ValueError(f"period_s must be positive, got {period_s}")

        with self._command_lock:
            command = self.data_proxies.get_command()
            command.set_led_ring(
                CommandLedRing(
                    rgba=(float(color[0]), float(color[1]), float(color[2]), float(alpha)),
                    animation=LedRingAnimation(animation).value,
                    period_s=float(period_s),
                    trigger=True,
                )
            )
            self.data_proxies.set_command(command)

    @staticmethod
    def get_scene_xml_path() -> str:
        """
        Returns the default scene XML path for the Stretch Mujoco Simulator.
        """
        return str(utils.models_path / "scene_stretch4.xml")

    @staticmethod
    def get_robot_xml_path(tool_name: str | None = None, urdf_path: str | None = None) -> str:
        """
        Generates the robot MJCF and returns its XML path.

        Args:
            tool_name: the stretch4_urdf tool to build with, see `get_urdf_path()`.
                Ignored if `urdf_path` is given.
            urdf_path: a URDF from `get_urdf_path()` to generate from, to skip
                generating another one.
        """
        from stretch4_mujoco.models.stretch_4.mjcf_generator import generate_mjcf

        if urdf_path is None:
            urdf_path = Stretch4MujocoSimulator.get_urdf_path(tool_name)

        # Paths for dynamic generation
        raw_mjcf_path = str(utils.models_path / "stretch_4" / "autogenerated_stretch_4_model.xml")
        dynamic_xml_path = str(utils.models_path / "stretch_4" / "stretch_4_dynamic.xml")

        generate_mjcf(urdf_path, raw_mjcf_path)

        # Create wrapper XML that includes the generated MJCF
        wrapper_xml = f"""<mujoco model="stretch_4">
  <include file="defaults.xml"/>
  <include file="autogenerated_stretch_4_model.xml"/>
  <include file="autogenerated_contact.xml"/>
  <include file="autogenerated_actuator_sensor.xml"/>
  <include file="keyframes.xml"/>
</mujoco>"""

        with open(dynamic_xml_path, "w") as f:
            f.write(wrapper_xml)

        return utils.get_absolute_path_stretch_xml(dynamic_xml_path)

    @staticmethod
    def get_default_model_batch_tool_names() -> tuple[str, str, str]:
        return "SE4", "francis", "eoa_wrist_dw4_tool_sg4"

    @staticmethod
    def get_urdf_path(tool_name: str | None = None) -> str:
        """
        Generates a URDF with `tool_name`, or the default tool if None, and returns its path.
        """
        model_name, batch_name, default_tool_name = (
            Stretch4MujocoSimulator.get_default_model_batch_tool_names()
        )
        if tool_name is None:
            tool_name = default_tool_name

        out_dir = tempfile.mkdtemp()
        generated_urdf_path = get_urdf(
            model_name=model_name,
            batch_name=batch_name,
            tool_name=tool_name,
            output_dir=out_dir,
            description="mujoco_stretch_4",
        )
        print(f"Generated URDF path: {generated_urdf_path}")
        return generated_urdf_path

    @staticmethod
    def get_all_cameras() -> list[StretchCameras]:
        return StretchCameras.all_stretch4()

    @staticmethod
    def get_rgb_cameras() -> list[StretchCameras]:
        return StretchCameras.rgb_stretch4()

    def pull_camera_data(self) -> StatusStretchCameras:
        data = super().pull_camera_data()
        if data.cam_nav_rgb_se4_center_low_rez is not None:
            data.cam_nav_rgb_se4_center = data.cam_nav_rgb_se4_center_low_rez
            data.cam_nav_rgb_se4_center_low_rez = None
        return data

    def is_reached_set_position(self, actuator: str | Actuators, position_tolerance: float = 0.05):
        """
        Checks if the joint has reached a previously commanded location.

        Only listens to the `move_to` command.
        """
        if isinstance(actuator, str):
            actuator = Actuators[actuator]

        if actuator in [
            Actuators.base_rotate,
            Actuators.base_translate,
            Actuators.left_wheel_vel,
            Actuators.right_wheel_vel,
            Actuators.back_wheel_vel,
        ]:
            raise NotImplementedError(f"Check joint reached is not supported for {actuator}.")

        return super().is_reached_set_position(
            actuator=actuator, position_tolerance=position_tolerance
        )

    def wait_while_is_moving(
        self,
        actuator: str | Actuators,
        timeout: float | None = 5.0,
        check_interval: float = 0.1,
        position_tolerance: float = 0.0005,
    ):
        """
        Checks position after a delay, and blocks if position has changed.
        If `timeout` is None, will block indefinitely.
        """
        if isinstance(actuator, str):
            actuator = Actuators[actuator]

        def check_if_moved():
            """Checks movement, returns True if movement is detected."""
            time.sleep(check_interval)

            if self._has_move_in_flight(actuator, self.pull_status()):
                return True

            if actuator in [
                Actuators.left_wheel_vel,
                Actuators.right_wheel_vel,
                Actuators.back_wheel_vel,
                Actuators.base_rotate,
                Actuators.base_translate,
            ]:
                current_position = actuator.get_position_relative(self.pull_status())
                if actuator == Actuators.left_wheel_vel or actuator == Actuators.base_translate:
                    current_position = current_position[0]
                elif actuator == Actuators.right_wheel_vel:
                    current_position = current_position[1]
                elif actuator == Actuators.back_wheel_vel:
                    current_position = current_position[0]
                elif actuator == Actuators.base_rotate:
                    current_position = current_position[2]
            else:
                current_position = actuator.get_position(self.pull_status())

            if not actuator in self._last_movement_positions:
                self._last_movement_positions[actuator] = current_position
                return True

            last_position = self._last_movement_positions[actuator]

            is_moved = not np.isclose(current_position, last_position, atol=position_tolerance)

            self._last_movement_positions[actuator] = current_position

            return is_moved

        if not block_until_check_succeeds(
            wait_timeout=timeout,
            check=lambda: check_if_moved() == False,
            is_alive=self.is_running,
            time_fn=lambda: self.pull_status().time,
        ):
            if timeout is not None:
                click.secho(
                    f"Timeout: Joint {actuator.name} is still moving after {timeout}.",
                    fg="red",
                )
            return False
        return True

    @require_connection
    def _move_to(
        self,
        actuator: str | Actuators,
        pos: float,
        v_m: float | None = None,
        a_m: float | None = None,
    ) -> None:
        """
        Move the actuator to an absolute position.
        Args:
            actuator: string name of the actuator or Actuator enum instance
            pos: float, absolute position goal

        Use `wait_until_at_setpoint()` or `wait_while_is_moving()` to block until the joint reaches its location.
        """
        if isinstance(actuator, str):
            actuator = Actuators[actuator]

        if actuator in [
            Actuators.left_wheel_vel,
            Actuators.right_wheel_vel,
            Actuators.back_wheel_vel,
            Actuators.base_rotate,
            Actuators.base_translate,
        ]:
            raise Exception(
                f"Cannot set an absolute position for a continuous joint {actuator.name}"
            )
        return super()._move_to(actuator=actuator, pos=pos, v_m=v_m, a_m=a_m)

    @require_connection
    def _move_by(
        self,
        actuator: str | Actuators,
        pos: float,
        v_m: float | None = None,
        a_m: float | None = None,
    ):
        """
        Move the actuator by a relative amount.
        Args:
            actuator: string name of the actuator or Actuator enum instance
            pos: float, position to increment by

        Use `wait_until_at_setpoint()` or `wait_while_is_moving()` to block until the joint reaches its location.
        """
        if isinstance(actuator, str):
            actuator = Actuators[actuator]

        if actuator in [
            Actuators.left_wheel_vel,
            Actuators.right_wheel_vel,
            Actuators.back_wheel_vel,
        ]:
            click.secho(
                f"Cannot set a position for a velocity joint {actuator.name}",
                fg="red",
            )
            raise Exception(
                f"Cannot set an absolute position for a continuous joint {actuator.name}"
            )

        return super()._move_by(actuator=actuator, pos=pos, v_m=v_m, a_m=a_m)

    @require_connection
    def _set_base_velocity(self, v_x: float, v_y: float, omega: float) -> None:
        """
        Set the base velocity of the robot
        Args:
            v_x: float, linear velocity
            v_y: float, linear velocity
            omega: float, angular velocity
        """

        with self._command_lock:
            command = self.data_proxies.get_command()
            command.set_base_velocity(
                CommandBaseVelocity(v_x=v_x, v_y=v_y, omega=omega, trigger=True)
            )


            self.data_proxies.set_command(command)

    @require_connection
    def pull_lidar_points(self) -> dict[str, np.ndarray]:
        """
        Traces rays and computes point clouds from this robot's simulated lidars.

        The lidars are only ray cast once this has been called, so the first call
        waits for the first scan, see `_request_data()`.

        Returns:
            The hit points of each lidar in the robot's base frame, as (N, 3)
            arrays keyed "left" and "right".
        """
        self._request_data("lidar", lambda: bool(self.data_proxies.get_lidar_points()))
        return self.data_proxies.get_lidar_points()

    @require_connection
    def pull_line_sensor_points(self) -> dict[str, np.ndarray]:
        """
        Where each of the six base line sensors hit, keyed `sensor_0` ... `sensor_5`
        (clockwise from robot forward), as (N, 3) points in the base_footprint frame.

        Only bins that measured a distance are included. For the per-bin ranges
        and status codes the real robot reports, use `pull_sensor_data()` and its
        `line_sensor_ranges`/`line_sensor_codes`.

        The line sensors are only ray cast once sensor data has been pulled, so
        the first call waits for the first reading, see `_request_data()`.

        Returns:
            The hit points of each line sensor, keyed `sensor_0` ... `sensor_5`.
        """
        sensors = self.pull_sensor_data()
        if sensors.line_sensor_points is None:
            return {}

        return {
            f"sensor_{i}": points[~np.isnan(points[:, 0])]
            for i, points in enumerate(sensors.line_sensor_points)
        }
