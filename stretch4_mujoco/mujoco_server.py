import contextlib
from dataclasses import dataclass, field
import multiprocessing
from multiprocessing.managers import DictProxy, SyncManager
from multiprocessing.synchronize import Lock
import os
import signal
import threading
import time
from typing import Callable

import click
import mujoco
import mujoco._functions
import mujoco._enums
import numpy as np
from mujoco._structs import MjData, MjModel
import mujoco._enums

from stretch4_mujoco.datamodels.status_stretch_camera import StatusStretchCameras
from stretch4_mujoco.datamodels.status_stretch_joints import StatusStretchJoints
from stretch4_mujoco.datamodels.status_stretch_sensors import StatusStretchSensors
from stretch4_mujoco.enums.actuators import Actuators
from stretch4_mujoco.enums.stretch_cameras import StretchCameras
from stretch4_mujoco.enums.stretch_sensors import StretchSensors
from stretch4_mujoco.safe_motions.safe_motion_manager import SafeMotionManager
from stretch4_mujoco.mujoco_server_camera_manager import (
    MujocoServerCameraManagerThreaded,
    MujocoServerCameraManagerSync,
)
from stretch4_mujoco.datamodels.status_command import StatusCommand
# BaseController moved to mujoco_robot.py; re-exported here for existing imports.
from stretch4_mujoco.mujoco_robot import BaseController, MujocoRobot  # noqa: F401
from stretch4_mujoco.mujoco_server_sensor_manager import MujocoServerSensorManagerThreaded
from stretch4_mujoco.multi_robot import (
    RobotPose,
    build_multi_robot_model,
    count_robots,
    robot_name_prefix,
)
from stretch4_mujoco.shared_camera_frames import SharedCameraFrameReader, SharedCameraFrameWriter
import stretch4_mujoco.utils as utils
from stretch4_mujoco.utils import FpsCounter, change_start_pose
from stretch4_mujoco.trapezoidal_profile import TrapezoidalProfile

@dataclass
class MujocoServerProxies:
    _command: "DictProxy[str, StatusCommand]"
    _status: "DictProxy[str, StatusStretchJoints]"
    _cameras: "DictProxy[str, StatusStretchCameras]"
    _sensors: "DictProxy[str, StatusStretchSensors]"
    _joint_limits: "DictProxy[str, dict[Actuators, tuple[float, float]]]"
    _lidar_lidar_points: "DictProxy[str, dict[str, np.ndarray]]"
    _camera_frames_lock: Lock
    """Held while a batch of camera frames is copied in or out of shared memory."""

    _camera_frame_writer: SharedCameraFrameWriter | None = field(default=None, repr=False)
    _camera_frame_reader: SharedCameraFrameReader | None = field(default=None, repr=False)

    _requests: "DictProxy[str, bool] | None" = None
    """Which kinds of data (`DATA_KINDS`) a client has asked this robot for.

    The sim process only renders cameras and casts sensor rays for a robot once
    its client first pulls them. None means everything is requested."""

    DATA_KINDS = ("cameras", "sensors", "lidar")
    """The kinds of data rendered on request: camera frames, sensor readings
    (IMU, line sensors, base lidar ranges), and 3D lidar point clouds."""

    def __setattr__(self, name: str, value) -> None:
        try:
            super().__setattr__(name, value)
        except BrokenPipeError:
            ...

    def __getstate__(self) -> dict:
        """
        Pickle the proxies for the sim process, leaving out this process's
        shared memory attachments.

        Returns:
            The attributes to pickle.
        """
        state = self.__dict__.copy()
        state["_camera_frame_writer"] = None
        state["_camera_frame_reader"] = None
        return state

    def request(self, kind: str) -> None:
        """
        Ask the sim process to start producing one kind of data for this robot.

        Args:
            kind: One of `DATA_KINDS`.

        Returns:
            None.
        """
        if kind not in self.DATA_KINDS:
            raise ValueError(f"Unknown data kind {kind!r}; expected one of {self.DATA_KINDS}.")
        if self._requests is not None:
            self._requests[kind] = True

    def is_requested(self, kind: str) -> bool:
        """
        Whether a client has asked for one kind of data for this robot.

        Args:
            kind: One of `DATA_KINDS`.

        Returns:
            True once requested, and always if these proxies track no requests.
        """
        if self._requests is None:
            return True
        return bool(self._requests.get(kind, False))

    def get_status(self) -> StatusStretchJoints:
        return self._status["val"]

    def set_status(self, value: StatusStretchJoints):
        self._status["val"] = value

    def get_command(self) -> StatusCommand:
        return self._command["val"]

    def set_command(self, value: StatusCommand):
        self._command["val"] = value

    def get_cameras(self) -> StatusStretchCameras:
        """
        Pull the latest camera batch, with frames read from shared memory.

        Returns:
            The batch. Its frames are copies the caller owns.
        """
        if self._camera_frame_reader is None:
            self._camera_frame_reader = SharedCameraFrameReader(self._camera_frames_lock, self._cameras)
        return self._camera_frame_reader.read()

    def set_cameras(self, value: StatusStretchCameras) -> None:
        """
        Publish a camera batch, with frames copied into shared memory.

        Args:
            value: The batch to publish. It is not modified.

        Returns:
            None.
        """
        if self._camera_frame_writer is None:
            self._camera_frame_writer = SharedCameraFrameWriter(self._camera_frames_lock, self._cameras)
        self._camera_frame_writer.write(value)

    def close_camera_frames(self, unlink_leftovers: bool = False) -> None:
        """
        Release this process's camera frame segments and attachments.

        Args:
            unlink_leftovers: Also unlink segments the sim process left behind.
                Only pass True once the sim process has exited.

        Returns:
            None.
        """
        if self._camera_frame_writer is not None:
            self._camera_frame_writer.close()
        if self._camera_frame_reader is not None:
            self._camera_frame_reader.close(unlink_leftovers=unlink_leftovers)

    def get_sensors(self) -> StatusStretchSensors:
        return self._sensors["val"]

    def set_sensors(self, value: StatusStretchSensors):
        self._sensors["val"] = value

    def get_lidar_points(self) -> dict[str, np.ndarray]:
        return self._lidar_lidar_points.get("val", {})

    def set_lidar_points(self, value: dict[str, np.ndarray]):
        self._lidar_lidar_points["val"] = value

    def get_joint_limits(self) -> dict[Actuators, tuple[float, float]]:
        return self._joint_limits["val"]

    def set_joint_limit(self, actuator: Actuators, min_max: tuple[float, float]):
        limits = self._joint_limits["val"]
        limits[actuator] = min_max

        self._joint_limits["val"] = limits

    @staticmethod
    def default(manager: SyncManager) -> "MujocoServerProxies":
        """
        Create the proxies the main and sim processes share.

        Args:
            manager: The Manager that holds the shared dicts.

        Returns:
            The proxies, to pass to the sim process when it is spawned.
        """
        return MujocoServerProxies(
            # The sim process is always spawned, and a lock can only be passed
            # to a process started by its own context.
            _camera_frames_lock=multiprocessing.get_context("spawn").Lock(),
            _command=manager.dict({"val": StatusCommand.default()}),
            _status=manager.dict({"val": StatusStretchJoints.default()}),
            _cameras=manager.dict({"val": StatusStretchCameras.default()}),
            _sensors=manager.dict({"val": StatusStretchSensors.default()}),
            _joint_limits=manager.dict({"val": {}}),
            _lidar_lidar_points=manager.dict({"val": {}}),
            _requests=manager.dict({kind: False for kind in MujocoServerProxies.DATA_KINDS}),
        )


class MujocoServer:
    """
    Use `MucocoServer.launch_server()` to start the headless simulator.

    This uses the mujoco simulator in headless mode.

    The server owns the model, the physics loop and the cameras. Each robot in
    the scene is driven by a `MujocoRobot` in `self.robots`; robot 0 is the one
    the scene XML includes. The per-robot attributes and methods on the server
    itself (`base_controller`, `joint_profiles`, `push_command()`, ...) act on
    robot 0, so single-robot callers are unaffected.
    """

    @classmethod
    def launch_server(
        cls,
        scene_xml_path: str | None,
        model: MjModel | None,
        camera_hz: float,
        show_viewer_ui: bool,
        stop_mujoco_process_event: threading.Event,
        data_proxies: MujocoServerProxies,
        cameras_to_use: list[StretchCameras],
        start_translation: list|None,
        start_rotation_quat: list|None,
        viewer_track_body: str|None = None,
        viewer_look_at_body: str|None = None,
        additional_robot_poses: list[RobotPose] | None = None,
        additional_robot_proxies: list[MujocoServerProxies] | None = None,
    ) -> None:
        """
        Build a server and run it until it is asked to stop. The sim process's entry point.

        Args:
            scene_xml_path: Path to the scene XML, or None for the default scene.
            model: A prebuilt model to use instead of `scene_xml_path`.
            camera_hz: Rate to render the cameras at.
            show_viewer_ui: Whether to show the viewer's side panels.
            stop_mujoco_process_event: Set to stop the server.
            data_proxies: Robot 0's proxies, which also carry the camera and sensor data.
            cameras_to_use: Robot 0's cameras to render.
            start_translation: Robot 0's spawn translation, or None to keep the scene's.
            start_rotation_quat: Robot 0's spawn orientation, or None to keep the scene's.
            viewer_track_body: Body for the viewer camera to follow.
            viewer_look_at_body: Body to aim the viewer's free camera at once.
            additional_robot_poses: Spawn poses of the robots after robot 0.
            additional_robot_proxies: Proxies of the robots after robot 0, one per pose.

        Returns:
            None.
        """
        server = cls(
            scene_xml_path,
            model,
            stop_mujoco_process_event,
            data_proxies,
            start_translation,
            start_rotation_quat,
            viewer_track_body,
            viewer_look_at_body,
            additional_robot_poses=additional_robot_poses,
            additional_robot_proxies=additional_robot_proxies,
        )
        server.run(
            show_viewer_ui=show_viewer_ui,
            camera_hz=camera_hz,
            cameras_to_use=cameras_to_use,
        )

    def __init__(
        self,
        scene_xml_path: str | None,
        model: MjModel | None,
        stop_mujoco_process_event: threading.Event,
        data_proxies: MujocoServerProxies,
        start_translation: list|None,
        start_rotation_quat: list|None,
        viewer_track_body: str|None = None,
        viewer_look_at_body: str|None = None,
        additional_robot_poses: list[RobotPose] | None = None,
        additional_robot_proxies: list[MujocoServerProxies] | None = None,
    ):
        """
        Initialize the Simulator handle with a scene
        Args:
            scene_xml_path: str, path to the scene xml file
            model: MjModel, Mujoco model object
            stop_mujoco_process_event: Set to stop the server.
            data_proxies: Robot 0's proxies, which also carry the camera and sensor data.
            start_translation: Robot 0's spawn translation, or None to keep the scene's.
            start_rotation_quat: Robot 0's spawn orientation, or None to keep the scene's.
            viewer_track_body: name of a body for the viewer camera to follow, or
                None to leave the camera at Mujoco's default framing of the whole
                scene. Only the passive viewer honours this. See
                MujocoServerPassive._track_body_with_viewer_camera().
            viewer_look_at_body: name of a body to aim the viewer's free camera at
                once, at startup, leaving it free afterwards. Only the passive
                viewer honours this, and viewer_track_body wins if both are given.
                See MujocoServerPassive._point_free_camera_at_body().
            additional_robot_poses: Spawn poses of further robots to attach to the
                scene, see `build_multi_robot_model()`. Needs `scene_xml_path`
                rather than a prebuilt `model`.
            additional_robot_proxies: One proxies object per robot after robot 0,
                for its `StretchMujocoSimulator` handle to talk to it through:
                one per pose, or one per extra robot already in a prebuilt
                `model` (see `count_robots()`).
        """
        additional_robot_poses = additional_robot_poses or []
        additional_robot_proxies = additional_robot_proxies or []

        if model is not None and scene_xml_path is not None:
            raise ValueError("You should not provide both a model and a scene_xml_path. Please provide only one.")

        if additional_robot_poses and model is not None:
            raise ValueError(
                "Additional robots are attached to a scene XML; they cannot be added to a prebuilt model."
            )

        if scene_xml_path is None:
            # Import here to avoid circular dependency
            from stretch4_mujoco import StretchMujocoSimulator
            scene_xml_path = StretchMujocoSimulator.get_scene_xml_path()

        if model is None:
            if additional_robot_poses:
                model = build_multi_robot_model(scene_xml_path, additional_robot_poses)
            else:
                model = MjModel.from_xml_path(scene_xml_path)

        # A prebuilt model may already hold several robots, see `count_robots()`.
        if count_robots(model) != 1 + len(additional_robot_proxies):
            raise ValueError(
                f"The model has {count_robots(model)} robot(s), but proxies were given for "
                f"{1 + len(additional_robot_proxies)}."
            )

        change_start_pose(model, name="stretch4", translation=start_translation, rotation_quat=start_rotation_quat)

        self.mjmodel = model

        self.mjdata = MjData(self.mjmodel)
        mujoco.mj_forward(self.mjmodel, self.mjdata)
        # Initialize position actuators to current positions to prevent initial slumping
        for i in range(self.mjmodel.na):
            if self.mjmodel.actuator_biastype[i] == 1: # position/affine actuators
                self.mjdata.ctrl[i] = self.mjdata.actuator(i).length[0]

        self._base_in_pos_motion = False

        self.viewer_track_body = viewer_track_body
        self.viewer_look_at_body = viewer_look_at_body

        self._stop_mujoco_process_event = stop_mujoco_process_event

        self.data_proxies = data_proxies

        self.physics_fps_counter = FpsCounter()

        self._last_wall_time = time.perf_counter()
        self._last_sim_time = 0.0

        self.sensor_manager = MujocoServerSensorManagerThreaded(
            sensor_hz=10,
            sensors_to_use=StretchSensors.from_mjmodel(self.mjmodel),
            mujoco_server=self,
        )

        self.control_rate_hz = 100.0
        self.physics_dt = self.mjmodel.opt.timestep
        self.physics_steps_per_control_step = int(1.0 / (self.control_rate_hz * self.physics_dt)) 
        print(f"Physics dt: {self.physics_dt}, Control rate: {self.control_rate_hz}Hz, "
              f"Physics steps per control step: {self.physics_steps_per_control_step}")

        # Built last: each robot reads the model, data and control rate above.
        all_proxies = [data_proxies, *additional_robot_proxies]
        self.robots: list[MujocoRobot] = [
            MujocoRobot(self, index, robot_name_prefix(index), proxies)
            for index, proxies in enumerate(all_proxies)
        ]

        signal.signal(signal.SIGTERM, lambda num, h: self.request_to_stop())
        signal.signal(signal.SIGINT, lambda num, h: self.request_to_stop())

    # -- Robot 0, for single-robot callers -----------------------------------

    @property
    def robot(self) -> MujocoRobot:
        """
        Robot 0, the robot the scene XML includes.

        Returns:
            The robot.
        """
        return self.robots[0]

    @property
    def robot_settings(self) -> dict:
        """
        Get robot 0's settings from config.py.

        Returns:
            The settings dict, see `MujocoRobot.robot_settings`.
        """
        return self.robot.robot_settings

    @property
    def use_diff_drive(self) -> bool:
        """
        Whether robot 0 has a differential drive base, i.e. is a Stretch 3.

        Returns:
            True for a diff drive base, False for an omni base.
        """
        return self.robot.use_diff_drive

    @property
    def is_parallel_gripper(self) -> bool:
        """
        Whether robot 0 carries the parallel gripper (PG4).

        Returns:
            True for the PG4, False otherwise.
        """
        return self.robot.is_parallel_gripper

    @property
    def base_controller(self) -> BaseController:
        """
        Robot 0's base controller.

        Returns:
            The base controller.
        """
        return self.robot.base_controller

    @property
    def joint_profiles(self) -> dict[str, TrapezoidalProfile]:
        """
        Robot 0's joint motion profiles, keyed by actuator name.

        Returns:
            The profiles.
        """
        return self.robot.joint_profiles

    @property
    def joint_profile_travel(self) -> dict[str, tuple[float, float]]:
        """
        How far each of robot 0's profiled actuators may travel.

        Returns:
            The (low, high) setpoint range, keyed by actuator name.
        """
        return self.robot.joint_profile_travel

    def _update_joint_profiles(self, dt: float) -> None:
        """
        Advance robot 0's joint profiles one control interval and write out the setpoints.

        Args:
            dt: The control interval, in seconds.

        Returns:
            None.
        """
        self.robot._update_joint_profiles(dt)

    @property
    def actuator_command_seq(self) -> dict[str, int]:
        """
        Robot 0's per-actuator command counters, see `MujocoRobot.actuator_command_seq`.

        Returns:
            The counters, keyed by actuator name.
        """
        return self.robot.actuator_command_seq

    @property
    def safe_motion_manager(self) -> SafeMotionManager:
        """
        Robot 0's safe motion manager.

        Returns:
            The safe motion manager.
        """
        return self.robot.safe_motion_manager

    def _measured_position(self, actuator_name: str) -> float:
        """
        Read one of robot 0's actuator positions.

        Args:
            actuator_name: The actuator name.

        Returns:
            The actuator length, in its ctrl units.
        """
        return self.robot._measured_position(actuator_name)

    def _set_actuator_position(
        self,
        actuator_name: str,
        pos: float,
        max_vel: float | None = None,
        max_accel: float | None = None,
    ) -> None:
        """
        Command one of robot 0's actuators to an absolute position.

        Args:
            actuator_name: The actuator name.
            pos: The goal position, in the actuator's ctrl units.
            max_vel: Velocity limit for this move, or None for the default.
            max_accel: Acceleration limit for this move, or None for the default.

        Returns:
            None.
        """
        self.robot._set_actuator_position(actuator_name, pos, max_vel, max_accel)

    def _set_actuator_velocity(
        self,
        actuator_name: str,
        vel: float,
        dt: float,
        max_accel: float | None = None,
    ) -> None:
        """
        Jog one of robot 0's actuators.

        Args:
            actuator_name: The actuator name.
            vel: The jog velocity, in ctrl units per second.
            dt: The control interval, used by actuators without a profile.
            max_accel: Acceleration limit for this jog, or None for the default.

        Returns:
            None.
        """
        self.robot._set_actuator_velocity(actuator_name, vel, dt, max_accel)

    def update_joint_limits(self) -> None:
        """
        Publish every robot's joint limits to its proxies.

        Returns:
            None.
        """
        for robot in self.robots:
            robot.update_joint_limits()


    def set_camera_manager(
        self,
        camera_hz: float,
        cameras_to_use: list[StretchCameras],
        *,
        use_camera_thread: bool,
        use_threadpool_executor: bool,
    ):
        """
        This should be called before trying to render offscreen cameras.

        If `use_camera_thread` is false, `self.camera_manager.pull_camera_data_at_camera_rate()` should be called on a UI thread.
        This is the recommended usage.

        If `use_camera_thread` is true, a thread will be spawned to call Renderer.render().
        This may not work on all platforms since rendering should happen on the main thread.
        This mode is mainly used with the Mujoco Managed Viewer, to avoid rendering on the physics thread.
        """
        if use_camera_thread or use_threadpool_executor:
            self.camera_manager = MujocoServerCameraManagerThreaded(
                use_camera_thread=use_camera_thread,
                use_threadpool_executor=use_threadpool_executor,
                camera_hz=camera_hz,
                cameras_to_use=cameras_to_use,
                mujoco_server=self,
            )
        else:
            self.camera_manager = MujocoServerCameraManagerSync(
                camera_hz=camera_hz,
                cameras_to_use=cameras_to_use,
                mujoco_server=self,
            )

    def run(
        self,
        show_viewer_ui: bool,
        camera_hz: float,
        cameras_to_use: list[StretchCameras],
    ):
        # self.__run_headless_simulation(camera_hz=camera_hz, cameras_to_use=cameras_to_use)
        self.__run_headless_simulation_with_physics_thread(
            camera_hz=camera_hz,
            cameras_to_use=cameras_to_use,
        )

    def _is_requested_to_stop(self):
        try:
            return self._stop_mujoco_process_event.is_set()
        except (EOFError, BrokenPipeError):
            # We likely lost connection to the main process if we've hit this.
            return True

    def request_to_stop(self):
        try:
            self._stop_mujoco_process_event.set()
        except (EOFError, BrokenPipeError):
            # We likely lost connection to the main process if we've hit this.
            ...

    def close(self) -> None:
        """
        Stop the camera and sensor threads and release renderers and camera frame segments.

        Returns:
            None.
        """
        self.request_to_stop()

        if isinstance(self.camera_manager, MujocoServerCameraManagerThreaded):
            self.camera_manager.cameras_thread.join()

        if isinstance(self.sensor_manager, MujocoServerSensorManagerThreaded):
            self.sensor_manager.sensors_thread.join()

        self.camera_manager.close()
        for robot in self.robots:
            robot.data_proxies.close_camera_frames()

    def _run_ui_simulation(self, show_viewer_ui: bool) -> None:
        """
        Run the simulation with the viewer
        """
        raise NotImplementedError(
            "This is headless mode. Use MujocoServerPassive or MujocoServerManaged to run the UI simulator."
        )

    def _physics_step(self, lock: contextlib.AbstractContextManager):
        """
        Calls mj_step multiple times and _ctrl_callback once.
        """
        with lock:
            # Run physics steps
            for _ in range(self.physics_steps_per_control_step):
                mujoco._functions.mj_step(self.mjmodel, self.mjdata)

            self._ctrl_callback(self.mjmodel, self.mjdata)

    def _physics_loop(
        self, lock: contextlib.AbstractContextManager, termination_check: Callable[[], bool]
    ):
        """
        A loop to use when starting physics in a thread, maintaining precise real-time synchronization.
        """
        target_period = 1.0 / self.control_rate_hz
        next_target_time = time.perf_counter()

        while termination_check():
            next_target_time += target_period
            self._physics_step(lock=lock)

            time_until_next = next_target_time - time.perf_counter()
            if time_until_next > 0.001:
                time.sleep(time_until_next - 0.0005)

            while time.perf_counter() < next_target_time:
                pass

            if next_target_time < time.perf_counter() - (target_period * 10):
                next_target_time = time.perf_counter()

        click.secho("Physics Loop has terminated.", fg="red")

    def __run_headless_simulation(
        self, camera_hz: float, cameras_to_use: list[StretchCameras]
    ) -> None:
        """
        Run the simulation without the viewer headless.

        Headless mode manages its own `set_camera_manager()` call.
        """
        print("Running headless simulation...")

        self.set_camera_manager(
            use_camera_thread=False,
            use_threadpool_executor=False,
            camera_hz=camera_hz,
            cameras_to_use=cameras_to_use,
        )

        target_period = 1.0 / self.control_rate_hz
        next_target_time = time.perf_counter()

        while not self._is_requested_to_stop():
            next_target_time += target_period
            self._physics_step(contextlib.nullcontext())
            self.camera_manager.pull_camera_data_at_camera_rate(is_sleep_until_ready=False)

            time_until_next = next_target_time - time.perf_counter()
            if time_until_next > 0.001:
                time.sleep(time_until_next - 0.0005)

            while time.perf_counter() < next_target_time:
                pass

            if next_target_time < time.perf_counter() - (target_period * 10):
                next_target_time = time.perf_counter()

        self.close()

    def __run_headless_simulation_with_physics_thread(
        self,
        camera_hz: float,
        cameras_to_use: list[StretchCameras],
    ) -> None:
        """
        Run the simulation without the viewer headless.

        Headless mode manages its own `set_camera_manager()` call.
        """
        print("Running headless simulation...")

        self.set_camera_manager(
            use_camera_thread=False,
            use_threadpool_executor=False,
            camera_hz=camera_hz,
            cameras_to_use=cameras_to_use,
        )

        physics_thread = threading.Thread(
            target=self._physics_loop,
            args=(self.camera_manager.camera_lock, lambda: not self._is_requested_to_stop()),
            daemon=True,
        )
        physics_thread.start()

        while not self._is_requested_to_stop():
            self.camera_manager.pull_camera_data_at_camera_rate(is_sleep_until_ready=True)

        physics_thread.join()
        self.close()

    def _ctrl_callback(self, model: MjModel, data: MjData) -> None:
        """
        Run one control cycle for every robot. Called after the physics steps.

        Args:
            model: The model being stepped.
            data: The data being stepped.

        Returns:
            None.
        """
        self.mjdata = data
        self.mjmodel = model

        if not self.mjdata or not self.mjdata.time:
            print("WARNING: no mujoco data to report")
            return

        self.physics_fps_counter.tick(sim_time=data.time)
        for robot in self.robots:
            robot.pull_status()
            self.push_command(robot.data_proxies.get_command(), robot)
            # Last, so a safe motion overrides the setpoints `push_command()` just
            # wrote rather than being overwritten by them. See `SafeMotion`.
            robot.safe_motion_manager.step()

        self._last_wall_time = time.perf_counter()
        self._last_sim_time = self.mjdata.time

    def pull_status(self) -> None:
        """
        Read robot 0's state from the simulator and publish it to its proxies.

        Returns:
            None.
        """
        self.robot.pull_status()

    def push_command(self, command_status: StatusCommand, robot: MujocoRobot | None = None) -> None:
        """
        Apply a robot's pending commands and step its controllers one control interval.

        Viewer flavours override this to handle the commands that act on the
        viewer rather than on the robot.

        Args:
            command_status: The robot's current command, from its proxies.
            robot: The robot to command, or None for robot 0.

        Returns:
            None.
        """
        (robot or self.robot).push_command(command_status)
