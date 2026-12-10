"""Tests for scenes with more than one robot.

The server-level tests drive `MujocoServer` in-process, stepping it by hand; the
client-level test runs the simulator in a headless process through the
`StretchMujocoSimulator.get_robot()` handles.
"""

import contextlib
import math
import multiprocessing
import threading

import mujoco
import numpy as np
import pytest

from stretch4_mujoco.datamodels.status_command import (
    CommandBaseVelocity,
    CommandKeyframe,
)
from stretch4_mujoco.enums.stretch_cameras import StretchCameras
from stretch4_mujoco.mujoco_server import MujocoServer, MujocoServerProxies
from stretch4_mujoco.multi_robot import (
    RobotPose,
    build_multi_robot_model,
    count_robots,
    robot_name_prefix,
)
from stretch4_mujoco.stretch4_mujoco_simulator import Stretch4MujocoSimulator

ROBOT_1_POSE = RobotPose(translation=[1.2, 0.6, 0.0])


@pytest.fixture()
def server():
    """
    A headless two-robot `MujocoServer` we can step by hand.

    Function scoped, so every test starts with both robots at rest.

    Returns:
        The server, with robot 1 at `ROBOT_1_POSE`.
    """
    manager = multiprocessing.Manager()
    server = MujocoServer(
        scene_xml_path=Stretch4MujocoSimulator.get_scene_xml_path(),
        model=None,
        stop_mujoco_process_event=threading.Event(),
        data_proxies=MujocoServerProxies.default(manager),
        start_translation=None,
        start_rotation_quat=None,
        additional_robot_poses=[ROBOT_1_POSE],
        additional_robot_proxies=[MujocoServerProxies.default(manager)],
    )
    yield server
    server.request_to_stop()
    manager.shutdown()


def step(server: MujocoServer, seconds: float) -> None:
    """
    Step the server's physics and control for a stretch of sim time.

    Args:
        server: The server to step.
        seconds: How much sim time to advance.

    Returns:
        None.
    """
    for _ in range(int(seconds * server.control_rate_hz)):
        server._physics_step(contextlib.nullcontext())


def send_command(server: MujocoServer, index: int, edit) -> None:
    """
    Edit one robot's command the way its `StretchMujocoSimulator` handle would.

    Args:
        server: The server.
        index: The robot to command.
        edit: Called with the robot's `StatusCommand` to modify it in place.

    Returns:
        None.
    """
    proxies = server.robots[index].data_proxies
    command = proxies.get_command()
    edit(command)
    proxies.set_command(command)


def test_robot_name_prefix():
    """Robot 0 keeps bare names; the others are namespaced."""
    assert robot_name_prefix(0) == ""
    assert robot_name_prefix(1) == "robot1/"
    with pytest.raises(ValueError):
        robot_name_prefix(-1)


def test_each_robot_gets_its_own_elements(server: MujocoServer):
    """Both robots have the full set of actuators, and their wheels touch the floor."""
    assert len(server.robots) == 2
    robot_0, robot_1 = server.robots

    assert set(robot_0.actuator_base_names.values()) == set(robot_1.actuator_base_names.values())
    assert not set(robot_0.actuator_base_names) & set(robot_1.actuator_base_names)
    assert set(robot_0.joint_profiles) == set(robot_1.joint_profiles)

    floor_id = mujoco.mj_name2id(server.mjmodel, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    paired = {
        mujoco.mj_id2name(server.mjmodel, mujoco.mjtObj.mjOBJ_GEOM, int(geom))
        for geom1, geom in zip(server.mjmodel.pair_geom1, server.mjmodel.pair_geom2)
        if geom1 == floor_id
    }
    for wheel in ("left_wheel_link", "right_wheel_link", "back_wheel_link"):
        assert wheel in paired
        assert robot_name_prefix(1) + wheel in paired

    assert robot_1.data_proxies.get_joint_limits() == robot_0.data_proxies.get_joint_limits()

    x, y, _ = robot_1.base_controller.get_base_pose()
    assert (x, y) == pytest.approx(ROBOT_1_POSE.translation[:2], abs=1e-3)


def test_joint_commands_move_only_their_robot(server: MujocoServer):
    """A lift and arm command to robot 1 leaves robot 0 where it was."""
    robot_0, robot_1 = server.robots
    step(server, 0.5)
    lift_0, arm_0 = robot_0._measured_position("lift"), robot_0._measured_position("arm")

    robot_1._set_actuator_position("lift", 0.8)
    robot_1._set_actuator_position("arm", 0.3)
    step(server, 4.0)

    assert robot_1._measured_position("lift") == pytest.approx(0.8, abs=0.01)
    assert robot_1._measured_position("arm") == pytest.approx(0.3, abs=0.01)
    assert robot_0._measured_position("lift") == pytest.approx(lift_0, abs=0.005)
    assert robot_0._measured_position("arm") == pytest.approx(arm_0, abs=0.005)

    status_1 = robot_1.data_proxies.get_status()
    status_0 = robot_0.data_proxies.get_status()
    assert status_1.lift.pos == pytest.approx(0.8, abs=0.01)
    assert status_0.lift.pos == pytest.approx(lift_0, abs=0.005)


def test_each_robot_has_its_own_keyframes(server: MujocoServer):
    """Attached robots bring their own, namespaced keyframes, and nothing else."""
    model = server.mjmodel
    assert sorted(model.key(i).name for i in range(model.nkey)) == [
        "home",
        "robot1/home",
        "robot1/stow",
        "stow",
    ]
    robot_0, robot_1 = server.robots
    for name in ("home", "stow"):
        assert robot_1._keyframe_targets(name) == pytest.approx(
            {
                actuator_id + model.nu // 2: target
                for actuator_id, target in robot_0._keyframe_targets(name).items()
            }
        )


def test_keyframe_homes_only_its_robot(server: MujocoServer):
    """Robot 1's home keyframe poses robot 1 and leaves robot 0 alone."""
    robot_0, robot_1 = server.robots
    home = server.mjmodel.keyframe("home").ctrl
    lift_home = float(home[server.mjmodel.actuator("lift").id])
    arm_home = float(home[server.mjmodel.actuator("arm").id])
    step(server, 0.5)
    lift_0 = robot_0._measured_position("lift")

    send_command(server, 1, lambda c: c.set_keyframe(CommandKeyframe(name="home", trigger=True)))
    step(server, 6.0)

    assert robot_1._measured_position("lift") == pytest.approx(lift_home, abs=0.01)
    assert robot_1._measured_position("arm") == pytest.approx(arm_home, abs=0.01)
    assert robot_0._measured_position("lift") == pytest.approx(lift_0, abs=0.005)


def test_base_velocity_drives_only_its_robot(server: MujocoServer):
    """Driving robot 1's base forward leaves robot 0's base in place."""
    robot_0, robot_1 = server.robots
    # An unhomed robot's base settles ~8 mm over its first second after spawning,
    # in a single-robot scene too, so let that finish before measuring.
    step(server, 2.0)
    start_0 = robot_0.base_controller.get_base_pose()
    start_1 = robot_1.base_controller.get_base_pose()

    send_command(
        server,
        1,
        lambda c: c.set_base_velocity(CommandBaseVelocity(v_x=0.2, v_y=0.0, omega=0.0, trigger=True)),
    )
    step(server, 2.0)
    send_command(
        server,
        1,
        lambda c: c.set_base_velocity(CommandBaseVelocity(v_x=0.0, v_y=0.0, omega=0.0, trigger=True)),
    )
    step(server, 1.0)

    moved_1 = np.linalg.norm(robot_1.base_controller.get_base_pose()[:2] - start_1[:2])
    moved_0 = np.linalg.norm(robot_0.base_controller.get_base_pose()[:2] - start_0[:2])
    assert moved_1 > 0.2
    assert moved_0 < 0.005


def test_other_robots_geoms_are_not_self_collision(server: MujocoServer):
    """Contact with the other robot cannot read as a self-collision."""
    robot_0, robot_1 = server.robots
    model = server.mjmodel
    for geom_id in range(model.ngeom):
        assert not (robot_0._is_robot_geom(geom_id) and robot_1._is_robot_geom(geom_id))
    assert any(robot_0._is_robot_geom(g) for g in range(model.ngeom))
    assert any(robot_1._is_robot_geom(g) for g in range(model.ngeom))


def test_overtilt_is_per_robot(server: MujocoServer):
    """Tilting robot 1 trips its overtilt safe motion and not robot 0's."""
    robot_0, robot_1 = server.robots
    free_joint = next(
        j
        for j in range(server.mjmodel.njnt)
        if server.mjmodel.jnt_bodyid[j] == robot_1.root_body_id
    )
    qadr = server.mjmodel.jnt_qposadr[free_joint]
    half = math.radians(15.0) / 2
    server.mjdata.qpos[qadr + 3 : qadr + 7] = [math.cos(half), math.sin(half), 0.0, 0.0]
    mujoco.mj_forward(server.mjmodel, server.mjdata)

    for robot in server.robots:
        robot.safe_motion_manager.step()

    overtilt = "safe_motion_overtilt_avoid"
    assert robot_1.safe_motion_manager.controllers[overtilt].status["in_overtilt"]
    assert not robot_0.safe_motion_manager.controllers[overtilt].status["in_overtilt"]
    assert robot_1.safe_motion_manager.overrides.is_freewheeling
    assert not robot_0.safe_motion_manager.overrides.is_freewheeling


def test_additional_robots_need_a_scene_xml():
    """A prebuilt model cannot have robots attached to it."""
    manager = multiprocessing.Manager()
    try:
        model = mujoco.MjModel.from_xml_path(Stretch4MujocoSimulator.get_scene_xml_path())
        with pytest.raises(ValueError):
            MujocoServer(
                scene_xml_path=None,
                model=model,
                stop_mujoco_process_event=threading.Event(),
                data_proxies=MujocoServerProxies.default(manager),
                start_translation=None,
                start_rotation_quat=None,
                additional_robot_poses=[ROBOT_1_POSE],
                additional_robot_proxies=[MujocoServerProxies.default(manager)],
            )
    finally:
        manager.shutdown()


@pytest.mark.requires_gl
def test_get_robot_controls_each_robot_through_the_client():
    """`sim.get_robot(1)` is a full simulator handle for the second robot."""
    sim = Stretch4MujocoSimulator(
        cameras_to_use=[StretchCameras.cam_gripper_se4_left_rgb],
        additional_robot_poses=[ROBOT_1_POSE],
    )
    sim.start(headless=True)
    try:
        robot_1 = sim
        robot_2 = sim.get_robot(1)
        assert isinstance(robot_2, Stretch4MujocoSimulator)
        assert sim.num_robots == 2
        assert sim.get_robot(0) is sim
        assert sim.get_robot(1) is robot_2
        assert robot_2.get_robot(0) is sim
        with pytest.raises(IndexError):
            sim.get_robot(2)

        robot_1.home()
        robot_2.home()

        lift_1 = robot_1.lift.status.pos
        robot_2.lift.move_to(0.9)
        robot_2.arm.move_to(0.25)
        robot_2.wait_command(timeout=15.0)
        assert robot_2.lift.status.pos == pytest.approx(0.9, abs=0.01)
        assert robot_2.arm.status.pos == pytest.approx(0.25, abs=0.01)
        assert robot_1.lift.status.pos == pytest.approx(lift_1, abs=0.005)

        x_1, y_1, _ = robot_1.get_base_pose()
        x_2, y_2, _ = robot_2.get_base_pose()
        assert (x_2, y_2) == pytest.approx(ROBOT_1_POSE.translation[:2], abs=0.05)
        robot_2.base.translate_by(0.2)
        robot_2.wait_command(timeout=15.0)
        assert robot_2.get_base_pose()[0] == pytest.approx(x_2 + 0.2, abs=0.02)
        assert robot_1.get_base_pose()[:2] == pytest.approx((x_1, y_1), abs=0.005)

        with pytest.raises(RuntimeError):
            robot_2.start()
        assert robot_2.is_running()
    finally:
        sim.stop()
    assert not robot_2.is_running()


@pytest.mark.requires_gl
def test_each_robot_renders_its_own_data_only_once_pulled():
    """Nothing is rendered for a robot until its data is pulled, and then it is its own."""
    camera = StretchCameras.cam_gripper_se4_left_rgb
    sim = Stretch4MujocoSimulator(cameras_to_use=[camera], additional_robot_poses=[ROBOT_1_POSE])
    sim.start(headless=True)
    try:
        robot_1, robot_2 = sim, sim.get_robot(1)
        # Give the sim time to have rendered something, had anything asked.
        robot_1.wait_command(timeout=1.0)
        for robot in (robot_1, robot_2):
            assert robot.data_proxies.get_cameras().time == 0
            assert robot.data_proxies.get_sensors().time == 0
            assert robot.data_proxies.get_lidar_points() == {}

        frame_2 = robot_2.pull_camera_data().get_camera_data(camera)
        assert robot_1.data_proxies.get_cameras().time == 0

        frame_1 = robot_1.pull_camera_data().get_camera_data(camera)
        assert frame_1.shape == frame_2.shape
        assert np.abs(frame_1.astype(float) - frame_2.astype(float)).mean() > 1.0

        assert robot_2.pull_sensor_data().time > 0
        assert robot_1.data_proxies.get_sensors().time == 0
        assert len(robot_2.pull_line_sensor_points()) == 6

        lidar_2 = robot_2.pull_lidar_points()
        assert robot_1.data_proxies.get_lidar_points() == {}
        assert len(lidar_2["left"]) > 1000 and len(lidar_2["right"]) > 1000
        # Expressed in robot 2's own base frame, so the cloud surrounds the origin
        # rather than robot 2's spot in the world.
        centroid = np.concatenate([lidar_2["left"], lidar_2["right"]]).mean(axis=0)
        assert np.linalg.norm(centroid[:2]) < np.linalg.norm(ROBOT_1_POSE.translation[:2])
    finally:
        sim.stop()


def test_prebuilt_multi_robot_model_gets_a_handle_per_robot():
    """A model that already holds several robots gets a handle for each."""
    model = build_multi_robot_model(
        Stretch4MujocoSimulator.get_scene_xml_path(), [ROBOT_1_POSE, RobotPose([1.2, -0.6, 0.0])]
    )
    assert count_robots(model) == 3
    sim = Stretch4MujocoSimulator(model=model)
    assert sim.num_robots == 3
    assert sim.get_robot(2).robot_index == 2
    with pytest.raises(ValueError):
        Stretch4MujocoSimulator(model=model, additional_robot_poses=[ROBOT_1_POSE])
