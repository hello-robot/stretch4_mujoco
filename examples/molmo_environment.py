"""
Run Stretch 4 inside a MolmoSpaces scene (https://github.com/allenai/molmospaces).

MolmoSpaces builds a scene as a `mujoco.MjSpec`, attaches a robot into it, and
compiles the result. Their `examples/add_robot` (xarm7) shows the pattern:

    spec = MjSpec.from_file(scene_xml)
    Robot.add_robot_to_scene(robot_config, spec, prefix="robot_0/", pos=..., quat=...)
    model = spec.compile()

This example does the same for the Stretch 4 MJCF that
`stretch4_mujoco/models/stretch_4/mjcf_generator.py` generates, then hands the
compiled `MjModel` to `Stretch4MujocoSimulator(model=...)` so the usual
stretch4_mujoco control/camera/lidar API drives the robot inside the house.

`add_stretch_to_scene()` below is deliberately shaped like MolmoSpaces'
`Robot.add_robot_to_scene()` classmethod, so it can be lifted into a
`StretchRobot(Robot)` subclass if you later want to run Stretch through their
datagen pipeline instead of through `Stretch4MujocoSimulator`.

With --num_robots N the house gets N robots side by side, robot 0 at the spawn
point and the rest `--robot_spacing` apart to its left. `sim.get_robot(i)` drives
robot i, and --keyboard/--gamepad switch between them (Tab, or RT + D-pad right);
the camera and lidar views follow the robot being driven.

Requires the Linux-only `molmo` extra: `uv pip install -e ".[molmo]"`.

Usage:
    # A scene from a MolmoSpaces house dataset (downloads assets on first use)
    python -m examples.molmo_environment --dataset procthor-10k --house-index 0

    # Or any scene XML on disk
    python -m examples.molmo_environment --scene /path/to/scene.xml

    # With the parallel gripper (PG4) instead of the standard gripper (SG4)
    python -m examples.molmo_environment --parallel_gripper

    # Two robots, driven one at a time from the keyboard
    python -m examples.molmo_environment --num_robots 2 --keyboard
"""

import re
import time
from pathlib import Path

import click
import cv2
import numpy as np
from mujoco import MjModel, MjSpec, MjsBody

from examples.camera_feeds import show_camera_feeds_sync
from examples.rerun_utils import RerunLogger
from stretch4_mujoco.multi_robot import attach_robot, robot_name_prefix
from stretch4_mujoco.sim_teleop import highlight_active_robot
from stretch4_mujoco.stretch4_mujoco_simulator import Stretch4MujocoSimulator

# The wheel contact pairs in models/stretch_4/contact.xml are written against a
# geom named "floor" (the one in models/room_scene/room_scene.xml). A MolmoSpaces
# house has its own floors, so those pairs get retargeted at attach time.
STRETCH_FLOOR_GEOM = "floor"

# `molmo_spaces/housegen/builder.py`'s `add_room()` names each room's floor
# mesh geom "room_<id>_visual_0".
ROOM_FLOOR_GEOM_PATTERN = re.compile(r"^room_(\d+)_visual_0$")


def find_largest_room_spawn_xy(spec: MjSpec) -> tuple[float, float] | None:
    """
    Find a point inside the largest room of a MolmoSpaces house, in scene xy.

    A procthor house is not generally centered on the scene origin, so
    defaulting the robot's spawn x/y to (0, 0) -- as if the scene origin were
    always inside the house -- can spawn it outside the building entirely.

    housegen's `add_room()` positions each room's floor geom (named
    "room_<id>_visual_0") with `pos=[0, 0, room_z]` relative to a body that is
    otherwise left at the world origin. MuJoCo's mesh compiler recenters a
    mesh around its own centroid and folds the offset into the compiled
    `geom_pos`, so after compiling, `geom_pos[:2]` for a room's floor mesh is
    already a point at that room's centroid, in scene world coordinates.

    Returns None if the scene has no MolmoSpaces room floor meshes (e.g. a
    bare, non-MolmoSpaces scene XML), so callers can fall back to their own
    default.
    """
    model = spec.compile()

    best_xy = None
    best_area = -1.0
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name
        if not name or not ROOM_FLOOR_GEOM_PATTERN.match(name):
            continue
        # geom_aabb is [center_x, center_y, center_z, half_x, half_y, half_z]
        # in the geom's own (mesh-inertia-aligned) frame, which generally
        # doesn't line up with world xy -- but since a floor mesh is flat,
        # its two largest half-extents approximate the room's footprint
        # regardless of that frame's orientation.
        half_extents = sorted(model.geom_aabb[geom_id][3:], reverse=True)
        area = 4.0 * half_extents[0] * half_extents[1]
        if area > best_area:
            best_area = area
            best_xy = (float(model.geom_pos[geom_id][0]), float(model.geom_pos[geom_id][1]))
    return best_xy


def resolve_spawn_position(
    spec: MjSpec, x: float | None, y: float | None, z: float
) -> list[float]:
    """
    Fill in unset x/y spawn coordinates from the scene's largest room, if any.

    x and y default to None (rather than 0.0) on the CLI specifically so this
    can tell "the user wants the origin" apart from "let the scene pick a
    spawn point that's actually inside the house".
    """
    if x is not None and y is not None:
        return [x, y, z]

    room_xy = find_largest_room_spawn_xy(spec)
    if room_xy is None:
        if x is None and y is None:
            click.secho(
                "No MolmoSpaces room floor meshes found in the scene; "
                "defaulting spawn x/y to 0.0. Pass --x/--y explicitly if the "
                "robot spawns outside the scene.",
                fg="yellow",
            )
        room_xy = (0.0, 0.0)
    else:
        click.secho(
            f"Defaulting spawn to the largest room's centroid: x={room_xy[0]:.2f}, "
            f"y={room_xy[1]:.2f}. Pass --x/--y to override.",
            fg="yellow",
        )
    return [x if x is not None else room_xy[0], y if y is not None else room_xy[1], z]


def find_floor_geoms(spec: MjSpec) -> list[str]:
    """
    Return the names of the geoms in a MolmoSpaces scene that the robot drives on.

    MolmoSpaces' housegen (`molmo_spaces/housegen/builder.py`) gives a house one
    colliding ground plane, named "floor", built from its `__STRUCTURAL_MJT__`
    class. Conveniently that is the same name the Stretch contact pairs already
    use, so on a stock house this usually finds exactly one geom and the
    retargeting below is a no-op.

    Note that the per-room floor meshes ("room_<id>_visual_0") are deliberately
    *not* matched. Despite being what `molmo_spaces/utils/scene_maps.py` scans to
    render its walkable-area maps, they are built from the `__VISUAL_MJT__` class
    (contype=0, conaffinity=0, mass=1e-8) and are pure decoration. Pairing a
    wheel against one would be worse than useless: an explicit `<pair>` bypasses
    contype/conaffinity filtering, so it would resurrect collisions with a mesh
    the scene intends to be non-physical.
    """
    floor_geoms = []
    for geom in spec.geoms:
        name = geom.name
        if not name or not name.startswith(STRETCH_FLOOR_GEOM):
            continue
        if geom.contype == 0 and geom.conaffinity == 0:
            continue  # visual-only, see above
        floor_geoms.append(name)
    return floor_geoms


def apply_stretch_solver_options(spec: MjSpec, robot_spec: MjSpec) -> None:
    """
    Copy the solver settings the Stretch model is tuned for onto the scene.

    `MjSpec` attachment merges model elements only -- `<option>` stays whatever
    the scene declared -- but the anisotropic wheel friction is only faithfully
    reproduced under an elliptic friction cone with a high `impratio`. These are
    the values from models/stretch_4/defaults.xml. MolmoSpaces scenes are already
    elliptic with `impratio=10`, so this mostly just raises the impedance ratio.
    """
    spec.option.cone = robot_spec.option.cone
    spec.option.impratio = robot_spec.option.impratio
    spec.option.noslip_iterations = robot_spec.option.noslip_iterations
    spec.option.integrator = robot_spec.option.integrator
    spec.option.enableflags |= robot_spec.option.enableflags


def add_stretch_to_scene(
    spec: MjSpec,
    pos: list[float],
    quat: list[float],
    robot_xml_path: str | None = None,
    floor_geom_names: list[str] | None = None,
    match_solver_options: bool = True,
    tool_name: str | None = None,
    prefix: str = "",
) -> MjsBody:
    """
    Attach the generated Stretch 4 MJCF to a MolmoSpaces scene spec, in place.

    Mirrors MolmoSpaces' `Robot.add_robot_to_scene()`, with two Stretch-specific
    departures from their xarm7 example:

    1. No mocap base body. xarm7 is a fixed arm that gets teleported by a mocap
       body; Stretch is a mobile base whose root body carries a freejoint and is
       driven by its wheels, and a free-jointed body cannot hang off a mocap
       body. The root is attached straight to a worldbody frame instead.
    2. Robot 0 is attached with an empty name prefix, where MolmoSpaces would
       pass "robot_0/", and robot `i` with "robot{i}/" (see
       `stretch4_mujoco.multi_robot.robot_name_prefix()`). That is the naming
       `Stretch4MujocoSimulator` expects: robot 0 under bare names, each further
       robot reached through `sim.get_robot(i)`. The scene must not already use
       the robot's bare names.

    The omniwheel contact pairs are retargeted from the "floor" geom the Stretch
    MJCF is written against onto the scene's own floors, see
    `multi_robot.attach_robot()`. Without them the base drives like a cart.

    Args:
        spec: the MolmoSpaces scene spec to attach into.
        pos: robot spawn position in the scene, [x, y] or [x, y, z].
        quat: robot spawn orientation as a MuJoCo [w, x, y, z] quaternion.
        robot_xml_path: Stretch MJCF to attach. Defaults to the freshly generated
            one from `Stretch4MujocoSimulator.get_robot_xml_path()`.
        floor_geom_names: scene geoms to treat as drivable floor. Defaults to
            `find_floor_geoms(spec)`.
        match_solver_options: overwrite the scene's `<option>` with the Stretch
            model's, see `apply_stretch_solver_options()`.
        tool_name: the stretch4_urdf tool to generate the Stretch with, or None
            for the standard gripper (SG4). Ignored if `robot_xml_path` is given.
        prefix: the robot's name prefix, see `robot_name_prefix()`.

    Returns:
        The attached root body.

    Raises:
        RuntimeError: If the scene has no floor geoms to drive on.
    """
    if robot_xml_path is None:
        # Regenerates the MJCF from the URDF via mjcf_generator.generate_mjcf().
        robot_xml_path = Stretch4MujocoSimulator.get_robot_xml_path(tool_name)
    if floor_geom_names is None:
        floor_geom_names = find_floor_geoms(spec)
    if not floor_geom_names:
        raise RuntimeError(
            "No floor geoms found in the scene, so the omniwheel contact pairs cannot be "
            "retargeted. Pass --floor-geom explicitly (repeatable)."
        )

    if match_solver_options:
        apply_stretch_solver_options(spec, MjSpec.from_file(str(robot_xml_path)))

    return attach_robot(
        spec,
        prefix,
        pos,
        quat,
        robot_xml_path=str(robot_xml_path),
        floor_geom_names=floor_geom_names,
    )


def spawn_poses(
    pos: list[float], quat: list[float], num_robots: int, spacing: float
) -> list[list[float]]:
    """
    Place robots side by side, starting at robot 0's spawn and stepping to its left.

    Args:
        pos: Robot 0's spawn position, [x, y, z].
        quat: The robots' shared spawn orientation, as a MuJoCo [w, x, y, z] quaternion.
        num_robots: How many robots to place.
        spacing: Distance between neighbouring robots, in metres.

    Returns:
        One [x, y, z] spawn position per robot, robot 0's first.
    """
    w, x, y, z = quat
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    # The robot's +y (left) in the world frame.
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    return [list(np.asarray(pos, dtype=float) + index * spacing * left) for index in range(num_robots)]


def build_model(
    scene_xml_path: str,
    x: float | None,
    y: float | None,
    z: float,
    quat: list[float],
    floor_geom_names: list[str] | None = None,
    match_solver_options: bool = True,
    write_to_file: str | None = None,
    tool_name: str | None = None,
    num_robots: int = 1,
    robot_spacing: float = 1.0,
) -> MjModel:
    """
    Load a MolmoSpaces scene, attach one or more Stretch 4 robots to it, and compile it.

    x/y may be None to auto-spawn in the scene's largest room, see
    `resolve_spawn_position()`. Further robots stand `robot_spacing` apart to
    robot 0's left, see `spawn_poses()`; nothing checks that the spot is free.

    Args:
        scene_xml_path: The MolmoSpaces (or any) scene XML.
        x: Robot 0's spawn x, or None for the largest room's centroid.
        y: Robot 0's spawn y, or None for the largest room's centroid.
        z: Robot 0's spawn z.
        quat: The robots' spawn orientation, as a MuJoCo [w, x, y, z] quaternion.
        floor_geom_names: Scene geoms to drive on. Defaults to `find_floor_geoms()`.
        match_solver_options: Overwrite the scene's `<option>` with the Stretch model's.
        write_to_file: Also write the combined scene XML here.
        tool_name: The stretch4_urdf tool to build the robots with, or None for the SG4.
        num_robots: How many robots to attach.
        robot_spacing: Distance between neighbouring robots, in metres.

    Returns:
        A model ready for `Stretch4MujocoSimulator(model=...)`, which gives each
        robot after robot 0 a handle through `sim.get_robot(i)`.
    """
    spec = MjSpec.from_file(str(scene_xml_path))

    pos = resolve_spawn_position(spec, x, y, z)

    # Generated once: every robot is the same robot.
    robot_xml_path = Stretch4MujocoSimulator.get_robot_xml_path(tool_name)

    for index, robot_pos in enumerate(spawn_poses(pos, quat, num_robots, robot_spacing)):
        add_stretch_to_scene(
            spec,
            pos=robot_pos,
            quat=quat,
            robot_xml_path=robot_xml_path,
            floor_geom_names=floor_geom_names,
            match_solver_options=match_solver_options and index == 0,
            prefix=robot_name_prefix(index),
        )

    model = spec.compile()

    if write_to_file is not None:
        Path(write_to_file).write_text(spec.to_xml())
        click.secho(f"Wrote combined scene to {write_to_file}", fg="green")

    return model


def resolve_molmospaces_scene(dataset: str, split: str, house_index: int, variant: str) -> str:
    """
    Look up a house from a MolmoSpaces dataset and install its assets locally.

    Requires molmospaces to be installed; the scene and its object/grasp archives
    are downloaded into the MolmoSpaces resource cache on first use.
    """
    try:
        from molmo_spaces.molmo_spaces_constants import get_scenes
        from molmo_spaces.utils.lazy_loading_utils import (
            install_scene_with_objects_and_grasps_from_path,
        )
    except ImportError as e:
        raise click.ClickException(
            "MolmoSpaces is not installed, so --dataset cannot be resolved. Either install it\n"
            '  pip install ".[molmo]"\n'
            "or point --scene at a scene XML on disk."
        ) from e

    houses = get_scenes(dataset, split=split)[split]
    if house_index not in houses or houses[house_index] is None:
        raise click.ClickException(
            f"House {house_index} is not available in {dataset}/{split}. "
            f"Available indices: {sorted(i for i, h in houses.items() if h is not None)[:20]}..."
        )

    house = houses[house_index]
    # Older dataset indices map an index straight to a path, newer ones map it to
    # a {variant: path} dict ("base", "ceiling", "map", ...).
    if isinstance(house, dict):
        if house.get(variant) is None:
            available = [v for v, p in house.items() if p is not None]
            raise click.ClickException(
                f"Variant '{variant}' unavailable for house {house_index}. Available: {available}"
            )
        scene_path = house[variant]
    else:
        scene_path = house

    click.secho(f"Installing MolmoSpaces scene assets for {scene_path}...", fg="yellow")
    install_scene_with_objects_and_grasps_from_path(str(scene_path))
    return str(scene_path)


@click.command()
@click.option("--scene", type=str, default=None, help="Path to a scene XML. Overrides --dataset.")
@click.option("--dataset", type=str, default="procthor-10k", help="MolmoSpaces house dataset")
@click.option("--split", type=str, default="train", help="Dataset split")
@click.option("--house-index", type=int, default=0, help="House index within the split")
@click.option(
    "--variant",
    type=str,
    default="base",
    help="House variant. 'base' omits the ceiling, which keeps the scene viewable from above.",
)
@click.option(
    "--x",
    type=float,
    default=None,
    help="Robot spawn x, in scene coordinates. Defaults to the centroid of the "
    "scene's largest room.",
)
@click.option(
    "--y",
    type=float,
    default=None,
    help="Robot spawn y, in scene coordinates. Defaults to the centroid of the "
    "scene's largest room.",
)
@click.option(
    "--z",
    type=float,
    default=0.0,
    help="Robot spawn z. The MJCF already lifts the wheels onto z=0, so raise this only "
    "if the scene's floor sits above the origin.",
)
@click.option("--yaw", type=float, default=0.0, help="Robot spawn yaw about +z, in radians")
@click.option(
    "--num_robots",
    type=click.IntRange(min=1),
    default=1,
    help="How many robots to spawn, side by side to the left of robot 0.",
)
@click.option(
    "--robot_spacing",
    type=float,
    default=1.0,
    help="Distance between neighbouring robots, in metres. Not checked against walls "
    "or furniture, so pass --x/--y/--yaw to place them somewhere clear.",
)
@click.option(
    "--floor-geom",
    type=str,
    multiple=True,
    help="Scene geom to treat as drivable floor for the omniwheel contact pairs. "
    "Repeatable. Defaults to auto-detection by MolmoSpaces naming convention.",
)
@click.option(
    "--match-solver-options/--keep-scene-solver-options",
    default=True,
    help="Overwrite the scene's <option> with the values the Stretch model is tuned for.",
)
@click.option("--write-to-file", type=str, default=None, help="Write the combined scene XML here")
@click.option(
    "--parallel_gripper",
    is_flag=True,
    help="Use the parallel gripper (PG4) instead of the standard Stretch 4 gripper (SG4).",
)
@click.option("--headless", is_flag=True, help="Run without the MuJoCo viewer")
@click.option("--keyboard", is_flag=True, help="Drive the robot with the keyboard (WASDQE, ...)")
@click.option("--gamepad", is_flag=True, help="Drive the robot with an Xbox-style gamepad")
@click.option(
    "--imagery/--no_imagery",
    default=True,
    help="Show all the cameras' imagery. On by default; pass --no_imagery to skip rendering them.",
)
@click.option(
    "--lidar/--no_lidar",
    default=True,
    help="Show the lidar point cloud in Rerun. On by default; pass --no_lidar to skip it.",
)
@click.option(
    "--opencv",
    is_flag=True,
    help="Show camera imagery in OpenCV windows instead of Rerun.",
)
@click.option(
    "--show_metrics",
    is_flag=True,
    help="Print the physics/camera fps and sim-to-real time ratio to the cli.",
)
def main(
    scene: str | None,
    dataset: str,
    split: str,
    house_index: int,
    variant: str,
    x: float | None,
    y: float | None,
    z: float,
    yaw: float,
    num_robots: int,
    robot_spacing: float,
    floor_geom: tuple[str, ...],
    match_solver_options: bool,
    write_to_file: str | None,
    parallel_gripper: bool,
    headless: bool,
    keyboard: bool,
    gamepad: bool,
    imagery: bool,
    lidar: bool,
    opencv: bool,
    show_metrics: bool,
) -> None:
    """
    Load a MolmoSpaces house with one or more Stretch 4 robots in it, and drive them.

    \f
    Args:
        scene: Path to a scene XML, overriding the dataset.
        dataset: MolmoSpaces house dataset.
        split: Dataset split.
        house_index: House index within the split.
        variant: House variant.
        x: Robot 0's spawn x, or None for the largest room's centroid.
        y: Robot 0's spawn y, or None for the largest room's centroid.
        z: Robot 0's spawn z.
        yaw: The robots' spawn yaw, in radians.
        num_robots: How many robots to spawn.
        robot_spacing: Distance between neighbouring robots, in metres.
        floor_geom: Scene geoms to drive on, or empty to auto-detect.
        match_solver_options: Overwrite the scene's <option> with the Stretch model's.
        write_to_file: Also write the combined scene XML here.
        parallel_gripper: Use the parallel gripper (PG4).
        headless: Run without the viewer.
        keyboard: Drive the robots from the keyboard.
        gamepad: Drive the robots from a gamepad.
        imagery: Show the driven robot's cameras.
        lidar: Show the driven robot's lidar point cloud.
        opencv: Show imagery in OpenCV windows instead of Rerun.
        show_metrics: Show the physics/camera fps and sim-to-real ratio.

    Returns:
        None.
    """
    if keyboard and gamepad:
        raise click.UsageError("Pass at most one of --keyboard/--gamepad.")

    tool_name = Stretch4MujocoSimulator.PARALLEL_GRIPPER_TOOL_NAME if parallel_gripper else None

    scene_xml_path = scene or resolve_molmospaces_scene(dataset, split, house_index, variant)

    model = build_model(
        scene_xml_path=scene_xml_path,
        x=x,
        y=y,
        z=z,
        quat=[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)],
        floor_geom_names=list(floor_geom) or None,
        match_solver_options=match_solver_options,
        write_to_file=write_to_file,
        tool_name=tool_name,
        num_robots=num_robots,
        robot_spacing=robot_spacing,
    )

    rerun_logger = RerunLogger()

    cameras_to_use = Stretch4MujocoSimulator.get_rgb_cameras() if imagery else []

    sim = Stretch4MujocoSimulator(
        model=model,
        cameras_to_use=cameras_to_use,
        camera_hz=10.0 if lidar else 30.0,
        tool_name=tool_name,
    )
    sim.start(headless=headless, viewer_look_at_body="stretch4")

    if lidar or ((imagery or show_metrics) and not opencv):
        # With --opencv the frames go to OpenCV windows, so Rerun shouldn't lay
        # out camera panels that will never receive an image.
        rerun_logger.init_rerun(
            use_stretch_3=False, cameras_to_use=[] if opencv else cameras_to_use
        )

    robots = [sim.get_robot(index) for index in range(sim.num_robots)]
    # The robot whose cameras and lidar are shown, kept in step with the teleop.
    active_robot = [sim]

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

    teleop = None
    if keyboard:
        from stretch4_mujoco.sim_teleop import KeyboardTeleop, print_keyboard_help

        print_keyboard_help()
        teleop = KeyboardTeleop(sim, robots=robots, on_robot_switched=on_robot_switched)
    elif gamepad:
        from stretch4_mujoco.sim_teleop import GamepadTeleop

        teleop = GamepadTeleop(sim, robots=robots, on_robot_switched=on_robot_switched)
    if teleop is not None:
        if len(robots) > 1:
            highlight_active_robot(robots, 0)
        teleop.start()

    try:
        while sim.is_running():
            if not imagery:
                # `pull_camera_data()` is what paces this loop, so without it the
                # loop has to pace itself.
                time.sleep(0.05)

            robot = active_robot[0]
            camera_data = None
            if imagery:
                if opencv:
                    show_camera_feeds_sync(robot, show_metrics)
                else:
                    camera_data = robot.pull_camera_data()
                    rerun_logger.update_camera_images(camera_data)

            if show_metrics and not (imagery and opencv):
                status = robot.pull_status()
                metrics = {"physics_fps": status.fps}
                if camera_data is not None:
                    metrics["camera_fps"] = camera_data.fps
                rerun_logger.update_metrics(
                    metrics, message=status.sim_to_real_time_ratio_msg
                )

            if lidar:
                rerun_logger.update_pointcloud_viz(robot.pull_lidar_points(), "world/lidar_points")
    except KeyboardInterrupt:
        pass
    finally:
        rerun_logger.stop()
        if teleop is not None:
            teleop.stop()
        sim.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
