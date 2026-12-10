"""
Build scenes with more than one Stretch in them.

Robot 0 is whatever robot the scene XML already includes, under its bare element
names ("stretch4", "lift", "base_link", ...), so every single-robot code path keeps
working unchanged. Each additional robot is attached with `mujoco.MjSpec` under a
name prefix, `robot{index}/`, which keeps its actuators, joints, sensors, cameras,
materials and keyframes ("robot1/home") distinct from robot 0's.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
from mujoco import MjModel, MjsBody, MjSpec

# The name `mjcf_generator.generate_mjcf()` gives the robot's root, free-jointed body.
ROBOT_ROOT_BODY = "stretch4"

# The omniwheel contact pairs in models/stretch_4/contact.xml are written against
# this scene geom, see `_retarget_floor_pairs()`.
FLOOR_GEOM = "floor"

# The robot wrapper `Stretch4MujocoSimulator.get_robot_xml_path()` generates, which
# the bundled scenes include as robot 0. Resolved from this file rather than from
# `utils.models_path`, which can point elsewhere in a spawned process (e.g. under
# pytest, where the repo root is itself importable as `stretch4_mujoco`).
DEFAULT_ROBOT_XML_PATH = str(Path(__file__).parent / "models" / "stretch_4" / "stretch_4_dynamic.xml")


@dataclass
class RobotPose:
    """
    Where to spawn an additional robot in the scene.

    Attributes:
        translation: Spawn position (x, y, z) in the world frame, in metres. The
            robot MJCF already lifts the wheels onto z=0, so z is normally 0.
        rotation_quat: Spawn orientation as a MuJoCo (w, x, y, z) quaternion, or
            None to face along world +x like robot 0 does by default.
    """

    translation: list[float]
    rotation_quat: list[float] | None = None


def robot_name_prefix(index: int) -> str:
    """
    Return the element-name prefix of a robot in a multi-robot scene.

    Args:
        index: The robot index. 0 is the robot the scene XML includes itself.

    Returns:
        An empty string for robot 0, and "robot{index}/" for every other robot.
    """
    if index < 0:
        raise ValueError(f"Robot index must be non-negative, got {index}.")
    return "" if index == 0 else f"robot{index}/"


def count_robots(mjmodel: MjModel) -> int:
    """
    Count the robots in a compiled model.

    Robots are numbered as `build_multi_robot_model()` and `attach_robot()` name
    them: robot 0's root body is "stretch4", robot `i`'s is "robot{i}/stretch4".

    Args:
        mjmodel: The compiled model.

    Returns:
        The number of consecutively numbered robots, 0 if the model has no robot 0.
    """
    count = 0
    while (
        mujoco.mj_name2id(
            mjmodel, mujoco.mjtObj.mjOBJ_BODY, robot_name_prefix(count) + ROBOT_ROOT_BODY
        )
        != -1
    ):
        count += 1
    return count


def _retarget_floor_pairs(
    scene_spec: MjSpec, robot_spec: MjSpec, prefix: str, floor_geom_names: list[str]
) -> None:
    """
    Move the robot's floor contact pairs from the robot spec onto the scene spec.

    The pairs give the omniwheels their anisotropic friction, so the base drives
    like an omni base rather than a cart; they cannot be dropped. An explicit
    `<pair>` also bypasses contype/conaffinity filtering, so the wheels touch every
    floor listed. In the robot spec the pairs reference a "floor" geom, which the
    robot spec does not have (and which an attached robot would look up as
    "{prefix}floor"). So they are removed from the robot spec before attaching, and
    re-created on the scene spec against each named floor and the prefixed robot geom.

    Args:
        scene_spec: The scene being built. Gains one pair per removed pair and floor.
        robot_spec: The robot about to be attached. Loses its floor pairs.
        prefix: The prefix the robot is attached under.
        floor_geom_names: The scene geoms the robot drives on.

    Returns:
        None.

    Raises:
        ValueError: If the robot spec has no floor pairs to retarget.
    """
    templates = [pair for pair in robot_spec.pairs if pair.geomname1 == FLOOR_GEOM]
    if not templates:
        raise ValueError(
            f"No contact pairs against '{FLOOR_GEOM}' found in the Stretch MJCF. "
            "models/stretch_4/contact.xml is expected to define them for the omniwheels."
        )
    for template in templates:
        for floor_geom_name in floor_geom_names:
            pair = scene_spec.add_pair()
            pair.geomname1 = floor_geom_name
            pair.geomname2 = prefix + template.geomname2
            pair.condim = template.condim
            pair.friction = template.friction
            pair.solref = template.solref
            pair.solreffriction = template.solreffriction
            pair.solimp = template.solimp
            pair.margin = template.margin
            pair.gap = template.gap
        robot_spec.delete(template)


def attach_robot(
    scene_spec: MjSpec,
    prefix: str,
    pos: list[float],
    quat: list[float] | None = None,
    robot_xml_path: str = DEFAULT_ROBOT_XML_PATH,
    floor_geom_names: list[str] | None = None,
) -> MjsBody:
    """
    Attach a Stretch to a scene spec, in place, under a name prefix.

    The robot spec is compiled before it is attached: MuJoCo only namespaces a
    child's keyframes once they are compiled, so the robot arrives with its own
    "{prefix}home" and "{prefix}stow" keyframes.

    Args:
        scene_spec: The scene to attach the robot to.
        prefix: The robot's element-name prefix, see `robot_name_prefix()`. Empty
            only for robot 0 of a scene that does not include a robot itself.
        pos: Spawn position, [x, y] or [x, y, z], in the world frame.
        quat: Spawn orientation as a MuJoCo (w, x, y, z) quaternion, or None for identity.
        robot_xml_path: The robot wrapper XML to attach. Defaults to the one
            `get_robot_xml_path()` generates.
        floor_geom_names: The scene geoms the omniwheels drive on. Defaults to "floor".

    Returns:
        The attached root body.

    Raises:
        ValueError: If a floor geom is missing from the scene.
    """
    floor_geom_names = floor_geom_names or [FLOOR_GEOM]
    for floor_geom_name in floor_geom_names:
        if scene_spec.geom(floor_geom_name) is None:
            raise ValueError(
                f"The scene has no '{floor_geom_name}' geom for the robot's omniwheels to drive on."
            )

    robot_spec = MjSpec.from_file(robot_xml_path)
    _retarget_floor_pairs(scene_spec, robot_spec, prefix, floor_geom_names)
    # The scene and robot both call their root default class "main". That
    # compiles, but serializes to a second unnamed <default> that MuJoCo will not
    # read back ("empty class name"), so `spec.to_xml()` would write a scene
    # nobody can open. Elements point at their default rather than naming it, so
    # the compiled model is unchanged.
    robot_spec.default.name = "stretch_main"
    robot_spec.compile()

    pos = list(pos) + [0.0] * (3 - len(pos))
    frame = scene_spec.worldbody.add_frame(pos=pos, quat=quat if quat is not None else [1, 0, 0, 0])
    return frame.attach_body(robot_spec.body(ROBOT_ROOT_BODY), prefix, "")


def build_multi_robot_model(
    scene_xml_path: str,
    additional_robot_poses: list[RobotPose],
    robot_xml_path: str = DEFAULT_ROBOT_XML_PATH,
) -> MjModel:
    """
    Compile a scene with its own robot plus one attached robot per pose.

    The scene's robot keeps its bare names and becomes robot 0. The robot for
    `additional_robot_poses[i]` is attached under `robot_name_prefix(i + 1)`.

    Args:
        scene_xml_path: A scene XML that includes a robot and has a "floor" geom.
        additional_robot_poses: The spawn pose of each robot after robot 0.
        robot_xml_path: The robot wrapper XML to attach. Defaults to the one
            `get_robot_xml_path()` generates, i.e. the same robot as robot 0.

    Returns:
        The compiled model.

    Raises:
        ValueError: If the scene has no robot or no "floor" geom.
    """
    scene_spec = MjSpec.from_file(scene_xml_path)
    if scene_spec.body(ROBOT_ROOT_BODY) is None:
        raise ValueError(
            f"The scene {scene_xml_path} has no '{ROBOT_ROOT_BODY}' body. Additional "
            "robots are attached alongside the robot the scene includes itself."
        )

    for index, pose in enumerate(additional_robot_poses, start=1):
        attach_robot(
            scene_spec,
            robot_name_prefix(index),
            pose.translation,
            pose.rotation_quat,
            robot_xml_path=robot_xml_path,
        )

    return scene_spec.compile()


def get_root_body_id(mjmodel: MjModel, prefix: str) -> int:
    """
    Look up the root body of one robot in a compiled model.

    Args:
        mjmodel: The compiled model.
        prefix: The robot's name prefix, see `robot_name_prefix()`.

    Returns:
        The id of the robot's root body.

    Raises:
        ValueError: If the model has no such robot.
    """
    body_id = mujoco.mj_name2id(mjmodel, mujoco.mjtObj.mjOBJ_BODY, prefix + ROBOT_ROOT_BODY)
    if body_id == -1:
        raise ValueError(f"The model has no robot body named '{prefix + ROBOT_ROOT_BODY}'.")
    return body_id
