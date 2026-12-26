import dataclasses
import math
import pathlib
import re
import time
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Callable, Tuple

import cv2
import numpy as np
import importlib.resources
import yourdfpy as urdf_loader


from functools import wraps

import mujoco
import mujoco._functions
import mujoco._callbacks
import mujoco._render
import mujoco._enums
import mujoco.viewer
import numpy as np
from mujoco._structs import MjModel
from mujoco.glfw import GLContext as GlFwContext

import stretch4_mujoco.config as config

if TYPE_CHECKING:
    from stretch4_mujoco.stretch4_mujoco_simulator import StretchMujocoSimulator


models_path = importlib.resources.files("stretch4_mujoco") / "models"


def get_urdf_package_path(package_name="stretch_urdf"):
    return importlib.resources.files(package_name)


def get_urdf_file_name(model_name, tool_name):
    return f"stretch_description_{model_name}_{tool_name}.urdf"


def get_mesh_files_directory(package_name="stretch_urdf"):
    return get_urdf_package_path(package_name) / "meshes"


def require_connection(function):
    """Wraps class methods that need self"""

    def wrapper_function(self: "StretchMujocoSimulator", *args, **kwargs):
        if not self.is_running():
            raise ConnectionError(
                "The Stretch Mujoco Simulator is not running. Use the start() method to start it."
            )
        return function(self, *args, **kwargs)

    return wrapper_function


def compute_K(fovy: float, width: int, height: int) -> np.ndarray:
    """
    Compute camera intrinsic matrix
    """
    f = 0.5 * height / math.tan(fovy * math.pi / 360)
    return np.array(((f, 0, width / 2), (0, f, height / 2), (0, 0, 1)))


def Rx(theta):
    """
    Rotation matrix about x-axis
    """
    return np.matrix(
        [
            [1, 0, 0],
            [0, math.cos(theta), -math.sin(theta)],
            [0, math.sin(theta), math.cos(theta)],
        ]
    )


def Ry(theta):
    """
    Rotation matrix about y-axis
    """
    return np.matrix(
        [
            [math.cos(theta), 0, math.sin(theta)],
            [0, 1, 0],
            [-math.sin(theta), 0, math.cos(theta)],
        ]
    )


def Rz(theta):
    """
    Rotation matrix about z-axis
    """
    return np.matrix(
        [[math.cos(theta), -math.sin(theta), 0], [math.sin(theta), math.cos(theta), 0], [0, 0, 1]]
    )


def limit_depth_distance(depth_image_meters: np.ndarray, max_depth: float) -> np.ndarray:
    """
    Limit depth distance
    """
    return np.where(depth_image_meters > max_depth, 0, depth_image_meters)


def H0_from_driving_dir(wheel_dia_m, base_radius, forward_dir):
    """
    H0 is the matrix that transforms the base velocity to wheel velocities
    For three wheeled system:
    u[3x1] = H0[3x3] * Vb[3x1]
    u = wheel velocities
    Vb = Twist velocity of the base frame (vx, vy, wz)
    https://control.ros.org/rolling/doc/ros2_controllers/doc/mobile_robot_kinematics.html#omnidirectional-wheeled-mobile-robots
    """
    forwards = {"basquiat": 30.0, "basquiat+": 30, "calder": 30.0}
    gamma = forwards[forward_dir]
    h0 = np.array(
        [
            [np.sin(np.radians(gamma)), -np.cos(np.radians(gamma)), -base_radius],
            [np.sin(np.radians(gamma + 120.0)), -np.cos(np.radians(gamma + 120.0)), -base_radius],
            [np.sin(np.radians(gamma + 240.0)), -np.cos(np.radians(gamma + 240.0)), -base_radius],
        ]
    )
    _r = wheel_dia_m / 2
    h0 = h0 * (1 / _r)
    return h0


def inverse_3x3_matrix(matrix):
    if matrix.shape != (3, 3):
        raise ValueError("Input must be a 3x3 matrix.")
    determinant = np.linalg.det(matrix)
    if determinant == 0:
        raise ValueError("Matrix is singular and cannot be inverted.")
    return np.linalg.inv(matrix)


def rotation_3x3_matrix(theta):
    return np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )


def gravity_tilt_from_z_axis(z_axis) -> float:
    """Angle between a frame's local +Z and world +Z, i.e. how far it leans.

    This is the sim's stand-in for the base IMU's `gravity_tilt` on the robot --
    see `IMUBase.calculate_tilt_angle` in stretch4_body, which takes the same
    arccos of the dot product against world +Z.

    Args:
        z_axis: the frame's local +Z expressed in world coordinates. In MuJoCo
            that is the third column of the frame's rotation matrix, e.g.
            `mjdata.site_xmat[id].reshape(3, 3)[:, 2]`.

    Returns:
        The tilt in radians, in `[0, pi]`. Upright is 0.
    """
    v = np.asarray(z_axis, dtype=float)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return 0.0
    return float(np.arccos(np.clip(v[2] / norm, -1.0, 1.0)))


def gravity_tilt_from_quaternion(q_wxyz) -> float:
    """`gravity_tilt_from_z_axis` for a frame given as a quaternion.

    Args:
        q_wxyz: the frame's orientation as `(w, x, y, z)` -- MuJoCo's `framequat`
            order, and the order the robot's IMU reports.

    Returns:
        The tilt in radians, in `[0, pi]`. A zero-norm quaternion reads as
        upright, which is what the robot does while the IMU is still warming up.
    """
    w, x, y, z = (float(v) for v in q_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0.0:
        return 0.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    # Third column of the quaternion's rotation matrix: local +Z in world frame.
    return gravity_tilt_from_z_axis(
        (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    )


def site_gravity_tilt(mjmodel, mjdata, site_name: str = "imu") -> float:
    """The tilt of a named site, read straight off the current kinematics.

    Preferred over the `base_quat` sensor inside the control callback: sensor
    values are whatever the last `mj_step` left behind, while `site_xmat` is the
    pose the next control cycle will act on.

    Returns:
        The tilt in radians, or 0.0 if the model has no such site.
    """
    site_id = mujoco.mj_name2id(mjmodel, mujoco._enums.mjtObj.mjOBJ_SITE, site_name)
    if site_id == -1:
        return 0.0
    return gravity_tilt_from_z_axis(mjdata.site_xmat[site_id].reshape(3, 3)[:, 2])


def diff_drive_fwd_kinematics(w_left: float, w_right: float) -> tuple:
    """
    Calculate the linear and angular velocity of a differential drive robot.
    """
    wheel_diameter = config.robot_settings["wheel_diameter"]
    wheel_separation = config.robot_settings["wheel_separation"]
    R = wheel_diameter / 2
    L = wheel_separation
    if R <= 0:
        raise ValueError("Radius must be greater than zero.")
    if L <= 0:
        raise ValueError("Distance between wheels must be greater than zero.")

    # Linear velocity (V) is the average of the linear velocities of the two wheels
    V = R * (w_left + w_right) / 2.0

    # Angular velocity (omega) is the difference in linear velocities divided by the distance
    # between the wheels
    omega = R * (w_right - w_left) / L

    return (V, omega)


def diff_drive_inv_kinematics(V: float, omega: float) -> tuple:
    """
    Calculate the rotational velocities of the left and right wheels for a
    differential drive robot.
    """
    wheel_diameter = config.robot_settings["wheel_diameter"]
    wheel_separation = config.robot_settings["wheel_separation"]
    R = wheel_diameter / 2
    L = wheel_separation
    if R <= 0:
        raise ValueError("Radius must be greater than zero.")
    if L <= 0:
        raise ValueError("Distance between wheels must be greater than zero.")

    # Calculate the rotational velocities of the wheels
    w_left = (V - (omega * L / 2)) / R
    w_right = (V + (omega * L / 2)) / R

    return (w_left, w_right)


class FpsCounter:
    def __init__(self):
        self._fps_counter = 0
        self._wall_time = time.perf_counter()

        self.fps = 0
        """The actual fps count"""

        self.sim_to_real_ratio: float | None = None
        """Sim time compared with real time"""

        self._last_sim_time = 0

    def tick(self, sim_time: float | None = None):
        """
        Call this during step() to update the fps counter.

        Pass sim_time to calculate sim-to-real time.
        """
        self._fps_counter += 1

        elapsed = time.perf_counter() - self._wall_time
        # When one second has passed, count:
        if elapsed >= 1.0:
            new_wall_time = time.perf_counter()

            if sim_time:
                self.sim_to_real_ratio = (sim_time - self._last_sim_time) / (
                    new_wall_time - self._wall_time
                )
                self._last_sim_time = sim_time

            self.fps = self._fps_counter / elapsed
            self._wall_time = new_wall_time
            self._fps_counter = 0

    @property
    def sim_to_real_time_ratio_msg(self):
        if self.sim_to_real_ratio is None:
            return "sim_to_real_ratio is not set. Call `tick(sim_time=)` with the sim_time to calculate it."
        return f"Sim is running {self.sim_to_real_ratio:.3f}x as fast as realtime"


class URDFmodel:
    def __init__(self, urdf_file_path: str) -> None:
        """
        Load URDF model
        """
        self.urdf = urdf_loader.URDF.load(urdf_file_path, load_meshes=False)
        self.joint_names = []

        # Copy over joint names that exist in this URDF, excluding
        #  * wheels
        #  * the right finger
        #  * head joints if they are not present
        # Also ensures they are in the same order regardless of URDF parsing
        for joint_name in [
            "joint_wrist_yaw",
            "joint_wrist_pitch",
            "joint_wrist_roll",
            "joint_lift",
            "joint_arm_l0",
            "joint_arm_l1",
            "joint_arm_l2",
            "joint_arm_l3",
            "joint_gripper_finger_left",
            "joint_head_pan",
            "joint_head_tilt",
            
            "wrist_yaw_joint",
            "wrist_pitch_joint",
            "wrist_roll_joint",
            "lift_joint",
            "arm_l4_joint",
            "arm_l3_joint",
            "arm_l2_joint",
            "arm_l1_joint",
            "gripper_finger_left_joint",
            "finger_left_joint",
            "head_pan_joint",
            "head_tilt_joint",
        ]:
            if joint_name in self.urdf.joint_map:
                self.joint_names.append(joint_name)

    def get_transform(self, cfg: dict, link_name: str) -> np.ndarray:
        """
        Get transformation matrix of the link w.r.t. the base_link
        """
        lk_cfg = {
            "joint_wrist_yaw": cfg["wrist_yaw"],
            "joint_wrist_pitch": cfg["wrist_pitch"],
            "joint_wrist_roll": cfg["wrist_roll"],
            "joint_lift": cfg["lift"],
            "joint_arm_l0": cfg["arm"] / 4,
            "joint_arm_l1": cfg["arm"] / 4,
            "joint_arm_l2": cfg["arm"] / 4,
            "joint_arm_l3": cfg["arm"] / 4,
            
            "wrist_yaw_joint": cfg["wrist_yaw"],
            "wrist_pitch_joint": cfg["wrist_pitch"],
            "wrist_roll_joint": cfg["wrist_roll"],
            "lift_joint": cfg["lift"],
            "arm_l4_joint": cfg["arm"] / 4,
            "arm_l3_joint": cfg["arm"] / 4,
            "arm_l2_joint": cfg["arm"] / 4,
            "arm_l1_joint": cfg["arm"] / 4,
        }
        if (
            "joint_head_pan" in cfg.keys()
        ):  # Assumes is pan is available, joint_head_tilt is also available.
            lk_cfg["joint_head_pan"] = cfg["head_pan"]
            lk_cfg["joint_head_tilt"] = cfg["head_tilt"]
        if "head_pan_joint" in cfg.keys():
            lk_cfg["head_pan_joint"] = cfg["head_pan"]
            lk_cfg["head_tilt_joint"] = cfg["head_tilt"]
        
        if "gripper" in cfg.keys():
            lk_cfg["joint_gripper_finger_left"] = cfg["gripper"]
            lk_cfg["joint_gripper_finger_right"] = cfg["gripper"]
            lk_cfg["gripper_finger_left_joint"] = cfg["gripper"]
            lk_cfg["gripper_finger_right_joint"] = cfg["gripper"]
            lk_cfg["finger_left_joint"] = cfg["gripper"]
            lk_cfg["finger_right_joint"] = cfg["gripper"]
            
        valid_lk_cfg = {k: v for k, v in lk_cfg.items() if k in self.urdf.joint_map}
        self.urdf.update_cfg(valid_lk_cfg)
        return self.urdf.get_transform(link_name, self.urdf.base_link)


def replace_xml_tag_value(xml_str: str, tag: str, attribute: str, pattern: str, value: str) -> str:
    """
    Replace value of a specific tag in an XML string
    Args:
        xml_str: XML string
        tag: Tag name
        attribute: Attribute name
        pattern: Pattern to match
        value: Value to replace with
    Returns:
        str: Modified XML string
    """
    root = ET.fromstring(xml_str)
    tree = ET.ElementTree(root)
    for elem in tree.iter(tag):
        if attribute in elem.attrib.keys():
            if pattern == elem.attrib[attribute]:
                elem.attrib[attribute] = value
    return ET.tostring(root, encoding="unicode")


def xml_remove_subelement(xml_str: str, subelement: str) -> str:
    """
    Remove actuator subelement from MuJoCo XML string
    Args:
        xml_str: MuJoCo XML string
    Returns:
        str: Modified MuJoCo XML string
    """
    root = ET.fromstring(xml_str)
    tree = ET.ElementTree(root)
    for elem in tree.iter(subelement):
        root.remove(elem)
    return ET.tostring(root, encoding="unicode")


def xml_add_floor_geom(xml_str: str) -> str:
    """
    Add a floor geom to the worldbody of a MuJoCo XML string
    Args:
        xml_str: MuJoCo XML string
    Returns:
        str: Modified MuJoCo XML string
    """
    root = ET.fromstring(xml_str)
    worldbody = root.find("worldbody")
    if worldbody is not None:
        floor_exists = False
        for geom in worldbody.findall("geom"):
            if geom.get("name") == "floor":
                floor_exists = True
                break
        if not floor_exists:
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": "floor",
                    "type": "plane",
                    "pos": "0 0 0",
                    "size": "10 10 0.02",
                    "rgba": "0 0 0 0",
                    "contype": "1",
                    "conaffinity": "1",
                },
            )
    return ET.tostring(root, encoding="unicode")


def xml_remove_tag_by_name(xml_string: str, tag: str, name: str) -> Tuple[str, dict | None]:
    """
    Remove a subelement from an XML string with a specified tag and name attribute
    """
    # Parse the XML string into an ElementTree
    root = ET.fromstring(xml_string)

    # Find the parent element of the subelement to be removed
    parent_map = {c: p for p in root.iter() for c in p}

    removed_body_attrib = None
    # Iterate through the subelements to find the one with the specified tag and name attribute
    for elem in root.iter(tag):
        if elem.get("name") == name:
            # Remove the matching subelement
            removed_body_attrib = elem.attrib
            parent = parent_map[elem]
            parent.remove(elem)
            break

    # Convert the ElementTree back to a string
    return ET.tostring(root, encoding="unicode"), removed_body_attrib


def xml_modify_body_pos(
    xml_string: str, tag: str, name: str, pos: np.ndarray, quat: np.ndarray
) -> str:
    """
    Modify the position attribute of a tag with a specified name
    """
    # Parse the XML string into an ElementTree
    root = ET.fromstring(xml_string)
    # Find the element with body tag and name attribute
    for elem in root.iter(tag):
        if elem.get("name") == name:
            elem.set("pos", " ".join(map(str, pos)))
            elem.set("quat", " ".join(map(str, quat)))
    return ET.tostring(root, encoding="unicode")


def insert_line_after_mujoco_tag(xml_string: str, line_to_insert: str) -> str:
    """
    Insert a new line after the mujoco tag in the XML string
    """
    # Define the pattern to match the mujoco tag
    pattern = r'(<mujoco\s+model="base"\s*>)'

    match = re.search(pattern, xml_string)
    if match:
        tag = match.group(1)
        return xml_string.replace(tag, f"{tag}\n    {line_to_insert}", 1)

    return xml_string


def get_absolute_path_stretch_xml(xml_file: str, robot_pose_attrib: dict | None = None) -> str:
    """
    Generates Robot XML with absolute path to files
    Args:
        xml_file: Path to starting xml file
        robot_pose_attrib: Robot pose attributes in form {"pos": "x y z", "quat": "x y z w"}
    Returns:
        str: Path to the generated XML file
    """
    print("DEFAULT XML: {}".format(xml_file))

    with open(xml_file, "r") as f:
        default_robot_xml = f.read()

    parent_folder = pathlib.Path(xml_file).parent
    assets_folder = models_path / "assets"

    default_robot_xml = default_robot_xml.replace(
        'assetdir="assets"', f'assetdir="{assets_folder.as_posix()}"'
    )

    # find all the line which has the pattern {file="something.type"}
    # and replace the file path with the absolute path
    pattern = r'file="(.+?)"'
    for match in re.finditer(pattern, default_robot_xml):
        file_path = match.group(1)

        for folder_option in [parent_folder, models_path, assets_folder]:
            abs_path = folder_option / file_path
            if abs_path.exists():
                default_robot_xml = default_robot_xml.replace(file_path, abs_path.as_posix())
                break

    if robot_pose_attrib is not None:
        pos = f'pos="{robot_pose_attrib["pos"]}" quat="{robot_pose_attrib["quat"]}"'
        default_robot_xml = default_robot_xml.replace(
            '<body name="base_link" childclass="stretch">',
            f'<body name="base_link" childclass="stretch" {pos}>',
        )

    # Absosolute path converted streth xml
    output_path = models_path / "stretch_temp_abs.xml"
    with open(output_path, "w") as f:
        f.write(default_robot_xml)
    print("Saving temp abs path xml: {}".format(output_path))
    return str(output_path)


def map_between_ranges(
    value: float, from_min_max: Tuple[float, float], to_min_max: Tuple[float, float]
) -> float:
    """
    Map a value from one range to another
    """
    return (value - from_min_max[0]) * (to_min_max[1] - to_min_max[0]) / (
        from_min_max[1] - from_min_max[0]
    ) + to_min_max[0]


def get_depth_color_map(depth_image, clor_map=cv2.COLORMAP_JET):
    """
    Map finite depths to colors. Use color index zero for missing pixels
    and for frames without a depth range.
    """
    depth_min = np.min(depth_image)
    depth_max = np.max(depth_image)
    if not (np.isfinite(depth_min) and np.isfinite(depth_max)):
        valid = np.isfinite(depth_image)
        finite_depths = depth_image[valid]
        if not finite_depths.size:
            return cv2.applyColorMap(np.zeros_like(depth_image, dtype=np.uint8), clor_map)
        depth_min, depth_max = finite_depths.min(), finite_depths.max()
        depth_image = np.where(valid, depth_image, depth_max)

    if depth_min == depth_max:
        return cv2.applyColorMap(np.zeros_like(depth_image, dtype=np.uint8), clor_map)

    normalized_depth = (depth_image - depth_min) / (depth_max - depth_min)
    depth_8bit = ((1 - normalized_depth) * 255).astype(np.uint8)
    depth_8bit = cv2.applyColorMap(depth_8bit, clor_map)
    return depth_8bit


def dataclass_from_dict(klass, dict_data: dict):
    # references https://stackoverflow.com/a/54769644
    try:
        fieldtypes = {f.name: f.type for f in dataclasses.fields(klass)}
        return klass(**{f: dataclass_from_dict(fieldtypes[f], dict_data[f]) for f in dict_data})
    except:
        return dict_data  # Not a dataclass field


def block_until_check_succeeds(
    wait_timeout: float | None, check: Callable[[], bool], is_alive: Callable[[], bool], time_fn: Callable[[], float] | None = None
) -> bool:
    """Blocks until the check callback succeeds"""

    if wait_timeout is None:
        while is_alive():
            if check():
                return True
        return False

    t_fn = time_fn if time_fn is not None else time.time
    start_time = t_fn()

    while t_fn() - start_time < wait_timeout:
        if not is_alive():
            return False
        if check():
            return True
        time.sleep(0.01)

    return False


def release_gl_context(renderer: mujoco.Renderer) -> None:
    """
    Release the renderer's GL context from the calling thread.

    A context can only be current on one thread. EGL refuses to make a context
    current while another thread still holds it, and CGL's `make_current` locks
    the context until it is released, so another thread waits forever. Call
    this on the thread that last rendered, before rendering from another one.
    `Renderer.render()` makes the context current again.

    Args:
        renderer: The renderer whose context was last made current on this
            thread.

    Returns:
        None.
    """
    gl_context = renderer._gl_context
    if gl_context is None:
        return

    backend = type(gl_context).__module__
    if backend == "mujoco.egl":
        import mujoco.egl
        from mujoco.egl import egl_ext

        egl_ext.eglMakeCurrent(
            mujoco.egl.EGL_DISPLAY, egl_ext.EGL_NO_SURFACE, egl_ext.EGL_NO_SURFACE, egl_ext.EGL_NO_CONTEXT
        )
    elif backend == "mujoco.osmesa":
        from OpenGL import GL, osmesa

        osmesa.OSMesaMakeCurrent(None, None, GL.GL_FLOAT, 0, 0)
    elif backend == "mujoco.cgl":
        from mujoco.cgl import cgl

        cgl.CGLUnlockContext(gl_context._context)
        cgl.CGLSetCurrentContext(None)
    elif backend == "mujoco.glfw":
        import glfw

        glfw.make_context_current(None)


def switch_to_glfw_renderer(mjmodel: MjModel, renderer: mujoco.Renderer):
    """
    On Darwin, the default renderer in `mujoco/gl_context.py` is CGL, which is not compatible with offscreen rendering.

    This function frees the initial display context and creates a new one with GLFW.
    """
    if renderer._gl_context:
        renderer._gl_context.free()
    if renderer._mjr_context:
        renderer._mjr_context.free()

    renderer._gl_context = GlFwContext(480, 640)

    renderer._gl_context.make_current()

    renderer._mjr_context = mujoco._render.MjrContext(
        mjmodel, mujoco._enums.mjtFontScale.mjFONTSCALE_150.value
    )
    mujoco._render.mjr_setBuffer(
        mujoco._enums.mjtFramebuffer.mjFB_OFFSCREEN.value, renderer._mjr_context
    )
    renderer._mjr_context.readDepthMap = mujoco._enums.mjtDepthMap.mjDEPTH_ZEROFAR


def change_start_pose(
    model: MjModel,
    name: str,
    translation: list | None = None,
    rotation_quat: list | None = None,
):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

    if body_id == -1:
        raise ValueError(f"Body '{name}' not found in the MjModel.")

    joint_id = -1
    for j in range(model.njnt):
        if model.jnt_bodyid[j] == body_id:
            joint_id = j
            break

    if joint_id == -1:
        raise ValueError(f"Body '{name}' does not have any joints attached. Cannot change start pose.")

    # Since the model has a Free Joint, we must change the default QPOS (qpos0).
    qadr = model.jnt_qposadr[joint_id]

    print(
        "Changing start pose of body '{}' from qpos0 '{}' to '{}' and '{}'".format(
            name, model.qpos0[qadr : qadr + 7], translation, rotation_quat
        )
    )
    if translation is not None:
        model.qpos0[qadr : qadr + 2] = translation[:2]
        model.qpos0[qadr + 2] += translation[2]

    if rotation_quat is not None:
        model.qpos0[qadr + 3 : qadr + 7] = rotation_quat


try:
    # Only Python >12 has override.
    override = __import__("typing").override
except:  # noqa

    def override(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper
