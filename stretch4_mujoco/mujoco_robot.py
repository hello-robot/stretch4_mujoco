"""
Per-robot control on the Mujoco process.

`MujocoServer` owns the model, the physics loop, the viewer and the cameras.
Everything that belongs to one robot -- its joint motion profiles, its base
controller, its safe motions, its LED rings, and the command and status it
exchanges with its `StretchMujocoSimulator` handle -- lives on a `MujocoRobot`,
one per robot in the scene.

A robot's model elements are named with its prefix, see
`stretch4_mujoco.multi_robot.robot_name_prefix()`. Robot 0's prefix is empty, so
for a single-robot scene every name is exactly what it was before.
"""

import time
from typing import TYPE_CHECKING

import click
import mujoco
import mujoco._enums
import mujoco._functions
import numpy as np
from mujoco._structs import MjData, MjModel

import stretch4_mujoco.config as config
import stretch4_mujoco.utils as utils
from stretch4_mujoco.datamodels.status_command import (
    CommandBaseVelocity,
    CommandLedRing,
    CommandMove,
    StatusCommand,
)
from stretch4_mujoco.datamodels.status_stretch_joints import StatusStretchJoints
from stretch4_mujoco.enums.actuators import Actuators
from stretch4_mujoco.enums.led_ring import LED_RING_MATERIAL, LedRingAnimation
from stretch4_mujoco.multi_robot import get_root_body_id
from stretch4_mujoco.safe_motions.safe_motion_manager import SafeMotionManager
from stretch4_mujoco.trapezoidal_profile import TrapezoidalProfile
from stretch4_mujoco.utils import (
    H0_from_driving_dir,
    inverse_3x3_matrix,
    rotation_3x3_matrix,
)

if TYPE_CHECKING:
    from stretch4_mujoco.mujoco_server import MujocoServer, MujocoServerProxies


class BaseController:
    """
    Drives one robot's mobile base: wheel velocity profiles, odometry, and the
    closed-loop relative translate and rotate moves.
    """

    def __init__(self, robot: "MujocoRobot") -> None:
        """
        Set up the wheel profiles and omnibase kinematics for one robot.

        Args:
            robot: The robot whose base this drives.
        """
        self.robot = robot
        self.active_translate_x: CommandMove | None = None
        self.active_translate_y: CommandMove | None = None
        self.active_rotate: CommandMove | None = None
        self.active_velocity: CommandBaseVelocity | None = None

        self.start_pose_x = 0.0
        self.start_pose_y = 0.0
        self.start_pose_theta = 0.0

        # Trapezoidal profiles for omni wheels
        # Values can be tuned. max_vel and max_accel should match or slightly exceed robot capabilities.
        # Stepper motors have a max velocity around 50.0 rad/s
        max_vel_multiplier = 1.0
        self.left_wheel_profile = TrapezoidalProfile(max_vel=50.0*max_vel_multiplier, max_accel=15.0*max_vel_multiplier)
        self.right_wheel_profile = TrapezoidalProfile(max_vel=50.0*max_vel_multiplier, max_accel=15.0*max_vel_multiplier)
        self.back_wheel_profile = TrapezoidalProfile(max_vel=50.0*max_vel_multiplier, max_accel=15.0*max_vel_multiplier)
        self.profiles_initialized = False

        # omnibase params from config
        self.params = config.robot_settings_se4['omnibase']
        motion_default = self.params['motion']['default']
        self.curr_max_accel_xy_m = motion_default.get('accel_xy_m', 0.25) * max_vel_multiplier
        self.curr_max_accel_w_r = motion_default.get('accel_w_r', 2.0) * max_vel_multiplier
        self.curr_max_vel_xy_m = motion_default.get('vel_xy_m', 0.3) * max_vel_multiplier
        self.curr_max_vel_w_r = motion_default.get('vel_w_r', 2.0) * max_vel_multiplier

        # Omnibase kinematics
        self.H0 = H0_from_driving_dir(self.params['wheel_diameter_m'], self.params['base_radius_m'], self.params['forward_dir'])
        self.H0_inv = inverse_3x3_matrix(self.H0)

        # Status
        self.status = {'x': 0, 'y': 0, 'theta': 0, 'x_vel': 0, 'y_vel': 0, 'theta_vel': 0,
                       'pose_time_s': 0, 'wheel0_vel': 0, 'wheel1_vel': 0, 'wheel2_vel': 0}

    def push_command(self, command: CommandMove | CommandBaseVelocity):
        """Push a command to the base. Call `update()` to set the next trajectory."""
        if isinstance(command, CommandBaseVelocity):
            if command.v_x == 0.0 and command.v_y == 0.0 and command.omega == 0.0:
                self._clear_command(is_stop_motion=True)
            else:
                self.active_velocity = command
                self.active_translate_x = None
                self.active_translate_y = None
                self.active_rotate = None
        elif isinstance(command, CommandMove):
            self.active_velocity = None
            if command.actuator_name == Actuators.base_translate.name:
                self.active_rotate = None
                if self.active_translate_y is None:
                    curr_pose = self.get_base_pose()
                    self.start_pose_x = curr_pose[0]
                    self.start_pose_y = curr_pose[1]
                    self.start_pose_theta = curr_pose[2]
                self.active_translate_x = command
            elif command.actuator_name == Actuators.base_translate_y.name:
                self.active_rotate = None
                if self.active_translate_x is None:
                    curr_pose = self.get_base_pose()
                    self.start_pose_x = curr_pose[0]
                    self.start_pose_y = curr_pose[1]
                    self.start_pose_theta = curr_pose[2]
                self.active_translate_y = command
            elif command.actuator_name == Actuators.base_rotate.name:
                self.active_translate_x = None
                self.active_translate_y = None
                self.active_rotate = command
                self.start_pose_theta = self.get_base_pose()[2]

    def _clear_command(self, is_stop_motion: bool):
        self.active_translate_x = None
        self.active_translate_y = None
        self.active_rotate = None
        self.active_velocity = None

        if is_stop_motion:
            self._set_base_velocity(0.0, 0.0, 0.0, a_m=self.curr_max_accel_xy_m, a_r=self.curr_max_accel_w_r)

    def _set_wheel_vel(self, left_wheel_vel: float, back_wheel_vel: float, right_wheel_vel: float) -> None:
        """
        Store measured wheel speeds in the status as motor-frame velocities.

        The inputs are wheel (output-shaft) speeds, which are multiplied by the
        gear ratio and wheel polarity, since _update_odom and motor_vel_to_base_vel
        expect status['wheelN_vel'] in the motor frame.

        Args:
            left_wheel_vel: Left wheel (wheel 0) joint velocity in rad/s.
            back_wheel_vel: Back wheel (wheel 1) joint velocity in rad/s.
            right_wheel_vel: Right wheel (wheel 2) joint velocity in rad/s.

        Returns:
            None.
        """
        # Wheel number is based on http://3.12.229.27/index.php/Base_Frame_Convention_%26_Wheel_Odometry
        # Wheel polarity was trial and error
        self.status['wheel0_vel'] = self.params['wheel0_polarity'] * left_wheel_vel * self.params['gr']
        self.status['wheel1_vel'] = self.params['wheel1_polarity'] * back_wheel_vel * self.params['gr']
        self.status['wheel2_vel'] = self.params['wheel2_polarity'] * right_wheel_vel * self.params['gr']

    def _control_wheel_vel(self, wheel0_vel, wheel0_accel, wheel1_vel, wheel1_accel, wheel2_vel, wheel2_accel):
        # Wheel number is based on http://3.12.229.27/index.php/Base_Frame_Convention_%26_Wheel_Odometry
        # Wheel polarity was trial and error
        # default_accel = 150.0
        default_accel = 15.0
        self.left_wheel_profile.max_accel = abs(wheel0_accel) if abs(wheel0_accel) > 1e-3 else default_accel
        self.left_wheel_profile.set_target_velocity(self.params['wheel0_polarity'] * wheel0_vel)

        self.back_wheel_profile.max_accel = abs(wheel1_accel) if abs(wheel1_accel) > 1e-3 else default_accel
        self.back_wheel_profile.set_target_velocity(self.params['wheel1_polarity'] * wheel1_vel)

        self.right_wheel_profile.max_accel = abs(wheel2_accel) if abs(wheel2_accel) > 1e-3 else default_accel
        self.right_wheel_profile.set_target_velocity(self.params['wheel2_polarity'] * wheel2_vel)

    def _update_odom(self, dt):
        """
        Calculate SE2 position of the base in odom frame from wheel odometry
        Important:
         - Assumes pull_status() was just called
         - Assumes the user calls this method at a regular frequency (>30hz)

        dt: 1/frequency at which this method is called
        """
        wheel_speeds = np.array([self.status['wheel0_vel'],
                                 self.status['wheel1_vel'],
                                 self.status['wheel2_vel']])
        Vb = self.H0_inv @ (wheel_speeds/self.params['gr'])
        # TODO x_vel and y_vel are in the base frame. Does it need to be rotated by status['theta']?
        base_speeds=self.motor_vel_to_base_vel(wheel_speeds)
        self.status['x_vel'] = float(base_speeds[0])
        self.status['y_vel'] = float(base_speeds[1])
        self.status['theta_vel'] = float(base_speeds[2])

        if dt is None:
            if self.status['pose_time_s'] is None:
                #print("pose_time_s is NONE")
                self.status['pose_time_s'] = time.time()

            dt = time.time() - self.status['pose_time_s']

        Sb = Vb*dt
        Sb = rotation_3x3_matrix(self.status['theta']) @ Sb
        self.status['x'] += float(Sb[0])
        self.status['y'] += float(Sb[1])
        self.status['theta'] += float(Sb[2])
        # if True:
        #     print(f"DEBUG_ODOM: wheel_speeds={wheel_speeds}, Vb={Vb}, dt={dt:.4f}, Sb={Sb}, status_y={self.status['y']:.4f}, status_theta={self.status['theta']:.4f}")
        self.status['pose_time_s'] = time.time()

    def update(self) -> None:
        """
        Step the wheel velocity profiles and set the wheel actuator ctrls.

        The profiles run in the motor frame; the wheel actuators' MJCF gear maps
        that back to wheel speed. The active base command, if any, then sets the
        next profile targets.

        Returns:
            None.
        """
        if not self.profiles_initialized:
            # Need to initialize profiles with current positions to avoid sudden jumps.
            # Actuator length is already gear * qpos, i.e. motor-frame position.
            self.left_wheel_profile.set_position(self.robot.actuator(Actuators.left_wheel_vel.name).length[0])
            self.right_wheel_profile.set_position(self.robot.actuator(Actuators.right_wheel_vel.name).length[0])
            self.back_wheel_profile.set_position(self.robot.actuator(Actuators.back_wheel_vel.name).length[0])
            self.profiles_initialized = True

        # Always step the profiles if we are in omni mode
        if not self.robot.use_diff_drive:
            # Step profiles
            # dt = self.robot.mjmodel.opt.timestep
            dt = 1.0 / self.robot.control_rate_hz
            l_pos = self.left_wheel_profile.update(dt)
            r_pos = self.right_wheel_profile.update(dt)
            b_pos = self.back_wheel_profile.update(dt)

            # if abs(self.left_wheel_profile.current_vel) > 1e-3 or abs(self.right_wheel_profile.current_vel) > 1e-3 or abs(self.back_wheel_profile.current_vel) > 1e-3:
            #     print(f"DEBUG_WHEELS: L_vel={self.left_wheel_profile.current_vel:.4f}/{self.left_wheel_profile.target_vel:.4f}, R_vel={self.right_wheel_profile.current_vel:.4f}/{self.right_wheel_profile.target_vel:.4f}, B_vel={self.back_wheel_profile.current_vel:.4f}/{self.back_wheel_profile.target_vel:.4f}, L_pos={l_pos:.4f}, R_pos={r_pos:.4f}, B_pos={b_pos:.4f}")

            # Apply to actuators (which are velocity actuators with gear=6)
            self.robot.actuator(Actuators.left_wheel_vel.name).ctrl = self.left_wheel_profile.current_vel
            self.robot.actuator(Actuators.right_wheel_vel.name).ctrl = self.right_wheel_profile.current_vel
            self.robot.actuator(Actuators.back_wheel_vel.name).ctrl = self.back_wheel_profile.current_vel

        if self.active_velocity is not None:
            return self._set_base_velocity(
                translational_velocity_x=self.active_velocity.v_x,
                translational_velocity_y=self.active_velocity.v_y,
                angular_velocity_z=self.active_velocity.omega
            )

        if self.active_rotate is not None:
            return self._base_rotate_by(self.active_rotate.pos)

        if self.active_translate_x is not None or self.active_translate_y is not None:
            # Re-read active translate properties, because one might be finished
            x_inc = self.active_translate_x.pos if self.active_translate_x is not None else 0.0
            y_inc = self.active_translate_y.pos if self.active_translate_y is not None else 0.0
            if x_inc == 0.0 and y_inc == 0.0:
                 return self._clear_command(is_stop_motion=True)
            return self._base_translate_by_combined(x_inc, y_inc)

    def get_base_pose(self) -> np.ndarray:
        """Get the se(2) base pose: x, y, and theta"""
        base_link = self.robot.body("base_link")
        xyz = base_link.xpos
        rotation = base_link.xmat.reshape(3, 3)
        theta = np.arctan2(rotation[1, 0], rotation[0, 0])
        return np.array([xyz[0], xyz[1], theta])

    def _base_translate_by_combined(self, x_inc: float, y_inc: float) -> None:
        """
        Translate the base by certain increments in X and/or Y using current body frame error.
        """
        curr_pose = self.get_base_pose()
        curr_x, curr_y, curr_theta = curr_pose[0], curr_pose[1], curr_pose[2]

        # Global target position calculated from starting pose
        start_th = self.start_pose_theta
        target_x = self.start_pose_x + x_inc * np.cos(start_th) - y_inc * np.sin(start_th)
        target_y = self.start_pose_y + x_inc * np.sin(start_th) + y_inc * np.cos(start_th)

        # Position error in global frame
        dx_global = target_x - curr_x
        dy_global = target_y - curr_y

        # Transform error into CURRENT body frame
        err_x = dx_global * np.cos(curr_theta) + dy_global * np.sin(curr_theta)
        err_y = -dx_global * np.sin(curr_theta) + dy_global * np.cos(curr_theta)

        Kp = 8.0
        a_xy = self.curr_max_accel_xy_m

        # Calculate velocity commands for X and Y in CURRENT body frame
        if self.active_translate_x is not None:
            if abs(err_x) < 0.003:
                self.active_translate_x = None
                x_v = 0.0
            else:
                v_decel_x = np.sqrt(2.0 * a_xy * abs(err_x))
                x_v = np.clip(Kp * err_x, -self.curr_max_vel_xy_m, self.curr_max_vel_xy_m)
                x_v = np.copysign(min(abs(x_v), v_decel_x), err_x) if err_x != 0 else 0.0
                if abs(x_v) > 0 and abs(x_v) < 0.035:
                    x_v = np.copysign(0.035, x_v)
        else:
            x_v = 0.0

        if self.active_translate_y is not None:
            if abs(err_y) < 0.003:
                self.active_translate_y = None
                y_v = 0.0
            else:
                v_decel_y = np.sqrt(2.0 * a_xy * abs(err_y))
                y_v = np.clip(Kp * err_y, -self.curr_max_vel_xy_m, self.curr_max_vel_xy_m)
                y_v = np.copysign(min(abs(y_v), v_decel_y), err_y) if err_y != 0 else 0.0
                if abs(y_v) > 0 and abs(y_v) < 0.035:
                    y_v = np.copysign(0.035, y_v)
        else:
            y_v = 0.0

        if self.active_translate_x is None and self.active_translate_y is None:
            return self._clear_command(is_stop_motion=True)

        # Active smooth heading & cross-track steering stabilization
        theta_err = (self.start_pose_theta - curr_theta + np.pi) % (2 * np.pi) - np.pi

        # Steering correction: align heading while gently steering towards the target line
        if self.active_translate_x is not None and self.active_translate_y is None:
            steering_corr = np.clip(-3.0 * err_y, -0.2, 0.2)
        elif self.active_translate_y is not None and self.active_translate_x is None:
            steering_corr = np.clip(3.0 * err_x, -0.2, 0.2)
        else:
            steering_corr = 0.0

        w_v = np.clip(10.0 * theta_err + steering_corr, -0.5, 0.5)

        self._set_base_velocity(x_v, y_v, w_v)

    def _base_rotate_by(self, theta_inc: float) -> None:
        """
        Rotate the base by a certain w.r.t base global pose
        """
        target_theta = self.start_pose_theta + theta_inc
        curr_theta = self.get_base_pose()[2]

        # Normalize angle difference to [-pi, pi]
        theta_err = (target_theta - curr_theta + np.pi) % (2 * np.pi) - np.pi

        if abs(theta_err) < 0.012:
            return self._clear_command(is_stop_motion=True)

        a_r = self.curr_max_accel_w_r
        v_decel = np.sqrt(2.0 * a_r * abs(theta_err))

        Kp = 5.0
        w_v = np.clip(Kp * theta_err, -self.curr_max_vel_w_r, self.curr_max_vel_w_r)
        w_v = np.copysign(min(abs(w_v), v_decel), theta_err)
        if abs(w_v) > 0 and abs(w_v) < 0.10:
            w_v = np.copysign(0.10, w_v)

        self._set_base_velocity(0.0, 0.0, w_v)


    def _set_base_velocity_diff_drive(self, v_linear: float, omega: float) -> None:
        """
        Set the base velocity of the robot
        Args:
            v_linear: float, linear velocity
            omega: float, angular velocity
        """
        w_left, w_right = utils.diff_drive_inv_kinematics(v_linear, omega)
        self.robot.actuator(Actuators.left_wheel_vel.name).ctrl = w_left
        self.robot.actuator(Actuators.right_wheel_vel.name).ctrl = w_right

    def _set_base_velocity_omni_drive(self,
    translational_velocity_x: float, translational_velocity_y:float, angular_velocity_z: float, a_m=None, a_r=None) -> None:
        """
        Set the base velocity of the robot
        Args:
            v_linear: float, linear velocity
            omega: float, angular velocity
        """
        # motion limits
        translational_velocity_x = np.clip(translational_velocity_x, -self.curr_max_vel_xy_m,
                                           self.curr_max_vel_xy_m)
        translational_velocity_y = np.clip(translational_velocity_y, -self.curr_max_vel_xy_m,
                                           self.curr_max_vel_xy_m)
        angular_velocity_z = np.clip(angular_velocity_z, -self.curr_max_vel_w_r,
                                     self.curr_max_vel_w_r)

        if a_m is not None:
            a_m = abs(a_m)
        else:
            a_m = self.curr_max_accel_xy_m

        if a_r is not None:
            a_r = abs(a_r)
        else:
            a_r = self.curr_max_accel_w_r

        a_m_wheel = (2 / self.params['wheel_diameter_m']) * (
                    a_m + self.params['base_radius_m'] * a_r)  # max wheel velocity

        # calculate the motor vels
        u = self.base_vel_to_motor_vel([translational_velocity_x, translational_velocity_y, angular_velocity_z])
        aa = self.compute_motor_acceleration(u, a_m_wheel)

        # Set targets and accels for the profiles (targets need to be motor frame)
        self._control_wheel_vel(u[0], aa[0], u[1], aa[1], u[2], aa[2])

    def base_vel_to_motor_vel(self,v):
        #Convert base velocities to motor velocities
        Vb = np.array(v)
        u_w = self.H0 @ Vb #  wheel target velocites
        u = u_w * self.params['gr'] # motor target velocities
        return u

    def motor_vel_to_base_vel(self,u):
        u_w = u / self.params['gr']
        Vb = self.H0_inv @ u_w
        return Vb

    def compute_motor_acceleration(self, u_target, a_m_wheel):
        """
        Take target velocities (motor frame) (rad/s) and a desired acceleration
        Return the accelerations (motor frame) that achieve the target
        at the same time in the future.
        """
        u_target_w=u_target/self.params['gr']
        return self.compute_wheel_acceleration(u_target_w,a_m_wheel)

    def compute_wheel_acceleration(self, u_target_w, a_m_wheel):
        """
        Take target velocities (wheel frame) (rad/s) and a desired acceleration
        Return the accelerations (motor frame) that achieve the target
        at the same time in the future.
        """
        if hasattr(self, 'left_wheel_profile'):
            u_current_w = np.array([
                self.params['wheel0_polarity'] * self.left_wheel_profile.current_vel,
                self.params['wheel1_polarity'] * self.back_wheel_profile.current_vel,
                self.params['wheel2_polarity'] * self.right_wheel_profile.current_vel
            ]) / self.params['gr']
        else:
            wheel_speeds = np.array([self.status['wheel0_vel'],
                                     self.status['wheel1_vel'],
                                     self.status['wheel2_vel']])  # current motor velocities
            u_current_w = wheel_speeds / self.params['gr']  # current wheel velocities

        delta_u = u_target_w - u_current_w
        max_delta = np.max(np.abs(delta_u))

        if max_delta == 0:
            accel = np.zeros_like(delta_u)
        else:
            T = max_delta / a_m_wheel #Worst case time to accel/deccel to target
            accel = delta_u / T

        return accel * self.params["gr"]  # Convert to motor velocities

    def _set_base_velocity(self,
    translational_velocity_x: float, translational_velocity_y:float, angular_velocity_z: float, a_m=None, a_r=None) -> None:
        if self.robot.use_diff_drive:
            return self._set_base_velocity_diff_drive(translational_velocity_x, angular_velocity_z)

        return self._set_base_velocity_omni_drive(translational_velocity_x, translational_velocity_y, angular_velocity_z, a_m=a_m, a_r=a_r)


class MujocoRobot:
    """
    One robot in a Mujoco scene, as the Mujoco process sees it.

    Reads the robot's commands from its proxies and turns them into actuator
    setpoints, steps its joint profiles, base controller and safe motions, and
    publishes its status. Model elements are looked up through `actuator()`,
    `joint()`, `body()` and `name()`, which add the robot's name prefix.
    """

    def __init__(
        self,
        server: "MujocoServer",
        index: int,
        prefix: str,
        data_proxies: "MujocoServerProxies",
    ) -> None:
        """
        Bind a robot to its elements in the server's model and to its proxies.

        The server's model, data and control rate must be set up before this is
        called, since the joint profiles and safe motions read them.

        Args:
            server: The server whose model holds this robot.
            index: The robot's index, 0 for the robot the scene XML includes.
            prefix: The robot's element-name prefix, see `robot_name_prefix()`.
            data_proxies: The proxies this robot's `StretchMujocoSimulator`
                handle reads status from and writes commands to.
        """
        self.server = server
        self.index = index
        self.prefix = prefix
        self.data_proxies = data_proxies

        self.root_body_id = get_root_body_id(self.mjmodel, prefix)

        # Which robot this is, read off the joints it has. Diff drive is assumed
        # to mean Stretch 3.
        self.use_diff_drive = True
        for b_name in Actuators.back_wheel_vel.get_joint_names_in_mjcf():
            if self._name2id(mujoco.mjtObj.mjOBJ_JOINT, b_name) != -1:
                self.use_diff_drive = False
                break

        self.is_parallel_gripper = any(
            self._name2id(mujoco.mjtObj.mjOBJ_JOINT, name) != -1
            for name in ("finger_left_joint", "finger_right_joint")
        )

        # This robot's actuators, with their names as robot 0 would have them.
        self.actuator_base_names: dict[int, str] = {
            actuator_id: self.mjmodel.actuator(actuator_id).name[len(prefix):]
            for actuator_id in range(self.mjmodel.nu)
            if self._is_own_actuator(actuator_id)
        }

        # Keyframes this robot fell back to robot 0's for, see `_keyframe_targets()`.
        self._warned_keyframe_fallbacks: set[str] = set()

        # Stretch 4's head LED rings share one material, so recolouring it
        # drives both. Models without the rings (Stretch 3, bare scenes) just
        # leave this at -1 and the LED commands become no-ops.
        self._led_ring_matid = self._name2id(mujoco.mjtObj.mjOBJ_MATERIAL, LED_RING_MATERIAL)
        self._led_ring = CommandLedRing(
            rgba=tuple(self.mjmodel.mat_rgba[self._led_ring_matid])
            if self._led_ring_matid != -1
            else (0.0, 0.0, 0.0, 1.0),
            animation=LedRingAnimation.solid,
            period_s=2.0,
            trigger=False,
        )

        self.base_controller = BaseController(self)

        self.update_joint_limits()

        self.joint_profiles = self._build_joint_profiles()

        # Bumped every time a caller commands an actuator. A safe motion that
        # has stopped a joint needs to tell "the caller has said nothing since"
        # from "the caller has asked for something new", and it cannot read
        # that off the profile: an override parks a joint on a zero-velocity
        # goal, which is byte for byte what an explicit stop command leaves.
        self.actuator_command_seq: dict[str, int] = {
            name: 0 for name in self.joint_profiles
        }

        # Needs the profiles and the base controller it overrides, so it is
        # built last.
        self.safe_motion_manager = SafeMotionManager(self)

    # -- Shared simulation state ---------------------------------------------

    @property
    def mjmodel(self) -> MjModel:
        """
        The server's model, which holds every robot in the scene.

        Returns:
            The model.
        """
        return self.server.mjmodel

    @property
    def mjdata(self) -> MjData:
        """
        The server's data, which holds every robot in the scene.

        Returns:
            The data.
        """
        return self.server.mjdata

    @property
    def control_rate_hz(self) -> float:
        """
        The rate the server steps the robots' control at.

        Returns:
            The control rate in Hz.
        """
        return self.server.control_rate_hz

    @property
    def robot_settings(self) -> dict:
        """
        Get the robot settings from config.py that match this robot's model.

        Returns:
            The settings dict for Stretch 3, Stretch 4 with the parallel gripper,
            or Stretch 4 with the standard gripper.
        """
        # This assumes self.use_diff_drive==True means we're using Stretch 3. This could be ambiguous. TODO: Add an explicit flag for robot version.
        if self.use_diff_drive:
            return config.robot_settings
        if self.is_parallel_gripper:
            return config.robot_settings_se4_pg4
        return config.robot_settings_se4

    # -- Element lookup ------------------------------------------------------

    def name(self, element_name: str) -> str:
        """
        Prefix an element name with this robot's prefix.

        Args:
            element_name: The element's name as robot 0 has it, e.g. "lift".

        Returns:
            This robot's name for the element, e.g. "robot1/lift".
        """
        return self.prefix + element_name

    def _name2id(self, obj_type: mujoco.mjtObj, element_name: str) -> int:
        """
        Look up one of this robot's elements by its unprefixed name.

        Args:
            obj_type: The kind of element.
            element_name: The element's name as robot 0 has it.

        Returns:
            The element id, or -1 if this robot has no such element.
        """
        return mujoco.mj_name2id(self.mjmodel, obj_type, self.name(element_name))

    def actuator(self, actuator_name: str):
        """
        Get one of this robot's actuators from the data.

        Args:
            actuator_name: The actuator's name as robot 0 has it.

        Returns:
            The actuator's `MjData` accessor.
        """
        return self.mjdata.actuator(self.name(actuator_name))

    def joint(self, joint_name: str):
        """
        Get one of this robot's joints from the data.

        Args:
            joint_name: The joint's name as robot 0 has it.

        Returns:
            The joint's `MjData` accessor.
        """
        return self.mjdata.joint(self.name(joint_name))

    def body(self, body_name: str):
        """
        Get one of this robot's bodies from the data.

        Args:
            body_name: The body's name as robot 0 has it.

        Returns:
            The body's `MjData` accessor.
        """
        return self.mjdata.body(self.name(body_name))

    def owns_body(self, body_id: int) -> bool:
        """
        Whether a body is part of this robot's kinematic tree.

        Args:
            body_id: Any body in the model.

        Returns:
            True if the body hangs off this robot's root body.
        """
        return int(self.mjmodel.body_rootid[body_id]) == self.root_body_id

    def _is_own_actuator(self, actuator_id: int) -> bool:
        """
        Whether an actuator drives part of this robot.

        Decided by what the actuator transmits to, not by its name, since robot
        0's names carry no prefix to tell them from the scene's own actuators.

        Args:
            actuator_id: Any actuator in the model.

        Returns:
            True if the actuator's joint, tendon, site or body belongs to this robot.
        """
        model = self.mjmodel
        trn_type = model.actuator_trntype[actuator_id]
        trn_id = int(model.actuator_trnid[actuator_id][0])
        if trn_type in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_JOINTINPARENT):
            body_id = int(model.jnt_bodyid[trn_id])
        elif trn_type == mujoco.mjtTrn.mjTRN_TENDON:
            # A tendon belongs to whoever owns its first joint.
            wrap = int(model.tendon_adr[trn_id])
            if model.wrap_type[wrap] != mujoco.mjtWrap.mjWRAP_JOINT:
                return False
            body_id = int(model.jnt_bodyid[model.wrap_objid[wrap]])
        elif trn_type == mujoco.mjtTrn.mjTRN_SITE:
            body_id = int(model.site_bodyid[trn_id])
        elif trn_type == mujoco.mjtTrn.mjTRN_BODY:
            body_id = trn_id
        else:
            return False
        return self.owns_body(body_id)

    # -- Joint profiles ------------------------------------------------------

    def _build_joint_profiles(self) -> dict[str, TrapezoidalProfile]:
        """
        Make a trapezoidal motion profile for each of this robot's rate-limited actuators.

        Also records each actuator's default and ceiling limits and its travel.
        Everything is keyed by the unprefixed actuator name.

        Returns:
            The profiles, keyed by unprefixed actuator name.
        """
        profiles: dict[str, TrapezoidalProfile] = {}
        self.joint_profile_defaults: dict[str, tuple[float, float]] = {}
        self.joint_profile_ceilings: dict[str, tuple[float, float]] = {}
        self.joint_profile_travel: dict[str, tuple[float, float]] = {}
        for i, name in self.actuator_base_names.items():
            if not name:
                continue
            limits = config.get_actuator_motion_limits(name, settings=self.robot_settings)
            if limits is None:
                continue
            max_vel, max_accel = limits
            profile = TrapezoidalProfile(max_vel=max_vel, max_accel=max_accel)
            profile.set_position(float(self.mjdata.ctrl[i]))
            profiles[name] = profile
            self.joint_profile_defaults[name] = (max_vel, max_accel)
            # What a per-command `v_m`/`a_m` is allowed to raise the profile to.
            # stretch_body's `'max'` tier is the joint's real ceiling, so a caller
            # asking for more gets clamped rather than overdriving the joint.
            ceiling = config.get_actuator_motion_limits(
                name, profile="max", settings=self.robot_settings
            )
            self.joint_profile_ceilings[name] = ceiling if ceiling else (max_vel, max_accel)
            # How far the setpoint may travel. Every joint on the robot bounds its
            # own setpoint -- `FeetechSMHello.move_to` clips `x_des` to the servo's
            # soft motion limits, and the stepper firmware clips `cmd.x_des` to
            # `motion_limits` before handing it to the motion generator -- so a
            # held jog parks at the limit instead of winding past it.
            if self.mjmodel.actuator_ctrllimited[i]:
                low, high = self.mjmodel.actuator_ctrlrange[i]
                self.joint_profile_travel[name] = (float(low), float(high))
        return profiles

    def _clamp_to_travel(self, actuator_name: str, pos: float) -> float:
        """Clip a setpoint to the actuator's range, as the robot clips to its limits."""
        travel = self.joint_profile_travel.get(actuator_name)
        if travel is None:
            return pos
        low, high = travel
        return min(max(pos, low), high)

    def _apply_profile_limits(
        self, actuator_name: str, profile: TrapezoidalProfile, vel, accel
    ) -> None:
        """Retune one profile to a command's `v_m`/`a_m`, clamped to the joint's ceiling. """
        default_vel, default_accel = self.joint_profile_defaults.get(
            actuator_name, (profile.max_vel, profile.max_accel)
        )
        ceiling_vel, ceiling_accel = self.joint_profile_ceilings.get(
            actuator_name, (profile.max_vel, profile.max_accel)
        )
        # An unset limit means "the default profile", not "whatever the last
        # command left behind" -- otherwise a jog in precision mode would quietly
        # slow down every plain move_to that followed it.
        profile.max_vel = min(abs(vel), ceiling_vel) if vel else default_vel
        profile.max_accel = min(abs(accel), ceiling_accel) if accel else default_accel

    def _keyframe_targets(self, name: str) -> dict[int, float]:
        """
        Read this robot's ctrl targets from a keyframe.

        Uses the robot's own keyframe, "{prefix}{name}", which `attach_robot()`
        gives every attached robot. A model built some other way may only have
        robot 0's keyframe, whose columns for this robot are zero-padded; then
        each actuator reads robot 0's actuator of the same name instead.

        Args:
            name: The keyframe, e.g. "home" or "stow", without the prefix.

        Returns:
            The target ctrl of each of this robot's actuators, keyed by actuator id.

        Raises:
            KeyError: If neither this robot nor robot 0 has the keyframe.
        """
        own_key = self.name(name)
        if mujoco.mj_name2id(self.mjmodel, mujoco.mjtObj.mjOBJ_KEY, own_key) != -1:
            ctrl = self.mjmodel.keyframe(own_key).ctrl
            return {i: float(ctrl[i]) for i in self.actuator_base_names}

        if mujoco.mj_name2id(self.mjmodel, mujoco.mjtObj.mjOBJ_KEY, name) == -1:
            raise KeyError(f"The model has no keyframe '{own_key}' or '{name}'.")
        if name not in self._warned_keyframe_fallbacks:
            self._warned_keyframe_fallbacks.add(name)
            click.secho(
                f"Robot {self.index} has no '{own_key}' keyframe; using robot 0's '{name}'.",
                fg="yellow",
            )
        ctrl = self.mjmodel.keyframe(name).ctrl
        targets = {}
        for i, actuator_name in self.actuator_base_names.items():
            column = mujoco.mj_name2id(self.mjmodel, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
            targets[i] = float(ctrl[column if column != -1 else i])
        return targets

    def _apply_keyframe(self, name: str) -> None:
        """
        Pose this robot at a keyframe, rate limited like any other move.

        Args:
            name: The keyframe, e.g. "home" or "stow", without the robot's prefix.

        Returns:
            None.
        """
        targets = self._keyframe_targets(name)
        for i, actuator_name in self.actuator_base_names.items():
            target = targets[i]
            profile = self.joint_profiles.get(actuator_name) if actuator_name else None
            if actuator_name:
                self._note_command(actuator_name)
            if profile is None:
                self.mjdata.ctrl[i] = target
            else:
                # A keyframe carries no speed of its own, so put every joint back
                # on its default profile first; otherwise a stow inherits whatever
                # the last jog left behind -- a precision-mode crawl, say.
                self._apply_profile_limits(actuator_name, profile, None, None)
                profile.set_target_position(target)

    def _measured_position(self, actuator_name: str) -> float:
        """
        Read an actuator's current position.

        Args:
            actuator_name: The unprefixed actuator name.

        Returns:
            The actuator length, in its ctrl units.
        """
        return float(self.actuator(actuator_name).length[0])

    def _note_command(self, actuator_name: str) -> None:
        """Record that a caller has just commanded this actuator."""
        if actuator_name in self.actuator_command_seq:
            self.actuator_command_seq[actuator_name] += 1

    def _set_actuator_position(
        self,
        actuator_name: str,
        pos: float,
        max_vel: float | None = None,
        max_accel: float | None = None,
    ) -> None:
        """Command an absolute position, rate limited if the actuator has limits."""
        self._note_command(actuator_name)
        profile = self.joint_profiles.get(actuator_name)
        if profile is None:
            self.actuator(actuator_name).ctrl = pos
        else:
            self._apply_profile_limits(actuator_name, profile, max_vel, max_accel)
            profile.set_target_position(self._clamp_to_travel(actuator_name, pos))

    def _set_actuator_velocity(
        self,
        actuator_name: str,
        vel: float,
        dt: float,
        max_accel: float | None = None,
    ) -> None:
        """Jog an actuator, rate limited if the actuator has limits."""
        self._note_command(actuator_name)
        profile = self.joint_profiles.get(actuator_name)
        if profile is None:
            current = float(self.actuator(actuator_name).ctrl[0])
            self.actuator(actuator_name).ctrl = current + vel * dt
        else:
            self._apply_profile_limits(actuator_name, profile, vel, max_accel)
            profile.set_target_velocity(vel)

    def _update_joint_profiles(self, dt: float) -> None:
        """Advance every profile one control interval and write out the setpoints."""
        for name, profile in self.joint_profiles.items():
            pos = profile.update(dt)
            if profile.mode == profile.VELOCITY:
                # Position goals are already clipped in `_set_actuator_position`;
                # only an integrating jog can run off the end. `set_position()`
                # parks the setpoint on the limit and zeroes the velocity, so
                # there is nothing to unwind when the jog reverses.
                clamped = self._clamp_to_travel(name, pos)
                if clamped != pos:
                    profile.set_position(clamped)
                    pos = clamped
            self.actuator(name).ctrl = pos

    def update_joint_limits(self) -> None:
        """
        Publish this robot's joint limits to its proxies.

        Returns:
            None.
        """
        limits = {}
        for i in range(self.mjmodel.njnt):
            if not self.owns_body(int(self.mjmodel.jnt_bodyid[i])):
                continue
            name = mujoco._functions.mj_id2name(self.mjmodel, mujoco._enums.mjtObj.mjOBJ_JOINT, i)
            if not name or not name.startswith(self.prefix):
                continue
            name = name[len(self.prefix):]
            joint_range = self.mjmodel.jnt_range[i]  # This gives [lower_limit, upper_limit]
            try:
                actuator = Actuators.get_actuator_by_joint_names_in_mjcf(name)
                if actuator not in limits:
                    limits[actuator] = []
                limits[actuator].append((joint_range[0], joint_range[1]))
            except:
                ...

        for actuator, ranges in limits.items():
            if actuator == Actuators.arm:
                min_limit = 0.0
                max_limit = sum(r[1] for r in ranges)
            elif actuator == Actuators.gripper and not self.use_diff_drive:
                    def get_angle_from_chord_length_and_radius(radius_m, chord_m):
                        return 2 * np.arcsin(chord_m / (2 * radius_m))   # radians

                    max_limit = get_angle_from_chord_length_and_radius(
                                            self.robot_settings['gripper_conversion']['finger_length_m'],
                                            self.robot_settings['gripper_conversion']['aperture_open_m'],
                                            )
                    min_limit = get_angle_from_chord_length_and_radius(
                                            self.robot_settings['gripper_conversion']['finger_length_m'],
                                            self.robot_settings['gripper_conversion']['aperture_closed_m'],
                                            )

            else:
                min_limit, max_limit = ranges[-1]

            self.data_proxies.set_joint_limit(
                actuator=actuator, min_max=(min_limit, max_limit)
            )

    # -- Status and commands -------------------------------------------------

    def _is_robot_geom(self, geom_id: int) -> bool:
        """
        Whether a geom is one of this robot's, for the self-collision check.

        Args:
            geom_id: Any geom in the model.

        Returns:
            True if the geom is on this robot and has a robot-part name.
        """
        if not self.owns_body(int(self.mjmodel.geom_bodyid[geom_id])):
            return False
        g_name = mujoco.mj_id2name(self.mjmodel, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if not g_name:
            return False
        return "link_" in g_name or "_link" in g_name or "stretch" in g_name or "base_" in g_name

    def pull_status(self) -> None:
        """
        Read this robot's joint, base and contact state from the simulator and publish it.

        Base pose comes from the base_link body pose. In omni mode the base twist
        comes from wheel odometry over the ground-truth wheel joint velocities, so
        it reflects wheel slip but not encoder noise. The result is written to the
        robot's status proxy rather than returned.

        Returns:
            None.
        """

        new_status = StatusStretchJoints.default()
        new_status.fps = self.server.physics_fps_counter.fps

        new_status.time = self.mjdata.time
        new_status.sim_to_real_time_ratio_msg = self.server.physics_fps_counter.sim_to_real_time_ratio_msg
        new_status.lift.pos = self.actuator(Actuators.lift.name).length[0]
        new_status.lift.vel = self.actuator(Actuators.lift.name).velocity[0]
        new_status.lift.effort = self.actuator(Actuators.lift.name).force[0]

        new_status.arm.pos = self.actuator(Actuators.arm.name).length[0]
        new_status.arm.vel = self.actuator(Actuators.arm.name).velocity[0]
        new_status.arm.effort = self.actuator(Actuators.arm.name).force[0]

        if self.use_diff_drive:
            # Head joints are only available in Stretch 3. Using diff drive is assuming we're using Stretch 3. TODO: add an explicit flag for head joint to avoid confusion
            new_status.head_pan.pos = self.actuator(Actuators.head_pan.name).length[0]
            new_status.head_pan.vel = self.actuator(Actuators.head_pan.name).velocity[0]
            new_status.head_pan.effort = self.actuator(Actuators.head_pan.name).force[0]

            new_status.head_tilt.pos = self.actuator(Actuators.head_tilt.name).length[0]
            new_status.head_tilt.vel = self.actuator(Actuators.head_tilt.name).velocity[0]
            new_status.head_tilt.effort = self.actuator(Actuators.head_tilt.name).force[0]

        new_status.wrist_yaw.pos = self.actuator(Actuators.wrist_yaw.name).length[0]
        new_status.wrist_yaw.vel = self.actuator(Actuators.wrist_yaw.name).velocity[0]
        new_status.wrist_yaw.effort = self.actuator(Actuators.wrist_yaw.name).force[0]

        new_status.wrist_pitch.pos = self.actuator(Actuators.wrist_pitch.name).length[0]
        new_status.wrist_pitch.vel = self.actuator(Actuators.wrist_pitch.name).velocity[0]
        new_status.wrist_pitch.effort = self.actuator(Actuators.wrist_pitch.name).force[0]

        new_status.wrist_roll.pos = self.actuator(Actuators.wrist_roll.name).length[0]
        new_status.wrist_roll.vel = self.actuator(Actuators.wrist_roll.name).velocity[0]
        new_status.wrist_roll.effort = self.actuator(Actuators.wrist_roll.name).force[0]


        if self.use_diff_drive:
            new_status.gripper.pos = self._to_real_gripper_range(
                self.actuator("gripper").length[0]
            )
            new_status.gripper.vel = self.actuator("gripper").velocity[
                0
            ]  # This is still in sim gripper range
            new_status.gripper.effort = self.actuator("gripper").force[0]
        else:
            new_status.gripper_left_finger.pos = self.actuator(Actuators.gripper_left_finger.name).length[0]
            new_status.gripper_left_finger.vel = self.actuator(Actuators.gripper_left_finger.name).velocity[0]
            new_status.gripper_left_finger.effort = self.actuator(Actuators.gripper_left_finger.name).force[0]
            new_status.gripper_right_finger.pos = self.actuator(Actuators.gripper_right_finger.name).length[0]
            new_status.gripper_right_finger.vel = self.actuator(Actuators.gripper_right_finger.name).velocity[0]
            new_status.gripper_right_finger.effort = self.actuator(Actuators.gripper_right_finger.name).force[0]

            # Populate gripper status (aperture in radians) by converting from finger URDF joint angle
            avg_finger_pos = (new_status.gripper_left_finger.pos + new_status.gripper_right_finger.pos) / 2.0
            new_status.gripper.pos = self.urdf_angle_radians_to_aperture_angle_radians(avg_finger_pos)
            new_status.gripper.vel = (new_status.gripper_left_finger.vel + new_status.gripper_right_finger.vel) / 2.0
            new_status.gripper.effort = (new_status.gripper_left_finger.effort + new_status.gripper_right_finger.effort) / 2.0

        left_wheel_vel = self.actuator(Actuators.left_wheel_vel.name).velocity[0]
        right_wheel_vel = self.actuator(Actuators.right_wheel_vel.name).velocity[0]

        if not self.use_diff_drive:
            # We use ground truth wheel velocity to calculate wheel odometry
            # We won't see motor or encoder noise represented, but we will see wheel slip and numerical integration.
            # qvel is the wheel (output-shaft) speed; _set_wheel_vel applies the gear ratio itself.
            left_wheel_vel = self.joint(Actuators.left_wheel_vel.get_joint_names_in_mjcf()[1]).qvel[0]
            back_wheel_vel = self.joint(Actuators.back_wheel_vel.get_joint_names_in_mjcf()[1]).qvel[0]
            right_wheel_vel = self.joint(Actuators.right_wheel_vel.get_joint_names_in_mjcf()[1]).qvel[0]
            self.base_controller._set_wheel_vel(left_wheel_vel=left_wheel_vel, back_wheel_vel=back_wheel_vel, right_wheel_vel=right_wheel_vel)

            # Compute wheel odometry and assign it
            self.base_controller._update_odom(1.0 / self.control_rate_hz)
            new_status.base.x_vel = self.base_controller.status['x_vel']
            new_status.base.y_vel = self.base_controller.status['y_vel']
            new_status.base.theta_vel = self.base_controller.status['theta_vel']
            new_status.base.x, new_status.base.y, new_status.base.theta = self.base_controller.get_base_pose()
            new_status.base.active_translate_x = (self.base_controller.active_translate_x is not None)
            new_status.base.active_translate_y = (self.base_controller.active_translate_y is not None)
            new_status.base.active_rotate = (self.base_controller.active_rotate is not None)
        else:
            (
                new_status.base.x_vel,
                new_status.base.theta_vel,
            ) = utils.diff_drive_fwd_kinematics(left_wheel_vel, right_wheel_vel)

            (
                new_status.base.x,
                new_status.base.y,
                new_status.base.theta,
            ) = self.base_controller.get_base_pose()



        new_status.actuators_in_motion = [
            name for name, profile in self.joint_profiles.items() if not profile.is_settled
        ]

        # Only contacts between two parts of this robot count: touching another
        # robot in the scene is a collision, but not a self-collision.
        new_status.is_self_colliding = False
        for i in range(self.mjdata.ncon):
            contact = self.mjdata.contact[i]
            if self._is_robot_geom(contact.geom1) and self._is_robot_geom(contact.geom2):
                # A lot of geoms might technically intersect by design depending on limits, but ncon tracks active contacts.
                new_status.is_self_colliding = True
                break

        # From the previous control cycle: `pull_status()` runs ahead of the
        # safe motions, so this is the tilt they last acted on.
        overtilt = self.safe_motion_manager.controllers.get("safe_motion_overtilt_avoid")
        if overtilt is not None:
            new_status.gravity_tilt = overtilt.status["gravity_tilt"]
            new_status.in_overtilt = overtilt.status["in_overtilt"]

        guarded = self.safe_motion_manager.controllers.get("safe_motion_guarded_contact")
        if guarded is not None:
            new_status.guarded_events = guarded.status["guarded_events"]
            new_status.in_guarded_event = dict(guarded.status["in_guarded_event"])

        self.data_proxies.set_status(new_status)

    def _to_real_gripper_range(self, pos: float) -> float:
        """
        Map the gripper position to real gripper range
        """
        return utils.map_between_ranges(
            pos,
            self.robot_settings["sim_gripper_min_max"],
            self.robot_settings["gripper_min_max"],
        )

    def push_command(self, command_status: StatusCommand) -> None:
        """
        Turn this robot's pending commands into actuator setpoints, and step its
        joint profiles and base controller one control interval.

        Commands that were acted on have their trigger cleared and are written
        back to the robot's command proxy.

        Args:
            command_status: The robot's current command, from its proxies.

        Returns:
            None.
        """
        modified = False
        # move_by
        for _, command in command_status.move_by.items():
            if command.trigger:
                command.trigger = False
                modified = True
                actuator_name = command.actuator_name
                pos = command.pos
                if actuator_name in (Actuators.base_translate.name, Actuators.base_translate_y.name, Actuators.base_rotate.name):
                    self.base_controller.push_command(command)
                elif actuator_name == Actuators.gripper.name:
                    if self.use_diff_drive:
                        current_value = self._to_real_gripper_range(
                            self.actuator(actuator_name).length[0]
                        )
                        self.actuator(actuator_name).ctrl = self._to_sim_gripper_range(
                            current_value + pos
                        )
                    else:
                        current_ctrl_left = self._measured_position(
                            Actuators.gripper_left_finger.name
                        )
                        current_aperture = self.urdf_angle_radians_to_aperture_angle_radians(current_ctrl_left)
                        target_aperture = current_aperture + pos
                        finger_pos = self.aperture_angle_radians_to_urdf_angle_radians(target_aperture)
                        self._set_actuator_position(Actuators.gripper_left_finger.name, finger_pos)
                        self._set_actuator_position(Actuators.gripper_right_finger.name, finger_pos)
                else:
                    current_value = self._measured_position(actuator_name)
                    self._set_actuator_position(
                        actuator_name, current_value + pos, command.vel, command.accel
                    )

        # move_to
        for _, command in command_status.move_to.items():
            if command.trigger:
                command.trigger = False
                modified = True
                actuator_name = command.actuator_name

                pos = command.pos
                if actuator_name in (Actuators.base_translate.name, Actuators.base_translate_y.name, Actuators.base_rotate.name):
                    raise NotImplementedError(
                        f"Cannot set move_to for {actuator_name}, which is a relative joint."
                    )
                elif actuator_name == Actuators.gripper.name:
                    if self.use_diff_drive:
                        self.actuator(actuator_name).ctrl = self._to_sim_gripper_range(pos)
                    else:
                        finger_pos = self.aperture_angle_radians_to_urdf_angle_radians(pos)
                        # The aperture -> finger map is linear, so rates scale by it too.
                        finger_scale = self.aperture_angle_radians_to_urdf_angle_radians(
                            1.0
                        ) - self.aperture_angle_radians_to_urdf_angle_radians(0.0)
                        finger_vel = None if command.vel is None else command.vel * finger_scale
                        finger_accel = (
                            None if command.accel is None else command.accel * finger_scale
                        )
                        self._set_actuator_position(
                            Actuators.gripper_left_finger.name,
                            finger_pos,
                            finger_vel,
                            finger_accel,
                        )
                        self._set_actuator_position(
                            Actuators.gripper_right_finger.name,
                            finger_pos,
                            finger_vel,
                            finger_accel,
                        )
                else:
                    self._set_actuator_position(
                        actuator_name, pos, command.vel, command.accel
                    )

        # joint_velocities (continuous integration control)
        #
        # A zero here is a real command -- "stop" -- rather than a no-op, so that
        # releasing a jog decelerates through the profile instead of freezing the
        # setpoint mid-ramp. Entries are removed outright by `set_move_to()` /
        # `set_move_by()`, which is what hands the joint back to position mode.
        dt = 1.0 / self.control_rate_hz
        for actuator_name, jog in list(command_status.joint_velocities.items()):
            target_vel = jog.vel
            target_accel = jog.accel
            if actuator_name == Actuators.gripper.name:
                if self.use_diff_drive:
                    if target_vel == 0.0:
                        continue
                    current_ctrl = self._to_real_gripper_range(
                        self.actuator(actuator_name).ctrl[0]
                    )
                    self.actuator(actuator_name).ctrl = self._to_sim_gripper_range(
                        current_ctrl + target_vel * dt
                    )
                else:
                    # The jog is given in aperture radians; the fingers are
                    # commanded in URDF radians, and the two are related by a
                    # fixed linear map, so the rate scales by the same factor.
                    aperture_to_finger = self.aperture_angle_radians_to_urdf_angle_radians(
                        1.0
                    ) - self.aperture_angle_radians_to_urdf_angle_radians(0.0)
                    finger_vel = target_vel * aperture_to_finger
                    finger_accel = (
                        None if target_accel is None else target_accel * aperture_to_finger
                    )
                    self._set_actuator_velocity(
                        Actuators.gripper_left_finger.name, finger_vel, dt, finger_accel
                    )
                    self._set_actuator_velocity(
                        Actuators.gripper_right_finger.name, finger_vel, dt, finger_accel
                    )
            else:
                self._set_actuator_velocity(actuator_name, target_vel, dt, target_accel)

        # set_base_velocity
        if command_status.base_velocity is not None and command_status.base_velocity.trigger:
            command_status.base_velocity.trigger = False
            modified = True
            self.base_controller.push_command(command_status.base_velocity)

        # led_ring
        if command_status.led_ring is not None and command_status.led_ring.trigger:
            command_status.led_ring.trigger = False
            modified = True
            self._led_ring = command_status.led_ring
        self._update_led_ring()

        # keyframe
        if command_status.keyframe is not None and command_status.keyframe.trigger:
            command_status.keyframe.trigger = False
            modified = True
            self._apply_keyframe(command_status.keyframe.name)

        self._update_joint_profiles(dt)
        self.base_controller.update()

        if modified:
            self.data_proxies.set_command(command_status)

    def _update_led_ring(self) -> None:
        """Drive the head LED rings' material from the current command.

        Called every control step, so an animation advances with sim time
        rather than wall time and stays in step with a paused or stepped sim.
        """
        if self._led_ring_matid == -1:
            return

        cmd = self._led_ring
        r, g, b, a = cmd.rgba
        period = max(cmd.period_s, 1e-6)
        phase = (self.mjdata.time % period) / period

        if cmd.animation == LedRingAnimation.off:
            level = 0.0
        elif cmd.animation == LedRingAnimation.pulse:
            # Raised cosine: full brightness once per period, never negative.
            level = 0.5 * (1.0 - np.cos(2.0 * np.pi * phase))
        elif cmd.animation == LedRingAnimation.blink:
            level = 1.0 if phase < 0.5 else 0.0
        else:
            level = 1.0

        self.mjmodel.mat_rgba[self._led_ring_matid] = (r * level, g * level, b * level, a)

    def _to_sim_gripper_range(self, pos: float) -> float:
        """
        Map the gripper position to sim gripper range
        """
        return utils.map_between_ranges(
            pos,
            self.robot_settings["gripper_min_max"],
            self.robot_settings["sim_gripper_min_max"],
        )

    # NOTE: This is copied from gripper_conversions.py to avoid a stretch4_body dependency, except the urdf offset hsa been removed
    def aperture_angle_radians_to_urdf_angle_radians(self, aperture_angle_radians):

        def get_angle_from_chord_length_and_radius(radius_m, chord_m):
            return 2 * np.arcsin(chord_m / (2 * radius_m))   # radians

        aperture_open_rad = get_angle_from_chord_length_and_radius(
                                self.robot_settings['gripper_conversion']['finger_length_m'],
                                self.robot_settings['gripper_conversion']['aperture_open_m'],
                                )

        aperture_close_rad = get_angle_from_chord_length_and_radius(
                                self.robot_settings['gripper_conversion']['finger_length_m'],
                                self.robot_settings['gripper_conversion']['aperture_closed_m'],
                                )

        return utils.map_between_ranges(
            aperture_angle_radians,
            (aperture_close_rad, aperture_open_rad),
            (self.robot_settings['gripper_conversion']['urdf_closed_rad'], self.robot_settings['gripper_conversion']['urdf_open_rad'])
            )

    def urdf_angle_radians_to_aperture_angle_radians(self, urdf_angle_radians):
        def get_angle_from_chord_length_and_radius(radius_m, chord_m):
            return 2 * np.arcsin(chord_m / (2 * radius_m))   # radians

        aperture_open_rad = get_angle_from_chord_length_and_radius(
                                self.robot_settings['gripper_conversion']['finger_length_m'],
                                self.robot_settings['gripper_conversion']['aperture_open_m'],
                                )

        aperture_close_rad = get_angle_from_chord_length_and_radius(
                                self.robot_settings['gripper_conversion']['finger_length_m'],
                                self.robot_settings['gripper_conversion']['aperture_closed_m'],
                                )

        return utils.map_between_ranges(
            urdf_angle_radians,
            (self.robot_settings['gripper_conversion']['urdf_closed_rad'], self.robot_settings['gripper_conversion']['urdf_open_rad']),
            (aperture_close_rad, aperture_open_rad)
            )
