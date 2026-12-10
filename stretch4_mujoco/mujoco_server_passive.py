import threading
import time
from stretch4_mujoco.datamodels.status_command import StatusCommand
from stretch4_mujoco.utils import Rx, Ry, Rz, override
import numpy as np

import click
import mujoco
import mujoco._functions
import mujoco.viewer
from mujoco._enums import mjtGeom
from stretch4_mujoco.enums.stretch_cameras import StretchCameras
from stretch4_mujoco.mujoco_robot import MujocoRobot
from stretch4_mujoco.mujoco_server import MujocoServer
from stretch4_mujoco.utils import FpsCounter

import mujoco._enums


class MujocoServerPassive(MujocoServer):
    """
    A MujocoServer flavor that uses the mujoco passive viewer.

    Use `MujocoServerPassive.launch_server()` to start the simulator.

    To render offscreen cameras, please call `set_camera_manager(False,,)` and then `camera_manager.pull_camera_data_at_camera_rate()` in the UI thread.

    On MacOS, this needs to be started with `mjpython`. If you're using StretchMujocoSimulator.start(), this is automatically handled.

    https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer
    """

    @override
    def run(
        self,
        show_viewer_ui: bool,
        camera_hz: float,
        cameras_to_use: list[StretchCameras],
    ) -> None:
        """
        Set up camera rendering on the UI thread, then run the passive viewer.

        Args:
            show_viewer_ui: Whether to show the viewer's side panels.
            camera_hz: Rate to render the cameras at.
            cameras_to_use: The cameras to render for each robot.

        Returns:
            None.
        """
        # We're using the passive viewer, and have access to the UI thread. We can manage camera rendering on the UI thread:
        self.set_camera_manager(
            use_camera_thread=False,
            use_threadpool_executor=False,
            camera_hz=camera_hz,
            cameras_to_use=cameras_to_use,
        )
        # Must happen before the viewer opens its window, see there.
        self.camera_manager.create_renderers_for_all_robots()

        self._run_ui_simulation(show_viewer_ui)

    @override
    def _run_ui_simulation(self, show_viewer_ui: bool):
        """
        Start the Mujoco viewer in passive mode, with a thread stepping physics.

        Cameras render on this thread at the camera rate until the viewer
        window closes or a stop is requested. On macOS, this needs to be
        started with `mjpython`.

        https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer

        Args:
            show_viewer_ui: Whether to show the viewer's left and right panels.

        Returns:
            None.
        """
        self.viewer =  mujoco.viewer.launch_passive(
            model=self.mjmodel, data=self.mjdata, show_left_ui=show_viewer_ui, show_right_ui=show_viewer_ui
        )

        self.viewer._opt.flags[mujoco._enums.mjtVisFlag.mjVIS_RANGEFINDER] = False # Disables the lidar yellow lines.

        if self.viewer_track_body is not None:
            self._track_body_with_viewer_camera(self.viewer, self.viewer_track_body)
        elif self.viewer_look_at_body is not None:
            self._point_free_camera_at_body(self.viewer, self.viewer_look_at_body)

        with self.viewer as viewer:
            physics_thread = threading.Thread(
                target=self._physics_loop,
                name="PhysicsThread",
                args=(viewer.lock(), lambda: viewer.is_running() and not self._is_requested_to_stop()),
                daemon=True,
            )
            physics_thread.start()

            fps = FpsCounter()
            UI_FPS_CAP_RATE = (
                self.camera_manager.camera_rate
            )  # 1/Hz.Put the UI thread to sleep so that the physics thread can do work, to mitigate `viewer.lock()` locking physics thread.

            click.secho(
                f"Using the Mujoco Passive Viewer. Note: UI thread and camera rendering is capped to {1/UI_FPS_CAP_RATE}Hz to increase performance. You can set this rate using the `camera_rate` argument.",
                fg="green",
            )

            # Replace the camera_lock with the viewer lock so that we're not accessing mjdata at the same time as the physics thread.
            self.camera_manager.camera_lock = viewer.lock() #type: ignore

            last_warning = 0.0

            while viewer.is_running() and not self._is_requested_to_stop():
                fps.tick()
                start_time = time.perf_counter()
                # print(f"UI thread: {fps.fps=}, {self.physics_fps_counter.fps=}, {self.camera_manager.camera_fps_counter.fps=}")

                self.camera_manager.pull_camera_data_at_camera_rate(is_sleep_until_ready=False)

                viewer.sync()

                time_until_next_ui_update = UI_FPS_CAP_RATE - (time.perf_counter() - start_time)
                if time_until_next_ui_update > 0:
                    # Put the UI thread to sleep so that the physics thread can do work, to mitigate `viewer.lock()` taking up ticks.
                    time.sleep(time_until_next_ui_update)
                elif (start_time - last_warning) > 30.0:  # Only print warning every 30s
                    click.secho(
                        f"WARNING: Passive viewer and camera rendering is below the requested {1/UI_FPS_CAP_RATE}FPS on the last render.",
                        fg="yellow",
                    )
                    last_warning = start_time

            self.close()

            # The viewer's own render thread runs until the viewer is closed, so
            # joining it first always waited out the full timeout. Stop physics
            # first, since it steps under `viewer.lock()`.
            physics_thread.join(timeout=5.0)
            viewer.close()

            # Wait for any active threads to close, otherwise the mujoco window gets stuck:
            active_threads = threading.enumerate()
            for index, thread in enumerate(active_threads):
                if thread != threading.main_thread() and not isinstance(
                    thread, threading._DummyThread
                ):
                    click.secho(
                        f"Stopping thread {index}/{len(active_threads)-1} on the Mujoco Process.",
                        fg="blue",
                    )
                    thread.join(timeout=5.0)

            click.secho("Mujoco viewer has terminated.", fg="blue")

    def push_command(self, command_status: StatusCommand, robot: MujocoRobot | None = None) -> None:
        """
        Draw any requested world-frame arrows in the viewer, then apply the robot's commands.

        Args:
            command_status: The robot's current command, from its proxies.
            robot: The robot that sent it, or None for robot 0.

        Returns:
            None.
        """
        command_arrows = command_status.coordinate_frame_arrows_viz.copy()

        for arrows in command_arrows:
            if arrows.trigger:
                self._add_axes_to_user_scn(self.viewer.user_scn, np.array(arrows.position) , arrows.rotation)

                command_status.coordinate_frame_arrows_viz.remove(arrows)

        super().push_command(command_status, robot)


    @override
    def _track_body_with_viewer_camera(
        self,
        viewer,
        body_name: str,
        distance: float = 2.5,
        azimuth: float = 135.0,
        elevation: float = -20.0,
    ) -> None:
        """
        Point the viewer camera at a body and keep it there as the body moves.

        Mujoco's default free camera frames the whole model, which is fine for a
        robot on its own but useless in a large scene: in a procthor house the
        robot is a few pixels somewhere in a floorplan, and the house is not
        centred on the origin, so it may not even be on screen.

        A tracking camera follows the body instead. Orbiting, panning and zooming
        still work -- `azimuth`, `elevation` and `distance` only set where the
        camera starts.

        The camera follows the body's *position* but keeps a fixed world heading:
        it does not swing round as the robot turns, so the default three-quarter
        view is only a three-quarter view at the pose the robot spawns in. That
        is deliberate -- a camera that yaws with the base is unpleasant to watch
        -- but it does mean you may want to orbit once after the robot has
        driven somewhere.

        Note that Mujoco tracks the *root* of the named body's kinematic tree,
        not the body itself: `mjv_updateCamera` sets the camera's lookat to
        `subtree_com[body_rootid[trackbodyid]]`. For a robot that means its
        overall centre of mass, whichever of its bodies is named here.

        Args:
            viewer: the passive viewer handle.
            body_name: body to follow. A missing name is a warning, not an
                error -- an unframed camera is a much smaller problem than a
                simulator that refuses to start.
            distance: initial camera distance from the body, in metres.
            azimuth: initial horizontal camera angle, in degrees.
            elevation: initial vertical camera angle, in degrees. Negative looks
                down at the robot.
        """
        body_id = mujoco._functions.mj_name2id(
            self.mjmodel, mujoco._enums.mjtObj.mjOBJ_BODY, body_name
        )
        if body_id == -1:
            click.secho(
                f"Viewer camera cannot follow body {body_name!r}: no such body in the scene. "
                "Leaving the camera at Mujoco's default framing.",
                fg="yellow",
            )
            return

        viewer.cam.type = mujoco._enums.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = body_id
        viewer.cam.distance = distance
        viewer.cam.azimuth = azimuth
        viewer.cam.elevation = elevation

    def _point_free_camera_at_body(
        self,
        viewer,
        body_name: str,
        distance: float = 2.5,
        azimuth: float = 135.0,
        elevation: float = -20.0,
    ) -> None:
        """
        Aim the viewer's free camera at a body once, at startup.

        Solves the same problem as `_track_body_with_viewer_camera()` -- a robot a
        few pixels across somewhere in a house that is not centred on the origin --
        while leaving a plain free camera behind. That is the difference worth
        knowing: a tracking camera keeps rewriting `lookat` from the body's
        position every frame, so panning away from the robot is impossible, and the
        robot can never leave the centre of the picture. A free camera aimed once
        does what the mouse says from then on, and the robot drives around inside
        the shot.

        The point aimed at is the same one a tracking camera would follow: the
        centre of mass of the named body's kinematic subtree (`mjv_updateCamera`
        uses `subtree_com[body_rootid[trackbodyid]]`), which for a robot sits
        around its middle rather than down at the floor where its root body is.

        Args:
            viewer: the passive viewer handle.
            body_name: body to aim at. A missing name is a warning, not an error --
                an unframed camera is a much smaller problem than a simulator that
                refuses to start.
            distance: camera distance from the body, in metres.
            azimuth: horizontal camera angle, in degrees.
            elevation: vertical camera angle, in degrees. Negative looks down at
                the robot.
        """
        body_id = mujoco._functions.mj_name2id(
            self.mjmodel, mujoco._enums.mjtObj.mjOBJ_BODY, body_name
        )
        if body_id == -1:
            click.secho(
                f"Viewer camera cannot be aimed at body {body_name!r}: no such body in the "
                "scene. Leaving the camera at Mujoco's default framing.",
                fg="yellow",
            )
            return

        viewer.cam.type = mujoco._enums.mjtCamera.mjCAMERA_FREE
        viewer.cam.fixedcamid = -1
        viewer.cam.trackbodyid = -1
        viewer.cam.lookat[:] = self.mjdata.subtree_com[self.mjmodel.body_rootid[body_id]]
        viewer.cam.distance = distance
        viewer.cam.azimuth = azimuth
        viewer.cam.elevation = elevation

    def _add_axes_to_user_scn(self,
                            user_scn,
                            origin: np.ndarray,
                            rotation: tuple[float,float,float],
                            length: float = 0.2,
                            radius: float = 0.006):
        """
        Draw a right-handed RGB frame in `user_scn` using mjv_initGeom.

        * +X red, +Y green, +Z blue
        * `origin` 3-vector in world frame
        * `R`      3×3 rotation matrix, columns are local x,y,z in world frame
        """
        colors = np.array([[1, 0, 0, 1],   # +X
                        [0, 1, 0, 1],      # +Y
                        [0, 0, 1, 1]])     # +Z

        rot_matrix = Rx(rotation[0]) @ Ry(rotation[1]) @ Rz(rotation[2])
        for axis in range(3):
            if axis == 0:
                # Rotate +Z to +X: -90° about Y-axis
                R = np.array([
                    [0, 0, 1],
                    [0, 1, 0],
                    [-1, 0, 0]
                ])
            elif axis ==1:
                # Rotate +Z to +Y: -90° about X-axis
                R = np.array([
                    [-1, 0, 0],
                    [0, 0, 1],
                    [0, 1, 0]
                ])
            elif axis ==2:
                # No rotation needed
                R = np.eye(3)

            R = rot_matrix @ R

            size = [radius, radius, length]

            geom = user_scn.geoms[user_scn.ngeom]
            mujoco._functions.mjv_initGeom(
                geom,
                type= mjtGeom.mjGEOM_ARROW,
                size=size,
                pos=origin,
                mat=np.array(R).flatten(),
                rgba=colors[axis],
            )
            user_scn.ngeom += 1
