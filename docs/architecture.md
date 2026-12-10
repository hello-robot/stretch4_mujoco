# Using the Mujoco Simulator with Stretch

When using Mujoco to simulate Stretch, you can command [joints](../stretch4_mujoco/enums/actuators.py) and access joint poses and [camera](../stretch4_mujoco/enums/stretch_cameras.py) data.

## Getting Started

1. Read the [README](../README.md) to install the required dependencies.
2. Check out the controller examples, such as:

- [keyboard_teleop.py](../examples/keyboard_teleop.py)
- [gamepad_teleopy.py](../examples/gamepad_teleop.py)

3. Check out the headless examples, such as:

- [draw_circles.py](../examples/draw_circles.py)
- [camera_feeds.py](../examples/camera_feeds.py)

4. Check out the sensor example: [laser_scan.py](../examples/laser_scan.py)

### Terminology

The following words apply to this document only, to make it easier to read:

- [Mujoco](https://mujoco.readthedocs.io/en/stable/overview.html): An open-source physics engine.
- [Mujoco Viewer](https://mujoco.readthedocs.io/en/stable/programming/samples.html#sasimulate): An interactive Mujoco GUI that ships with Mujoco. This is spawned when you don't use `headless` mode.
- [Headless Mode](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#main-simulation): Using the Mujoco simulation without the Mujoco Viewer. This calls `mj_step` directly to step the simulation. For the purposes of Stretch Mujoco Simulations, this is a performant mode to run simulations in.
- [Stretch Mujoco Simulator](../stretch4_mujoco/stretch4_mujoco_simulator.py): A scaffolding that enables you to send commands and receive sensor data to and from Stretch in a Mujoco environment.

## Control Flow

All simulations using [Stretch Mujoco Simulator](../stretch4_mujoco/stretch4_mujoco_simulator.py) should have an entry point that looks similar to this:

```python
if __name__ == "__main__":

    # You can use all the camera's, but it takes longer to render, and may affect the overall simulation FPS.
    # cameras_to_use = StretchCameras.all_stretch4()
    cameras_to_use = [StretchCameras.cam_gripper_rgb]

    sim = StretchMujocoSimulator(cameras_to_use=cameras_to_use)

    sim.start(headless=True)
```

> You can use the `start()` method to specify headless or UI view modes. The Passive Viewer is the default and recommended non-headless mode.

> If you are using the simulation for machine-learning applications, it is recommended to use the headless mode for better performance.

> If you are displaying camera data or doing heavy computations on your Control Loop, it is recommended to move your control commands to a thread, and display the camera data on the main thread. See [Displaying camera data using OpenCV](#displaying-camera-data-using-opencv) below and the [camera_feeds.py](../examples/camera_feeds.py) example for more information.

### Commanding Stretch

When the simulator is running, you can use your script to send commands to Stretch, or read data from the simulation.

Use the following command to move the lift to `0.5m`: `sim.lift.move_to(0.5)`

### Reading data from Stretch

There are two methods for pulling data from the simulation: `sim.pull_status()` and `sim.pull_camera_data()`.

#### Stretch Status

Use `sim.pull_status()` to fetch the joint states of the robot.

This method returns a `StatusStretchJoints` [dataclass](../stretch4_mujoco/datamodels/status_stretch_joints.py) with the names of all the joints populated.

The statuses of all the joints are fetched at the same time.

#### Stretch Sensors

Use `sim.pull_sensor_data()` to fetch data from sensors on Stretch.

This methods returns a `StatusStretchSensors` [dataclass](../stretch4_mujoco/datamodels/status_stretch_sensors.py)

The statuses of all the sensors are fetched at the same time.

All the sensors defined in [`stretch.xml`](../stretch4_mujoco/models/scene.xml) are fetched:

```
  <sensor>
    <gyro name="base_gyro" site="base_imu"/>
    <accelerometer name="base_accel" site="base_imu"/>
    <rangefinder name="base_lidar" site="lidar" cutoff="10.0"/>
  </sensor>
```

> Note: The Lidar sensor (implemented as `<rangefinder/>`) is compute intensive. Comment it out in the XML, if you are not using it.

#### Stretch Cameras

Use `sim.pull_camera_data()` to fetch the pixel values from Stretch's cameras.

This method returns a `StatusStretchCameras` [dataclass](../stretch4_mujoco/datamodels/status_stretch_camera.py) with the names of all the cameras populated.

The pixel values of all the renderings of the cameras are fetched at the same time.

Note: this operation is computationally heavy. The more cameras that are requested, the slower the simulation may run.

#### Stretch 3D LiDAR Point Clouds

Use `sim.pull_lidar_points()` or `sim.pull_lidar_points()` to retrieve 3D LiDAR point clouds from the simulated left and right lidars on Stretch 4.

This method returns a dictionary with `"left"` and `"right"` keys, where each value is a NumPy array of shape `(N, 3)` containing the 3D hit points in the world coordinate frame:

```python
lidar_data = sim.pull_lidar_points()

# Access left and right lidar point clouds
left_points = lidar_data["left"]    # shape: (N, 3)
right_points = lidar_data["right"]  # shape: (M, 3)

print(f"Retrieved {len(left_points)} points from left lidar and {len(right_points)} points from right lidar.")
```

##### Displaying camera data using OpenCV

The [camera_feeds.py](../examples/camera_feeds.py) example shows a sample to display camera data using `cv2.imshow()`.

```python

camera_data = sim.pull_camera_data()

for camera in cameras_to_use:
    cv2.imshow(camera.name, camera_data.get_camera_data(camera))

cv2.waitKey(1)
```

> Important Note: you should call `cv2.imshow()` on the MAIN THREAD to avoid getting graphics library (GL) related errors from your OS.

### Misc Stretch Mujoco Simulator API calls

#### World Coordinate Frame Arrows

You can use `sim.add_world_frame((0.1, 0.0, 0.0))` to add arrows dynamically to the Mujoco viewer:

<img src="images/coordinate_frame_arrows.png" width=400/>

This also supports rotating the frame:

```
sim.add_world_frame((0.1,0,0), (0,0,0))
sim.add_world_frame((0.2,0,0), (1.57,0,0)) # (x, y, z), (r, p, y)
```

<img src="images/rotate_coordinate_frames.png" width=400/>

### Multiple robots

Pass `additional_robot_poses` to spawn more Stretch 4 robots next to the one the scene includes, and use `sim.get_robot(index)` to get a handle for each:

```python
from stretch4_mujoco.multi_robot import RobotPose

sim = Stretch4MujocoSimulator(
    additional_robot_poses=[RobotPose(translation=[0.7, 0.0, 0.0])],
)
sim.start()

robot_1 = sim                # robot 0, the scene's own robot
robot_2 = sim.get_robot(1)   # a Stretch4MujocoSimulator for the second robot

robot_1.home()
robot_2.home()
robot_2.lift.move_to(0.8)
```

Every handle has the same joint, base, keyframe, status and LED API as `sim`. Some things to know:

- The extra robots are attached to the scene XML when the simulator starts, so `additional_robot_poses` cannot be combined with a prebuilt `model`. The scene needs a `floor` geom for their omniwheels to drive on.
- A prebuilt `model` can hold several robots instead: build it with `multi_robot.attach_robot()` (or `build_multi_robot_model()`), and `Stretch4MujocoSimulator(model=model)` gives each robot a handle. [molmo_environment.py](../examples/molmo_environment.py) does this with `--num_robots`.
- Robot 0 keeps its plain element names. Robot `i` has its names prefixed with `robot{i}/` (e.g. `robot1/lift`, `robot1/stretch4`), which is what to pass to `viewer_track_body`, for example.
- Each robot has its own keyframes: `home` and `stow` for robot 0, `robot1/home` and `robot1/stow` for robot 1, and so on. `home()` and `stow()` on a handle use its robot's own.
- `start()` homes every robot. `stop()` on any handle stops the whole simulation.

### Cameras and sensors are rendered on demand

Each robot's cameras, sensors and lidar are only rendered once that robot's data is first pulled, so a robot nobody looks at costs nothing to render:

| Pulled with | Starts |
|---|---|
| `pull_camera_data()` | rendering the robot's `cameras_to_use` |
| `pull_sensor_data()`, `pull_line_sensor_points()` | reading the IMU sensors and ray casting the line sensors and base lidar |
| `pull_lidar_points()` | ray casting the two 3D lidars (the most expensive, ~50ms a scan) |

The first pull of each kind blocks until the simulator has produced that data once, so it never returns an empty frame. After that, rendering carries on at its usual rate for the rest of the run, and every pull returns at once. This applies to robot 0 too: `start()` no longer waits for a camera frame.

See [dual_robot.py](../examples/dual_robot.py) for two robots at a table, teleoperated one at a time: Tab switches robots with `--keyboard`, and RT + D-pad right with `--gamepad`. `KeyboardTeleop` and `GamepadTeleop` take a `robots` list for this.

## More to know

### Behind the scenes

When you call `sim.start()`, the following process diagram explains how Mujoco is launched and your Control Loop are managed.

> tl;dr The Mujoco simulator is started on a spawned process, and data is communicated between your main process and the Mujoco process using a [Multiprocesing Manager](https://docs.python.org/3/library/multiprocessing.html#multiprocessing.Manager).

<img src="images/mujoco_server_process_diagram.jpg" width=600>

### Mujoco rendering locks

Mujoco's [passive](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer) and headless modes need some access governance over the `mjdata` and `mjmodel` objects to behave correctly.

When using either of these modes, we are responsible for calling `mj_step` to step the simulation. This also means we're responsible for managing when Mujoco should render scenes. Calling `mj_step` is not a thread-safe operation, and if it's done while a render is rendering, bad things happen. So we use some mutexes to ensure these steps are in sync.

> Note: ignoring the use of mutexes to lock `mjdata` and `mjmodel` before rendering could cause Mujoco to crash, or instability errors such as "WARNING: Inertia matrix is too close to singular at DOF 11. Check model. WARNING: Nan, Inf or huge value in QPOS at DOF 0. The simulation is unstable."
