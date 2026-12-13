# Robot Hardware & Sensor Configuration

<div align="center">
  <img src="../assets/hardware_config.svg" alt="Custom 2950-point Robot Hardware Layout" width="100%"/>
</div>

## Verified Custom Configuration (`robot_config/custom_robot_2950.json`)
Built within the official **3,000-point Erebus v26.1 customization budget** (**`2950 / 3000` points used**, validated via `validate_custom_robot_config()` and Erebus `ProtoGenerator`):

| Component | Device Name(s) | Mounting / Geometry | Cost (pts) | Role |
| --- | --- | --- | ---: | --- |
| Differential Drive Wheels | `wheel1 motor`/`sensor`, `wheel2 motor`/`sensor` | `x = ±0.026 m`, `y = 0.0015 m` | 600 | Closed-loop velocity & encoder odometry |
| 360° Planar LiDAR | `lidar` | `x = 0, y = 0.0275 m, z = 0` | 500 | Swept corridor clearance, half-tile/wall mapping, target range raycast |
| GPS | `gps` | Centered (`y = 0.0115 m`) | 250 | Planar `(x, z)` fusion, slip validation, vertical `Y` trap drop sensing |
| Inertial Unit | `inertial_unit` | Centered (`y = 0.0115 m`) | 100 | Drift-free NUE world yaw (`0 rad = -Z North`, `+CCW`) |
| Floor Colour Sensor | `colour_sensor` | Front belly (`z = -0.030 m`) | 100 | Ground RGB for normal, swamp, trap, checkpoint, and passage tiles |
| Left Front Camera | `camera_left` | `x = -0.012 m, z = -0.037 m`, `+25°`, `64×64`, `FOV 1.0 rad` | 700 | Angled corridor & wall target recognition |
| Right Front Camera | `camera_right` | `x = +0.012 m, z = -0.037 m`, `-25°`, `64×64`, `FOV 1.0 rad` | 700 | Angled corridor & wall target recognition |
| Supervisor Comms | `emitter`, `receiver` | Built-in Erebus chassis | 0 | Official 9B target packets, `'G'` game info, `'L'` LoP, `'M'` map, `'E'` exit |
| **Total** | | | **2950 / 3000** | **100% Legal Custom Robot** |

## Hardware Abstraction & Fallback (`hal.py`)
`RobotHAL` automatically inspects attached Webots devices at startup:
- **Primary Profile (`custom_lidar_imu`):** `wheel1/2`, `lidar`, `inertial_unit`, `gps`, `colour_sensor`, `camera_left`, `camera_right`.
- **Default Fallback (`default_epuck`):** Automatically supports default Webots E-puck (`left/right wheel motor`, `ps0..ps7` IR array, `gyro`, `gps`, `colour_sensor`, `camera_left/centre/right` `64×40`), including an initial 5 cm GPS heading calibration probe when no `InertialUnit` is present.
