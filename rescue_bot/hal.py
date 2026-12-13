"""Hardware Abstraction Layer (HAL) for Erebus custom and default Webots robots."""

from dataclasses import dataclass, field
import json
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from rescue_bot.config import (
    ACCEL_CANDIDATES,
    COLOUR_SENSOR_CANDIDATES,
    CUSTOM_ROBOT_BUDGET_POINTS,
    CUSTOM_ROBOT_CAMERA_RESOLUTION_COSTS,
    CUSTOM_ROBOT_COMPONENT_COSTS,
    CUSTOM_ROBOT_COMPONENT_MAX_COUNTS,
    DEFAULT_IR_NAMES,
    EMITTER_CANDIDATES,
    GPS_CANDIDATES,
    GYRO_CANDIDATES,
    IMU_CANDIDATES,
    LEFT_ENCODER_CANDIDATES,
    LEFT_MOTOR_CANDIDATES,
    LIDAR_CANDIDATES,
    RECEIVER_CANDIDATES,
    RIGHT_ENCODER_CANDIDATES,
    RIGHT_MOTOR_CANDIDATES,
    VISION_CAMERA_CANDIDATES,
    RobotParameters,
)
from rescue_bot.logging_utils import RobotLogger


def ensure_webots_controller_importable(
    default_webots_home: str = r"C:\Program Files\Webots",
) -> None:
    """Allow importing Webots' `controller` module when running externally (<extern>)."""
    try:
        import controller  # noqa: F401
        return
    except ImportError:
        pass

    webots_home = os.environ.get("WEBOTS_HOME", default_webots_home)
    if os.path.isdir(webots_home):
        os.environ.setdefault("WEBOTS_HOME", webots_home)
        py_ctrl_path = os.path.join(webots_home, "lib", "controller", "python")
        if os.path.isdir(py_ctrl_path) and py_ctrl_path not in sys.path:
            sys.path.insert(0, py_ctrl_path)
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            ctrl_lib = os.path.join(webots_home, "lib", "controller")
            if os.path.isdir(ctrl_lib):
                os.add_dll_directory(ctrl_lib)


@dataclass
class RobotCapabilities:
    """Summary of sensors and actuators discovered on the active robot."""

    profile: str
    has_drive_motors: bool
    has_encoders: bool
    has_gps: bool
    has_imu: bool
    has_gyro: bool
    has_accelerometer: bool
    has_lidar: bool
    has_colour_sensor: bool
    has_emitter: bool
    has_receiver: bool
    camera_names: List[str] = field(default_factory=list)
    distance_sensor_names: List[str] = field(default_factory=list)


class RobotHAL:
    """Unified hardware wrapper supporting custom 3000-pt robots and default e-puck."""

    def __init__(
        self,
        robot: Optional[Any] = None,
        params: Optional[RobotParameters] = None,
        logger: Optional[RobotLogger] = None,
    ) -> None:
        self.params = params or RobotParameters()
        self.logger = logger or RobotLogger()

        if robot is None:
            ensure_webots_controller_importable()
            from controller import Robot  # type: ignore

            robot = Robot()

        self.robot: Any = robot
        self.logger.attach_time_source(self.get_time)

        basic_ts = int(round(self.robot.getBasicTimeStep())) if hasattr(self.robot, "getBasicTimeStep") else 16
        if basic_ts > 0 and self.params.time_step_ms % basic_ts != 0:
            self.time_step = max(basic_ts, (self.params.time_step_ms // basic_ts) * basic_ts)
        else:
            self.time_step = max(1, self.params.time_step_ms)

        self.left_motor: Optional[Any] = None
        self.right_motor: Optional[Any] = None
        self.left_encoder: Optional[Any] = None
        self.right_encoder: Optional[Any] = None
        self.gps: Optional[Any] = None
        self.imu: Optional[Any] = None
        self.gyro: Optional[Any] = None
        self.accelerometer: Optional[Any] = None
        self.lidar: Optional[Any] = None
        self.colour_sensor: Optional[Any] = None
        self.emitter: Optional[Any] = None
        self.receiver: Optional[Any] = None
        self.cameras: Dict[str, Any] = {}
        self.distance_sensors: Dict[str, Any] = {}

        self._last_left_vel: float = 0.0
        self._last_right_vel: float = 0.0
        self._last_logged_vel: Optional[Tuple[float, float]] = None
        self._step_hooks: List[Callable[[], None]] = []
        self._drive_motors_configured: bool = False

        self._discover_and_enable_devices()
        self.capabilities = self._build_capabilities()
        self._log_device_summary()

    def _safe_get_device(self, name: str) -> Optional[Any]:
        """Lookup device without triggering Webots C/stderr warnings for absent probes."""
        devices_map = getattr(self.robot, "devices", None)
        if isinstance(devices_map, dict):
            return devices_map.get(name)
        try:
            return self.robot.getDevice(name)
        except Exception:
            return None

    def _find_first_device(self, candidates: Iterable[str]) -> Tuple[Optional[str], Optional[Any]]:
        for name in candidates:
            dev = self._safe_get_device(name)
            if dev is not None:
                return name, dev
        return None, None

    def _safe_enable(self, dev: Optional[Any], label: str) -> bool:
        if dev is None:
            return False
        try:
            dev.enable(self.time_step)
            return True
        except Exception as exc:
            self.logger.warn(f"Failed to enable device '{label}': {exc}")
            return False

    def _scan_indexed_devices(self) -> List[Tuple[str, Any, Optional[int]]]:
        """Enumerate all devices when Robot.getNumberOfDevices/getDeviceByIndex exist."""
        found: List[Tuple[str, Any, Optional[int]]] = []
        if not (hasattr(self.robot, "getNumberOfDevices") and hasattr(self.robot, "getDeviceByIndex")):
            return found
        try:
            count = int(self.robot.getNumberOfDevices())
        except Exception:
            return found
        for idx in range(count):
            try:
                dev = self.robot.getDeviceByIndex(idx)
                name = dev.getName() if hasattr(dev, "getName") else f"device_{idx}"
                node_type = dev.getNodeType() if hasattr(dev, "getNodeType") else None
                found.append((name, dev, node_type))
            except Exception:
                continue
        return found

    def _discover_by_node_type(self) -> None:
        """Fallback discovery by Webots Node type for custom-named devices."""
        try:
            from controller import Node  # type: ignore
        except Exception:
            return

        node_map = {
            "GPS": getattr(Node, "GPS", None),
            "IMU": getattr(Node, "INERTIAL_UNIT", None),
            "GYRO": getattr(Node, "GYRO", None),
            "ACCEL": getattr(Node, "ACCELEROMETER", None),
            "LIDAR": getattr(Node, "LIDAR", None),
            "CAMERA": getattr(Node, "CAMERA", None),
            "DIST": getattr(Node, "DISTANCE_SENSOR", None),
            "EMITTER": getattr(Node, "EMITTER", None),
            "RECEIVER": getattr(Node, "RECEIVER", None),
        }

        for name, dev, ntype in self._scan_indexed_devices():
            if ntype is None:
                continue
            if ntype == node_map["GPS"] and self.gps is None:
                self.gps = dev
            elif ntype == node_map["IMU"] and self.imu is None:
                self.imu = dev
            elif ntype == node_map["GYRO"] and self.gyro is None:
                self.gyro = dev
            elif ntype == node_map["ACCEL"] and self.accelerometer is None:
                self.accelerometer = dev
            elif ntype == node_map["LIDAR"] and self.lidar is None:
                self.lidar = dev
            elif ntype == node_map["EMITTER"] and self.emitter is None:
                self.emitter = dev
            elif ntype == node_map["RECEIVER"] and self.receiver is None:
                self.receiver = dev
            elif ntype == node_map["DIST"] and name not in self.distance_sensors:
                self.distance_sensors[name] = dev
            elif ntype == node_map["CAMERA"]:
                if name in COLOUR_SENSOR_CANDIDATES or (
                    hasattr(dev, "getWidth") and hasattr(dev, "getHeight")
                    and dev.getWidth() == 1 and dev.getHeight() == 1
                ):
                    if self.colour_sensor is None:
                        self.colour_sensor = dev
                elif name not in self.cameras:
                    self.cameras[name] = dev

    def _discover_and_enable_devices(self) -> None:
        _, self.left_motor = self._find_first_device(LEFT_MOTOR_CANDIDATES)
        _, self.right_motor = self._find_first_device(RIGHT_MOTOR_CANDIDATES)
        _, self.left_encoder = self._find_first_device(LEFT_ENCODER_CANDIDATES)
        _, self.right_encoder = self._find_first_device(RIGHT_ENCODER_CANDIDATES)

        _, self.gps = self._find_first_device(GPS_CANDIDATES)
        _, self.imu = self._find_first_device(IMU_CANDIDATES)
        _, self.gyro = self._find_first_device(GYRO_CANDIDATES)
        _, self.accelerometer = self._find_first_device(ACCEL_CANDIDATES)
        _, self.lidar = self._find_first_device(LIDAR_CANDIDATES)
        _, self.colour_sensor = self._find_first_device(COLOUR_SENSOR_CANDIDATES)
        _, self.emitter = self._find_first_device(EMITTER_CANDIDATES)
        _, self.receiver = self._find_first_device(RECEIVER_CANDIDATES)

        for cam_name in VISION_CAMERA_CANDIDATES:
            cam = self._safe_get_device(cam_name)
            if cam is not None:
                self.cameras[cam_name] = cam

        for ds_name in DEFAULT_IR_NAMES:
            ds = self._safe_get_device(ds_name)
            if ds is not None:
                self.distance_sensors[ds_name] = ds

        self._discover_by_node_type()

        # Configure drive motors for continuous velocity control
        configured_motors = 0
        for label, motor in (("left_motor", self.left_motor), ("right_motor", self.right_motor)):
            if motor is not None:
                try:
                    motor.setPosition(float("inf"))
                    motor.setVelocity(0.0)
                    configured_motors += 1
                    if hasattr(motor, "getName"):
                        max_v = motor.getMaxVelocity() if hasattr(motor, "getMaxVelocity") else "N/A"
                        self.logger.debug(
                            f"Configured {label} ('{motor.getName()}') for velocity control (maxVel={max_v})."
                        )
                except Exception as exc:
                    self.logger.warn(f"Failed to configure {label}: {exc}")
        self._drive_motors_configured = configured_motors == 2

        # Enable all sensors (never enable Emitter)
        self._safe_enable(self.left_encoder, "left_encoder")
        self._safe_enable(self.right_encoder, "right_encoder")
        self._safe_enable(self.gps, "gps")
        self._safe_enable(self.imu, "inertial_unit")
        self._safe_enable(self.gyro, "gyro")
        self._safe_enable(self.accelerometer, "accelerometer")
        self._safe_enable(self.lidar, "lidar")
        self._safe_enable(self.colour_sensor, "colour_sensor")
        self._safe_enable(self.receiver, "receiver")

        for cam_name, cam in list(self.cameras.items()):
            if not self._safe_enable(cam, cam_name):
                self.cameras.pop(cam_name, None)

        for ds_name, ds in list(self.distance_sensors.items()):
            if not self._safe_enable(ds, ds_name):
                self.distance_sensors.pop(ds_name, None)

    def _build_capabilities(self) -> RobotCapabilities:
        has_lidar = self.lidar is not None
        has_imu = self.imu is not None
        profile = "custom_lidar_imu" if (has_lidar or has_imu) else "default_epuck"
        return RobotCapabilities(
            profile=profile,
            has_drive_motors=(self.left_motor is not None and self.right_motor is not None),
            has_encoders=(self.left_encoder is not None and self.right_encoder is not None),
            has_gps=(self.gps is not None),
            has_imu=has_imu,
            has_gyro=(self.gyro is not None),
            has_accelerometer=(self.accelerometer is not None),
            has_lidar=has_lidar,
            has_colour_sensor=(self.colour_sensor is not None),
            has_emitter=(self.emitter is not None),
            has_receiver=(self.receiver is not None),
            camera_names=sorted(self.cameras.keys()),
            distance_sensor_names=sorted(self.distance_sensors.keys()),
        )

    def _log_device_summary(self) -> None:
        c = self.capabilities
        self.logger.info(
            f"HAL initialized (profile={c.profile}, dt={self.time_step}ms) | "
            f"motors={c.has_drive_motors}, encoders={c.has_encoders}, gps={c.has_gps}, "
            f"imu={c.has_imu}, gyro={c.has_gyro}, lidar={c.has_lidar}, "
            f"colour={c.has_colour_sensor}, cameras={c.camera_names}, "
            f"ir={len(c.distance_sensor_names)}, comms=({c.has_emitter},{c.has_receiver})"
        )
        if not c.has_drive_motors:
            self.logger.error("Drive motors missing! Motion commands will be no-ops.")
        if not c.has_lidar and not c.distance_sensor_names:
            self.logger.warn("No LiDAR or IR distance sensors available.")
        if not c.has_imu and not c.has_gyro:
            self.logger.warn("No InertialUnit or Gyro found; turning relies on wheel encoders.")

    def register_step_hook(self, callback: Callable[[], None]) -> None:
        """Register a callback invoked immediately after every successful simulation step."""
        if callback not in self._step_hooks:
            self._step_hooks.append(callback)

    def get_time(self) -> float:
        """Return current simulation time in seconds."""
        return float(self.robot.getTime())

    def step(self) -> bool:
        """Advance simulation by one time step; returns False when simulation ends."""
        ok = int(self.robot.step(self.time_step)) != -1
        if ok:
            for hook in list(self._step_hooks):
                try:
                    hook()
                except Exception as exc:
                    self.logger.warn(f"Step hook error: {exc}")
        return ok

    def clamp_wheel_speed(self, speed_rad_s: float) -> float:
        """Clamp wheel angular velocity to hardware max speed."""
        limit = self.params.max_wheel_speed_rad_s
        return max(-limit, min(limit, float(speed_rad_s)))

    def set_wheel_velocities(self, left_rad_s: float, right_rad_s: float) -> Tuple[float, float]:
        """Apply clamped angular velocities to left and right wheel motors."""
        left = self.clamp_wheel_speed(left_rad_s)
        right = self.clamp_wheel_speed(right_rad_s)
        self._last_left_vel = left
        self._last_right_vel = right
        if self.left_motor is not None:
            self.left_motor.setVelocity(left)
        if self.right_motor is not None:
            self.right_motor.setVelocity(right)
        if self._last_logged_vel is None or (
            abs(left - self._last_logged_vel[0]) >= 0.25
            or abs(right - self._last_logged_vel[1]) >= 0.25
            or ((left == 0.0 and right == 0.0) != (self._last_logged_vel == (0.0, 0.0)))
        ):
            self.logger.debug(f"Wheel command -> left={left:+.2f} rad/s, right={right:+.2f} rad/s")
            self._last_logged_vel = (left, right)
        return left, right

    def refresh_wheel_velocities(self) -> None:
        """Re-send last wheel velocities (required every step in Erebus swamps)."""
        self.set_wheel_velocities(self._last_left_vel, self._last_right_vel)

    def stop_motors(self) -> None:
        """Command both wheel motors to zero velocity."""
        self.set_wheel_velocities(0.0, 0.0)

    def has_device_name(self, device_name: str) -> bool:
        """Return True if a named device was discovered on this HAL instance."""
        if device_name in self.cameras or device_name in self.distance_sensors:
            return True
        for dev in (
            self.left_motor,
            self.right_motor,
            self.left_encoder,
            self.right_encoder,
            self.gps,
            self.imu,
            self.gyro,
            self.accelerometer,
            self.lidar,
            self.colour_sensor,
            self.emitter,
            self.receiver,
        ):
            if dev is not None and hasattr(dev, "getName") and dev.getName() == device_name:
                return True
        return False


@dataclass(frozen=True)
class CustomRobotValidation:
    """Legality & device audit result for a custom Erebus robot JSON configuration."""

    valid: bool
    budget: int
    total_cost: int
    component_counts: Dict[str, int]
    expected_device_names: List[str]
    errors: List[str]
    warnings: List[str]


def validate_custom_robot_config(config_path: str) -> CustomRobotValidation:
    """Validate an Erebus custom robot JSON file against official budget and component rules."""
    errors: List[str] = []
    warnings: List[str] = []
    counts: Dict[str, int] = {}
    expected_devices: List[str] = []
    total_cost = 0

    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        return CustomRobotValidation(
            valid=False,
            budget=CUSTOM_ROBOT_BUDGET_POINTS,
            total_cost=0,
            component_counts={},
            expected_device_names=[],
            errors=[f"Unable to read custom robot config '{config_path}': {exc}"],
            warnings=[],
        )

    if not isinstance(data, dict):
        return CustomRobotValidation(
            valid=False,
            budget=CUSTOM_ROBOT_BUDGET_POINTS,
            total_cost=0,
            component_counts={},
            expected_device_names=[],
            errors=["Custom robot JSON root must be an object."],
            warnings=[],
        )

    for key, comp in data.items():
        if not isinstance(comp, dict):
            errors.append(f"Component '{key}' is not a valid object.")
            continue
        comp_type = str(comp.get("name", ""))
        custom_name = comp.get("customName")
        counts[comp_type] = counts.get(comp_type, 0) + 1
        max_allowed = CUSTOM_ROBOT_COMPONENT_MAX_COUNTS.get(comp_type, 1)
        if counts[comp_type] > max_allowed:
            errors.append(f"Component '{comp_type}' exceeds max count {max_allowed}.")
            continue
        if comp_type not in CUSTOM_ROBOT_COMPONENT_COSTS:
            warnings.append(f"Unsupported component type '{comp_type}'.")
            continue
        if not custom_name:
            errors.append(f"Component '{key}' ({comp_type}) has missing customName.")
            continue

        sub_cost = CUSTOM_ROBOT_COMPONENT_COSTS[comp_type]
        if comp_type == "Camera" and "custom" in comp:
            res = comp["custom"]
            if not (isinstance(res, list) and len(res) == 2):
                errors.append(f"Camera '{custom_name}' has invalid resolution specification.")
                continue
            w, h = int(res[0]), int(res[1])
            if w not in CUSTOM_ROBOT_CAMERA_RESOLUTION_COSTS or h not in CUSTOM_ROBOT_CAMERA_RESOLUTION_COSTS:
                errors.append(f"Camera '{custom_name}' has illegal resolution {w}x{h}.")
                continue
            sub_cost += CUSTOM_ROBOT_CAMERA_RESOLUTION_COSTS[w] + CUSTOM_ROBOT_CAMERA_RESOLUTION_COSTS[h]

        total_cost += sub_cost
        try:
            x_val = float(comp.get("x", 0))
            y_val = float(comp.get("y", 0))
            z_val = float(comp.get("z", 0))
            if not (-370.0 <= x_val <= 370.0 and -100.0 <= y_val <= 370.0):
                errors.append(f"Component '{custom_name}' coordinates x={x_val}, y={y_val} outside chassis limits.")
            if comp_type == "Wheel":
                if not (-260.0 <= z_val <= 260.0):
                    errors.append(f"Wheel '{custom_name}' z={z_val} outside [-260, 260] limits.")
            elif not (-370.0 <= z_val <= 370.0):
                errors.append(f"Component '{custom_name}' z={z_val} outside [-370, 370] limits.")
        except (TypeError, ValueError):
            errors.append(f"Component '{custom_name}' has non-numeric translation coordinates.")

        if comp_type == "Wheel":
            expected_devices.append(f"{custom_name} motor")
            expected_devices.append(f"{custom_name} sensor")
        else:
            expected_devices.append(str(custom_name))

    if total_cost > CUSTOM_ROBOT_BUDGET_POINTS:
        errors.append(f"Total cost {total_cost} exceeds budget {CUSTOM_ROBOT_BUDGET_POINTS}.")
    if counts.get("Wheel", 0) < 2:
        errors.append("Differential drive requires at least 2 Wheel components.")

    return CustomRobotValidation(
        valid=(len(errors) == 0),
        budget=CUSTOM_ROBOT_BUDGET_POINTS,
        total_cost=total_cost,
        component_counts=counts,
        expected_device_names=expected_devices,
        errors=errors,
        warnings=warnings,
    )


def audit_hal_against_custom_config(hal: RobotHAL, config_path: str) -> Tuple[CustomRobotValidation, List[str]]:
    """Validate config legality and report any expected devices missing on live HAL."""
    validation = validate_custom_robot_config(config_path)
    missing = [dev_name for dev_name in validation.expected_device_names if not hal.has_device_name(dev_name)]
    return validation, missing
