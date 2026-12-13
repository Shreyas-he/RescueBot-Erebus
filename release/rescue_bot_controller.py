"""Auto-generated single-file Erebus controller bundled from rescue_bot/.
Upload this file via MainSupervisorWindow -> Load (robot0Controller).
"""

from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from statistics import median
from typing import Any, Callable, Deque, Dict, Iterable, List, Literal, Optional, Protocol, Sequence, Set, Tuple
import argparse
import csv
import heapq
import json
import math
import os
import struct
import sys
import time

# ==========================================================================
# Module: rescue_bot/config.py
# ==========================================================================
# Simulation timing and physical e-puck / custom_robot geometry (verified from proto)
DEFAULT_TIME_STEP_MS: int = 32
WHEEL_RADIUS_M: float = 0.020
AXLE_TRACK_M: float = 0.052  # Wheels at x = -0.026 m and x = +0.026 m
MAX_WHEEL_VELOCITY_RAD_S: float = 6.28
ROBOT_RADIUS_M: float = 0.037

# Supervisor detection and motion constraints (verified from MainSupervisor.py & Robot.py)
STOP_VELOCITY_THRESHOLD: float = 0.001
STOP_SETTLE_TIME_S: float = 1.10  # Slightly above 1.0 s supervisor requirement
POST_EMIT_HOLD_S: float = 0.15    # Delay after emitting identification before moving
AUTO_LOP_STATIONARY_LIMIT_S: float = 20.0

# Obstacle safety & clearance thresholds (sensor-type specific)
# Note: Default e-puck IR sensors use redColorSensitivity=1, inflating teal wall readings (~2.78x)
MIN_START_CLEARANCE_LIDAR_M: float = 0.115
MIN_START_CLEARANCE_IR_M: float = 0.105
MIN_SAFE_FRONT_LIDAR_M: float = 0.065
MIN_SAFE_FRONT_IR_M: float = 0.070

# Phase 3: Localization fusion & teleport / drop thresholds (verified vs MainSupervisor.py & ProtoGenerator.py)
GPS_ACCURACY_SIGMA_M: float = 0.0025
LOCALIZATION_GPS_ALPHA: float = 0.25
LOCALIZATION_GPS_Y_ALPHA: float = 0.15
LOCALIZATION_GPS_Y_BASELINE_ALPHA: float = 0.02
LOCALIZATION_TELEPORT_JUMP_M: float = 0.040
LOCALIZATION_GPS_COURSE_MIN_DIST_M: float = 0.080
LOCALIZATION_GPS_COURSE_GAIN: float = 0.12
TRAP_DROP_DELTA_M: float = 0.008  # Sustained drop relative to calibrated floor Y (>11x filtered sigma)
TRAP_DROP_CONFIRM_STEPS: int = 3  # ~96 ms confirmation window for vertical trap drops
TRAP_COLOUR_CONFIRM_STEPS: int = 2  # ~64 ms confirmation window for dark trap floor RGB
TRAP_PENDING_SPEED_RAD_S: float = 1.2  # Cautious crawl speed while confirming candidate trap colour

# Phase 3: Terrain types & official Erebus v26.1 rules (worldTile.proto, MapAnswer.py, Tile.py)
class TerrainType(str, Enum):
    """Competition-defined ground tile classifications."""

    UNKNOWN = "unknown"
    NORMAL = "normal"
    CHECKPOINT = "checkpoint"
    TRAP = "trap"
    SWAMP = "swamp"
    PASSAGE_BLUE = "passage_1_2"
    PASSAGE_YELLOW = "passage_1_3"
    PASSAGE_GREEN = "passage_1_4"
    PASSAGE_PURPLE = "passage_2_3"
    PASSAGE_ORANGE = "passage_2_4"
    PASSAGE_RED = "passage_3_4"


# Recommended base forward wheel speeds (rad/s) per terrain
# Note: Erebus v26.1 swamps accelerate match clock 5x-10x rather than capping wheel physics,
# so crossing swamps briskly reduces score/time loss while maintaining safe control elsewhere.
TERRAIN_SPEED_PROFILE_RAD_S: Dict[TerrainType, float] = {
    TerrainType.UNKNOWN: 3.8,
    TerrainType.NORMAL: 4.5,
    TerrainType.CHECKPOINT: 3.5,
    TerrainType.TRAP: 0.0,
    TerrainType.SWAMP: 6.0,
    TerrainType.PASSAGE_BLUE: 4.2,
    TerrainType.PASSAGE_YELLOW: 4.2,
    TerrainType.PASSAGE_GREEN: 4.2,
    TerrainType.PASSAGE_PURPLE: 4.2,
    TerrainType.PASSAGE_ORANGE: 4.2,
    TerrainType.PASSAGE_RED: 4.2,
}

# Custom robot legality rules (verified against MainSupervisor/ProtoGenerator.py)
CUSTOM_ROBOT_BUDGET_POINTS: int = 3000
CUSTOM_ROBOT_COMPONENT_COSTS: Dict[str, int] = {
    "Gyro": 100,
    "InertialUnit": 100,
    "GPS": 250,
    "Camera": 500,
    "Colour sensor": 100,
    "Accelerometer": 100,
    "Lidar": 500,
    "Wheel": 300,
    "Distance Sensor": 50,
}
CUSTOM_ROBOT_COMPONENT_MAX_COUNTS: Dict[str, int] = {
    "Wheel": 4,
    "Distance Sensor": 8,
    "Camera": 3,
}
CUSTOM_ROBOT_CAMERA_RESOLUTION_COSTS: Dict[int, int] = {
    32: 0,
    40: 0,
    64: 100,
    128: 200,
    256: 300,
}

# Phase 3: Anti-Lack-of-Progress watchdog parameters
WATCHDOG_TRANSLATION_STALL_S: float = 2.5
WATCHDOG_MIN_PROGRESS_M: float = 0.012
WATCHDOG_ROTATION_STALL_S: float = 2.5
WATCHDOG_MIN_TURN_RAD: float = 0.087  # ~5 degrees
WATCHDOG_MAX_CONSECUTIVE_RECOVERIES: int = 3
WATCHDOG_RECOVERY_WINDOW_S: float = 25.0
WATCHDOG_RECOVERY_COOLDOWN_S: float = 1.5
WATCHDOG_IDLE_WARN_S: float = 14.0

# Valid Erebus v26.1 reporting symbols
VICTIM_TYPES: Tuple[str, ...] = ("H", "S", "U")
COGNITIVE_TARGET_TYPES: Tuple[str, ...] = ("F", "P", "C", "O")
ALL_REPORT_TYPES: Tuple[str, ...] = VICTIM_TYPES + COGNITIVE_TARGET_TYPES

# Map matrix symbol legend (verified from MapAnswer.py and MapScorerExample.py)
MAP_SYMBOLS = {
    "unknown": "0",
    "wall": "1",
    "hole": "2",
    "swamp": "3",
    "checkpoint": "4",
    "start": "5",
    "obstacle": "x",
    "room4": "*",
    "passage_1_2": "b",
    "passage_2_3": "p",
    "passage_3_4": "r",
    "passage_1_4": "g",
    "passage_1_3": "y",
    "passage_2_4": "o",
}

# Candidate device names supporting both custom_robot_2950.json and default E-puck proto
LEFT_MOTOR_CANDIDATES: Tuple[str, ...] = ("wheel1 motor", "left wheel motor", "wheel_left motor")
RIGHT_MOTOR_CANDIDATES: Tuple[str, ...] = ("wheel2 motor", "right wheel motor", "wheel_right motor")
LEFT_ENCODER_CANDIDATES: Tuple[str, ...] = ("wheel1 sensor", "left wheel sensor", "wheel_left sensor")
RIGHT_ENCODER_CANDIDATES: Tuple[str, ...] = ("wheel2 sensor", "right wheel sensor", "wheel_right sensor")

GPS_CANDIDATES: Tuple[str, ...] = ("gps",)
IMU_CANDIDATES: Tuple[str, ...] = ("inertial_unit", "inertial unit", "imu")
GYRO_CANDIDATES: Tuple[str, ...] = ("gyro",)
ACCEL_CANDIDATES: Tuple[str, ...] = ("accelerometer",)
LIDAR_CANDIDATES: Tuple[str, ...] = ("lidar", "Lidar")
COLOUR_SENSOR_CANDIDATES: Tuple[str, ...] = ("colour_sensor", "color_sensor", "colour", "color")
EMITTER_CANDIDATES: Tuple[str, ...] = ("emitter",)
RECEIVER_CANDIDATES: Tuple[str, ...] = ("receiver",)
VISION_CAMERA_CANDIDATES: Tuple[str, ...] = (
    "camera_left",
    "camera_centre",
    "camera_center",
    "camera_right",
    "camera",
)
DEFAULT_IR_NAMES: Tuple[str, ...] = (
    "ps0",
    "ps1",
    "ps2",
    "ps3",
    "ps4",
    "ps5",
    "ps6",
    "ps7",
)

# Default E-puck IR sensor yaw angles relative to robot forward (-Z), verified from proto
DEFAULT_IR_ANGLES_DEG = {
    "ps0": 14.2,
    "ps1": 44.2,
    "ps2": 89.2,
    "ps3": 149.2,
    "ps4": -150.8,
    "ps5": -90.8,
    "ps6": -45.8,
    "ps7": -15.8,
}


# Phase 4: Official tile geometry, obstacle detection & exploration budgets
# Full tile = 0.3 * 0.4 = 0.120 m (MapAnswer 4x4 grid); half-tile = 0.060 m (2x2 grid)
TILE_SIZE_M: float = 0.120
HALF_TILE_SIZE_M: float = 0.060
TILE_WALL_HALF_THICKNESS_M: float = 0.005
TILE_ARRIVAL_TOLERANCE_M: float = 0.036

OBSTACLE_WALL_MAX_LIDAR_M: float = 0.095
OBSTACLE_OPEN_MIN_LIDAR_M: float = 0.130
OBSTACLE_WALL_MAX_IR_M: float = 0.095
OBSTACLE_OPEN_MIN_IR_M: float = 0.135
WALL_CONFIRM_OBSERVATIONS: int = 2

DEFAULT_MATCH_TIME_LIMIT_S: float = 480.0
SMOKE_EXPLORE_TIME_LIMIT_S: float = 60.0
RETURN_TO_START_RESERVE_BASE_S: float = 18.0
RETURN_TO_START_PER_STEP_S: float = 2.0
EXPLORE_MAX_STATE_TRANSITIONS: int = 2000

# Phase 4.1: GPS/encoder slip validation, corner clearance, sensor settling & time scaling
MIN_SAFE_DIAG_IR_M: float = 0.048
MIN_EMERGENCY_DIAG_IR_M: float = 0.022
MIN_CORROBORATED_FRONT_IR_M: float = 0.115
MIN_BILATERAL_PINCH_DIAG_IR_M: float = 0.038
MIN_ISOLATED_CORNER_DIAG_IR_M: float = 0.030
MIN_LATERAL_OPEN_FOR_CORNER_M: float = 0.125
DIAG_CAUTION_IR_M: float = 0.052
DIAG_CAUTION_SPEED_CAP_RAD_S: float = 2.8
MOTION_VALIDATION_MIN_DIST_M: float = 0.045
MOTION_SLIP_CHECK_MIN_ENC_M: float = 0.045
MOTION_SLIP_ROLLING_ENC_M: float = 0.036
MOTION_SLIP_MIN_RATIO: float = 0.48
MOTION_SLIP_NOISE_MARGIN_M: float = 0.012
MOTION_SLIP_CONFIRM_STEPS: int = 3
MOTION_PROGRESS_MIN_RATIO: float = 0.58
SENSOR_SETTLE_STEPS_AFTER_TURN: int = 3
MAP_HEADING_ALIGN_TOL_DEG: float = 15.0
EDGE_RECONCILE_MAX_ATTEMPTS: int = 4
SWAMP_GAME_TIME_PENALTY_S: float = 6.5
NARROW_LATERAL_CLEARANCE_M: float = 0.050
TIGHT_DIAG_CLEARANCE_M: float = 0.085

# Phase 5A: Verified Erebus v26.1 camera acquisition & reporting constants
CAMERA_DEFAULT_SAMPLING_PERIOD_MS: int = DEFAULT_TIME_STEP_MS
CAMERA_DEFAULT_FOV_RAD: float = 0.84
CAMERA_DEFAULT_NEAR_M: float = 0.0045
CAMERA_MAX_ALLOWED_COUNT: int = 3
CAMERA_ALLOWED_DIMENSIONS: Tuple[int, ...] = (32, 40, 64, 128, 256)

# Optical forward yaw angles (deg) relative to robot forward (FLU +X / CCW positive)
CAMERA_DEFAULT_YAW_DEG: Dict[str, float] = {
    "camera_left": 30.0,
    "camera_centre": 0.0,
    "camera_center": 0.0,
    "camera_right": -30.0,
    "camera": 0.0,
}
CAMERA_CUSTOM_2CAM_YAW_DEG: Dict[str, float] = {
    "camera_left": 25.0,
    "camera_right": -25.0,
}

# Verified supervisor protocol constants (Victim.py & MainSupervisor.py)
VICTIM_CODES: Tuple[str, ...] = ("H", "U", "S")
COGNITIVE_TARGET_CODES: Tuple[str, ...] = ("F", "P", "C", "O")
VICTIM_REPORT_MAX_DIST_M: float = 0.09
VICTIM_STATIONARY_MIN_S: float = 1.0
COGNITIVE_RING_WEIGHTS: Dict[str, int] = {"K": -2, "R": -1, "Y": 0, "G": 1, "B": 2}

CAMERA_TEST_MAX_SIM_S: float = 5.0
CAMERA_TEST_HARD_CAP_S: float = 12.0
CAMERA_TEST_DEFAULT_FRAMES: int = 3
CAMERA_TEST_DEFAULT_DIR: str = "debug/camera_test"

# Phase 5B/5C/5D: Verified official physical sizes, camera mounts, perception & reporting limits
# Note: Official proto defaults say FOV=0.84 rad, while live Webots runtime reports FOV=1.000 rad.
# Runtime Camera.getFov() metadata always takes precedence over static fallback.
VICTIM_PHYSICAL_SIZE_M: float = 0.016        # Victim.proto: Box { size 0.016 0.0001 0.016 }
COGNITIVE_PHYSICAL_SIZE_M: float = 0.040     # CognitiveTarget.proto: Plane { size 0.04 0.04 }

# Camera mounting offsets in robot frame (forward_m, left_m) from protos & custom_robot_2950.json
CAMERA_DEFAULT_OFFSETS_M: Dict[str, Tuple[float, float]] = {
    "camera_centre": (0.035, 0.000),
    "camera_center": (0.035, 0.000),
    "camera_left": (0.033, 0.010),
    "camera_right": (0.033, -0.010),
    "camera": (0.035, 0.000),
}
CAMERA_CUSTOM_OFFSETS_M: Dict[str, Tuple[float, float]] = {
    "camera_left": (0.037, 0.012),
    "camera_right": (0.037, -0.012),
}

# Victim recognition (Phase 5B)
VICTIM_MIN_CARD_AREA_PX: int = 24
VICTIM_MAX_CARD_AREA_PX: int = 1600
VICTIM_MIN_GLYPH_HEIGHT_PX: int = 4
VICTIM_MIN_TEMPLATE_SCORE: float = 0.42
VICTIM_MIN_CLASS_MARGIN: float = 0.05
VICTIM_MIN_CARD_CONTRAST: float = 36.0

# Cognitive target recognition (Phase 5C)
COGNITIVE_MIN_DIAMETER_PX: float = 8.0
COGNITIVE_MAX_DIAMETER_PX: float = 39.0
COGNITIVE_MIN_ELLIPSE_ASPECT: float = 0.42
COGNITIVE_RING_RADIAL_CENTERS: Tuple[float, ...] = (0.90, 0.70, 0.50, 0.30, 0.10)
COGNITIVE_MIN_CONFIDENCE: float = 0.62

# Unified perception tracking (Phase 5B/5C/5D)
PERCEPTION_DEFAULT_PROCESS_INTERVAL_S: float = 0.064
PERCEPTION_TEMPORAL_CONFIRM_COUNT: int = 2
PERCEPTION_STALE_TRACK_S: float = 2.5
PERCEPTION_MAX_TRACKS: int = 64
PERCEPTION_ASSOC_BEARING_TOL_RAD: float = 0.24

# Target localization, registry & dry-run reporting (Phase 5D)
TARGET_REGISTRY_ASSOC_RADIUS_M: float = 0.065
TARGET_REGISTRY_MAX_ASSOC_RADIUS_M: float = 0.115
REPORT_MIN_RECOG_CONFIDENCE: float = 0.60
COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE: float = 0.72
REPORT_MIN_LOC_CONFIDENCE: float = 0.50
REPORT_MAX_POSITION_UNCERTAINTY_M: float = 0.045
REPORT_SAME_SIDE_MIN_COS: float = 0.15
REPORT_COOLDOWN_S: float = 2.0
PERCEPTION_TEST_DEFAULT_TIME_S: float = 120.0
PERCEPTION_TEST_DEFAULT_DIR: str = "debug/perception_test"

@dataclass(frozen=True)
class RobotParameters:
    """Kinematic and timing parameters for the robot controller."""

    time_step_ms: int = DEFAULT_TIME_STEP_MS
    wheel_radius_m: float = WHEEL_RADIUS_M
    axle_track_m: float = AXLE_TRACK_M
    max_wheel_speed_rad_s: float = MAX_WHEEL_VELOCITY_RAD_S
    lidar_center_is_front: bool = True  # True when Lidar +X points robot forward (-Z)


# ==========================================================================
# Module: rescue_bot/logging_utils.py
# ==========================================================================
class RobotLogger:
    """Lightweight simulation-aware logger without GUI or file side-effect requirements."""

    LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}

    def __init__(self, name: str = "RescueBot", level: str = "INFO") -> None:
        self.name = name
        self._level = self.LEVELS.get(level.upper(), 20)
        self._time_fn = None

    def attach_time_source(self, time_fn) -> None:
        """Attach a callable returning simulation time in seconds."""
        self._time_fn = time_fn

    def set_level(self, level: str) -> None:
        """Update minimum log verbosity level."""
        self._level = self.LEVELS.get(level.upper(), self._level)

    def _emit(self, level_name: str, message: str) -> None:
        if self.LEVELS[level_name] < self._level:
            return
        sim_t: Optional[float] = None
        if self._time_fn is not None:
            try:
                sim_t = float(self._time_fn())
            except Exception:
                sim_t = None
        prefix = f"[{self.name}]" if sim_t is None else f"[{self.name} t={sim_t:6.2f}s]"
        print(f"{prefix} [{level_name}] {message}", flush=True)

    def debug(self, message: str) -> None:
        """Log a debug message."""
        self._emit("DEBUG", message)

    def info(self, message: str) -> None:
        """Log an informational message."""
        self._emit("INFO", message)

    def warn(self, message: str) -> None:
        """Log a warning message."""
        self._emit("WARN", message)

    def error(self, message: str) -> None:
        """Log an error message."""
        self._emit("ERROR", message)


# ==========================================================================
# Module: rescue_bot/hal.py
# ==========================================================================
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


# ==========================================================================
# Module: rescue_bot/camera.py
# ==========================================================================
try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore



@dataclass(frozen=True)
class CameraMetadata:
    """Static camera geometry and Webots acquisition configuration."""

    name: str
    width: int
    height: int
    fov_rad: float
    fov_deg: float
    near_m: float
    sampling_period_ms: int
    yaw_offset_deg: float
    yaw_offset_rad: float
    expected_buffer_bytes: int


@dataclass(frozen=True)
class CapturedCameraFrame:
    """Validated camera frame converted into an OpenCV-compatible BGR view."""

    camera_name: str
    width: int
    height: int
    timestamp_s: float
    fov_rad: float
    yaw_offset_rad: float
    bgra: Optional[Any]
    bgr: Optional[Any]
    valid: bool
    error: Optional[str] = None

    def bgr_contiguous(self) -> Optional[Any]:
        """Return a contiguous (H, W, 3) uint8 BGR array only when explicitly requested."""
        if not self.valid or self.bgr is None or np is None:
            return None
        return np.ascontiguousarray(self.bgr)


def validate_camera_buffer(raw: Any, width: int, height: int) -> Tuple[bool, Optional[str]]:
    """Validate raw Webots Camera.getImage() dimensions and byte payload size."""
    if width <= 0 or height <= 0:
        return False, f"invalid_dimensions({width}x{height})"
    if raw is None:
        return False, "empty_buffer(None)"
    try:
        mv = memoryview(raw)
        byte_len = len(mv)
    except TypeError:
        return False, f"unsupported_buffer_type({type(raw).__name__})"

    if byte_len == 0:
        return False, "empty_buffer"
    expected = int(width) * int(height) * 4
    if byte_len != expected:
        return False, f"invalid_buffer_size(got={byte_len},expected={expected})"
    return True, None


def decode_webots_bgra(
    raw: Any,
    width: int,
    height: int,
    copy_data: bool = False,
) -> Tuple[Optional[Any], Optional[Any], Optional[str]]:
    """Convert raw Webots BGRA buffer into (bgra, bgr) uint8 NumPy views without redundant copies."""
    ok, err = validate_camera_buffer(raw, width, height)
    if not ok:
        return None, None, err
    if np is None:
        return None, None, "numpy_unavailable"

    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        if copy_data:
            arr = arr.copy()
        bgra = arr.reshape((int(height), int(width), 4))
        bgr = bgra[:, :, :3]
        if bgr.ndim != 3 or bgr.shape != (int(height), int(width), 3) or bgr.dtype != np.uint8:
            return None, None, f"invalid_decoded_shape({getattr(bgr, 'shape', None)})"
        return bgra, bgr, None
    except Exception as exc:
        return None, None, f"decode_error({exc})"


def resolve_camera_yaw_deg(
    camera_name: str,
    discovered_names: Iterable[str],
    profile: str,
    overrides_deg: Optional[Dict[str, float]] = None,
) -> float:
    """Resolve optical forward yaw angle (deg, FLU CCW positive) for default and custom profiles."""
    if overrides_deg and camera_name in overrides_deg:
        return float(overrides_deg[camera_name])
    names = set(discovered_names)
    has_centre = "camera_centre" in names or "camera_center" in names
    if profile != "default_epuck" and not has_centre and camera_name in CAMERA_CUSTOM_2CAM_YAW_DEG:
        return float(CAMERA_CUSTOM_2CAM_YAW_DEG[camera_name])
    return float(CAMERA_DEFAULT_YAW_DEG.get(camera_name, 0.0))


class CameraAcquisition:
    """Discovers permitted vision cameras, validates frames, and handles headless debug saving."""

    def __init__(
        self,
        hal: Any,
        sampling_period_ms: int = CAMERA_DEFAULT_SAMPLING_PERIOD_MS,
        yaw_overrides_deg: Optional[Dict[str, float]] = None,
        enable_on_init: bool = True,
    ) -> None:
        self.hal = hal
        base_dt = max(1, int(getattr(hal, "time_step", CAMERA_DEFAULT_SAMPLING_PERIOD_MS)))
        req_period = max(base_dt, int(sampling_period_ms))
        self.sampling_period_ms: int = req_period
        self._yaw_overrides_deg = dict(yaw_overrides_deg) if yaw_overrides_deg else {}
        self._metadata: Dict[str, CameraMetadata] = {}
        self._warned_errors: Dict[str, str] = {}

        self._discover_and_configure(enable_on_init=enable_on_init)

    def _safe_float_attr(self, cam: Any, method_name: str, default: float) -> float:
        fn = getattr(cam, method_name, None)
        if not callable(fn):
            return default
        try:
            val = float(fn())
            return val if math.isfinite(val) and val > 0.0 else default
        except Exception:
            return default

    def _safe_int_attr(self, cam: Any, method_name: str, default: int) -> int:
        fn = getattr(cam, method_name, None)
        if not callable(fn):
            return default
        try:
            val = int(fn())
            return val if val > 0 else default
        except Exception:
            return default

    def _discover_and_configure(self, enable_on_init: bool) -> None:
        raw_cameras: Dict[str, Any] = dict(getattr(self.hal, "cameras", {}) or {})
        names = sorted(raw_cameras.keys())
        profile = str(getattr(getattr(self.hal, "capabilities", None), "profile", "default_epuck"))

        for name in names:
            cam = raw_cameras[name]
            if cam is None:
                continue

            if enable_on_init and hasattr(cam, "enable"):
                try:
                    current_period = self._safe_int_attr(cam, "getSamplingPeriod", 0)
                    if current_period != self.sampling_period_ms:
                        cam.enable(self.sampling_period_ms)
                except Exception as exc:
                    self.hal.logger.warn(
                        f"Camera '{name}' enable({self.sampling_period_ms}ms) failed: {exc}"
                    )
                    continue

            width = self._safe_int_attr(cam, "getWidth", 0)
            height = self._safe_int_attr(cam, "getHeight", 0)
            if width <= 0 or height <= 0:
                self.hal.logger.warn(f"Camera '{name}' ignored: invalid dimensions {width}x{height}.")
                continue

            fov_rad = self._safe_float_attr(cam, "getFov", CAMERA_DEFAULT_FOV_RAD)
            near_m = self._safe_float_attr(cam, "getNear", CAMERA_DEFAULT_NEAR_M)
            period = self._safe_int_attr(cam, "getSamplingPeriod", self.sampling_period_ms)
            yaw_deg = resolve_camera_yaw_deg(name, names, profile, self._yaw_overrides_deg)

            self._metadata[name] = CameraMetadata(
                name=name,
                width=width,
                height=height,
                fov_rad=fov_rad,
                fov_deg=math.degrees(fov_rad),
                near_m=near_m,
                sampling_period_ms=period,
                yaw_offset_deg=yaw_deg,
                yaw_offset_rad=math.radians(yaw_deg),
                expected_buffer_bytes=width * height * 4,
            )

    @property
    def camera_names(self) -> List[str]:
        return sorted(self._metadata.keys())

    @property
    def has_cameras(self) -> bool:
        return len(self._metadata) > 0

    def get_metadata(self, camera_name: str) -> Optional[CameraMetadata]:
        return self._metadata.get(camera_name)

    def all_metadata(self) -> Dict[str, CameraMetadata]:
        return dict(self._metadata)

    def capture_diagnostic(
        self,
        camera_name: str,
        timestamp_s: Optional[float] = None,
        copy_data: bool = False,
    ) -> Optional[CapturedCameraFrame]:
        """Acquire and validate a frame, returning validation diagnostics on buffer failures."""
        meta = self._metadata.get(camera_name)
        cam = (getattr(self.hal, "cameras", {}) or {}).get(camera_name)
        if meta is None or cam is None:
            return None

        ts = float(self.hal.get_time()) if timestamp_s is None else float(timestamp_s)
        try:
            raw = cam.getImage()
        except Exception as exc:
            return CapturedCameraFrame(
                camera_name=camera_name,
                width=meta.width,
                height=meta.height,
                timestamp_s=ts,
                fov_rad=meta.fov_rad,
                yaw_offset_rad=meta.yaw_offset_rad,
                bgra=None,
                bgr=None,
                valid=False,
                error=f"getImage_exception({exc})",
            )

        bgra, bgr, err = decode_webots_bgra(raw, meta.width, meta.height, copy_data=copy_data)
        return CapturedCameraFrame(
            camera_name=camera_name,
            width=meta.width,
            height=meta.height,
            timestamp_s=ts,
            fov_rad=meta.fov_rad,
            yaw_offset_rad=meta.yaw_offset_rad,
            bgra=bgra,
            bgr=bgr,
            valid=(err is None),
            error=err,
        )

    def capture(
        self,
        camera_name: str,
        timestamp_s: Optional[float] = None,
        copy_data: bool = False,
    ) -> Optional[CapturedCameraFrame]:
        """Acquire a validated frame, returning None cleanly if the camera or frame is invalid."""
        frame = self.capture_diagnostic(camera_name, timestamp_s=timestamp_s, copy_data=copy_data)
        if frame is None:
            return None
        if not frame.valid:
            err_key = f"{camera_name}:{frame.error}"
            if self._warned_errors.get(camera_name) != err_key:
                self._warned_errors[camera_name] = err_key
                self.hal.logger.warn(f"Camera '{camera_name}' frame invalid: {frame.error}")
            return None
        self._warned_errors.pop(camera_name, None)
        return frame

    def capture_all(
        self,
        timestamp_s: Optional[float] = None,
        copy_data: bool = False,
    ) -> Dict[str, CapturedCameraFrame]:
        """Acquire valid frames from all discovered vision cameras."""
        ts = float(self.hal.get_time()) if timestamp_s is None else float(timestamp_s)
        frames: Dict[str, CapturedCameraFrame] = {}
        for name in self.camera_names:
            frame = self.capture(name, timestamp_s=ts, copy_data=copy_data)
            if frame is not None:
                frames[name] = frame
        return frames

    @staticmethod
    def save_debug_frame(
        frame: CapturedCameraFrame,
        out_dir: Path,
        sample_index: int,
    ) -> Optional[Path]:
        """Write a captured BGR frame headlessly to PNG (no OpenCV GUI windows required)."""
        if not frame.valid or frame.bgr is None or cv2 is None:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = max(0, int(round(frame.timestamp_s * 1000.0)))
        safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in frame.camera_name)
        target = out_dir / f"{safe_name}_s{int(sample_index):03d}_t{ts_ms:06d}ms.png"
        ok = bool(cv2.imwrite(str(target), frame.bgr))
        return target if ok else None


# ==========================================================================
# Module: rescue_bot/victim_recognition.py
# ==========================================================================
try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore


# Pre-extracted 20x20 ink masks from official game/protos/textures/victim_*_not_found.png
# Ensures standalone dist/rescue_bot_bundled.py works identically without runtime asset files.
_OFFICIAL_GLYPH_MASKS: Dict[str, Tuple[str, ...]] = {
    "H": (  # victim_harmed_not_found.png (Phi symbol -> report code 'H')
        "00000001111110000000",
        "00000000111100000000",
        "00000000011000000000",
        "00000011111111100000",
        "00011111111111111000",
        "00111000011000011110",
        "01110000011000001110",
        "11110000011000001111",
        "11100000011000000111",
        "11100000011000000111",
        "11100000011000000111",
        "11100000011000000111",
        "11110000011000001111",
        "01110000011000001110",
        "00111100011000111100",
        "00011111111111110000",
        "00000001111110000000",
        "00000000011000000000",
        "00000000111100000000",
        "00000001111110000000",
    ),
    "S": (  # victim_stable_not_found.png (Psi symbol -> report code 'S')
        "11110001111110001111",
        "01110000111100001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "00111000011000011100",
        "00111000011000011100",
        "00011100011000111000",
        "00001111111111110000",
        "00000001111110000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000111100000000",
        "00000001111110000000",
    ),
    "U": (  # victim_unharmed_not_found.png (Omega symbol -> report code 'U')
        "00000001111111000000",
        "00000111111111110000",
        "00001110000001111000",
        "00011100000000111000",
        "00111100000000111100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111100000000111100",
        "00011100000000111000",
        "00011100000000111000",
        "00001110000001110000",
        "11000110000001100011",
        "11111111000011111111",
        "11111111000011111111",
        "11111111000011111111",
    ),
}


@dataclass(frozen=True)
class VictimCandidateResult:
    """Single victim detection or rejected candidate with scoring diagnostics."""

    accepted: bool
    report_code: str
    confidence: float
    camera_name: str
    bbox_xywh: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    apparent_height_px: int
    pixel_area: int
    timestamp_s: float
    template_family: str
    best_score: float
    second_best_score: float
    class_scores: Dict[str, float]
    card_contrast: float
    perspective_corrected: bool
    rejection_reason: Optional[str] = None


def _bits_to_array(rows: Tuple[str, ...]) -> Any:
    arr = np.array([[1.0 if ch == "1" else 0.0 for ch in r] for r in rows], dtype=np.float32)
    return arr


def _rotate_patch(patch: Any, angle_deg: float) -> Any:
    if abs(angle_deg) < 1e-3:
        return patch
    h, w = patch.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(patch, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)


def _norm_patch_for_ncc(patch: Any) -> Tuple[Any, float]:
    centered = patch - float(patch.mean())
    norm = float(np.linalg.norm(centered))
    return centered, norm


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    union = float(aw * ah + bw * bh - inter)
    return inter / max(1.0, union)


class VictimRecognizer:
    """Lightweight template + shape recognizer for H/S/U victim signs on native 64x40 frames."""

    def __init__(
        self,
        min_card_area_px: int = VICTIM_MIN_CARD_AREA_PX,
        max_card_area_px: int = VICTIM_MAX_CARD_AREA_PX,
        min_glyph_height_px: int = VICTIM_MIN_GLYPH_HEIGHT_PX,
        min_template_score: float = VICTIM_MIN_TEMPLATE_SCORE,
        min_class_margin: float = VICTIM_MIN_CLASS_MARGIN,
        min_card_contrast: float = VICTIM_MIN_CARD_CONTRAST,
    ) -> None:
        self.min_card_area_px = int(min_card_area_px)
        self.max_card_area_px = int(max_card_area_px)
        self.min_glyph_height_px = int(min_glyph_height_px)
        self.min_template_score = float(min_template_score)
        self.min_class_margin = float(min_class_margin)
        self.min_card_contrast = float(min_card_contrast)
        self.img_h_ctx: int = 0
        self.img_w_ctx: int = 0

        self._templates: Dict[str, List[Tuple[str, Any, float, Any]]] = {"H": [], "S": [], "U": []}
        self._negatives: List[Tuple[Any, float, Any, bool]] = []
        self._build_template_bank()

    def _register_template(self, code: str, family: str, mask20: Any) -> None:
        soft_f = np.clip(mask20.astype(np.float32), 0.0, 1.0)
        centered_s, norm_s = _norm_patch_for_ncc(soft_f)
        self._templates[code].append((family, centered_s, norm_s, soft_f))
        # Also register slightly blurred variant to match 64x40 INTER_AREA anti-aliased strokes
        blurred = cv2.GaussianBlur(soft_f, (3, 3), 0.65)
        centered_b, norm_b = _norm_patch_for_ncc(blurred)
        self._templates[code].append((family, centered_b, norm_b, blurred))

    def _build_latin_mask(self, letter: str, thickness: int = 3, font_id: Optional[int] = None) -> Any:
        canvas = np.zeros((48, 48), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX if font_id is None else font_id
        (tw, th), _ = cv2.getTextSize(letter, font, 1.35, thickness)
        org = ((48 - tw) // 2, (48 + th) // 2)
        cv2.putText(canvas, letter, org, font, 1.35, 255, thickness, cv2.LINE_AA)
        ys, xs = np.where(canvas > 100)
        crop = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        resized = cv2.resize(crop, (20, 20), interpolation=cv2.INTER_AREA)
        return (resized.astype(np.float32) / 255.0)

    def _build_template_bank(self) -> None:
        if np is None or cv2 is None:
            return

        # Family 1: Official Erebus v26.1 symbol templates (0, +-10, 180, 180+-10 deg)
        for code, rows in _OFFICIAL_GLYPH_MASKS.items():
            base = _bits_to_array(rows)
            for base_ang in (0.0, 180.0):
                for tilt in (-10.0, 0.0, 10.0):
                    rot = _rotate_patch(base, base_ang + tilt)
                    self._register_template(code, "official_symbol", rot)

        # Family 2: Clean Latin letters ('H', 'S', 'U') across common sans/duplex stroke styles
        for code in ("H", "S", "U"):
            for font_id in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
                for thickness in (3, 4):
                    latin = self._build_latin_mask(code, thickness=thickness, font_id=font_id)
                    for tilt in (-10.0, 0.0, 10.0):
                        rot = _rotate_patch(latin, tilt)
                        self._register_template(code, "latin_letter", rot)

        # Negative clutter / non-victim distractor shapes (O, X, I, T, solid square)
        for neg_char in ("O", "X", "I", "T"):
            is_circle = neg_char == "O"
            fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX) if is_circle else (cv2.FONT_HERSHEY_SIMPLEX,)
            for font_id in fonts:
                mask = self._build_latin_mask(neg_char, thickness=3, font_id=font_id)
                for variant in (np.clip(mask, 0.0, 1.0), cv2.GaussianBlur(mask, (3, 3), 0.65)):
                    c, n = _norm_patch_for_ncc(variant.astype(np.float32))
                    self._negatives.append((c, n, variant.astype(np.float32), is_circle))
        solid = np.ones((20, 20), dtype=np.float32)
        c, n = _norm_patch_for_ncc(solid)
        self._negatives.append((c, n, solid, False))

    def _score_patch(
        self,
        ink20: Any,
    ) -> Tuple[str, str, float, float, Dict[str, float], float]:
        """Match normalized 20x20 binary glyph against H/S/U template banks and distractors."""
        # Evaluate on soft contrast-normalized glyph (preserves thin strokes at 10-15 px card size)
        soft_cand = np.clip(ink20.astype(np.float32), 0.0, 1.0)
        c_cand, norm_cand = _norm_patch_for_ncc(soft_cand)
        if norm_cand < 1e-4:
            return "", "none", 0.0, 0.0, {"H": 0.0, "S": 0.0, "U": 0.0}, 1.0

        best_per_class: Dict[str, float] = {"H": 0.0, "S": 0.0, "U": 0.0}
        family_per_class: Dict[str, str] = {"H": "none", "S": "none", "U": "none"}

        cand_sum = float(soft_cand.sum())
        for code, bank in self._templates.items():
            for family, tmpl_c, tmpl_n, tmpl_soft in bank:
                if tmpl_n < 1e-4:
                    continue
                ncc = float(np.sum(c_cand * tmpl_c)) / (norm_cand * tmpl_n)
                inter = float(np.sum(np.minimum(soft_cand, tmpl_soft)))
                denom = cand_sum + float(tmpl_soft.sum())
                f1 = (2.0 * inter / denom) if denom > 0 else 0.0
                combined = 0.68 * max(0.0, ncc) + 0.32 * f1
                if combined > best_per_class[code]:
                    best_per_class[code] = combined
                    family_per_class[code] = family

        # Negative clutter; reject closed 'O' (top AND bottom arches closed with hollow center) vs 'Omega'/'U'
        center_core = float(soft_cand[6:14, 7:13].mean())
        center_stem_density = float(soft_cand[5:15, 7:13].mean())
        top_center = float(soft_cand[0:4, 7:13].mean())
        bot_center = float(soft_cand[16:20, 7:13].mean())
        bot_wings = 0.5 * (float(soft_cand[15:20, 0:6].mean()) + float(soft_cand[15:20, 14:20].mean()))
        psi_prongs = 0.5 * (float(soft_cand[0:4, 0:4].mean()) + float(soft_cand[0:4, 16:20].mean()))
        closed_loop_o = (center_core < 0.24) and (top_center >= 0.42) and (bot_center >= 0.42)

        # Lightweight physical stroke-topology adjustment (bounded +-0.07) resolving Phi/Psi/Omega flips
        best_per_class["H"] += 0.05 * min(1.0, center_stem_density * 1.4) + 0.03 * min(1.0, top_center * 1.5) - 0.04 * bot_wings
        best_per_class["S"] += 0.05 * min(1.0, center_stem_density * 1.4) + 0.05 * psi_prongs - 0.05 * bot_wings
        best_per_class["U"] += 0.05 * bot_wings - 0.04 * center_core - (0.04 if bot_center >= 0.52 and top_center >= 0.45 else 0.0)

        neg_best = 0.0
        circle_best = 0.0
        for neg_c, neg_n, neg_bin, is_circle in self._negatives:
            # Never let closed 'O' reject genuine open-bottom 'Omega' or open-top Latin 'U'
            if is_circle and (center_stem_density >= 0.28 or not closed_loop_o):
                continue
            if neg_n < 1e-4:
                continue
            ncc = float(np.sum(c_cand * neg_c)) / (norm_cand * neg_n)
            inter = float(np.sum(np.minimum(soft_cand, neg_bin)))
            denom = cand_sum + float(neg_bin.sum())
            f1 = (2.0 * inter / denom) if denom > 0 else 0.0
            score_val = 0.68 * max(0.0, ncc) + 0.32 * f1
            if is_circle:
                circle_best = max(circle_best, score_val)
            else:
                neg_best = max(neg_best, score_val)
        # Penalize closed circular 'O' distractors that lack both stem and open bottom/top gap
        if closed_loop_o and bot_wings < 0.45:
            circle_best = max(circle_best, 0.78)
        eff_neg = max(neg_best, circle_best + (0.04 if circle_best > 0.0 else 0.0))

        ranked = sorted(best_per_class.items(), key=lambda kv: kv[1], reverse=True)
        top_code, top_score = ranked[0]
        second_score = ranked[1][1]
        return top_code, family_per_class[top_code], top_score, second_score, best_per_class, eff_neg

    def _order_quad_points(self, pts: Any) -> Any:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        rect[0] = pts[int(np.argmin(s))]
        rect[2] = pts[int(np.argmax(s))]
        rect[1] = pts[int(np.argmin(diff))]
        rect[3] = pts[int(np.argmax(diff))]
        return rect

    def _rectify_card_roi(
        self,
        gray_roi: Any,
        contour: Optional[Any],
        origin_xy: Tuple[int, int],
    ) -> Tuple[Any, bool]:
        """Perspective-warp 4-corner white card into canonical square when quad is reliable."""
        if contour is None or gray_roi.size == 0:
            return gray_roi, False
        peri = cv2.arcLength(contour, True)
        if peri < 16.0:
            return gray_roi, False
        approx = cv2.approxPolyDP(contour, 0.06 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            return gray_roi, False

        pts = approx.reshape(4, 2).astype(np.float32)
        pts[:, 0] -= float(origin_xy[0])
        pts[:, 1] -= float(origin_xy[1])
        ordered = self._order_quad_points(pts)
        # Ensure quad spans significant non-degenerate edges
        w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
        h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
        if min(w_top, h_left) < 5.0:
            return gray_roi, False
        side = max(24, int(round(max(w_top, h_left) * 2.0)))
        dst = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(ordered, dst)
        warped = cv2.warpPerspective(gray_roi, mat, (side, side), flags=cv2.INTER_LINEAR)
        return warped, True

    def _classify_card_patch(
        self,
        patch_gray: Any,
        patch_hsv: Any,
        camera_name: str,
        bbox: Tuple[int, int, int, int],
        timestamp_s: float,
        perspective_corrected: bool,
    ) -> VictimCandidateResult:
        x, y, w, h = bbox
        cx = x + (w - 1) * 0.5
        cy = y + (h - 1) * 0.5

        def _reject(reason: str, conf: float = 0.0, contrast: float = 0.0) -> VictimCandidateResult:
            return VictimCandidateResult(
                accepted=False,
                report_code="",
                confidence=conf,
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family="none",
                best_score=0.0,
                second_best_score=0.0,
                class_scores={"H": 0.0, "S": 0.0, "U": 0.0},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=reason,
            )

        if patch_gray.size == 0 or w < 5 or h < 5:
            return _reject("card_too_small")

        # Reject cognitive targets or colorful walls via saturation check
        sat_ratio = float(np.mean(patch_hsv[:, :, 1] >= 100))
        if sat_ratio > 0.22:
            return _reject("high_color_saturation")

        # Reject unenclosed floor/trap corner step-edges (e.g. bright floor triangle meeting dark border)
        # Real Erebus victim signs frame dark ink inside a neutral bright card with >=3 bright sides.
        if (
            self.img_h_ctx > 0
            and (y + h) >= self.img_h_ctx
            and y >= int(self.img_h_ctx * 0.72)
            and min(w, h) <= 10
        ):
            return _reject("bottom_floor_corner_artifact")

        # Measure interior white card background vs foreground ink contrast
        p10 = float(np.percentile(patch_gray, 10))
        p85 = float(np.percentile(patch_gray, 85))
        contrast = p85 - p10
        if contrast < self.min_card_contrast:
            return _reject("low_internal_contrast", contrast=contrast)
        if p85 < 85.0:
            return _reject("card_too_dark", contrast=contrast)

        # Require card corners / margins not to split cleanly along a wall-floor diagonal shadow
        if min(patch_gray.shape[:2]) >= 8 and self.img_w_ctx > 0:
            c_vals = [
                float(patch_gray[0, 0]),
                float(patch_gray[0, -1]),
                float(patch_gray[-1, 0]),
                float(patch_gray[-1, -1]),
            ]
            bright_corners = sum(1 for cv in c_vals if cv >= (p10 + 0.45 * contrast))
            if bright_corners <= 1 and (x <= 1 or y <= 1 or (x + w) >= (self.img_w_ctx - 1) or (y + h) >= (self.img_h_ctx - 1)):
                return _reject("diagonal_corner_glint", contrast=contrast)

        # Reject unenclosed bipartite diagonal corner edges touching frame boundaries
        if self.img_w_ctx > 0 and (x <= 0 or y <= 0 or (x + w) >= self.img_w_ctx or (y + h) >= self.img_h_ctx):
            edge_medians = (
                float(np.median(patch_gray[0, :])),
                float(np.median(patch_gray[-1, :])),
                float(np.median(patch_gray[:, 0])),
                float(np.median(patch_gray[:, -1])),
            )
            bright_threshold = p10 + 0.50 * contrast
            bright_edges = sum(1 for em in edge_medians if em >= bright_threshold)
            if bright_edges < 2:
                return _reject("unenclosed_border_step_edge", contrast=contrast)
            # Bottom-left/bottom-right floor wedge: touches BOTH bottom and side borders with dark top edge
            touches_bottom = (y + h) >= self.img_h_ctx
            touches_side = (x <= 0) or ((x + w) >= self.img_w_ctx)
            if (
                touches_bottom
                and touches_side
                and y >= int(self.img_h_ctx * 0.60)
                and edge_medians[0] < bright_threshold
                and bright_edges < 3
            ):
                return _reject("bottom_corner_wedge_artifact", contrast=contrast)

        # Contrast-stretch ROI and fuse mild local adaptive thresholding for varying illumination
        norm_gray = np.clip((patch_gray.astype(np.float32) - p10) * (255.0 / max(1.0, contrast)), 0.0, 255.0)
        thr_val = 255.0 * 0.48
        global_ink = norm_gray < thr_val
        if min(patch_gray.shape[:2]) >= 12:
            norm_u8 = np.clip(norm_gray, 0, 255).astype(np.uint8)
            blk = max(5, ((min(norm_u8.shape[:2]) // 2) | 1))
            adapt = cv2.adaptiveThreshold(
                norm_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 10
            ) > 0
            ink_mask = np.logical_or(global_ink, np.logical_and(adapt, norm_gray < 255.0 * 0.60)).astype(np.uint8)
        else:
            ink_mask = global_ink.astype(np.uint8)

        # Trim 1-px outer border only when card margin clearly touches darker wall outside
        ih, iw = ink_mask.shape
        if ih >= 8 and iw >= 8:
            border_dark = (
                float(np.mean(ink_mask[0, :]))
                + float(np.mean(ink_mask[-1, :]))
                + float(np.mean(ink_mask[:, 0]))
                + float(np.mean(ink_mask[:, -1]))
            ) * 0.25
            if border_dark > 0.45:
                ink_mask = ink_mask[1:-1, 1:-1]

        ink_ratio = float(np.mean(ink_mask > 0))
        if ink_ratio < 0.08 or ink_ratio > 0.72:
            return _reject(f"invalid_ink_density({ink_ratio:.2f})", contrast=contrast)

        ys, xs = np.where(ink_mask > 0)
        if len(ys) < 6:
            return _reject("insufficient_ink_pixels", contrast=contrast)

        gy0, gy1 = int(ys.min()), int(ys.max())
        gx0, gx1 = int(xs.min()), int(xs.max())
        gh = gy1 - gy0 + 1
        gw = gx1 - gx0 + 1
        if gh < self.min_glyph_height_px or gw < 3:
            return _reject("glyph_too_small", contrast=contrast)
        glyph_aspect = gw / float(max(1, gh))
        if glyph_aspect < 0.35 or glyph_aspect > 2.2:
            return _reject(f"bad_glyph_aspect({glyph_aspect:.2f})", contrast=contrast)

        crop = ink_mask[gy0 : gy1 + 1, gx0 : gx1 + 1].astype(np.float32)
        # Aspect-preserving square pad before 20x20 normalization
        side = max(gh, gw)
        sq = np.zeros((side, side), dtype=np.float32)
        y_off = (side - gh) // 2
        x_off = (side - gw) // 2
        sq[y_off : y_off + gh, x_off : x_off + gw] = crop
        ink20 = cv2.resize(sq, (20, 20), interpolation=cv2.INTER_AREA)

        code, family, best_s, second_s, scores, neg_s = self._score_patch(ink20)
        margin = best_s - second_s

        if not code or best_s < self.min_template_score:
            return VictimCandidateResult(
                accepted=False,
                report_code=code,
                confidence=float(best_s),
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family=family,
                best_score=float(best_s),
                second_best_score=float(second_s),
                class_scores={k: round(float(v), 4) for k, v in scores.items()},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=f"low_template_score({best_s:.2f})",
            )

        if neg_s > best_s:
            return VictimCandidateResult(
                accepted=False,
                report_code="",
                confidence=float(best_s * 0.5),
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family=family,
                best_score=float(best_s),
                second_best_score=float(second_s),
                class_scores={k: round(float(v), 4) for k, v in scores.items()},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=f"distractor_match({neg_s:.2f}>={best_s:.2f})",
            )

        if margin < self.min_class_margin:
            return VictimCandidateResult(
                accepted=False,
                report_code=code,
                confidence=float(best_s * 0.7),
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family=family,
                best_score=float(best_s),
                second_best_score=float(second_s),
                class_scores={k: round(float(v), 4) for k, v in scores.items()},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=f"ambiguous_class(margin={margin:.3f})",
            )

        contrast_factor = min(1.0, contrast / 120.0)
        margin_factor = min(1.0, margin / 0.18)
        conf = max(0.0, min(1.0, 0.62 * best_s + 0.23 * margin_factor + 0.15 * contrast_factor))
        return VictimCandidateResult(
            accepted=True,
            report_code=code,
            confidence=conf,
            camera_name=camera_name,
            bbox_xywh=bbox,
            center_xy=(cx, cy),
            apparent_height_px=h,
            pixel_area=w * h,
            timestamp_s=timestamp_s,
            template_family=family,
            best_score=float(best_s),
            second_best_score=float(second_s),
            class_scores={k: round(float(v), 4) for k, v in scores.items()},
            card_contrast=contrast,
            perspective_corrected=perspective_corrected,
            rejection_reason=None,
        )

    def detect_frame(
        self,
        frame: CapturedCameraFrame,
    ) -> Tuple[List[VictimCandidateResult], List[VictimCandidateResult]]:
        """Detect victim candidates on one validated BGR camera frame."""
        if not frame.valid or frame.bgr is None or np is None or cv2 is None:
            return [], []

        bgr = frame.bgr
        img_h, img_w = bgr.shape[:2]
        self.img_h_ctx = img_h
        self.img_w_ctx = img_w
        eff_max_area = max(self.max_card_area_px, int(img_w * img_h * 0.45))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Light neutral card mask closed 3x3 so dark glyph strokes stay inside the card blob
        card_mask = ((hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 85)).astype(np.uint8) * 255
        kernel = np.ones((3, 3), dtype=np.uint8)
        card_closed = cv2.morphologyEx(card_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(card_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes: List[Tuple[Tuple[int, int, int, int], Optional[Any]]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if area < self.min_card_area_px or area > eff_max_area:
                continue
            aspect = w / float(max(1, h))
            if aspect < 0.42 or aspect > 2.0:
                continue
            # Ignore full-width white floor strips touching bottom horizon
            if w > int(img_w * 0.72) and y > int(img_h * 0.55):
                continue
            raw_boxes.append(((int(x), int(y), int(w), int(h)), cnt))

        # Tight-crop fallback: when a whole test fixture is a cropped white sign card
        if not raw_boxes and img_w <= 48 and img_h <= 48:
            raw_boxes.append(((0, 0, img_w, img_h), None))

        accepted: List[VictimCandidateResult] = []
        rejected: List[VictimCandidateResult] = []
        seen_boxes: List[Tuple[int, int, int, int]] = []

        for (x, y, w, h), cnt in raw_boxes:
            if any(_bbox_iou((x, y, w, h), prev) > 0.45 for prev in seen_boxes):
                continue
            seen_boxes.append((x, y, w, h))

            roi_gray = gray[y : y + h, x : x + w]
            roi_hsv = hsv[y : y + h, x : x + w]
            warped_gray, did_warp = self._rectify_card_roi(roi_gray, cnt, (x, y))
            eval_gray = warped_gray if did_warp else roi_gray
            # Keep same HSV crop when perspective-warping grayscale; saturation check is card-level
            res = self._classify_card_patch(
                patch_gray=eval_gray,
                patch_hsv=roi_hsv,
                camera_name=frame.camera_name,
                bbox=(x, y, w, h),
                timestamp_s=frame.timestamp_s,
                perspective_corrected=did_warp,
            )
            if res.accepted:
                accepted.append(res)
            else:
                rejected.append(res)

        return accepted, rejected


# ==========================================================================
# Module: rescue_bot/cognitive_recognition.py
# ==========================================================================
try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore



@dataclass(frozen=True)
class CognitiveCandidateResult:
    """Single cognitive target detection or rejected candidate with ring diagnostics."""

    accepted: bool
    report_code: str
    ring_sequence: str
    ring_sum: Optional[int]
    confidence: float
    camera_name: str
    bbox_xywh: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    apparent_height_px: int
    pixel_area: int
    timestamp_s: float
    ellipse_aspect: float
    perspective_corrected: bool
    ring_confidences: Tuple[float, ...]
    rejection_reason: Optional[str] = None


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    union = float(aw * ah + bw * bh - inter)
    return inter / max(1.0, union)


def classify_ring_pixel(
    b: int,
    g: int,
    r: int,
    h: int,
    s: int,
    v: int,
    ref_v_peak: Optional[float] = None,
) -> Tuple[str, float]:
    """Classify a single pixel or median BGR/HSV sample into {'K','R','Y','G','B','UNKNOWN'}."""
    cmax = max(b, g, r)
    cmin = min(b, g, r)
    chroma = cmax - cmin

    # Target Black ('K'): dark and neutral (rejects dark teal walls where chroma/S is higher)
    if v <= 76 and s <= 78 and chroma <= 32:
        conf = max(0.35, min(1.0, (80.0 - v) / 65.0))
        return "K", conf

    # Dark boundary-blended Black ('K') ring sandwiched between high-brightness chromatic rings
    if (
        ref_v_peak is not None
        and ref_v_peak >= 135.0
        and v <= min(94.0, 0.56 * ref_v_peak)
        and cmin <= 24
        and chroma <= 92
    ):
        conf = max(0.45, min(0.92, (105.0 - v) / 65.0))
        return "K", conf

    # Neutral mid/bright grays and whites are never valid chromatic target rings
    if s < 90 or v < 40:
        return "UNKNOWN", 0.0

    # Chromatic target rings with explicit separation from Erebus teal walls (H~94) & slate sky (H~111,S~110)
    # Require low green component on Red so anti-aliased Red+Yellow blend (orange) stays out of 'R'
    if (h <= 11 or h >= 167) and r > g + 28 and r > b + 28 and g <= max(38, int(0.46 * r)):
        margin = min(r - g, r - b)
        return "R", max(0.45, min(1.0, margin / 130.0))

    if 16 <= h <= 42 and min(r, g) > b + 20 and abs(r - g) <= max(50, int(0.58 * max(r, g))):
        margin = min(r - b, g - b)
        return "Y", max(0.45, min(1.0, margin / 130.0))

    if 43 <= h <= 74 and g > r + 28 and g > b + 28:
        margin = min(g - r, g - b)
        return "G", max(0.45, min(1.0, margin / 130.0))

    if 102 <= h <= 136 and s >= 135 and b > g + 35 and b > r + 35:
        margin = min(b - g, b - r)
        return "B", max(0.45, min(1.0, margin / 130.0))

    return "UNKNOWN", 0.0


def decode_ring_sequence(ring_sequence: str) -> Tuple[Optional[int], str]:
    """Compute official Erebus cognitive target sum and reporting code from 5-ring sequence."""
    seq = ring_sequence.strip().upper()
    if len(seq) != 5 or any(ch not in COGNITIVE_RING_WEIGHTS for ch in seq):
        return None, ""
    total = sum(COGNITIVE_RING_WEIGHTS[ch] for ch in seq)
    if 0 <= total < len(COGNITIVE_TARGET_CODES):
        return total, COGNITIVE_TARGET_CODES[total]
    return total, ""


class CognitiveRecognizer:
    """Concentric 5-ring HSV/BGR + perspective ellipse recognizer for native 64x40 Webots frames."""

    def __init__(
        self,
        min_diameter_px: float = COGNITIVE_MIN_DIAMETER_PX,
        max_diameter_px: float = COGNITIVE_MAX_DIAMETER_PX,
        min_ellipse_aspect: float = COGNITIVE_MIN_ELLIPSE_ASPECT,
        min_confidence: float = COGNITIVE_MIN_CONFIDENCE,
        min_minor_axis_px: float = 8.0,
    ) -> None:
        self.min_diameter_px = float(min_diameter_px)
        self.max_diameter_px = float(max_diameter_px)
        self.min_ellipse_aspect = float(min_ellipse_aspect)
        self.min_confidence = float(min_confidence)
        self.min_minor_axis_px = float(min_minor_axis_px)
        self._norm_size = 50
        self._norm_radius = 22.0
        self._precompute_ring_masks()

    def _precompute_ring_masks(self) -> None:
        if np is None:
            self._ring_masks = []
            self._sector_indices = None
            self._rr_grid = None
            return
        n = self._norm_size
        cx = (n - 1) * 0.5
        cy = (n - 1) * 0.5
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        rr = np.hypot(xx - cx, yy - cy) / self._norm_radius
        self._rr_grid = rr
        angles = np.arctan2(yy - cy, xx - cx)
        self._sector_indices = np.floor(((angles + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int32) % 8
        self._ring_masks = self._build_scaled_ring_masks(1.0)

    def _build_scaled_ring_masks(self, r_outer: float) -> List[Any]:
        if np is None or self._rr_grid is None:
            return []
        rr_s = self._rr_grid / max(0.75, float(r_outer))
        masks: List[Any] = []
        for idx, center_frac in enumerate(COGNITIVE_RING_RADIAL_CENTERS):
            if idx == 4:
                mask = rr_s <= 0.145
            elif idx == 0:
                mask = (rr_s >= 0.825) & (rr_s <= 0.915)
            else:
                mask = (rr_s >= (center_frac - 0.055)) & (rr_s <= (center_frac + 0.055))
            masks.append(mask)
        return masks

    def _estimate_effective_outer_radius(self, patch_bgr: Any) -> float:
        """Auto-calibrate true outer target disk radius against corner background (removes contour bleed)."""
        if np is None or self._rr_grid is None:
            return 1.0
        corner_mask = self._rr_grid >= 1.05
        if not np.any(corner_mask):
            return 1.0
        corner_bg = np.median(patch_bgr[corner_mask].astype(np.float32), axis=0)
        diffs = np.linalg.norm(patch_bgr.astype(np.float32) - corner_bg, axis=2)

        for r_cand in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80):
            ann = (self._rr_grid >= (r_cand - 0.035)) & (self._rr_grid <= (r_cand + 0.025))
            if not np.any(ann):
                continue
            fg_frac = float(np.mean(diffs[ann] >= 26.0))
            if fg_frac >= 0.62:
                return max(0.80, min(1.00, float(r_cand)))
        return 1.0

    def _build_candidate_mask(self, bgr: Any, hsv: Any) -> Tuple[Any, Any]:
        """Build (chromatic_mask, combined_color_or_pure_black_mask) excluding walls/floors."""
        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        red_mask = ((h <= 11) | (h >= 167)) & (s >= 115) & (v >= 45) & ((r - np.maximum(g, b)) >= 32)
        yellow_mask = (h >= 14) & (h <= 42) & (s >= 115) & (v >= 60) & ((np.minimum(r, g) - b) >= 28)
        green_mask = (h >= 44) & (h <= 73) & (s >= 130) & (v >= 45) & ((g - np.maximum(r, b)) >= 34)
        blue_mask = (h >= 102) & (h <= 136) & (s >= 135) & (v >= 50) & ((b - np.maximum(g, r)) >= 38)

        chroma_mask = (red_mask | yellow_mask | green_mask | blue_mask).astype(np.uint8) * 255

        # Neutral pure-black mask (includes slightly wall-blended K boundary pixels cleanly)
        cmax = np.maximum(np.maximum(b, g), r)
        cmin = np.minimum(np.minimum(b, g), r)
        pure_k_mask = ((v <= 72) & (s <= 85) & ((cmax - cmin) <= 32)).astype(np.uint8) * 255
        combined_mask = cv2.bitwise_or(chroma_mask, pure_k_mask)
        return chroma_mask, combined_mask

    def _has_outer_black_collar(self, bgr: Any, cx: float, cy: float, rx: float, ry: float) -> bool:
        """Detect finite outer Black ('K') ring collar surrounding an inner chromatic 4-ring core."""
        if rx < 4.0 or ry < 4.0:
            return False
        img_h, img_w = bgr.shape[:2]
        # Guarantee round(cx +- 1.40 * rx) and round(cy +- 1.40 * ry) remain strictly inside [0, dim-1]
        max_rx = 1.42 * rx + 1.0
        max_ry = 1.42 * ry + 1.0
        if (cx - max_rx) < 0.0 or (cx + max_rx) >= float(img_w) or (cy - max_ry) < 0.0 or (cy + max_ry) >= float(img_h):
            return False

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        collar_k_hits = 0
        collar_samples: List[Any] = []
        bg_samples: List[Any] = []
        for k in range(16):
            ang = (2.0 * math.pi * k) / 16.0
            ca, sa = math.cos(ang), math.sin(ang)
            ix = int(round(cx + 1.12 * rx * ca))
            iy = int(round(cy + 1.12 * ry * sa))
            ox = int(round(cx + 1.40 * rx * ca))
            oy = int(round(cy + 1.40 * ry * sa))
            if not (0 <= ix < img_w and 0 <= iy < img_h and 0 <= ox < img_w and 0 <= oy < img_h):
                return False
            pb, pg, pr = int(bgr[iy, ix, 0]), int(bgr[iy, ix, 1]), int(bgr[iy, ix, 2])
            ph, ps, pv = int(hsv[iy, ix, 0]), int(hsv[iy, ix, 1]), int(hsv[iy, ix, 2])
            col_lbl, _ = classify_ring_pixel(pb, pg, pr, ph, ps, pv)
            if col_lbl == "K":
                collar_k_hits += 1
            collar_samples.append(bgr[iy, ix].astype(np.float32))
            bg_samples.append(bgr[oy, ox].astype(np.float32))

        if collar_k_hits < 11:
            return False
        collar_med = np.median(collar_samples, axis=0)
        bg_med = np.median(bg_samples, axis=0)
        # Finite outer black ring MUST differ visibly from background wall outside 1.40 R
        return float(np.linalg.norm(bg_med - collar_med)) >= 24.0

    def _extract_rectified_patch(
        self,
        bgr: Any,
        contour: Any,
        bbox: Tuple[int, int, int, int],
        expand_outer_k: bool = False,
    ) -> Tuple[Optional[Any], Tuple[float, float], float, bool]:
        """Rectify elliptical foreshortened targets into a canonical 50x50 circular patch."""
        x, y, w, h = bbox
        n = self._norm_size
        target_d = 2.0 * self._norm_radius
        k_scale = 1.25 if expand_outer_k else 1.0

        box_aspect = min(w, h) / float(max(1, max(w, h)))
        # For nearly circular contours (aspect >= 0.85), minEnclosingCircle/bbox center avoids fitEllipse 45deg bias
        if len(contour) >= 5 and box_aspect < 0.85:
            (ecx, ecy), (ma_w, ma_h), angle_deg = cv2.fitEllipse(contour)
            if math.isfinite(ecx) and math.isfinite(ecy) and ma_w > 2.0 and ma_h > 2.0:
                # +1.0 px compensates Webots contour pixel-center vs continuous pixel outer radius
                ma_w = (ma_w + 1.0) * k_scale
                ma_h = (ma_h + 1.0) * k_scale
                major = max(ma_w, ma_h)
                minor = min(ma_w, ma_h)
                aspect = minor / max(1e-6, major)
                if aspect < self.min_ellipse_aspect:
                    return None, (float(ecx), float(ecy)), aspect, False

                sx = target_d / max(4.0, ma_w)
                sy = target_d / max(4.0, ma_h)
                did_warp = aspect < 0.90

                theta = math.radians(angle_deg)
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                dst_c = (n - 1) * 0.5
                m = np.array(
                    [
                        [sx * cos_t, sx * sin_t, dst_c - sx * (cos_t * ecx + sin_t * ecy)],
                        [-sy * sin_t, sy * cos_t, dst_c - sy * (-sin_t * ecx + cos_t * ecy)],
                    ],
                    dtype=np.float32,
                )
                patch = cv2.warpAffine(
                    bgr,
                    m,
                    (n, n),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                return patch, (float(ecx), float(ecy)), aspect, did_warp

        # Circular or small contour path using centroid moments + enclosing radius
        if box_aspect < self.min_ellipse_aspect:
            return None, (x + (w - 1) * 0.5, y + (h - 1) * 0.5), box_aspect, False
        moments = cv2.moments(contour)
        if moments["m00"] > 1e-3:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx = x + (w - 1) * 0.5
            cy = y + (h - 1) * 0.5
        (_, _), c_rad = cv2.minEnclosingCircle(contour)
        cnt_area = float(cv2.contourArea(contour))
        box_fill = cnt_area / float(max(1, w * h))
        # Prevent circumscribed sqrt(2) radius blow-up on square bounding contours (e.g. texture-only frames)
        eff_rad = min(float(c_rad) + 0.5, max(w, h) * 0.52) if box_fill >= 0.85 else (float(c_rad) + 0.5)
        r_px = max(max(w, h) * 0.5, eff_rad) * k_scale
        scale = self._norm_radius / max(2.0, r_px)
        dst_c = (n - 1) * 0.5
        m = np.array(
            [
                [scale, 0.0, dst_c - scale * cx],
                [0.0, scale, dst_c - scale * cy],
            ],
            dtype=np.float32,
        )
        patch = cv2.warpAffine(bgr, m, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return patch, (cx, cy), box_aspect, False

    def _classify_rectified_patch(
        self,
        patch_bgr: Any,
        camera_name: str,
        bbox: Tuple[int, int, int, int],
        center_xy: Tuple[float, float],
        ellipse_aspect: float,
        did_warp: bool,
        timestamp_s: float,
    ) -> CognitiveCandidateResult:
        x, y, w, h = bbox

        def _reject(
            reason: str,
            seq: str = "",
            rsum: Optional[int] = None,
            confs: Tuple[float, ...] = (),
            conf: float = 0.0,
        ) -> CognitiveCandidateResult:
            return CognitiveCandidateResult(
                accepted=False,
                report_code="",
                ring_sequence=seq,
                ring_sum=rsum,
                confidence=conf,
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=center_xy,
                apparent_height_px=max(w, h),
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                ellipse_aspect=ellipse_aspect,
                perspective_corrected=did_warp,
                ring_confidences=confs,
                rejection_reason=reason,
            )

        patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        r_outer = self._estimate_effective_outer_radius(patch_bgr)
        ring_masks = self._build_scaled_ring_masks(r_outer) or self._ring_masks
        disk_mask = (self._rr_grid <= (r_outer * 0.94)) if self._rr_grid is not None else None
        if disk_mask is not None and np.any(disk_mask):
            ref_v_peak = float(np.percentile(patch_hsv[disk_mask, 2], 90))
        else:
            ref_v_peak = float(np.percentile(patch_hsv[:, :, 2], 90))
        rings: List[str] = []
        ring_confs: List[float] = []

        for ring_idx, rmask in enumerate(ring_masks):
            pix_bgr = patch_bgr[rmask]
            pix_hsv = patch_hsv[rmask]
            if len(pix_bgr) == 0:
                return _reject(f"empty_ring_{ring_idx}")

            # Check azimuthal consistency across sectors on outer rings (0..2) to reject wall clutter
            if ring_idx <= 2 and self._sector_indices is not None:
                sec_ids = self._sector_indices[rmask]
                sector_votes: List[str] = []
                for sid in range(8):
                    sel = sec_ids == sid
                    if not np.any(sel):
                        continue
                    mb = int(np.median(pix_bgr[sel, 0]))
                    mg = int(np.median(pix_bgr[sel, 1]))
                    mr = int(np.median(pix_bgr[sel, 2]))
                    mh = int(np.median(pix_hsv[sel, 0]))
                    ms = int(np.median(pix_hsv[sel, 1]))
                    mv = int(np.median(pix_hsv[sel, 2]))
                    sc, _ = classify_ring_pixel(mb, mg, mr, mh, ms, mv, ref_v_peak=ref_v_peak)
                    sector_votes.append(sc)
                if not sector_votes:
                    return _reject(f"no_sector_samples_ring_{ring_idx}")

                # Majority sector color + full-ring median corroboration
                counts: Dict[str, int] = {}
                for sv in sector_votes:
                    counts[sv] = counts.get(sv, 0) + 1
                top_sec, top_cnt = max(counts.items(), key=lambda kv: kv[1])
                consistency = top_cnt / float(len(sector_votes))
                mb = int(np.median(pix_bgr[:, 0]))
                mg = int(np.median(pix_bgr[:, 1]))
                mr = int(np.median(pix_bgr[:, 2]))
                mh = int(np.median(pix_hsv[:, 0]))
                ms = int(np.median(pix_hsv[:, 1]))
                mv = int(np.median(pix_hsv[:, 2]))
                med_col, px_conf = classify_ring_pixel(mb, mg, mr, mh, ms, mv, ref_v_peak=ref_v_peak)
                min_req_cons = 0.50 if med_col == top_sec else 0.60
                if top_sec == "UNKNOWN" or consistency < min_req_cons:
                    return _reject(
                        f"inconsistent_ring_{ring_idx}({top_sec},{consistency:.2f})",
                        seq="".join(rings) + ("?" * (5 - len(rings))),
                    )
                label = top_sec
                if med_col != top_sec:
                    px_conf *= 0.85
                rings.append(label)
                ring_confs.append(float(0.6 * px_conf + 0.4 * consistency))
            else:
                mb = int(np.median(pix_bgr[:, 0]))
                mg = int(np.median(pix_bgr[:, 1]))
                mr = int(np.median(pix_bgr[:, 2]))
                mh = int(np.median(pix_hsv[:, 0]))
                ms = int(np.median(pix_hsv[:, 1]))
                mv = int(np.median(pix_hsv[:, 2]))
                label, px_conf = classify_ring_pixel(mb, mg, mr, mh, ms, mv, ref_v_peak=ref_v_peak)
                if label == "UNKNOWN":
                    return _reject(
                        f"unknown_inner_ring_{ring_idx}",
                        seq="".join(rings) + ("?" * (5 - len(rings))),
                    )
                rings.append(label)
                ring_confs.append(float(px_conf))

        seq = "".join(rings)
        ring_sum, report_code = decode_ring_sequence(seq)
        mean_ring_conf = float(sum(ring_confs) / max(1, len(ring_confs)))
        geom_conf = min(1.0, max(0.3, (max(w, h) / 14.0)) * (0.65 + 0.35 * ellipse_aspect))
        conf = max(0.0, min(1.0, 0.72 * mean_ring_conf + 0.28 * geom_conf))

        if not report_code or ring_sum is None:
            return _reject(
                f"invalid_ring_sum({ring_sum})",
                seq=seq,
                rsum=ring_sum,
                confs=tuple(round(c, 3) for c in ring_confs),
                conf=conf * 0.5,
            )

        if conf < self.min_confidence:
            return _reject(
                f"low_confidence({conf:.2f})",
                seq=seq,
                rsum=ring_sum,
                confs=tuple(round(c, 3) for c in ring_confs),
                conf=conf,
            )

        return CognitiveCandidateResult(
            accepted=True,
            report_code=report_code,
            ring_sequence=seq,
            ring_sum=ring_sum,
            confidence=conf,
            camera_name=camera_name,
            bbox_xywh=bbox,
            center_xy=center_xy,
            apparent_height_px=max(w, h),
            pixel_area=w * h,
            timestamp_s=timestamp_s,
            ellipse_aspect=ellipse_aspect,
            perspective_corrected=did_warp,
            ring_confidences=tuple(round(c, 3) for c in ring_confs),
            rejection_reason=None,
        )

    def detect_frame(
        self,
        frame: CapturedCameraFrame,
    ) -> Tuple[List[CognitiveCandidateResult], List[CognitiveCandidateResult]]:
        """Detect 5-ring cognitive targets on one validated BGR camera frame."""
        if not frame.valid or frame.bgr is None or np is None or cv2 is None:
            return [], []

        bgr = frame.bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        chroma_mask, combined_mask = self._build_candidate_mask(bgr, hsv)

        kernel = np.ones((3, 3), dtype=np.uint8)
        closed_chroma = cv2.morphologyEx(chroma_mask, cv2.MORPH_CLOSE, kernel)
        closed_comb = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        img_h, img_w = bgr.shape[:2]
        eff_max_dim = max(self.max_diameter_px, float(max(img_w, img_h)) * 0.90)
        # Evaluate combined (includes K boundary on teal walls) first, then chroma-only fallback
        candidate_entries: List[Tuple[Tuple[int, int, int, int], Any, bool]] = []
        for mask_img, is_combined in ((closed_comb, True), (closed_chroma, False)):
            contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                max_dim = max(w, h)
                min_dim = min(w, h)
                if max_dim < self.min_diameter_px or max_dim > eff_max_dim or min_dim < 5:
                    continue
                area = cv2.contourArea(cnt)
                if area < 24.0:
                    continue
                fill = area / float(max(1, w * h))
                if fill < 0.42:
                    continue
                # Combined contour must contain at least some chromatic energy unless pure-K test
                roi_chroma = chroma_mask[y : y + h, x : x + w]
                chroma_frac = float(np.mean(roi_chroma > 0))
                if is_combined and chroma_frac < 0.05:
                    continue
                candidate_entries.append(((int(x), int(y), int(w), int(h)), cnt, is_combined))

        accepted: List[CognitiveCandidateResult] = []
        rejected: List[CognitiveCandidateResult] = []
        seen_accepted: List[Tuple[int, int, int, int]] = []
        seen_rejected: List[Tuple[int, int, int, int]] = []

        for bbox, cnt, _is_comb in candidate_entries:
            if any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_accepted):
                continue

            bx, by, bw, bh = bbox
            touches_h_edge = (bx <= 0) or ((bx + bw) >= img_w)
            touches_v_edge = (by <= 0) or ((by + bh) >= img_h)
            touches_border = touches_h_edge or touches_v_edge
            min_dim = min(bw, bh)
            clipped_partial = (
                (touches_border and min_dim < 12)
                or (touches_h_edge and bw < 0.85 * bh)
                or (touches_v_edge and bh < 0.85 * bw)
            )
            if min_dim < self.min_minor_axis_px or clipped_partial:
                reason = (
                    f"clipped_border_partial({bw}x{bh})"
                    if clipped_partial
                    else f"insufficient_minor_width({bw}x{bh})"
                )
                if not any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_rejected):
                    seen_rejected.append(bbox)
                    rejected.append(
                        CognitiveCandidateResult(
                            accepted=False,
                            report_code="",
                            ring_sequence="",
                            ring_sum=None,
                            confidence=0.0,
                            camera_name=frame.camera_name,
                            bbox_xywh=bbox,
                            center_xy=(bx + (bw - 1) * 0.5, by + (bh - 1) * 0.5),
                            apparent_height_px=max(bw, bh),
                            pixel_area=bw * bh,
                            timestamp_s=frame.timestamp_s,
                            ellipse_aspect=min_dim / float(max(1, max(bw, bh))),
                            perspective_corrected=False,
                            ring_confidences=(),
                            rejection_reason=reason,
                        )
                    )
                continue

            patch, center_xy, aspect, did_warp = self._extract_rectified_patch(bgr, cnt, bbox)
            if patch is None:
                if not any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_rejected):
                    seen_rejected.append(bbox)
                    rejected.append(
                        CognitiveCandidateResult(
                            accepted=False,
                            report_code="",
                            ring_sequence="",
                            ring_sum=None,
                            confidence=0.0,
                            camera_name=frame.camera_name,
                            bbox_xywh=bbox,
                            center_xy=center_xy,
                            apparent_height_px=max(bbox[2], bbox[3]),
                            pixel_area=bbox[2] * bbox[3],
                            timestamp_s=frame.timestamp_s,
                            ellipse_aspect=aspect,
                            perspective_corrected=False,
                            ring_confidences=(),
                            rejection_reason=f"bad_ellipse_aspect({aspect:.2f})",
                        )
                    )
                continue

            res = self._classify_rectified_patch(
                patch_bgr=patch,
                camera_name=frame.camera_name,
                bbox=bbox,
                center_xy=center_xy,
                ellipse_aspect=aspect,
                did_warp=did_warp,
                timestamp_s=frame.timestamp_s,
            )
            # Check for finite outer Black ('K') ring collar surrounding an inner chromatic 4-ring core
            if (not res.ring_sequence.startswith("K")) and self._has_outer_black_collar(
                bgr, center_xy[0], center_xy[1], bbox[2] * 0.5, bbox[3] * 0.5
            ):
                patch_k, c_k, asp_k, warp_k = self._extract_rectified_patch(
                    bgr, cnt, bbox, expand_outer_k=True
                )
                if patch_k is not None:
                    bx, by, bw, bh = bbox
                    pad_x = max(1, int(round(bw * 0.125)))
                    pad_y = max(1, int(round(bh * 0.125)))
                    img_h, img_w = bgr.shape[:2]
                    x0 = max(0, bx - pad_x)
                    y0 = max(0, by - pad_y)
                    exp_bbox = (
                        x0,
                        y0,
                        min(img_w - x0, bw + 2 * pad_x),
                        min(img_h - y0, bh + 2 * pad_y),
                    )
                    res_k = self._classify_rectified_patch(
                        patch_bgr=patch_k,
                        camera_name=frame.camera_name,
                        bbox=exp_bbox,
                        center_xy=c_k,
                        ellipse_aspect=asp_k,
                        did_warp=warp_k,
                        timestamp_s=frame.timestamp_s,
                    )
                    if res_k.ring_sequence.startswith("K") and (
                        res_k.accepted or res_k.ring_sum is not None
                    ):
                        res = res_k
                        bbox = exp_bbox
            if res.accepted:
                seen_accepted.append(bbox)
                accepted.append(res)
            elif not any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_rejected):
                seen_rejected.append(bbox)
                rejected.append(res)

        return accepted, rejected


# ==========================================================================
# Module: rescue_bot/sensors.py
# ==========================================================================
def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to the canonical [-pi, pi] interval."""
    return math.atan2(math.sin(angle), math.cos(angle))


def rgb_to_hsv_deg(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Convert 8-bit RGB channels to (hue_deg [0, 360), sat [0, 1], val [0, 1])."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin

    if delta < 1e-9:
        hue = 0.0
    elif cmax == rf:
        hue = 60.0 * (((gf - bf) / delta) % 6.0)
    elif cmax == gf:
        hue = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        hue = 60.0 * (((rf - gf) / delta) + 4.0)

    sat = 0.0 if cmax < 1e-9 else delta / cmax
    return hue, sat, cmax


@dataclass(frozen=True)
class GpsReading:
    """Global position reading in Webots NUE world meters (x right, y up, z back)."""

    x: float
    y: float
    z: float
    valid: bool = True


@dataclass(frozen=True)
class OrientationReading:
    """Robot orientation reading with yaw in radians (+CCW left around +Y)."""

    roll: float
    pitch: float
    yaw: float
    source: str

    @property
    def yaw_deg(self) -> float:
        """Return yaw angle in degrees."""
        return math.degrees(self.yaw)


@dataclass(frozen=True)
class ColourReading:
    """Downward ground colour sensor reading."""

    r: int
    g: int
    b: int
    hue_deg: float
    saturation: float
    value: float


@dataclass(frozen=True)
class CameraFrame:
    """Captured camera image frame (BGR when NumPy is available)."""

    name: str
    width: int
    height: int
    raw_bgra: bytes
    bgr: Optional[object] = None


@dataclass(frozen=True)
class CardinalDistances:
    """Nearest obstacle distances in meters along robot cardinal directions."""

    front: Optional[float]
    left: Optional[float]
    back: Optional[float]
    right: Optional[float]
    source: str


@dataclass(frozen=True)
class IrFrontAssessment:
    """Geometry-aware classification of forward vs side-wall diagonal IR readings."""

    blocked: bool
    reason: str
    effective_front_m: Optional[float]
    f_raw_m: Optional[float]
    fl_diag_m: Optional[float]
    fr_diag_m: Optional[float]
    l_raw_m: Optional[float]
    r_raw_m: Optional[float]
    caution_side: str
    centering_bias_rad: float
    speed_cap_rad_s: Optional[float]
    ir_snapshot_str: str


@dataclass
class LidarScan:
    """Single horizontal LiDAR range scan with angle-indexed sector queries."""

    ranges: List[float]
    fov_rad: float
    min_range_m: float
    max_range_m: float
    layer_used: int
    center_is_front: bool = True

    def ray_angle_rad(self, index: int) -> float:
        """Compute ray angle relative to robot forward (-Z), +CCW left in radians."""
        n = len(self.ranges)
        if n <= 1:
            return 0.0
        rel = (self.fov_rad / 2.0) - (index / (n - 1)) * self.fov_rad
        if not self.center_is_front:
            rel = wrap_angle_rad(rel + math.pi)
        return rel

    def get_sector_min(
        self,
        center_deg: float,
        half_width_deg: float = 15.0,
        min_valid_m: Optional[float] = None,
    ) -> Optional[float]:
        """Return minimum finite valid range within [center - half_width, center + half_width].

        NaN/negative/invalid readings are ignored rather than treated as open clearance.
        Clustered (<min_range_m) positive hits (>=3 rays) report `min_range_m` as near-contact.
        """
        if not self.ranges:
            return None
        center_rad = math.radians(center_deg)
        half_rad = math.radians(max(0.0, half_width_deg))
        eff_min = self.min_range_m if min_valid_m is None else max(self.min_range_m, float(min_valid_m))
        best: Optional[float] = None
        sub_min_hits = 0
        for idx, dist in enumerate(self.ranges):
            ang = self.ray_angle_rad(idx)
            if abs(wrap_angle_rad(ang - center_rad)) > half_rad:
                continue
            if not math.isfinite(dist) or dist <= 0.0:
                continue
            if dist < eff_min:
                sub_min_hits += 1
                continue
            clamped = min(dist, self.max_range_m)
            if best is None or clamped < best:
                best = clamped
        if best is None and sub_min_hits >= 3:
            return eff_min
        return best

    def get_corridor_clearance(
        self,
        center_deg: float = 0.0,
        half_width_m: float = 0.040,
        max_angle_deg: float = 60.0,
    ) -> Optional[float]:
        """Return nearest obstacle range inside the swept corridor `|dist*sin(rel)| <= half_width_m`."""
        if not self.ranges:
            return None
        center_rad = math.radians(center_deg)
        max_ang_rad = math.radians(max_angle_deg)
        best_fwd: Optional[float] = None
        best_range: Optional[float] = None
        sub_min_hits = 0
        for idx, dist in enumerate(self.ranges):
            if not math.isfinite(dist) or dist <= 0.0:
                continue
            rel = wrap_angle_rad(self.ray_angle_rad(idx) - center_rad)
            if abs(rel) > max_ang_rad:
                continue
            if dist < self.min_range_m:
                sub_min_hits += 1
                continue
            clamped = min(dist, self.max_range_m)
            fwd = clamped * math.cos(rel)
            if fwd <= 0.0:
                continue
            lat = abs(clamped * math.sin(rel))
            if lat <= half_width_m:
                if best_fwd is None or fwd < best_fwd:
                    best_fwd = fwd
                    best_range = clamped
        if best_range is not None:
            return best_range
        if sub_min_hits >= 3:
            return self.min_range_m
        return self.get_sector_min(center_deg, 10.0)

    def invalid_ray_count(self) -> int:
        """Return number of NaN / non-positive invalid rays in the scan."""
        return sum(1 for d in self.ranges if (not math.isfinite(d) or d <= 0.0))


class SensorSuite:
    """High-level sensor acquisition with graceful missing-sensor handling."""

    def __init__(self, hal: RobotHAL) -> None:
        self.hal = hal
        self._gyro_yaw: float = 0.0
        self._gyro_last_time: Optional[float] = None
        self._enc_yaw: float = 0.0
        self._enc_last: Optional[Tuple[float, float]] = None
        self._enc_last_time: Optional[float] = None
        if hasattr(self.hal, "register_step_hook"):
            self.hal.register_step_hook(self.step_integrators)

    def reset_heading_integrators(self, yaw_rad: float = 0.0) -> None:
        """Reset integrated yaw estimates (used only when InertialUnit is absent)."""
        wrapped = wrap_angle_rad(yaw_rad)
        now = self.hal.get_time()
        self._gyro_yaw = wrapped
        self._gyro_last_time = now
        self._enc_yaw = wrapped
        self._enc_last = self.read_encoders()
        self._enc_last_time = now

    def set_heading_estimate(self, yaw_rad: float) -> None:
        """Shift integrated yaw estimates (e.g. after GPS course correction or LoP reset)."""
        wrapped = wrap_angle_rad(yaw_rad)
        now = self.hal.get_time()
        self._gyro_yaw = wrapped
        if self._gyro_last_time is None:
            self._gyro_last_time = now
        self._enc_yaw = wrapped
        if self._enc_last is None:
            self._enc_last = self.read_encoders()
            self._enc_last_time = now

    def step_integrators(self) -> None:
        """Update gyro and encoder yaw integrators at most once per simulation timestamp."""
        now = self.hal.get_time()
        if self.hal.gyro is not None:
            try:
                g = self.hal.gyro.getValues()
                vy = float(g[1])
                if math.isfinite(vy):
                    if self._gyro_last_time is None:
                        self._gyro_last_time = now
                    elif now > self._gyro_last_time:
                        dt = now - self._gyro_last_time
                        self._gyro_yaw = wrap_angle_rad(self._gyro_yaw + vy * dt)
                        self._gyro_last_time = now
            except Exception as exc:
                self.hal.logger.warn(f"Gyro read error: {exc}")

        if self.hal.capabilities.has_encoders:
            encoders = self.read_encoders()
            if encoders is not None:
                if self._enc_last is None or self._enc_last_time is None:
                    self._enc_last = encoders
                    self._enc_last_time = now
                elif now > self._enc_last_time:
                    dl = (encoders[0] - self._enc_last[0]) * self.hal.params.wheel_radius_m
                    dr = (encoders[1] - self._enc_last[1]) * self.hal.params.wheel_radius_m
                    dyaw = (dr - dl) / self.hal.params.axle_track_m
                    self._enc_yaw = wrap_angle_rad(self._enc_yaw + dyaw)
                    self._enc_last = encoders
                    self._enc_last_time = now

    def read_encoders(self) -> Optional[Tuple[float, float]]:
        """Return (left_rad, right_rad) wheel encoder angles, or None if unavailable."""
        left_enc = self.hal.left_encoder
        right_enc = self.hal.right_encoder
        if left_enc is None or right_enc is None:
            return None
        try:
            left = float(left_enc.getValue())
            right = float(right_enc.getValue())
            if not (math.isfinite(left) and math.isfinite(right)):
                return None
            return left, right
        except Exception as exc:
            self.hal.logger.warn(f"Encoder read error: {exc}")
            return None

    def read_gps(self) -> Optional[GpsReading]:
        """Return GPS position in world meters, or None if unavailable/uninitialized."""
        if self.hal.gps is None:
            return None
        try:
            vals = self.hal.gps.getValues()
            x, y, z = float(vals[0]), float(vals[1]), float(vals[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                return None
            return GpsReading(x=x, y=y, z=z, valid=True)
        except Exception as exc:
            self.hal.logger.warn(f"GPS read error: {exc}")
            return None

    def read_orientation(self) -> Optional[OrientationReading]:
        """Read orientation via InertialUnit (primary), Gyro (fallback 1), or encoders."""
        if self.hal.imu is not None:
            try:
                rpy = self.hal.imu.getRollPitchYaw()
                r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
                if math.isfinite(r) and math.isfinite(p) and math.isfinite(y):
                    return OrientationReading(
                        roll=wrap_angle_rad(r),
                        pitch=wrap_angle_rad(p),
                        yaw=wrap_angle_rad(y),
                        source="inertial_unit",
                    )
            except Exception as exc:
                self.hal.logger.warn(f"InertialUnit read error: {exc}")

        self.step_integrators()

        if self.hal.gyro is not None and self._gyro_last_time is not None:
            return OrientationReading(
                roll=0.0,
                pitch=0.0,
                yaw=self._gyro_yaw,
                source="gyro",
            )

        if self.hal.capabilities.has_encoders and self._enc_last is not None:
            return OrientationReading(roll=0.0, pitch=0.0, yaw=self._enc_yaw, source="encoders")

        return None

    def read_accelerometer(self) -> Optional[Tuple[float, float, float]]:
        """Read 3-axis acceleration in m/s^2 if Accelerometer is available."""
        if self.hal.accelerometer is None:
            return None
        try:
            vals = self.hal.accelerometer.getValues()
            ax, ay, az = float(vals[0]), float(vals[1]), float(vals[2])
            if all(math.isfinite(v) for v in (ax, ay, az)):
                return ax, ay, az
            return None
        except Exception as exc:
            self.hal.logger.warn(f"Accelerometer read error: {exc}")
            return None

    def read_lidar(self, layer: Optional[int] = None) -> Optional[LidarScan]:
        """Read a single horizontal LiDAR layer scan, returning None if unavailable."""
        lidar = self.hal.lidar
        if lidar is None:
            return None
        try:
            num_layers = int(lidar.getNumberOfLayers())
            if num_layers <= 0:
                return None
            # For 4-layer Lidar at y=0.046 m, layer 2 (-0.033 rad) reliably hits 0.06 m walls
            chosen_layer = (num_layers // 2) if layer is None else max(0, min(num_layers - 1, layer))
            raw = lidar.getLayerRangeImage(chosen_layer)
            if raw is None:
                return None
            max_r = float(lidar.getMaxRange())
            min_r = float(lidar.getMinRange())
            fov = float(lidar.getFov())
            ranges: List[float] = []
            for v in raw:
                fv = float(v)
                if math.isnan(fv) or (math.isinf(fv) and fv < 0.0) or fv <= 0.0:
                    ranges.append(float("nan"))
                elif math.isinf(fv) or fv > max_r:
                    ranges.append(max_r)
                else:
                    ranges.append(fv)
            return LidarScan(
                ranges=ranges,
                fov_rad=fov,
                min_range_m=min_r,
                max_range_m=max_r,
                layer_used=chosen_layer,
                center_is_front=self.hal.params.lidar_center_is_front,
            )
        except Exception as exc:
            self.hal.logger.warn(f"LiDAR read error: {exc}")
            return None

    def read_lidar_sector(
        self,
        center_rad: float = 0.0,
        half_width_rad: float = math.radians(8.0),
        min_valid_m: float = 0.015,
    ) -> Optional[float]:
        """Query minimum valid LiDAR range within [center_rad - half_width_rad, center_rad + half_width_rad]."""
        scan = self.read_lidar()
        if scan is None:
            return None
        return scan.get_sector_min(
            center_deg=math.degrees(center_rad),
            half_width_deg=math.degrees(half_width_rad),
            min_valid_m=min_valid_m,
        )

    def read_distance_sensors(self) -> Dict[str, float]:
        """Read all available IR distance sensors as {name: distance_m}."""
        readings: Dict[str, float] = {}
        for name, ds in self.hal.distance_sensors.items():
            try:
                val = float(ds.getValue())
                if math.isfinite(val):
                    readings[name] = val
            except Exception as exc:
                self.hal.logger.warn(f"DistanceSensor '{name}' read error: {exc}")
        return readings

    @staticmethod
    def clearance_thresholds(source: str) -> Tuple[float, float]:
        """Return (min_start_clearance_m, emergency_stop_m) calibrated for `source`."""
        if source == "lidar":
            return MIN_START_CLEARANCE_LIDAR_M, MIN_SAFE_FRONT_LIDAR_M
        return MIN_START_CLEARANCE_IR_M, MIN_SAFE_FRONT_IR_M

    def get_cardinal_distances(self) -> CardinalDistances:
        """Return front/left/back/right distances from LiDAR or IR sensor fallback."""
        scan = self.read_lidar()
        if scan is not None:
            return CardinalDistances(
                front=scan.get_sector_min(0.0, 15.0),
                left=scan.get_sector_min(90.0, 15.0),
                back=scan.get_sector_min(180.0, 15.0),
                right=scan.get_sector_min(-90.0, 15.0),
                source="lidar",
            )

        ir = self.read_distance_sensors()
        if ir:
            def _pick_min(names: Tuple[str, ...]) -> Optional[float]:
                vals = [ir[n] for n in names if n in ir]
                return min(vals) if vals else None

            # Use pure lateral IRs (ps5=-90.8 deg, ps2=+89.2 deg) so 45-deg diagonals do not report front walls as side walls
            if any(k in ir for k in DEFAULT_IR_ANGLES_DEG):
                return CardinalDistances(
                    front=_pick_min(("ps0", "ps7")),
                    left=_pick_min(("ps5",)) if "ps5" in ir else _pick_min(("ps6",)),
                    back=_pick_min(("ps3", "ps4")),
                    right=_pick_min(("ps2",)) if "ps2" in ir else _pick_min(("ps1",)),
                    source="ir_sensors",
                )
            vals = list(ir.values())
            return CardinalDistances(
                front=vals[0] if vals else None,
                left=None,
                back=None,
                right=None,
                source="ir_custom",
            )

        return CardinalDistances(front=None, left=None, back=None, right=None, source="none")

    def get_front_diagonal_min_ir(self) -> Optional[float]:
        """Return minimum front-diagonal IR distance (`ps1`, `ps6`), if available."""
        ir = self.read_distance_sensors()
        vals = [ir[name] for name in ("ps1", "ps6") if name in ir]
        return min(vals) if vals else None

    @staticmethod
    def format_ir_snapshot(ir: Dict[str, float]) -> str:
        """Format compact sorted IR sensor snapshot (`ps0..ps7`) for diagnostics."""
        if not ir:
            return "IR=[]"
        items = ", ".join(f"{k}={ir[k]:.3f}" for k in sorted(ir))
        return f"IR=[{items}]"

    def assess_ir_front_hazard(self, front_stop_thresh_m: Optional[float] = None) -> IrFrontAssessment:
        """Distinguish genuine forward/corner obstructions from corridor side walls on default e-puck IRs.

        E-puck IR geometry (`E-puck-custom-default-FLU.proto`):
        - `ps0`/`ps7` (`+14.2/-15.8 deg`) at `(+-0.010, -0.037)` span straight corridor ahead.
        - `ps1`/`ps6` (`+44.2/-45.8 deg`) at `(+-0.025, -0.025)` see centered `+-0.055 m` corridor walls
          at ~`0.042-0.043 m` geometric (`0.034-0.036 m` when slightly off-center).
        """
        stop_thresh = MIN_SAFE_FRONT_IR_M if front_stop_thresh_m is None else float(front_stop_thresh_m)
        ir = self.read_distance_sensors()
        snap = self.format_ir_snapshot(ir)
        if not ir or not any(k in ir for k in DEFAULT_IR_ANGLES_DEG):
            vals = list(ir.values())
            f_val = vals[0] if vals else None
            blocked = f_val is not None and f_val <= stop_thresh
            reason = f"obstacle_front({f_val:.3f}m<={stop_thresh:.3f}m,ir_custom)" if blocked and f_val is not None else "clear"
            return IrFrontAssessment(
                blocked=blocked,
                reason=reason,
                effective_front_m=f_val,
                f_raw_m=f_val,
                fl_diag_m=None,
                fr_diag_m=None,
                l_raw_m=None,
                r_raw_m=None,
                caution_side="none",
                centering_bias_rad=0.0,
                speed_cap_rad_s=None,
                ir_snapshot_str=snap,
            )

        front_vals = [ir[k] for k in ("ps0", "ps7") if k in ir]
        f_raw = min(front_vals) if front_vals else None
        fl_diag = ir.get("ps6")
        fr_diag = ir.get("ps1")
        l_raw = ir.get("ps5") if "ps5" in ir else fl_diag
        r_raw = ir.get("ps2") if "ps2" in ir else fr_diag

        diag_candidates = [(side, val) for side, val in (("left", fl_diag), ("right", fr_diag)) if val is not None]
        diag_min_side, diag_min = min(diag_candidates, key=lambda x: x[1]) if diag_candidates else ("none", None)

        # Gentle centering & speed moderation whenever either diagonal sees close wall/corner proximity
        caution_bias = 0.0
        caution_side = "none"
        speed_cap: Optional[float] = None
        if fl_diag is not None and fl_diag <= DIAG_CAUTION_IR_M and (fr_diag is None or fl_diag < fr_diag - 0.004):
            caution_side = "left"
            caution_bias = max(-0.14, min(0.0, 3.0 * (fl_diag - DIAG_CAUTION_IR_M)))
        elif fr_diag is not None and fr_diag <= DIAG_CAUTION_IR_M and (fl_diag is None or fr_diag < fl_diag - 0.004):
            caution_side = "right"
            caution_bias = min(0.14, max(0.0, 3.0 * (DIAG_CAUTION_IR_M - fr_diag)))
        elif fl_diag is not None and fl_diag <= DIAG_CAUTION_IR_M and fr_diag is not None and fr_diag <= DIAG_CAUTION_IR_M:
            caution_side = "both"
        if diag_min is not None and diag_min <= DIAG_CAUTION_IR_M:
            speed_cap = DIAG_CAUTION_SPEED_CAP_RAD_S

        # 1. Direct forward IR block (`ps0` or `ps7` <= stop threshold)
        if f_raw is not None and f_raw <= stop_thresh:
            eff = min(f_raw, diag_min) if (diag_min is not None and diag_min < f_raw) else f_raw
            return IrFrontAssessment(
                blocked=True,
                reason=f"obstacle_front({f_raw:.3f}m<={stop_thresh:.3f}m,ir_sensors)",
                effective_front_m=eff,
                f_raw_m=f_raw,
                fl_diag_m=fl_diag,
                fr_diag_m=fr_diag,
                l_raw_m=l_raw,
                r_raw_m=r_raw,
                caution_side=caution_side,
                centering_bias_rad=caution_bias,
                speed_cap_rad_s=speed_cap,
                ir_snapshot_str=snap,
            )

        # 2. Emergency outer-shoulder proximity where tire contact is imminent regardless of wall angle
        if diag_min is not None and diag_min <= MIN_EMERGENCY_DIAG_IR_M:
            return IrFrontAssessment(
                blocked=True,
                reason=f"obstacle_front_diag_emergency({diag_min_side}={diag_min:.3f}m<={MIN_EMERGENCY_DIAG_IR_M:.3f}m,ir_sensors)",
                effective_front_m=diag_min,
                f_raw_m=f_raw,
                fl_diag_m=fl_diag,
                fr_diag_m=fr_diag,
                l_raw_m=l_raw,
                r_raw_m=r_raw,
                caution_side=caution_side,
                centering_bias_rad=caution_bias,
                speed_cap_rad_s=speed_cap,
                ir_snapshot_str=snap,
            )

        # 3. Corroborated diagonal obstruction checks (<= MIN_SAFE_DIAG_IR_M = 0.048 m)
        if diag_min is not None and diag_min <= MIN_SAFE_DIAG_IR_M:
            # 3A: Front ray (`ps0`/`ps7`) not wide open -> genuine angled/partial corner obstacle intruding forward
            if f_raw is not None and f_raw <= MIN_CORROBORATED_FRONT_IR_M:
                return IrFrontAssessment(
                    blocked=True,
                    reason=(
                        f"obstacle_front_diag({diag_min_side}={diag_min:.3f}m<={MIN_SAFE_DIAG_IR_M:.3f}m,"
                        f"front={f_raw:.3f}m<={MIN_CORROBORATED_FRONT_IR_M:.3f}m)"
                    ),
                    effective_front_m=diag_min,
                    f_raw_m=f_raw,
                    fl_diag_m=fl_diag,
                    fr_diag_m=fr_diag,
                    l_raw_m=l_raw,
                    r_raw_m=r_raw,
                    caution_side=caution_side,
                    centering_bias_rad=caution_bias,
                    speed_cap_rad_s=speed_cap,
                    ir_snapshot_str=snap,
                )

            # 3B: Bilateral pinch narrower than a standard 0.110 m corridor
            if (
                fl_diag is not None
                and fr_diag is not None
                and fl_diag <= MIN_BILATERAL_PINCH_DIAG_IR_M
                and fr_diag <= MIN_BILATERAL_PINCH_DIAG_IR_M
            ):
                return IrFrontAssessment(
                    blocked=True,
                    reason=(
                        f"obstacle_front_diag_pinch(fl={fl_diag:.3f}m,fr={fr_diag:.3f}m"
                        f"<={MIN_BILATERAL_PINCH_DIAG_IR_M:.3f}m)"
                    ),
                    effective_front_m=diag_min,
                    f_raw_m=f_raw,
                    fl_diag_m=fl_diag,
                    fr_diag_m=fr_diag,
                    l_raw_m=l_raw,
                    r_raw_m=r_raw,
                    caution_side=caution_side,
                    centering_bias_rad=caution_bias,
                    speed_cap_rad_s=speed_cap,
                    ir_snapshot_str=snap,
                )

            # 3C: Isolated corner obstacle in open space (diagonal very close while same-side lateral sensor sees no corridor wall)
            same_side_lat = ir.get("ps5") if diag_min_side == "left" else ir.get("ps2")
            if (
                diag_min <= MIN_ISOLATED_CORNER_DIAG_IR_M
                and (same_side_lat is not None and same_side_lat >= MIN_LATERAL_OPEN_FOR_CORNER_M)
            ):
                return IrFrontAssessment(
                    blocked=True,
                    reason=(
                        f"obstacle_front_diag_corner({diag_min_side}={diag_min:.3f}m<={MIN_ISOLATED_CORNER_DIAG_IR_M:.3f}m,"
                        f"lat={same_side_lat:.3f}m)"
                    ),
                    effective_front_m=diag_min,
                    f_raw_m=f_raw,
                    fl_diag_m=fl_diag,
                    fr_diag_m=fr_diag,
                    l_raw_m=l_raw,
                    r_raw_m=r_raw,
                    caution_side=caution_side,
                    centering_bias_rad=caution_bias,
                    speed_cap_rad_s=speed_cap,
                    ir_snapshot_str=snap,
                )

            # Side-wall grazing / corridor entry while ps0/ps7 straight ahead are clear -> NOT a forward block!
            return IrFrontAssessment(
                blocked=False,
                reason=f"side_wall_caution({diag_min_side}={diag_min:.3f}m,front={f_raw if f_raw is not None else -1:.3f}m)",
                effective_front_m=f_raw,
                f_raw_m=f_raw,
                fl_diag_m=fl_diag,
                fr_diag_m=fr_diag,
                l_raw_m=l_raw,
                r_raw_m=r_raw,
                caution_side=caution_side,
                centering_bias_rad=caution_bias,
                speed_cap_rad_s=speed_cap,
                ir_snapshot_str=snap,
            )

        return IrFrontAssessment(
            blocked=False,
            reason="clear",
            effective_front_m=f_raw,
            f_raw_m=f_raw,
            fl_diag_m=fl_diag,
            fr_diag_m=fr_diag,
            l_raw_m=l_raw,
            r_raw_m=r_raw,
            caution_side=caution_side,
            centering_bias_rad=caution_bias,
            speed_cap_rad_s=speed_cap,
            ir_snapshot_str=snap,
        )

    def read_colour(self) -> Optional[ColourReading]:
        """Read downward 1x1 colour sensor as RGB + HSV."""
        cam = self.hal.colour_sensor
        if cam is None:
            return None
        try:
            img = cam.getImage()
            if not img or len(img) < 3:
                return None
            # Webots Camera.getImage() returns BGRA bytes
            b, g, r = int(img[0]), int(img[1]), int(img[2])
            h, s, v = rgb_to_hsv_deg(r, g, b)
            return ColourReading(r=r, g=g, b=b, hue_deg=h, saturation=s, value=v)
        except Exception as exc:
            self.hal.logger.warn(f"Colour sensor read error: {exc}")
            return None

    def read_camera(self, camera_name: str) -> Optional[CameraFrame]:
        """Capture frame from a named vision camera with strict buffer validation."""
        cam = self.hal.cameras.get(camera_name)
        if cam is None:
            return None
        try:
            raw = cam.getImage()
            width = int(cam.getWidth())
            height = int(cam.getHeight())
            _, bgr, err = decode_webots_bgra(raw, width, height, copy_data=False)
            if err is not None:
                return None
            return CameraFrame(
                name=camera_name,
                width=width,
                height=height,
                raw_bgra=raw,
                bgr=bgr,
            )
        except Exception as exc:
            self.hal.logger.warn(f"Camera '{camera_name}' read error: {exc}")
            return None

    def read_all_cameras(self) -> Dict[str, CameraFrame]:
        """Capture frames from every available vision camera."""
        frames: Dict[str, CameraFrame] = {}
        for name in self.hal.capabilities.camera_names:
            frame = self.read_camera(name)
            if frame is not None:
                frames[name] = frame
        return frames


# ==========================================================================
# Module: rescue_bot/perception.py
# ==========================================================================
TargetCategory = Literal["victim", "cognitive_target"]


@dataclass(frozen=True)
class VisualDetection:
    """Single-camera 2D detection candidate populated by unified perception."""

    camera_name: str
    category: TargetCategory
    raw_label: str
    report_code: str
    confidence: float
    bbox_xywh: Tuple[int, int, int, int]
    center_norm_xy: Tuple[float, float]
    pixel_area: int
    apparent_height_px: int
    timestamp_s: float
    bearing_rad: float = 0.0
    robot_bearing_rad: float = 0.0
    temporal_confirmed: bool = False
    observation_count: int = 1
    ring_sequence: Optional[str] = None
    ring_sum: Optional[int] = None
    diagnostics: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class RejectedCandidate:
    """Rejected detection candidate preserved for offline/live perception diagnostics."""

    camera_name: str
    category: TargetCategory
    reason: str
    confidence: float
    bbox_xywh: Tuple[int, int, int, int]
    timestamp_s: float
    raw_label: str = ""
    details: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class TargetHypothesis:
    """Aggregated multi-frame hypothesis ready for localization and reporting checks."""

    category: TargetCategory
    report_code: str
    confidence: float
    observation_count: int
    estimated_world_xz: Tuple[float, float]
    distance_to_robot_m: float
    last_seen_s: float


@dataclass(frozen=True)
class ReportedTargetRecord:
    """Deduplication log entry for targets transmitted (or dry-run evaluated) to MainSupervisor."""

    category: TargetCategory
    report_code: str
    world_xz: Tuple[float, float]
    reported_sim_time_s: float
    packet_sent: bool


@dataclass
class TrackedVisualTarget:
    """Bounded short-term temporal visual track for stability & cross-frame confirmation."""

    track_id: int
    category: TargetCategory
    report_code: str
    confidence_ema: float
    observation_count: int
    first_seen_s: float
    last_seen_s: float
    last_robot_bearing_rad: float
    cameras_seen: List[str] = field(default_factory=list)
    code_votes: Dict[str, int] = field(default_factory=dict)
    code_weighted_votes: Dict[str, float] = field(default_factory=dict)
    confirmed: bool = False
    last_detection: Optional[VisualDetection] = None


@dataclass(frozen=True)
class PerceptionFrameResult:
    """Output of a single perception cycle across all available cameras."""

    timestamp_s: float
    skipped_by_interval: bool
    cameras_processed: List[str]
    detections: List[VisualDetection]
    confirmed_detections: List[VisualDetection]
    rejected_candidates: List[RejectedCandidate]
    active_track_count: int
    process_time_ms: float


class TargetClassifierProtocol(Protocol):
    """Interface for lightweight local victim and cognitive-target visual classifiers."""

    def detect(self, frames: Dict[str, CapturedCameraFrame]) -> List[VisualDetection]:
        """Inspect multi-camera BGR frames and return raw 2D visual detections."""


class ConfidenceEstimatorProtocol(Protocol):
    """Interface for scoring detection stability, sharpness, and geometric validity."""

    def score(self, detection: VisualDetection, frame: CapturedCameraFrame) -> float:
        """Return normalized confidence in [0.0, 1.0]."""


class TargetLocalizerProtocol(Protocol):
    """Interface for projecting camera detections into world (x, z) meter coordinates."""

    def estimate_world_xz(
        self,
        detection: VisualDetection,
        camera_meta: CameraMetadata,
        robot_x_m: float,
        robot_z_m: float,
        robot_yaw_rad: float,
    ) -> Optional[Tuple[float, float]]:
        """Estimate target (x, z) world coordinates from robot pose and camera bearing."""


class TargetReporterProtocol(Protocol):
    """Interface for deduplicating and emitting compliant 9-byte Erebus target packets."""

    def should_report(
        self,
        hypothesis: TargetHypothesis,
        robot_x_m: float,
        robot_z_m: float,
        stationary_s: float,
    ) -> bool:
        """Check 0.09 m range, >= 1.0 s stationary dwell, and duplicate-report rules."""

    def submit(self, hypothesis: TargetHypothesis, comms: Any) -> Optional[ReportedTargetRecord]:
        """Pack and transmit the official report packet through SupervisorComms."""


class PerceptionPipelineStub:
    """Phase 5A/5B facade supporting pluggable classifier/localizer/reporter components."""

    def __init__(
        self,
        classifier: Optional[TargetClassifierProtocol] = None,
        confidence_estimator: Optional[ConfidenceEstimatorProtocol] = None,
        localizer: Optional[TargetLocalizerProtocol] = None,
        reporter: Optional[TargetReporterProtocol] = None,
    ) -> None:
        self.classifier = classifier
        self.confidence_estimator = confidence_estimator
        self.localizer = localizer
        self.reporter = reporter
        self.reported_records: List[ReportedTargetRecord] = []

    @property
    def is_recognition_enabled(self) -> bool:
        """True only when classifier components are attached."""
        return self.classifier is not None


def _wrap_rad(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def pixel_x_to_camera_bearing_rad(cx_px: float, width_px: int, fov_rad: float) -> float:
    """Pinhole horizontal bearing in camera frame (positive = left / CCW)."""
    if width_px <= 1 or fov_rad <= 1e-4:
        return 0.0
    half_w = width_px * 0.5
    fx = half_w / max(1e-6, math.tan(fov_rad * 0.5))
    optical_cx = (width_px - 1) * 0.5
    return math.atan2(optical_cx - cx_px, fx)


def _detection_vote_weight(det: VisualDetection) -> float:
    """Compute quality-weighted vote favoring confident, well-resolved, non-oblique views."""
    size_factor = min(1.5, max(0.35, det.apparent_height_px / 14.0))
    asp = float((det.diagnostics or {}).get("ellipse_aspect", 1.0))
    aspect_factor = 0.50 if asp < 0.60 else 1.0
    return max(0.05, det.confidence * size_factor * aspect_factor)


class UnifiedPerceptionPipeline:
    """Multi-camera victim + cognitive-target recognition with temporal tracking and suppression."""

    def __init__(
        self,
        victim_recognizer: Optional[VictimRecognizer] = None,
        cognitive_recognizer: Optional[CognitiveRecognizer] = None,
        process_interval_s: float = PERCEPTION_DEFAULT_PROCESS_INTERVAL_S,
        temporal_confirm_count: int = PERCEPTION_TEMPORAL_CONFIRM_COUNT,
        stale_track_s: float = PERCEPTION_STALE_TRACK_S,
        max_tracks: int = PERCEPTION_MAX_TRACKS,
        assoc_bearing_tol_rad: float = PERCEPTION_ASSOC_BEARING_TOL_RAD,
    ) -> None:
        self.victim_recognizer = victim_recognizer or VictimRecognizer()
        self.cognitive_recognizer = cognitive_recognizer or CognitiveRecognizer()
        self.process_interval_s = max(0.0, float(process_interval_s))
        self.temporal_confirm_count = max(1, int(temporal_confirm_count))
        self.stale_track_s = max(0.2, float(stale_track_s))
        self.max_tracks = max(4, int(max_tracks))
        self.assoc_bearing_tol_rad = max(0.05, float(assoc_bearing_tol_rad))

        self._tracks: List[TrackedVisualTarget] = []
        self._next_track_id: int = 1
        self._last_process_t: float = -1e9
        self._last_robot_yaw_rad: Optional[float] = None

    def reset_tracks(self) -> None:
        """Clear temporal track history cleanly."""
        self._tracks.clear()
        self._last_process_t = -1e9

    def _expire_stale_tracks(self, now_s: float) -> None:
        self._tracks = [
            tr for tr in self._tracks if (now_s - tr.last_seen_s) <= self.stale_track_s
        ]

    def _suppress_frame_duplicates(
        self,
        raw_dets: List[VisualDetection],
    ) -> List[VisualDetection]:
        """Suppress overlapping detections across categories or multiple cameras in one cycle."""
        ordered = sorted(raw_dets, key=lambda d: d.confidence, reverse=True)
        kept: List[VisualDetection] = []
        for det in ordered:
            duplicate = False
            for prev in kept:
                same_cam = det.camera_name == prev.camera_name
                if same_cam:
                    ax, ay, aw, ah = det.bbox_xywh
                    bx, by, bw, bh = prev.bbox_xywh
                    x1 = max(ax, bx)
                    y1 = max(ay, by)
                    x2 = min(ax + aw, bx + bw)
                    y2 = min(ay + ah, by + bh)
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    union = max(1, aw * ah + bw * bh - inter)
                    if (inter / float(union)) > 0.35:
                        duplicate = True
                        break
                elif (
                    det.category == prev.category
                    and det.report_code == prev.report_code
                    and abs(_wrap_rad(det.robot_bearing_rad - prev.robot_bearing_rad)) <= self.assoc_bearing_tol_rad
                ):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(det)
        return kept

    def _associate_and_update_tracks(
        self,
        detections: List[VisualDetection],
        now_s: float,
        robot_yaw_delta_rad: float,
    ) -> List[VisualDetection]:
        """Update bounded temporal tracks and annotate detections with confirmation status."""
        if abs(robot_yaw_delta_rad) > 1e-6:
            # Shift expected robot-relative track bearing inversely with robot rotation
            for tr in self._tracks:
                tr.last_robot_bearing_rad = _wrap_rad(tr.last_robot_bearing_rad - robot_yaw_delta_rad)

        self._expire_stale_tracks(now_s)
        updated: List[VisualDetection] = []

        for det in detections:
            best_track: Optional[TrackedVisualTarget] = None
            best_ang = self.assoc_bearing_tol_rad
            for tr in self._tracks:
                if tr.category != det.category:
                    continue
                ang = abs(_wrap_rad(det.robot_bearing_rad - tr.last_robot_bearing_rad))
                if ang <= best_ang:
                    # Also require same code or low prior vote disagreement
                    if tr.report_code == det.report_code or tr.observation_count <= 2:
                        best_ang = ang
                        best_track = tr

            if best_track is None:
                vw = _detection_vote_weight(det)
                tr = TrackedVisualTarget(
                    track_id=self._next_track_id,
                    category=det.category,
                    report_code=det.report_code,
                    confidence_ema=det.confidence,
                    observation_count=1,
                    first_seen_s=now_s,
                    last_seen_s=now_s,
                    last_robot_bearing_rad=det.robot_bearing_rad,
                    cameras_seen=[det.camera_name],
                    code_votes={det.report_code: 1},
                    code_weighted_votes={det.report_code: vw},
                    confirmed=(1 >= self.temporal_confirm_count),
                )
                self._next_track_id += 1
                if len(self._tracks) >= self.max_tracks:
                    self._tracks.sort(key=lambda t: t.last_seen_s)
                    self._tracks.pop(0)
                self._tracks.append(tr)
            else:
                tr = best_track
                vw = _detection_vote_weight(det)
                tr.observation_count += 1
                tr.last_seen_s = now_s
                tr.last_robot_bearing_rad = det.robot_bearing_rad
                if det.camera_name not in tr.cameras_seen:
                    tr.cameras_seen.append(det.camera_name)
                tr.code_votes[det.report_code] = tr.code_votes.get(det.report_code, 0) + 1
                tr.code_weighted_votes[det.report_code] = (
                    tr.code_weighted_votes.get(det.report_code, 0.0) + vw
                )
                # Pick dominant confidence-and-quality weighted class vote
                top_code, top_w = max(tr.code_weighted_votes.items(), key=lambda kv: kv[1])
                total_w = sum(tr.code_weighted_votes.values())
                top_votes = tr.code_votes.get(top_code, 0)
                tr.report_code = top_code
                tr.confidence_ema = 0.55 * tr.confidence_ema + 0.45 * det.confidence
                stability = top_w / max(1e-6, total_w)
                tr.confirmed = (
                    top_votes >= self.temporal_confirm_count
                    and stability >= 0.62
                )

            det_out = VisualDetection(
                camera_name=det.camera_name,
                category=det.category,
                raw_label=det.raw_label,
                report_code=tr.report_code if tr.confirmed else det.report_code,
                confidence=float(0.5 * det.confidence + 0.5 * tr.confidence_ema),
                bbox_xywh=det.bbox_xywh,
                center_norm_xy=det.center_norm_xy,
                pixel_area=det.pixel_area,
                apparent_height_px=det.apparent_height_px,
                timestamp_s=det.timestamp_s,
                bearing_rad=det.bearing_rad,
                robot_bearing_rad=det.robot_bearing_rad,
                temporal_confirmed=tr.confirmed,
                observation_count=tr.observation_count,
                ring_sequence=det.ring_sequence,
                ring_sum=det.ring_sum,
                diagnostics={
                    **(det.diagnostics or {}),
                    "track_id": tr.track_id,
                    "cameras_seen": list(tr.cameras_seen),
                    "code_votes": dict(tr.code_votes),
                },
            )
            tr.last_detection = det_out
            updated.append(det_out)

        return updated

    def process_frames(
        self,
        frames: Dict[str, CapturedCameraFrame],
        timestamp_s: Optional[float] = None,
        robot_yaw_rad: Optional[float] = None,
        force: bool = False,
    ) -> PerceptionFrameResult:
        """Process all valid camera frames into tracked visual detections and rejected candidates."""
        t0 = time.perf_counter()
        valid_frames = {
            name: f for name, f in sorted(frames.items())
            if f is not None and f.valid and f.bgr is not None
        }
        if timestamp_s is not None:
            now_s = float(timestamp_s)
        elif valid_frames:
            now_s = max(float(f.timestamp_s) for f in valid_frames.values())
        else:
            now_s = max(0.0, self._last_process_t)

        if not force and self.process_interval_s > 0.0 and (now_s - self._last_process_t) < self.process_interval_s:
            return PerceptionFrameResult(
                timestamp_s=now_s,
                skipped_by_interval=True,
                cameras_processed=[],
                detections=[],
                confirmed_detections=[],
                rejected_candidates=[],
                active_track_count=len(self._tracks),
                process_time_ms=0.0,
            )

        self._last_process_t = now_s
        yaw_delta = 0.0
        if robot_yaw_rad is not None:
            if self._last_robot_yaw_rad is not None:
                yaw_delta = _wrap_rad(float(robot_yaw_rad) - self._last_robot_yaw_rad)
            self._last_robot_yaw_rad = float(robot_yaw_rad)

        raw_dets: List[VisualDetection] = []
        rejected: List[RejectedCandidate] = []
        processed_names: List[str] = []

        for cam_name, frame in valid_frames.items():
            processed_names.append(cam_name)
            w = max(1, frame.width)
            h = max(1, frame.height)

            v_acc, v_rej = self.victim_recognizer.detect_frame(frame)
            for res in v_acc:
                bearing = pixel_x_to_camera_bearing_rad(res.center_xy[0], w, frame.fov_rad)
                rob_bearing = _wrap_rad(frame.yaw_offset_rad + bearing)
                nx = (res.center_xy[0] - (w - 1) * 0.5) / max(1.0, w * 0.5)
                ny = (res.center_xy[1] - (h - 1) * 0.5) / max(1.0, h * 0.5)
                raw_dets.append(
                    VisualDetection(
                        camera_name=cam_name,
                        category="victim",
                        raw_label=res.report_code,
                        report_code=res.report_code,
                        confidence=res.confidence,
                        bbox_xywh=res.bbox_xywh,
                        center_norm_xy=(nx, ny),
                        pixel_area=res.pixel_area,
                        apparent_height_px=res.apparent_height_px,
                        timestamp_s=frame.timestamp_s,
                        bearing_rad=bearing,
                        robot_bearing_rad=rob_bearing,
                        diagnostics={
                            "template_family": res.template_family,
                            "best_score": round(res.best_score, 4),
                            "second_best_score": round(res.second_best_score, 4),
                            "card_contrast": round(res.card_contrast, 1),
                            "perspective_corrected": res.perspective_corrected,
                            "fov_rad": frame.fov_rad,
                        },
                    )
                )
            for rej in v_rej:
                rejected.append(
                    RejectedCandidate(
                        camera_name=cam_name,
                        category="victim",
                        reason=rej.rejection_reason or "rejected",
                        confidence=rej.confidence,
                        bbox_xywh=rej.bbox_xywh,
                        timestamp_s=frame.timestamp_s,
                        raw_label=rej.report_code,
                        details={"best_score": round(rej.best_score, 4), "contrast": round(rej.card_contrast, 1)},
                    )
                )

            c_acc, c_rej = self.cognitive_recognizer.detect_frame(frame)
            for res in c_acc:
                bearing = pixel_x_to_camera_bearing_rad(res.center_xy[0], w, frame.fov_rad)
                rob_bearing = _wrap_rad(frame.yaw_offset_rad + bearing)
                nx = (res.center_xy[0] - (w - 1) * 0.5) / max(1.0, w * 0.5)
                ny = (res.center_xy[1] - (h - 1) * 0.5) / max(1.0, h * 0.5)
                raw_dets.append(
                    VisualDetection(
                        camera_name=cam_name,
                        category="cognitive_target",
                        raw_label=res.ring_sequence,
                        report_code=res.report_code,
                        confidence=res.confidence,
                        bbox_xywh=res.bbox_xywh,
                        center_norm_xy=(nx, ny),
                        pixel_area=res.pixel_area,
                        apparent_height_px=res.apparent_height_px,
                        timestamp_s=frame.timestamp_s,
                        bearing_rad=bearing,
                        robot_bearing_rad=rob_bearing,
                        ring_sequence=res.ring_sequence,
                        ring_sum=res.ring_sum,
                        diagnostics={
                            "ellipse_aspect": round(res.ellipse_aspect, 3),
                            "perspective_corrected": res.perspective_corrected,
                            "ring_confidences": res.ring_confidences,
                            "fov_rad": frame.fov_rad,
                        },
                    )
                )
            for rej in c_rej:
                rejected.append(
                    RejectedCandidate(
                        camera_name=cam_name,
                        category="cognitive_target",
                        reason=rej.rejection_reason or "rejected",
                        confidence=rej.confidence,
                        bbox_xywh=rej.bbox_xywh,
                        timestamp_s=frame.timestamp_s,
                        raw_label=rej.ring_sequence,
                        details={"ring_sum": rej.ring_sum, "ellipse_aspect": round(rej.ellipse_aspect, 3)},
                    )
                )

        deduped = self._suppress_frame_duplicates(raw_dets)
        tracked = self._associate_and_update_tracks(deduped, now_s=now_s, robot_yaw_delta_rad=yaw_delta)
        confirmed = [d for d in tracked if d.temporal_confirmed]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PerceptionFrameResult(
            timestamp_s=now_s,
            skipped_by_interval=False,
            cameras_processed=processed_names,
            detections=tracked,
            confirmed_detections=confirmed,
            rejected_candidates=rejected,
            active_track_count=len(self._tracks),
            process_time_ms=elapsed_ms,
        )


# ==========================================================================
# Module: rescue_bot/localization.py
# ==========================================================================
@dataclass(frozen=True)
class PoseEstimate:
    """Fused 2D+Y world pose in Webots NUE coordinates (yaw=0 -> -Z, +CCW left)."""

    x: float
    y: float
    z: float
    yaw_rad: float
    start_x: float
    start_y: float
    start_z: float
    start_yaw_rad: float
    distance_from_start_m: float
    odometry_total_m: float
    heading_source: str
    teleport_detected: bool
    yaw_drift_corrected: bool
    timestamp_s: float
    raw_gps_y: float = 0.0
    ground_y: float = 0.0
    vertical_drop_m: float = 0.0
    drop_confirm_steps: int = 0

    @property
    def yaw_deg(self) -> float:
        """Return fused yaw estimate in degrees."""
        return math.degrees(self.yaw_rad)


class RobotLocalizer:
    """Complementary GPS + encoder + orientation localizer with jump and drift handling."""

    def __init__(self, hal: RobotHAL, sensors: SensorSuite, attach_step_hook: bool = True) -> None:
        self.hal = hal
        self.sensors = sensors

        self._initialized: bool = False
        self._x: float = 0.0
        self._y: float = 0.0
        self._z: float = 0.0
        self._yaw: float = 0.0

        self._start_x: float = 0.0
        self._start_y: float = 0.0
        self._start_z: float = 0.0
        self._start_yaw: float = 0.0

        self._odometry_total_m: float = 0.0
        self._heading_source: str = "uninitialized"
        self._last_enc: Optional[Tuple[float, float]] = None
        self._last_sensor_yaw: Optional[float] = None
        self._last_update_t: float = -1.0

        self._pending_jump_gps: Optional[Tuple[float, float, float]] = None
        self._straight_anchor_gps: Optional[Tuple[float, float]] = None
        self._teleport_count: int = 0
        self._drift_corrections: int = 0
        self._heading_disagreement_count: int = 0
        self._last_heading_disagreement_deg: float = 0.0
        self._prev_orient_source: str = ""
        self._imu_enc_prev: Optional[Tuple[float, float]] = None
        self._imu_prev_yaw: Optional[float] = None
        self._gps_course_active: bool = False
        self._last_teleport_flag: bool = False
        self._last_drift_flag: bool = False
        self._world_yaw_calibrated: bool = False

        # GPS-only noise-smoothed position & slip decoupling
        self._gps_filt_x: float = 0.0
        self._gps_filt_z: float = 0.0
        self._gps_filt_initialized: bool = False
        self._slip_enc_accum_m: float = 0.0
        self._slip_gps_anchor_xz: Optional[Tuple[float, float]] = None
        self._last_slip_suspected: bool = False

        # Calibrated vertical floor reference & temporal trap-drop confirmation
        self._raw_gps_y: float = 0.0
        self._ground_y: float = 0.0
        self._y_sample_count: int = 0
        self._drop_confirm_steps: int = 0

        self._trail: Deque[Tuple[float, float, float]] = deque(maxlen=400)

        if attach_step_hook and hasattr(self.hal, "register_step_hook"):
            self.hal.register_step_hook(self.update)

    def reset(self) -> None:
        """Reset pose state and wait for next valid sensor fixes."""
        self._initialized = False
        self._odometry_total_m = 0.0
        self._last_enc = None
        self._last_sensor_yaw = None
        self._last_update_t = -1.0
        self._pending_jump_gps = None
        self._straight_anchor_gps = None
        self._teleport_count = 0
        self._drift_corrections = 0
        self._heading_disagreement_count = 0
        self._last_heading_disagreement_deg = 0.0
        self._prev_orient_source = ""
        self._imu_enc_prev = None
        self._imu_prev_yaw = None
        self._gps_course_active = False
        self._last_teleport_flag = False
        self._last_drift_flag = False
        self._world_yaw_calibrated = False
        self._gps_filt_x = 0.0
        self._gps_filt_z = 0.0
        self._gps_filt_initialized = False
        self._slip_enc_accum_m = 0.0
        self._slip_gps_anchor_xz = None
        self._last_slip_suspected = False
        self._raw_gps_y = 0.0
        self._ground_y = 0.0
        self._y_sample_count = 0
        self._drop_confirm_steps = 0
        self._trail.clear()

    def _initialize_from_sensors(
        self,
        now: float,
        gps: Optional[GpsReading],
        yaw_rad: float,
        heading_source: str,
        enc: Optional[Tuple[float, float]],
    ) -> None:
        if gps is not None:
            self._x, self._y, self._z = gps.x, gps.y, gps.z
            self._gps_filt_x, self._gps_filt_z = gps.x, gps.z
            self._gps_filt_initialized = True
            self._slip_gps_anchor_xz = (gps.x, gps.z)
            self._raw_gps_y = gps.y
            self._ground_y = gps.y
            self._y_sample_count = 1
        else:
            self._x, self._y, self._z = 0.0, 0.0, 0.0
            self._gps_filt_x, self._gps_filt_z = 0.0, 0.0
            self._gps_filt_initialized = False
            self._slip_gps_anchor_xz = None
            self._raw_gps_y = 0.0
            self._ground_y = 0.0
            self._y_sample_count = 0
        self._slip_enc_accum_m = 0.0
        self._last_slip_suspected = False
        self._world_yaw_calibrated = (heading_source == "inertial_unit")
        self._drop_confirm_steps = 0
        self._yaw = wrap_angle_rad(yaw_rad)
        self._start_x, self._start_y, self._start_z = self._x, self._y, self._z
        self._start_yaw = self._yaw
        self._last_enc = enc
        self._last_sensor_yaw = self._yaw
        self._heading_source = heading_source
        self._prev_orient_source = heading_source
        self._imu_enc_prev = enc
        self._imu_prev_yaw = self._yaw
        self._last_update_t = now
        self._initialized = True
        self._trail.append((now, self._x, self._z))

    def _update_heading(self, enc: Optional[Tuple[float, float]] = None) -> Tuple[float, str, bool]:
        orient = self.sensors.read_orientation()
        yaw_drift_corrected = False

        if orient is not None and orient.source == "inertial_unit":
            if (
                self._imu_prev_yaw is not None
                and enc is not None
                and self._imu_enc_prev is not None
                and self._prev_orient_source == "inertial_unit"
            ):
                dl = (enc[0] - self._imu_enc_prev[0]) * self.hal.params.wheel_radius_m
                dr = (enc[1] - self._imu_enc_prev[1]) * self.hal.params.wheel_radius_m
                dyaw_enc = (dr - dl) / self.hal.params.axle_track_m
                dyaw_imu = wrap_angle_rad(orient.yaw - self._imu_prev_yaw)
                disagree_deg = abs(math.degrees(wrap_angle_rad(dyaw_imu - dyaw_enc)))
                self._last_heading_disagreement_deg = disagree_deg
                if disagree_deg > 15.0:
                    self._heading_disagreement_count += 1
                    self.hal.logger.warn(
                        f"IMU vs encoder heading disagreement ({disagree_deg:.1f}deg in step; keeping IMU primary)."
                    )
            self._imu_prev_yaw = orient.yaw
            self._imu_enc_prev = enc
            self._yaw = orient.yaw
            self._last_sensor_yaw = orient.yaw
            self._prev_orient_source = "inertial_unit"
            if hasattr(self.sensors, "set_heading_estimate"):
                self.sensors.set_heading_estimate(orient.yaw)
            return self._yaw, "inertial_unit", False

        if orient is not None:
            if self._prev_orient_source != orient.source or self._last_sensor_yaw is None:
                self._yaw = orient.yaw
            else:
                dyaw = wrap_angle_rad(orient.yaw - self._last_sensor_yaw)
                self._yaw = wrap_angle_rad(self._yaw + dyaw)
            self._last_sensor_yaw = orient.yaw
            self._prev_orient_source = orient.source
            return self._yaw, orient.source, yaw_drift_corrected

        return self._yaw, self._heading_source, False

    def _apply_gps_course_drift_correction(self, gps: Optional[GpsReading], is_straight_drive: bool) -> bool:
        """During sustained straight driving without IMU, correct gyro/encoder yaw drift via GPS course."""
        if gps is None or self.hal.imu is not None or not is_straight_drive:
            if not is_straight_drive:
                self._straight_anchor_gps = None
            return False

        if self._straight_anchor_gps is None:
            self._straight_anchor_gps = (gps.x, gps.z)
            return False

        ax, az = self._straight_anchor_gps
        dx = gps.x - ax
        dz = gps.z - az
        dist = math.hypot(dx, dz)
        if dist < LOCALIZATION_GPS_COURSE_MIN_DIST_M:
            return False

        gps_course_yaw = wrap_angle_rad(math.atan2(-dx, -dz))
        err = wrap_angle_rad(gps_course_yaw - self._yaw)
        self._straight_anchor_gps = (gps.x, gps.z)

        # Guard against wheel scrub/sidewall push pretending to be straight travel
        if abs(err) > math.radians(25.0):
            return False

        self._yaw = wrap_angle_rad(self._yaw + LOCALIZATION_GPS_COURSE_GAIN * err)
        if hasattr(self.sensors, "set_heading_estimate"):
            self.sensors.set_heading_estimate(self._yaw)
        self._last_sensor_yaw = self._yaw
        self._drift_corrections += 1
        self._gps_course_active = True
        self._world_yaw_calibrated = True
        return True

    def set_world_yaw(self, yaw_rad: float, sync_start_yaw: bool = True) -> PoseEstimate:
        """Align heading estimate (and gyro/encoder integrators) to calibrated world NUE yaw."""
        wrapped = wrap_angle_rad(yaw_rad)
        self._yaw = wrapped
        self._last_sensor_yaw = wrapped
        if sync_start_yaw:
            self._start_yaw = wrapped
        if hasattr(self.sensors, "reset_heading_integrators"):
            self.sensors.reset_heading_integrators(wrapped)
        self._straight_anchor_gps = None
        self._world_yaw_calibrated = True
        if self.hal.imu is not None:
            self._heading_source = "inertial_unit"
        elif self.hal.gyro is not None:
            self._heading_source = "gyro+gps_cal"
        return self.current_pose()

    def resync_from_gps(self) -> PoseEstimate:
        """Snap planar pose back to settled/filtered GPS without erasing start origin or yaw calibration."""
        gps = self.sensors.read_gps()
        if gps is not None:
            if self._gps_filt_initialized and math.hypot(gps.x - self._gps_filt_x, gps.z - self._gps_filt_z) <= 0.025:
                self._x = 0.5 * (self._gps_filt_x + gps.x)
                self._z = 0.5 * (self._gps_filt_z + gps.z)
            else:
                self._x = gps.x
                self._z = gps.z
            self._gps_filt_x, self._gps_filt_z = self._x, self._z
            self._gps_filt_initialized = True
            self._slip_gps_anchor_xz = (self._x, self._z)
        self._slip_enc_accum_m = 0.0
        self._last_slip_suspected = False
        self._pending_jump_gps = None
        self._last_enc = self.sensors.read_encoders()
        return self.current_pose()

    def notify_relocation(self, known_yaw_rad: Optional[float] = 0.0) -> PoseEstimate:
        """Synchronize pose immediately after MainSupervisor Lack of Progress relocation."""
        now = self.hal.get_time()
        gps = self.sensors.read_gps()
        enc = self.sensors.read_encoders()
        orient = self.sensors.read_orientation()

        if gps is not None:
            self._x, self._y, self._z = gps.x, gps.y, gps.z
            self._gps_filt_x, self._gps_filt_z = gps.x, gps.z
            self._gps_filt_initialized = True
            self._slip_gps_anchor_xz = (gps.x, gps.z)
            self._slip_enc_accum_m = 0.0
            self._last_slip_suspected = False
            self._raw_gps_y = gps.y
            self._ground_y = gps.y
            self._y_sample_count = 1
            self._drop_confirm_steps = 0
        if orient is not None and orient.source == "inertial_unit":
            self._yaw = orient.yaw
            self._heading_source = "inertial_unit"
        elif known_yaw_rad is not None:
            self._yaw = wrap_angle_rad(known_yaw_rad)
            if hasattr(self.sensors, "set_heading_estimate"):
                self.sensors.set_heading_estimate(self._yaw)
            self._last_sensor_yaw = self._yaw
            if orient is not None:
                self._heading_source = orient.source

        self._last_enc = enc
        self._pending_jump_gps = None
        self._straight_anchor_gps = None
        self._gps_course_active = False
        self._teleport_count += 1
        self._last_teleport_flag = True
        self._last_update_t = now
        self._trail.clear()
        self._trail.append((now, self._x, self._z))
        self.hal.logger.warn(
            f"Localizer resynced after relocation -> pose=({self._x:.3f}, {self._y:.3f}, {self._z:.3f}), "
            f"yaw={math.degrees(self._yaw):.1f}deg [{self._heading_source}]"
        )
        return self.current_pose()

    def update(self) -> PoseEstimate:
        """Run one complementary filter step fusing encoders, GPS, and orientation."""
        now = self.hal.get_time()
        if self._initialized and now <= self._last_update_t:
            return self.current_pose()

        gps = self.sensors.read_gps()
        enc = self.sensors.read_encoders()
        orient = self.sensors.read_orientation()

        if not self._initialized:
            init_yaw = orient.yaw if orient is not None else 0.0
            init_src = orient.source if orient is not None else "open_loop"
            self._initialize_from_sensors(now, gps, init_yaw, init_src, enc)
            return self.current_pose()

        prev_yaw = self._yaw
        new_yaw, src, _ = self._update_heading(enc=enc)
        mid_yaw = wrap_angle_rad(prev_yaw + 0.5 * wrap_angle_rad(new_yaw - prev_yaw))

        ds = 0.0
        if enc is not None and self._last_enc is not None:
            dl = (enc[0] - self._last_enc[0]) * self.hal.params.wheel_radius_m
            dr = (enc[1] - self._last_enc[1]) * self.hal.params.wheel_radius_m
            ds = 0.5 * (dl + dr)
        self._last_enc = enc

        x_pred = self._x - math.sin(mid_yaw) * ds
        z_pred = self._z - math.cos(mid_yaw) * ds
        self._odometry_total_m += abs(ds)

        teleport_detected = False
        if gps is not None:
            if not self._gps_filt_initialized:
                self._gps_filt_x, self._gps_filt_z = gps.x, gps.z
                self._gps_filt_initialized = True
                self._slip_gps_anchor_xz = (gps.x, gps.z)

            jump_m = math.hypot(gps.x - x_pred, gps.z - z_pred)
            if jump_m <= LOCALIZATION_TELEPORT_JUMP_M:
                self._gps_filt_x += 0.45 * (gps.x - self._gps_filt_x)
                self._gps_filt_z += 0.45 * (gps.z - self._gps_filt_z)
                self._slip_enc_accum_m += abs(ds)
                if self._slip_gps_anchor_xz is None:
                    self._slip_gps_anchor_xz = (self._gps_filt_x, self._gps_filt_z)

                # If wheels turn repeatedly without chassis GPS displacement, boost GPS authority to stop pose drift
                alpha = LOCALIZATION_GPS_ALPHA
                if self._slip_enc_accum_m >= 0.025:
                    gps_prog = math.hypot(
                        self._gps_filt_x - self._slip_gps_anchor_xz[0],
                        self._gps_filt_z - self._slip_gps_anchor_xz[1],
                    )
                    if gps_prog < 0.008:
                        alpha = 0.72
                        self._last_slip_suspected = True
                    else:
                        self._last_slip_suspected = False
                        self._slip_enc_accum_m = 0.0
                        self._slip_gps_anchor_xz = (self._gps_filt_x, self._gps_filt_z)

                self._x = x_pred + alpha * (gps.x - x_pred)
                self._z = z_pred + alpha * (gps.z - z_pred)
                self._update_vertical_filter(gps.y)
                self._pending_jump_gps = None
            else:
                # Two-sample confirmation distinguishes real supervisor relocation from single-frame noise
                if self._pending_jump_gps is not None:
                    px, _, pz = self._pending_jump_gps
                    if math.hypot(gps.x - px, gps.z - pz) <= 0.020:
                        self._x, self._y, self._z = gps.x, gps.y, gps.z
                        self._gps_filt_x, self._gps_filt_z = gps.x, gps.z
                        self._gps_filt_initialized = True
                        self._slip_enc_accum_m = 0.0
                        self._slip_gps_anchor_xz = (gps.x, gps.z)
                        self._last_slip_suspected = False
                        self._raw_gps_y = gps.y
                        self._ground_y = gps.y
                        self._y_sample_count = 1
                        self._drop_confirm_steps = 0
                        self._pending_jump_gps = None
                        self._straight_anchor_gps = None
                        self._teleport_count += 1
                        teleport_detected = True
                        self.hal.logger.warn(
                            f"GPS jump confirmed ({jump_m:.3f}m) -> snapped pose to "
                            f"({self._x:.3f}, {self._y:.3f}, {self._z:.3f})"
                        )
                    else:
                        self._pending_jump_gps = (gps.x, gps.y, gps.z)
                        self._x, self._z = x_pred, z_pred
                else:
                    self._pending_jump_gps = (gps.x, gps.y, gps.z)
                    self._x, self._z = x_pred, z_pred
        else:
            self._x, self._z = x_pred, z_pred

        left_cmd = getattr(self.hal, "_last_left_vel", 0.0)
        right_cmd = getattr(self.hal, "_last_right_vel", 0.0)
        is_straight = (
            not teleport_detected
            and left_cmd > 1.0
            and right_cmd > 1.0
            and abs(left_cmd - right_cmd) <= 0.35
            and abs(wrap_angle_rad(new_yaw - prev_yaw)) < math.radians(2.0)
        )
        drift_corr = self._apply_gps_course_drift_correction(gps, is_straight)
        if self._gps_course_active and self.hal.imu is None and "+gps_course" not in src:
            src = f"{src}+gps_course"

        self._heading_source = src
        self._last_teleport_flag = teleport_detected
        self._last_drift_flag = drift_corr
        self._last_update_t = now
        self._trail.append((now, self._x, self._z))
        return self.current_pose()

    def _update_vertical_filter(self, raw_y: float) -> None:
        """Low-pass filter GPS Y, calibrate nominal floor baseline, and confirm sustained drops."""
        self._raw_gps_y = raw_y
        if self._y_sample_count == 0:
            self._y = raw_y
            self._ground_y = raw_y
            self._y_sample_count = 1
            self._drop_confirm_steps = 0
            return

        self._y = self._y + LOCALIZATION_GPS_Y_ALPHA * (raw_y - self._y)
        if self._y_sample_count < 10:
            # Running baseline initialization during initial flat-floor ticks (ignore sudden pit plunges)
            if abs(raw_y - self._ground_y) <= 0.010:
                self._y_sample_count += 1
                self._ground_y += (raw_y - self._ground_y) / float(self._y_sample_count)
        elif abs(raw_y - self._ground_y) <= 0.005 and self._drop_confirm_steps == 0:
            self._ground_y += LOCALIZATION_GPS_Y_BASELINE_ALPHA * (raw_y - self._ground_y)

        drop_m = max(0.0, self._ground_y - self._y)
        if drop_m >= TRAP_DROP_DELTA_M:
            self._drop_confirm_steps += 1
        else:
            self._drop_confirm_steps = 0

    def current_pose(self) -> PoseEstimate:
        """Return the latest fused pose estimate without modifying filter state."""
        return PoseEstimate(
            x=self._x,
            y=self._y,
            z=self._z,
            yaw_rad=self._yaw,
            start_x=self._start_x,
            start_y=self._start_y,
            start_z=self._start_z,
            start_yaw_rad=self._start_yaw,
            distance_from_start_m=math.hypot(self._x - self._start_x, self._z - self._start_z),
            odometry_total_m=self._odometry_total_m,
            heading_source=self._heading_source,
            teleport_detected=self._last_teleport_flag,
            yaw_drift_corrected=self._last_drift_flag,
            timestamp_s=max(0.0, self._last_update_t),
            raw_gps_y=self._raw_gps_y,
            ground_y=self._ground_y,
            vertical_drop_m=max(0.0, self._ground_y - self._y),
            drop_confirm_steps=self._drop_confirm_steps,
        )

    def distance_from_start(self) -> float:
        """Planar Euclidean distance (meters) from the recorded starting position."""
        return math.hypot(self._x - self._start_x, self._z - self._start_z)

    def distance_to(self, target_x: float, target_z: float) -> float:
        """Planar Euclidean distance (meters) from current position to `(target_x, target_z)`."""
        return math.hypot(target_x - self._x, target_z - self._z)

    def heading_to(self, target_x: float, target_z: float) -> float:
        """World yaw angle (radians) pointing from current position toward `(target_x, target_z)`."""
        return wrap_angle_rad(math.atan2(-(target_x - self._x), -(target_z - self._z)))

    def has_fallen_into_trap(self) -> bool:
        """Return True only when filtered Y shows a sustained drop below calibrated ground height."""
        return self._initialized and self._drop_confirm_steps >= TRAP_DROP_CONFIRM_STEPS

    def recent_displacement(self, window_s: float) -> Optional[float]:
        """Planar net displacement over the last `window_s` seconds, or None if history too short."""
        if len(self._trail) < 2:
            return None
        latest_t, latest_x, latest_z = self._trail[-1]
        earliest_t = self._trail[0][0]
        if (latest_t - earliest_t) < max(0.2, 0.65 * window_s):
            return None
        target_t = latest_t - window_s
        ref_x, ref_z = self._trail[0][1], self._trail[0][2]
        for t, px, pz in self._trail:
            if t >= target_t:
                ref_x, ref_z = px, pz
                break
        return math.hypot(latest_x - ref_x, latest_z - ref_z)

    @property
    def teleport_count(self) -> int:
        return self._teleport_count

    @property
    def drift_corrections(self) -> int:
        return self._drift_corrections

    @property
    def heading_disagreement_count(self) -> int:
        return self._heading_disagreement_count

    @property
    def last_heading_disagreement_deg(self) -> float:
        return self._last_heading_disagreement_deg

    @property
    def is_world_yaw_calibrated(self) -> bool:
        return self._world_yaw_calibrated

    @property
    def slip_suspected(self) -> bool:
        return self._last_slip_suspected

    def gps_filtered_position(self) -> Optional[Tuple[float, float]]:
        """Return noise-filtered planar GPS coordinates `(x, z)` when available."""
        if not self._gps_filt_initialized:
            return None
        return (self._gps_filt_x, self._gps_filt_z)


# ==========================================================================
# Module: rescue_bot/target_localization.py
# ==========================================================================
@dataclass(frozen=True)
class LocalizedTargetEstimate:
    """World-coordinate localization estimate with explicit uncertainty and range diagnostics."""

    camera_name: str
    category: str
    report_code: str
    world_x_m: float
    world_z_m: float
    x_cm: int
    z_cm: int
    distance_to_robot_m: float
    distance_to_camera_m: float
    camera_bearing_rad: float
    world_ray_yaw_rad: float
    inferred_surface_normal_xz: Tuple[float, float]
    position_uncertainty_m: float
    localization_confidence: float
    uncertain: bool
    range_source: str
    fov_used_rad: float
    reason: str


def resolve_camera_mount_offset_m(camera_name: str, profile: str = "default_epuck") -> Tuple[float, float]:
    """Return camera center offset (forward_m, left_m) in robot frame."""
    if profile != "default_epuck" and camera_name in CAMERA_CUSTOM_OFFSETS_M:
        return CAMERA_CUSTOM_OFFSETS_M[camera_name]
    return CAMERA_DEFAULT_OFFSETS_M.get(camera_name, (0.035, 0.0))


class TargetLocalizer:
    """Estimates target world (x, z) coordinates and uncertainty strictly from onboard sensors."""

    def __init__(self, robot_profile: str = "default_epuck") -> None:
        self.robot_profile = robot_profile

    def _query_sensor_range(
        self,
        sensors: Optional[Any],
        robot_bearing_rad: float,
    ) -> Optional[Tuple[float, str]]:
        """Query LiDAR or centered IR range along `robot_bearing_rad` when geometrically aligned."""
        if sensors is None:
            return None

        # 1. LiDAR narrow ray lookup when available (tightened half-width to avoid door-edge bleed)
        if getattr(getattr(sensors, "hal", None), "lidar", None) is not None and hasattr(
            sensors, "read_lidar_sector"
        ):
            r = sensors.read_lidar_sector(
                center_rad=robot_bearing_rad,
                half_width_rad=math.radians(4.5),
                min_valid_m=0.015,
            )
            if r is not None and 0.015 <= r <= 0.45:
                return float(r), "lidar_ray"

        # 2. IR directional corroboration matching actual e-puck mounting angles (NUE CCW +left)
        if hasattr(sensors, "read_distance_sensors"):
            ir_map = sensors.read_distance_sensors()
            if ir_map:
                # Angle (rad, +CCW left) & radial body offset (m) for each e-puck IR sensor
                ir_geom = (
                    (("ps0", "ps7"), 0.0, 0.037, math.radians(18.0), "ir_front"),
                    (("ps6",), math.radians(45.8), 0.035, math.radians(16.0), "ir_front_left"),
                    (("ps1",), math.radians(-44.2), 0.035, math.radians(16.0), "ir_front_right"),
                    (("ps5",), math.pi * 0.5, 0.036, math.radians(16.0), "ir_left"),
                    (("ps2",), -math.pi * 0.5, 0.036, math.radians(16.0), "ir_right"),
                )
                for keys, center_ang, offset_m, tol_rad, src_lbl in ir_geom:
                    if abs(wrap_angle_rad(robot_bearing_rad - center_ang)) <= tol_rad:
                        vals = [ir_map[k] for k in keys if k in ir_map and ir_map[k] < 0.22]
                        if vals:
                            return float(min(vals) + offset_m), src_lbl
        return None

    def _raycast_confirmed_wall(
        self,
        maze_map: Optional[Any],
        cam_world_x: float,
        cam_world_z: float,
        world_ray_yaw: float,
        max_range_m: float = 0.40,
    ) -> Optional[float]:
        """Intersect viewing ray with closest confirmed MazeMap WALL boundary face."""
        if maze_map is None or not hasattr(maze_map, "edges"):
            return None
        rx = -math.sin(world_ray_yaw)
        rz = -math.cos(world_ray_yaw)
        ts = float(getattr(maze_map, "tile_size_m", 0.120))
        ox = float(getattr(maze_map, "origin_x", 0.0))
        oz = float(getattr(maze_map, "origin_z", 0.0))
        half_wall = 0.005
        best_t: Optional[float] = None

        for edge_key, rec in maze_map.edges.items():
            if getattr(getattr(rec, "state", None), "value", str(getattr(rec, "state", ""))) != "wall":
                continue
            (ax, az), (bx, bz) = edge_key
            if ax != bx and az == bz:
                # Vertical wall edge between (min_x, az) and (min_x+1, az)
                if abs(rx) < 1e-5:
                    continue
                edge_center_x = ox + (min(ax, bx) + 0.5) * ts
                face_x = edge_center_x - half_wall if rx > 0.0 else edge_center_x + half_wall
                t = (face_x - cam_world_x) / rx
                if 0.015 <= t <= max_range_m:
                    hz = cam_world_z + t * rz
                    z_center = oz + az * ts
                    if abs(hz - z_center) <= (0.52 * ts):
                        if best_t is None or t < best_t:
                            best_t = t
            elif az != bz and ax == bx:
                # Horizontal wall edge between (ax, min_z) and (ax, min_z+1)
                if abs(rz) < 1e-5:
                    continue
                edge_center_z = oz + (min(az, bz) + 0.5) * ts
                face_z = edge_center_z - half_wall if rz > 0.0 else edge_center_z + half_wall
                t = (face_z - cam_world_z) / rz
                if 0.015 <= t <= max_range_m:
                    hx = cam_world_x + t * rx
                    x_center = ox + ax * ts
                    if abs(hx - x_center) <= (0.52 * ts):
                        if best_t is None or t < best_t:
                            best_t = t
        return best_t

    def localize_detection(
        self,
        detection: VisualDetection,
        camera_meta: CameraMetadata,
        pose: PoseEstimate,
        sensors: Optional[Any] = None,
        maze_map: Optional[Any] = None,
    ) -> LocalizedTargetEstimate:
        """Transform 2D detection + pose + runtime FOV into world coordinates & uncertainty."""
        # Always prioritize runtime camera FOV from CameraMetadata (e.g. 1.000 rad), not static fallback
        fov_rad = float(camera_meta.fov_rad)
        width = max(1, int(camera_meta.width))
        height = max(1, int(camera_meta.height))
        bx, by, bw, bh = detection.bbox_xywh
        cx_px = bx + (bw - 1) * 0.5

        cam_bearing = pixel_x_to_camera_bearing_rad(cx_px, width, fov_rad)
        focal_px = (width * 0.5) / max(1e-6, math.tan(fov_rad * 0.5))

        target_h_m = (
            VICTIM_PHYSICAL_SIZE_M if detection.category == "victim" else COGNITIVE_PHYSICAL_SIZE_M
        )
        apparent_h = max(1.0, float(detection.apparent_height_px))

        # Edge-clipping & severe oblique skew checks (prevent treating clipped size as exact depth)
        touches_border = (bx <= 0) or (by <= 0) or ((bx + bw) >= width) or ((by + bh) >= height)
        aspect = bw / float(max(1, bh))
        severe_oblique = (aspect < 0.52) or (aspect > 1.75)
        tiny_bbox = apparent_h <= 5.0

        # Vertical extent is invariant to vertical-axis wall yaw obliqueness
        depth_cam_m = (target_h_m * focal_px) / apparent_h
        ray_range_m = depth_cam_m / max(0.45, math.cos(cam_bearing))
        ray_range_m = max(0.015, min(0.60, ray_range_m))

        robot_bearing = wrap_angle_rad(camera_meta.yaw_offset_rad + cam_bearing)
        world_ray_yaw = wrap_angle_rad(pose.yaw_rad + robot_bearing)

        fwd_off, left_off = resolve_camera_mount_offset_m(camera_meta.name, self.robot_profile)
        fwd_x = -math.sin(pose.yaw_rad)
        fwd_z = -math.cos(pose.yaw_rad)
        left_x = -math.cos(pose.yaw_rad)
        left_z = math.sin(pose.yaw_rad)

        cam_world_x = pose.x + fwd_x * fwd_off + left_x * left_off
        cam_world_z = pose.z + fwd_z * fwd_off + left_z * left_off

        # Base pinhole range uncertainty scales quadratically with distance & inversely with height_px
        rel_px_err = 1.25 / max(3.0, apparent_h)
        unc_m = max(0.010, ray_range_m * rel_px_err)
        range_source = "pinhole_vertical"
        reason = "nominal_pinhole"

        sensor_hit = self._query_sensor_range(sensors, robot_bearing)
        wall_hit_m = self._raycast_confirmed_wall(maze_map, cam_world_x, cam_world_z, world_ray_yaw)
        final_cam_range_m = ray_range_m
        if sensor_hit is not None:
            s_robot_dist, s_src = sensor_hit
            # Project (fwd_off, left_off) camera mount offset onto viewing ray in robot frame
            cam_proj = fwd_off * math.cos(robot_bearing) + left_off * math.sin(robot_bearing)
            s_cam_dist = max(0.015, s_robot_dist - cam_proj)
            diff = abs(s_cam_dist - ray_range_m)
            disagree_tol = min(0.115, max(0.055, ray_range_m * (2.0 / max(3.5, apparent_h))))
            if diff <= disagree_tol and not touches_border:
                # Agreeing range sensor reduces depth variance cleanly (especially valuable for small 1.6cm victims)
                w_sensor = 0.78 if detection.category == "victim" else 0.65
                final_cam_range_m = w_sensor * s_cam_dist + (1.0 - w_sensor) * ray_range_m
                unc_m = min(unc_m, 0.012 + 0.20 * diff)
                range_source = f"fused({s_src}+pinhole)"
                reason = "sensor_corroborated"
            elif touches_border and s_cam_dist <= 0.25:
                final_cam_range_m = s_cam_dist
                unc_m = max(unc_m, 0.032)
                range_source = f"{s_src}_clipped_fallback"
                reason = "clipped_bbox_sensor_range"
            else:
                unc_m = max(unc_m, min(0.06, 0.45 * diff))
                reason = f"range_disagreement({diff:.3f}m)"
        elif wall_hit_m is not None:
            w_diff = abs(wall_hit_m - ray_range_m)
            if w_diff <= max(0.07, 0.40 * ray_range_m) and not touches_border:
                w_wall = 0.72 if detection.category == "victim" else 0.60
                final_cam_range_m = w_wall * wall_hit_m + (1.0 - w_wall) * ray_range_m
                unc_m = min(unc_m, 0.015 + 0.20 * w_diff)
                range_source = "fused(maze_wall+pinhole)"
                reason = "wall_geometry_corroborated"
            elif touches_border and wall_hit_m <= 0.25:
                final_cam_range_m = wall_hit_m
                unc_m = max(unc_m, 0.030)
                range_source = "maze_wall_clipped_fallback"
                reason = "clipped_bbox_wall_range"

        uncertain = False
        if touches_border and sensor_hit is None and wall_hit_m is None:
            unc_m = max(unc_m, 0.055)
            uncertain = True
            reason = "partial_border_clip_uncertain"
        elif tiny_bbox and sensor_hit is None and wall_hit_m is None:
            unc_m = max(unc_m, 0.050)
            uncertain = True
            reason = "too_few_pixels_uncertain"
        elif severe_oblique:
            unc_m = max(unc_m, 0.040)
            uncertain = True
            reason = "oblique_perspective_uncertain"

        ray_x = -math.sin(world_ray_yaw)
        ray_z = -math.cos(world_ray_yaw)
        world_x = cam_world_x + ray_x * final_cam_range_m
        world_z = cam_world_z + ray_z * final_cam_range_m
        dist_robot = math.hypot(world_x - pose.x, world_z - pose.z)

        # Target's wall surface normal points roughly opposite the viewing ray back toward robot
        surf_nx, surf_nz = -ray_x, -ray_z

        loc_conf = max(0.05, min(1.0, 1.0 - (unc_m / 0.09)))
        if uncertain:
            loc_conf *= 0.65

        return LocalizedTargetEstimate(
            camera_name=camera_meta.name,
            category=detection.category,
            report_code=detection.report_code,
            world_x_m=world_x,
            world_z_m=world_z,
            x_cm=int(round(world_x * 100.0)),
            z_cm=int(round(world_z * 100.0)),
            distance_to_robot_m=dist_robot,
            distance_to_camera_m=final_cam_range_m,
            camera_bearing_rad=cam_bearing,
            world_ray_yaw_rad=world_ray_yaw,
            inferred_surface_normal_xz=(surf_nx, surf_nz),
            position_uncertainty_m=unc_m,
            localization_confidence=loc_conf,
            uncertain=uncertain,
            range_source=range_source,
            fov_used_rad=fov_rad,
            reason=reason,
        )

    def estimate_world_xz(
        self,
        detection: VisualDetection,
        camera_meta: CameraMetadata,
        robot_x_m: float,
        robot_z_m: float,
        robot_yaw_rad: float,
    ) -> Optional[Tuple[float, float]]:
        """TargetLocalizerProtocol implementation returning (world_x_m, world_z_m) if reliable."""
        stub_pose = PoseEstimate(
            x=robot_x_m,
            y=0.0,
            z=robot_z_m,
            yaw_rad=robot_yaw_rad,
            start_x=0.0,
            start_y=0.0,
            start_z=0.0,
            start_yaw_rad=0.0,
            distance_from_start_m=0.0,
            odometry_total_m=0.0,
            heading_source="external",
            teleport_detected=False,
            yaw_drift_corrected=False,
            timestamp_s=detection.timestamp_s,
        )
        est = self.localize_detection(detection, camera_meta, stub_pose, sensors=None)
        if est.uncertain:
            return None
        return est.world_x_m, est.world_z_m


# ==========================================================================
# Module: rescue_bot/target_registry.py
# ==========================================================================
class RegistryStatus(str, Enum):
    """Lifecycle states of a tracked target in the robot's registry."""

    NEWLY_DETECTED = "NEWLY_DETECTED"
    OBSERVED = "OBSERVED"
    CONFIRMED = "CONFIRMED"
    ELIGIBLE = "ELIGIBLE"
    TRANSMITTED = "TRANSMITTED"
    AMBIGUOUS_OR_REJECTED = "AMBIGUOUS_OR_REJECTED"


@dataclass
class TargetRegistryEntry:
    """Consolidated world target entity fused across multiple frames and cameras."""

    target_id: str
    category: str
    report_code: str
    world_x_m: float
    world_z_m: float
    position_uncertainty_m: float
    recognition_confidence: float
    localization_confidence: float
    observation_count: int
    first_seen_s: float
    last_seen_s: float
    cameras_seen: List[str] = field(default_factory=list)
    code_votes: Dict[str, int] = field(default_factory=dict)
    code_weighted_votes: Dict[str, float] = field(default_factory=dict)
    inferred_surface_normal_xz: Tuple[float, float] = (0.0, 1.0)
    last_robot_distance_m: float = 999.0
    reporting_eligible: bool = False
    status: RegistryStatus = RegistryStatus.NEWLY_DETECTED
    transmitted_count: int = 0
    last_transmitted_s: Optional[float] = None
    last_rejection_reason: Optional[str] = None
    ring_sequence: Optional[str] = None
    approach_attempts: int = 0
    approach_aborted: bool = False
    last_approach_s: Optional[float] = None
    dry_run_completed: bool = False
    failed_approach_tiles: List[Tuple[int, int]] = field(default_factory=list)
    deferred_until_visited_count: int = 0
    deferred_until_sim_s: float = 0.0
    deferred_obs_count: int = 0
    deferred_loc_conf: float = 0.0
    deferred_recog_conf: float = 0.0
    deferred_best_hops: int = 999
    rescue_state_outcome: str = "unattempted"
    failed_reasons: List[str] = field(default_factory=list)
    reacquire_scanned: bool = False
    reacquire_reason: Optional[str] = None
    reacquire_positions: List[Tuple[int, int]] = field(default_factory=list)
    last_reacquire_sim_s: float = -1e9
    close_range_confirmed_s: Optional[float] = None
    report_outcome: str = "not_transmitted"
    observed_score_delta: Optional[float] = None
    schedule_status: str = "unattempted"
    schedule_skip_reason: Optional[str] = None
    distinct_viewpoint_count: int = 1
    _last_view_pose_xz: Tuple[float, float] = (0.0, 0.0)
    _last_view_height_px: int = 0
    _weight_sum: float = 0.0
    _wx_sum: float = 0.0
    _wz_sum: float = 0.0

    @property
    def x_cm(self) -> int:
        return int(round(self.world_x_m * 100.0))

    @property
    def z_cm(self) -> int:
        return int(round(self.world_z_m * 100.0))


class TargetRegistry:
    """Associates localized observations into unique target records and prevents duplicate reports."""

    def __init__(
        self,
        assoc_radius_m: float = TARGET_REGISTRY_ASSOC_RADIUS_M,
        max_assoc_radius_m: float = TARGET_REGISTRY_MAX_ASSOC_RADIUS_M,
        confirm_observations: int = 2,
    ) -> None:
        self.assoc_radius_m = float(assoc_radius_m)
        self.max_assoc_radius_m = float(max_assoc_radius_m)
        self.confirm_observations = max(1, int(confirm_observations))
        self._entries: Dict[str, TargetRegistryEntry] = {}
        self._penalized_positions: List[Tuple[str, float, float]] = []
        self._next_id: int = 1

    def _effective_assoc_radius(self, unc_a: float, unc_b: float) -> float:
        return min(self.max_assoc_radius_m, self.assoc_radius_m + 0.5 * (unc_a + unc_b))

    def _find_matching_entry(
        self,
        det: VisualDetection,
        loc: LocalizedTargetEstimate,
    ) -> Optional[TargetRegistryEntry]:
        best_entry: Optional[TargetRegistryEntry] = None
        best_score = 1e9

        for entry in self._entries.values():
            if entry.category != det.category:
                continue
            dist = math.hypot(entry.world_x_m - loc.world_x_m, entry.world_z_m - loc.world_z_m)
            nx_a, nz_a = entry.inferred_surface_normal_xz
            nx_b, nz_b = loc.inferred_surface_normal_xz
            n_dot = (nx_a * nx_b + nz_a * nz_b) / max(1e-6, math.hypot(nx_a, nz_a) * math.hypot(nx_b, nz_b))

            already_done = entry.status == RegistryStatus.TRANSMITTED or entry.dry_run_completed
            rad = self._effective_assoc_radius(entry.position_uncertainty_m, loc.position_uncertainty_m)
            same_code = entry.report_code == det.report_code
            if already_done and n_dot >= 0.0:
                rad = max(rad, 0.098)
            if dist > rad:
                continue

            # Keep separate opposite-wall or adjacent distinct targets, while merging already-reported
            # same-wall fragmentation and genuine victim view flips.
            if not same_code:
                if already_done and n_dot >= 0.0 and dist <= 0.098:
                    pass
                elif det.category == "victim" and n_dot >= 0.35 and dist <= 0.060:
                    pass
                elif dist > 0.048:
                    continue

            score = dist - (0.015 if same_code else 0.0)
            if score < best_score:
                best_score = score
                best_entry = entry
        return best_entry

    def update(
        self,
        det: VisualDetection,
        loc: LocalizedTargetEstimate,
        robot_x_m: float,
        robot_z_m: float,
    ) -> TargetRegistryEntry:
        """Register or refine a localized detection; updates status & eligibility flags."""
        match = self._find_matching_entry(det, loc)
        # Do not create duplicate entries near a penalized false spot unless strong new evidence appears
        if match is None and det.confidence < 0.85:
            for p_cat, px, pz in self._penalized_positions:
                if p_cat == det.category and math.hypot(loc.world_x_m - px, loc.world_z_m - pz) <= 0.10:
                    existing_pen = next(
                        (
                            e
                            for e in self._entries.values()
                            if e.report_outcome == "observed_penalty"
                            and math.hypot(e.world_x_m - px, e.world_z_m - pz) <= 0.10
                        ),
                        None,
                    )
                    if existing_pen is not None:
                        return existing_pen
        inv_var = 1.0 / max(0.008, loc.position_uncertainty_m) ** 2
        if loc.uncertain:
            inv_var *= 0.25
        elif loc.distance_to_robot_m <= 0.14 and loc.position_uncertainty_m <= 0.020:
            # Close-range, low-uncertainty surface lock dominates noisy corridor/swamp estimates
            inv_var *= 2.5

        asp = float((det.diagnostics or {}).get("ellipse_aspect", 1.0))
        size_factor = min(1.5, max(0.35, det.apparent_height_px / 14.0))
        vote_w = max(0.05, det.confidence * size_factor * (0.50 if asp < 0.60 else 1.0))

        if match is None:
            tid = f"T-{self._next_id:04d}"
            self._next_id += 1
            entry = TargetRegistryEntry(
                target_id=tid,
                category=det.category,
                report_code=det.report_code,
                world_x_m=loc.world_x_m,
                world_z_m=loc.world_z_m,
                position_uncertainty_m=loc.position_uncertainty_m,
                recognition_confidence=det.confidence,
                localization_confidence=loc.localization_confidence,
                observation_count=1,
                first_seen_s=det.timestamp_s,
                last_seen_s=det.timestamp_s,
                cameras_seen=[det.camera_name],
                code_votes={det.report_code: 1},
                code_weighted_votes={det.report_code: vote_w},
                inferred_surface_normal_xz=loc.inferred_surface_normal_xz,
                last_robot_distance_m=loc.distance_to_robot_m,
                ring_sequence=det.ring_sequence,
                distinct_viewpoint_count=1,
                _last_view_pose_xz=(float(robot_x_m), float(robot_z_m)),
                _last_view_height_px=int(det.apparent_height_px),
                _weight_sum=inv_var,
                _wx_sum=loc.world_x_m * inv_var,
                _wz_sum=loc.world_z_m * inv_var,
            )
            self._entries[tid] = entry
        else:
            entry = match
            moved_view = math.hypot(robot_x_m - entry._last_view_pose_xz[0], robot_z_m - entry._last_view_pose_xz[1]) >= 0.015
            new_cam = det.camera_name not in entry.cameras_seen
            px_delta = abs(int(det.apparent_height_px) - entry._last_view_height_px) >= 2
            is_independent_view = moved_view or new_cam or px_delta
            if is_independent_view:
                entry.distinct_viewpoint_count += 1
                entry._last_view_pose_xz = (float(robot_x_m), float(robot_z_m))
                entry._last_view_height_px = int(det.apparent_height_px)
            # Downweight stationary redundant identical frames so localization uncertainty isn't artificially halved
            eff_inv_var = inv_var if is_independent_view else (inv_var * 0.25)
            eff_vote_w = vote_w if is_independent_view else (vote_w * 0.45)

            entry.observation_count += 1
            entry.last_seen_s = det.timestamp_s
            if new_cam:
                entry.cameras_seen.append(det.camera_name)
            entry.code_votes[det.report_code] = entry.code_votes.get(det.report_code, 0) + 1
            entry.code_weighted_votes[det.report_code] = (
                entry.code_weighted_votes.get(det.report_code, 0.0) + eff_vote_w
            )
            entry.report_code = max(entry.code_weighted_votes.items(), key=lambda kv: kv[1])[0]
            if det.ring_sequence and entry.report_code == det.report_code:
                entry.ring_sequence = det.ring_sequence

            # Freeze already-transmitted / penalized target coordinates so trailing corridor views never drift logs
            if entry.status != RegistryStatus.TRANSMITTED and entry.report_outcome != "observed_penalty":
                entry._weight_sum += eff_inv_var
                entry._wx_sum += loc.world_x_m * eff_inv_var
                entry._wz_sum += loc.world_z_m * eff_inv_var
                entry.world_x_m = entry._wx_sum / entry._weight_sum
                entry.world_z_m = entry._wz_sum / entry._weight_sum
                # Fused uncertainty shrinks with corroborating independent views down to 8mm floor
                entry.position_uncertainty_m = max(0.008, min(0.10, 1.0 / math.sqrt(entry._weight_sum)))
                entry.recognition_confidence = max(
                    entry.recognition_confidence, 0.55 * entry.recognition_confidence + 0.45 * det.confidence
                )
                entry.localization_confidence = max(
                    0.05, min(1.0, 1.0 - (entry.position_uncertainty_m / 0.09))
                )
                # Average surface normal unit vector
                nx = 0.6 * entry.inferred_surface_normal_xz[0] + 0.4 * loc.inferred_surface_normal_xz[0]
                nz = 0.6 * entry.inferred_surface_normal_xz[1] + 0.4 * loc.inferred_surface_normal_xz[1]
                nlen = math.hypot(nx, nz)
                if nlen > 1e-6:
                    entry.inferred_surface_normal_xz = (nx / nlen, nz / nlen)
            entry.last_robot_distance_m = math.hypot(entry.world_x_m - robot_x_m, entry.world_z_m - robot_z_m)

        self._refresh_entry_status(entry)
        return entry

    def refresh_distances(self, robot_x_m: float, robot_z_m: float) -> None:
        """Update robot-to-target distance and eligibility across active targets."""
        for entry in self._entries.values():
            entry.last_robot_distance_m = math.hypot(entry.world_x_m - robot_x_m, entry.world_z_m - robot_z_m)
            self._refresh_entry_status(entry)

    def _refresh_entry_status(self, entry: TargetRegistryEntry) -> None:
        if entry.report_outcome == "observed_penalty" or entry.rescue_state_outcome == "penalized":
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
            entry.reporting_eligible = False
            entry.last_rejection_reason = "penalized_suppressed"
            return

        if entry.status == RegistryStatus.TRANSMITTED or entry.transmitted_count > 0:
            entry.status = RegistryStatus.TRANSMITTED
            entry.reporting_eligible = False
            return

        if entry.code_weighted_votes:
            total_w = sum(entry.code_weighted_votes.values())
            top_w = entry.code_weighted_votes.get(entry.report_code, 0.0)
            vote_purity = top_w / max(1e-6, total_w)
        else:
            total_votes = sum(entry.code_votes.values())
            top_votes = entry.code_votes.get(entry.report_code, 0)
            vote_purity = top_votes / float(max(1, total_votes))

        if entry.observation_count >= 3 and vote_purity < 0.60:
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
            entry.reporting_eligible = False
            entry.last_rejection_reason = f"unstable_votes(purity={vote_purity:.2f})"
            return

        if entry.category == "victim" and entry.observation_count >= 2 and entry.observation_count < 4 and getattr(entry, "distinct_viewpoint_count", 2) < 1:
            entry.status = RegistryStatus.OBSERVED
            entry.reporting_eligible = False
            entry.last_rejection_reason = "awaiting_independent_view"
            return

        confirmed = entry.observation_count >= self.confirm_observations and vote_purity >= 0.65
        if not confirmed:
            entry.status = (
                RegistryStatus.NEWLY_DETECTED if entry.observation_count == 1 else RegistryStatus.OBSERVED
            )
            entry.reporting_eligible = False
            entry.last_rejection_reason = "awaiting_temporal_confirmation"
            return

        # Eligible only if confidence, uncertainty, and proximity criteria are satisfied
        min_recog = (
            COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE
            if entry.category == "cognitive_target"
            else REPORT_MIN_RECOG_CONFIDENCE
        )
        eligible = (
            entry.recognition_confidence >= min_recog
            and entry.localization_confidence >= REPORT_MIN_LOC_CONFIDENCE
            and entry.position_uncertainty_m <= REPORT_MAX_POSITION_UNCERTAINTY_M
            and entry.last_robot_distance_m <= VICTIM_REPORT_MAX_DIST_M
        )
        entry.reporting_eligible = eligible
        entry.status = RegistryStatus.ELIGIBLE if eligible else RegistryStatus.CONFIRMED
        if not eligible:
            if entry.last_robot_distance_m > VICTIM_REPORT_MAX_DIST_M:
                entry.last_rejection_reason = f"outside_9cm_radius({entry.last_robot_distance_m:.3f}m)"
            elif entry.position_uncertainty_m > REPORT_MAX_POSITION_UNCERTAINTY_M:
                entry.last_rejection_reason = f"high_pos_uncertainty({entry.position_uncertainty_m:.3f}m)"
            elif entry.recognition_confidence < min_recog:
                entry.last_rejection_reason = (
                    f"low_recog_confidence({entry.recognition_confidence:.2f}<{min_recog:.2f})"
                )
            else:
                entry.last_rejection_reason = "low_confidence"
        else:
            entry.last_rejection_reason = None

    def mark_transmitted(self, target_id: str, sim_time_s: float) -> None:
        """Mark target as transmitted (do NOT assume supervisor accepted without proof)."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.transmitted_count += 1
        entry.last_transmitted_s = float(sim_time_s)
        entry.reporting_eligible = False
        entry.status = RegistryStatus.TRANSMITTED

    def mark_rejected(self, target_id: str, reason: str) -> None:
        entry = self._entries.get(target_id)
        if entry is None:
            return
        if entry.status != RegistryStatus.TRANSMITTED:
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
        entry.reporting_eligible = False
        entry.last_rejection_reason = reason

    def mark_dry_run_completed(self, target_id: str) -> None:
        """Mark target evaluated in dry-run rescue cycle without emitting or claiming TRANSMITTED."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.dry_run_completed = True
        entry.rescue_state_outcome = "dry_run_success"
        entry.report_outcome = "dry_run"
        entry.schedule_status = "dry_run_success"
        entry.schedule_skip_reason = None
        entry.last_rejection_reason = "dry_run_evaluated"

    def mark_report_outcome(
        self,
        target_id: str,
        outcome: str,
        score_delta: Optional[float] = None,
    ) -> None:
        """Record observable supervisor outcome distinctly (gain vs penalty vs unverified)."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.report_outcome = str(outcome)
        entry.observed_score_delta = score_delta
        if outcome == "observed_penalty":
            entry.rescue_state_outcome = "penalized"
            entry.schedule_status = "penalized"
            entry.schedule_skip_reason = "observed_score_penalty"
            entry.reporting_eligible = False
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
            entry.last_rejection_reason = "penalized_suppressed"
            self._penalized_positions.append((entry.category, entry.world_x_m, entry.world_z_m))
        elif outcome == "positive_score_gain":
            entry.rescue_state_outcome = "reported_gain"
            entry.schedule_status = "reported_gain"
            entry.schedule_skip_reason = None
        elif outcome == "unverified":
            entry.rescue_state_outcome = "reported_unverified"
            entry.schedule_status = "reported_unverified"

    def mark_close_range_confirmed(self, target_id: str, sim_time_s: float) -> None:
        entry = self._entries.get(target_id)
        if entry is not None:
            entry.close_range_confirmed_s = float(sim_time_s)

    def mark_reacquire_scanned(
        self,
        target_id: str,
        reason: Optional[str] = None,
        tile: Optional[Tuple[int, int]] = None,
        sim_time_s: Optional[float] = None,
    ) -> None:
        """Record bounded active reacquisition attempt and viewpoint tile for unconfirmed candidates."""
        entry = self._entries.get(target_id)
        if entry is not None:
            entry.reacquire_scanned = True
            if tile is not None and tile not in entry.reacquire_positions:
                entry.reacquire_positions.append(tile)
            if sim_time_s is not None:
                entry.last_reacquire_sim_s = float(sim_time_s)
            if reason is not None:
                entry.reacquire_reason = reason

    def record_scheduler_status(self, target_id: str, status: str, reason: Optional[str] = None) -> None:
        """Record the latest scheduler disposition / skip reason for summary diagnostics."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.schedule_status = str(status)
        entry.schedule_skip_reason = reason

    def get_promising_unconfirmed_targets(
        self,
        now_s: float,
        max_age_s: float = 8.0,
        current_tile: Optional[Tuple[int, int]] = None,
        allow_revisit_new_viewpoint: bool = False,
        include_ambiguous_victims: bool = False,
    ) -> List[TargetRegistryEntry]:
        """Return single/weak-observation (or endgame ambiguous-vote) candidates for bounded reacquisition."""
        candidates: List[TargetRegistryEntry] = []
        for entry in self._entries.values():
            if entry.report_outcome == "observed_penalty" or entry.status == RegistryStatus.TRANSMITTED:
                continue
            if entry.status == RegistryStatus.NEWLY_DETECTED:
                pass
            elif (
                include_ambiguous_victims
                and allow_revisit_new_viewpoint
                and entry.status == RegistryStatus.AMBIGUOUS_OR_REJECTED
                and entry.category == "victim"
                and entry.observation_count >= 3
                and entry.localization_confidence >= 0.70
                and entry.position_uncertainty_m <= 0.030
            ):
                total_v = sum(entry.code_votes.values()) or entry.observation_count
                top_v = entry.code_votes.get(entry.report_code, 0)
                if (top_v / float(max(1, total_v))) < 0.45:
                    continue
            else:
                continue
            if not allow_revisit_new_viewpoint:
                if entry.reacquire_scanned:
                    continue
                if (now_s - entry.last_seen_s) > max_age_s:
                    continue
            else:
                if len(entry.reacquire_positions) >= 2:
                    continue
                if current_tile is not None and current_tile in entry.reacquire_positions:
                    continue
                if (now_s - entry.last_reacquire_sim_s) < 6.0 and entry.reacquire_scanned:
                    continue
            min_loc_eff = 0.22 if allow_revisit_new_viewpoint else 0.35
            if entry.recognition_confidence < 0.48 or entry.localization_confidence < min_loc_eff:
                continue
            if entry.last_robot_distance_m > 0.48:
                continue
            candidates.append(entry)
        candidates.sort(
            key=lambda e: e.recognition_confidence * max(0.35, e.localization_confidence) + (0.25 if e.observation_count >= 3 else 0.0),
            reverse=True,
        )
        return candidates

    def mark_deferred(
        self,
        target_id: str,
        failed_tile: Optional[Tuple[int, int]],
        current_visited_count: int,
        sim_time_s: float,
        reason: str,
        cooldown_s: float = 12.0,
        best_hops: int = 999,
    ) -> None:
        """Defer target after a failed approach so other targets/tiles can be explored first."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        if failed_tile is not None and failed_tile not in entry.failed_approach_tiles:
            entry.failed_approach_tiles.append(failed_tile)
        if reason and reason not in entry.failed_reasons:
            entry.failed_reasons.append(reason)
        entry.deferred_until_visited_count = int(current_visited_count)
        entry.deferred_until_sim_s = float(sim_time_s) + max(0.0, float(cooldown_s))
        entry.deferred_obs_count = int(entry.observation_count)
        entry.deferred_loc_conf = float(entry.localization_confidence)
        entry.deferred_recog_conf = float(entry.recognition_confidence)
        entry.deferred_best_hops = int(best_hops)
        entry.rescue_state_outcome = "deferred"
        entry.last_rejection_reason = reason

    def mark_aborted(self, target_id: str, reason: str) -> None:
        """Mark target rescue attempt aborted cleanly while preserving observation history."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.approach_aborted = True
        entry.rescue_state_outcome = "aborted"
        if reason and reason not in entry.failed_reasons:
            entry.failed_reasons.append(reason)
        entry.last_rejection_reason = reason

    def entries(self) -> List[TargetRegistryEntry]:
        return list(self._entries.values())

    def get(self, target_id: str) -> Optional[TargetRegistryEntry]:
        return self._entries.get(target_id)

    def clear(self) -> None:
        self._entries.clear()


# ==========================================================================
# Module: rescue_bot/terrain.py
# ==========================================================================
TERRAIN_TO_MAP_SYMBOL: Dict[TerrainType, str] = {
    TerrainType.UNKNOWN: MAP_SYMBOLS["unknown"],
    TerrainType.NORMAL: MAP_SYMBOLS["unknown"],
    TerrainType.TRAP: MAP_SYMBOLS["hole"],
    TerrainType.SWAMP: MAP_SYMBOLS["swamp"],
    TerrainType.CHECKPOINT: MAP_SYMBOLS["checkpoint"],
    TerrainType.PASSAGE_BLUE: MAP_SYMBOLS["passage_1_2"],
    TerrainType.PASSAGE_YELLOW: MAP_SYMBOLS["passage_1_3"],
    TerrainType.PASSAGE_GREEN: MAP_SYMBOLS["passage_1_4"],
    TerrainType.PASSAGE_PURPLE: MAP_SYMBOLS["passage_2_3"],
    TerrainType.PASSAGE_ORANGE: MAP_SYMBOLS["passage_2_4"],
    TerrainType.PASSAGE_RED: MAP_SYMBOLS["passage_3_4"],
}


@dataclass(frozen=True)
class TerrainReading:
    """Classified floor tile beneath the robot's forward-mounted ground colour sensor."""

    terrain: TerrainType
    map_symbol: str
    confidence: float
    r: int
    g: int
    b: int
    hue_deg: float
    saturation: float
    value: float
    recommended_speed_rad_s: float
    is_hazard: bool
    trap_confirmed: bool = False
    hazard_reason: str = ""
    checkpoint_confirmed: bool = False
    terrain_reason: str = ""


def classify_rgb(r: int, g: int, b: int) -> Tuple[TerrainType, float]:
    """Classify an 8-bit ground RGB reading against Erebus v26.1 worldTile/MapAnswer materials.

    Supports both unlit linear diffuse colors and Webots gamma/lighting-scaled values:
    - Trap / Black Hole (`trap TRUE`): rim `0.05 0.05 0.05`, shadowed pit `0.3 0.3 0.3`
    - Swamp (`swamp TRUE`): ochre/brown `0.5176 0.3922 0.1922` (moderate sat, R-B ~ 65-95)
    - Checkpoint (`checkpoint TRUE`): `CorrodedMetal` mottled metallic/rust (`max_c` <= 140 or tarnished chroma spread >= 6)
    - Normal floor (`tileColor 0.635 0.635 0.635`): uniform neutral grey/white (`(152,152,152)` custom shadow, `(162,162,162)` linear, `(249,249,249)` lit)
    - Passages (`MapAnswer.py`): Blue, Yellow, Green, Purple, Orange, Red
    """
    ri = max(0, min(255, int(r)))
    gi = max(0, min(255, int(g)))
    bi = max(0, min(255, int(b)))
    hue, sat, val = rgb_to_hsv_deg(ri, gi, bi)

    max_c = max(ri, gi, bi)
    min_c = min(ri, gi, bi)
    chroma_span = max_c - min_c
    spread = ri - bi  # Distinguishes ochre swamp (spread ~65-95) from vivid orange passage (spread >= 135)

    # 1. Black hole / pit trap: very low brightness, low saturation
    if max_c <= 95 and sat <= 0.45:
        conf = min(1.0, max(0.60, (98.0 - max_c) / 60.0))
        return TerrainType.TRAP, conf

    # 2. Chromatic tiles (passages + ochre swamp)
    if sat >= 0.30:
        # Green passage / unhidden green start tile
        if 80.0 <= hue <= 160.0 and sat >= 0.40 and val >= 0.25:
            return TerrainType.PASSAGE_GREEN, min(1.0, 0.5 + 0.5 * sat)

        # Blue passage (1 <-> 2)
        if 195.0 <= hue <= 255.0 and sat >= 0.42 and val >= 0.25:
            return TerrainType.PASSAGE_BLUE, min(1.0, 0.5 + 0.5 * sat)

        # Purple passage (2 <-> 3)
        if 255.0 < hue <= 332.0 and sat >= 0.35 and val >= 0.22:
            return TerrainType.PASSAGE_PURPLE, min(1.0, 0.5 + 0.5 * sat)

        # Red passage (3 <-> 4)
        if (hue <= 18.0 or hue > 332.0) and sat >= 0.42 and val >= 0.30:
            return TerrainType.PASSAGE_RED, min(1.0, 0.5 + 0.5 * sat)

        # Yellow vs Orange vs Swamp in [18 deg, 80 deg]
        if 18.0 < hue <= 80.0 and ri >= gi - 15 and gi > bi:
            # Orange passage (`0.9, 0.6, 0.1`): very high R-B spread even under bright gamma/light
            if hue <= 56.0 and spread >= 125 and (sat >= 0.52 or val >= 0.88):
                return TerrainType.PASSAGE_ORANGE, min(1.0, 0.55 + 0.45 * sat)

            # Yellow passage (`0.9, 0.9, 0.1`): near-equal R and G, R-B >= 120
            if 48.0 <= hue <= 80.0 and abs(ri - gi) <= 35 and spread >= 110:
                return TerrainType.PASSAGE_YELLOW, min(1.0, 0.55 + 0.45 * sat)

            # Swamp (`0.5176, 0.3922, 0.1922`): warm ochre brown, strictly R > G > B, moderate spread
            if 18.0 < hue <= 50.0 and ri > gi > bi and 35 <= spread < 125 and val >= 0.30:
                return TerrainType.SWAMP, min(1.0, 0.60 + 0.40 * sat)

    # 3. CorrodedMetal checkpoint vs Uniform matte Normal floor
    # Genuine uniform grey normal flooring (e.g. custom shaded (152,152,152), (162,162,162), (249,249,249))
    # has nearly zero saturation & zero R/G/B channel spread.
    if max_c >= 145 and sat < 0.042 and chroma_span <= 5:
        return TerrainType.NORMAL, 0.90

    # Oxidized/tarnished CorrodedMetal: warm/tarnished bronze-grey tint with RGB spread, or darkened metallic pits <= 144
    if (
        (95 < max_c <= 215 and 0.045 <= sat < 0.34 and chroma_span >= 6)
        or (95 < max_c <= 195 and 0.30 <= sat < 0.52 and spread < 52 and chroma_span >= 8)
        or (122 <= max_c <= 172 and chroma_span >= 4 and sat >= 0.028 and (ri - bi) >= 2)
        or (95 < max_c <= 144 and (chroma_span >= 3 or max_c <= 138))
    ):
        conf = min(0.92, max(0.68, 0.68 + chroma_span / 60.0))
        return TerrainType.CHECKPOINT, conf

    if max_c >= 143 and sat < 0.30:
        return TerrainType.NORMAL, 0.88

    # Low-saturation dark fallback
    if val <= 0.36:
        return TerrainType.TRAP, 0.55
    return TerrainType.UNKNOWN, 0.35


class TerrainClassifier:
    """Stateful terrain tracker supporting adaptive speed selection and trap confirmation."""

    def __init__(self, sensors: SensorSuite, max_wheel_speed_rad_s: float = 6.28) -> None:
        self.sensors = sensors
        self.max_wheel_speed_rad_s = max_wheel_speed_rad_s
        self.counts: Dict[TerrainType, int] = {t: 0 for t in TerrainType}
        self.last_reading: Optional[TerrainReading] = None
        self.known_traps: List[Tuple[float, float]] = []
        self.swamp_entries: int = 0
        self.checkpoint_entries: int = 0
        self.trap_detections: int = 0
        self._prev_terrain: TerrainType = TerrainType.UNKNOWN
        self._prev_trap_confirmed: bool = False
        self._prev_checkpoint_confirmed: bool = False

        # Temporal confirmation & standalone calibrated vertical baseline
        self._colour_trap_steps: int = 0
        self._cp_confirm_steps: int = 0
        self._recent_floor_window: List[Tuple[int, int, TerrainType]] = []
        self._y_filt: Optional[float] = None
        self._y_ground: Optional[float] = None
        self._y_samples: int = 0
        self._y_drop_steps: int = 0

    def reset_vertical_baseline(self, y_val: Optional[float] = None) -> None:
        """Reset vertical GPS baseline and confirmation counters (e.g. after LoP relocation)."""
        self._y_filt = y_val
        self._y_ground = y_val
        self._y_samples = 1 if y_val is not None else 0
        self._y_drop_steps = 0
        self._colour_trap_steps = 0
        self._cp_confirm_steps = 0
        self._prev_checkpoint_confirmed = False
        self._recent_floor_window.clear()

    def _update_vertical_drop(self, gps_y: Optional[float]) -> Tuple[bool, str]:
        """Filter vertical GPS fluctuations against calibrated floor height before flagging a drop."""
        if gps_y is None:
            return False, ""
        if self._y_filt is None or self._y_ground is None or self._y_samples == 0:
            self._y_filt = gps_y
            self._y_ground = gps_y
            self._y_samples = 1
            self._y_drop_steps = 0
            return False, ""

        self._y_filt = self._y_filt + LOCALIZATION_GPS_Y_ALPHA * (gps_y - self._y_filt)
        if self._y_samples < 10:
            if abs(gps_y - self._y_ground) <= 0.010:
                self._y_samples += 1
                self._y_ground += (gps_y - self._y_ground) / float(self._y_samples)
        elif abs(gps_y - self._y_ground) <= 0.005 and self._y_drop_steps == 0:
            self._y_ground += LOCALIZATION_GPS_Y_BASELINE_ALPHA * (gps_y - self._y_ground)

        drop_m = max(0.0, self._y_ground - self._y_filt)
        if drop_m >= TRAP_DROP_DELTA_M:
            self._y_drop_steps += 1
        else:
            self._y_drop_steps = 0

        confirmed = self._y_drop_steps >= TRAP_DROP_CONFIRM_STEPS
        detail = (
            f"gps_vertical_drop(raw_y={gps_y:.4f}m, filt_y={self._y_filt:.4f}m, "
            f"base_y={self._y_ground:.4f}m, drop={drop_m:.4f}m, "
            f"frames={self._y_drop_steps}/{TRAP_DROP_CONFIRM_STEPS})"
        )
        return confirmed, detail

    def recommended_speed(self, terrain: TerrainType) -> float:
        """Return safe recommended wheel velocity (rad/s) for `terrain`."""
        speed = TERRAIN_SPEED_PROFILE_RAD_S.get(terrain, 4.0)
        return max(0.0, min(self.max_wheel_speed_rad_s, speed))

    def classify_colour(
        self,
        colour: Optional[ColourReading],
        gps_y: Optional[float] = None,
        drop_confirmed: Optional[bool] = None,
        drop_detail: str = "",
    ) -> TerrainReading:
        """Classify ground colour with temporal trap confirmation and calibrated vertical drop check."""
        local_drop, local_drop_detail = self._update_vertical_drop(gps_y)
        drop_active = drop_confirmed if drop_confirmed is not None else local_drop

        if colour is None and not drop_active:
            self._colour_trap_steps = 0
            reading = TerrainReading(
                terrain=TerrainType.UNKNOWN,
                map_symbol=TERRAIN_TO_MAP_SYMBOL[TerrainType.UNKNOWN],
                confidence=0.0,
                r=0,
                g=0,
                b=0,
                hue_deg=0.0,
                saturation=0.0,
                value=0.0,
                recommended_speed_rad_s=self.recommended_speed(TerrainType.UNKNOWN),
                is_hazard=False,
                trap_confirmed=False,
                hazard_reason="",
            )
            self.counts[TerrainType.UNKNOWN] += 1
            self._prev_trap_confirmed = False
            self.last_reading = reading
            return reading

        if colour is not None:
            r, g, b = colour.r, colour.g, colour.b
            h, s, v = colour.hue_deg, colour.saturation, colour.value
            terrain, conf = classify_rgb(r, g, b)
        else:
            r, g, b = 0, 0, 0
            h, s, v = 0.0, 0.0, 0.0
            terrain, conf = TerrainType.UNKNOWN, 0.0

        trap_confirmed = False
        is_hazard = False
        hazard_reason = ""
        rec_speed = self.recommended_speed(terrain)

        if terrain == TerrainType.TRAP:
            self._colour_trap_steps += 1
            if drop_active or self._colour_trap_steps >= TRAP_COLOUR_CONFIRM_STEPS:
                trap_confirmed = True
                is_hazard = True
                rec_speed = 0.0
                if drop_active:
                    hazard_reason = drop_detail or local_drop_detail
                else:
                    hazard_reason = (
                        f"colour_confirmed(RGB=({r},{g},{b}), max={max(r, g, b)}, "
                        f"frames={self._colour_trap_steps}/{TRAP_COLOUR_CONFIRM_STEPS})"
                    )
            else:
                # Pending frame 1: slow cautiously without triggering false stop or polluting trap map
                rec_speed = min(self.max_wheel_speed_rad_s, TRAP_PENDING_SPEED_RAD_S)
                hazard_reason = (
                    f"colour_pending(RGB=({r},{g},{b}), "
                    f"frames={self._colour_trap_steps}/{TRAP_COLOUR_CONFIRM_STEPS})"
                )
        else:
            self._colour_trap_steps = 0
            if drop_active:
                terrain = TerrainType.TRAP
                conf = 1.0
                trap_confirmed = True
                is_hazard = True
                rec_speed = 0.0
                hazard_reason = drop_detail or local_drop_detail

        checkpoint_confirmed = False
        terrain_reason = f"rgb=({r},{g},{b})->{terrain.value}"
        if colour is not None and not is_hazard:
            chroma_span = max(r, g, b) - min(r, g, b)
            self._recent_floor_window.append((max(r, g, b), chroma_span, terrain))
            if len(self._recent_floor_window) > 12:
                self._recent_floor_window.pop(0)

            if terrain == TerrainType.CHECKPOINT:
                self._cp_confirm_steps += 1
                cp_in_win = sum(1 for _m, _sp, tt in self._recent_floor_window if tt == TerrainType.CHECKPOINT)
                v_vals = [m for m, _sp, _tt in self._recent_floor_window]
                tex_span = (max(v_vals) - min(v_vals)) if v_vals else 0
                if self._cp_confirm_steps >= 2 or cp_in_win >= 2:
                    checkpoint_confirmed = True
                    terrain_reason = (
                        f"cp_confirmed(steps={self._cp_confirm_steps},win={cp_in_win},"
                        f"tex_span={tex_span},chroma={chroma_span},RGB=({r},{g},{b}))"
                    )
                else:
                    terrain_reason = f"cp_pending_1_of_2(RGB=({r},{g},{b}),chroma={chroma_span})"
            else:
                self._cp_confirm_steps = 0
                # Detect textured neutral CorrodedMetal across the 12-frame (~3.6 cm) floor window when
                # brightness fluctuates cleanly with dark metallic dips (uniform 152,152,152 has span=0, dips=0).
                if terrain in (TerrainType.NORMAL, TerrainType.UNKNOWN) and len(self._recent_floor_window) >= 4:
                    v_vals = [m for m, _sp, _tt in self._recent_floor_window[-12:]]
                    tex_span = max(v_vals) - min(v_vals)
                    dark_dips = sum(1 for mv in v_vals if mv <= 143)
                    if tex_span >= 12 and dark_dips >= 2 and min(v_vals) <= 143 and max(r, g, b) <= 170:
                        terrain = TerrainType.CHECKPOINT
                        conf = 0.72
                        checkpoint_confirmed = True
                        rec_speed = self.recommended_speed(TerrainType.CHECKPOINT)
                        terrain_reason = f"cp_texture_var(span={tex_span},dips={dark_dips},RGB=({r},{g},{b}))"
        else:
            self._cp_confirm_steps = 0

        self.counts[terrain] = self.counts.get(terrain, 0) + 1
        if terrain != self._prev_terrain:
            if terrain == TerrainType.SWAMP:
                self.swamp_entries += 1
            self._prev_terrain = terrain

        if checkpoint_confirmed and not self._prev_checkpoint_confirmed:
            self.checkpoint_entries += 1
        self._prev_checkpoint_confirmed = checkpoint_confirmed

        if trap_confirmed and not self._prev_trap_confirmed:
            self.trap_detections += 1
        self._prev_trap_confirmed = trap_confirmed

        reading = TerrainReading(
            terrain=terrain,
            map_symbol=TERRAIN_TO_MAP_SYMBOL[terrain],
            confidence=conf,
            r=r,
            g=g,
            b=b,
            hue_deg=h,
            saturation=s,
            value=v,
            recommended_speed_rad_s=rec_speed,
            is_hazard=is_hazard,
            trap_confirmed=trap_confirmed,
            hazard_reason=hazard_reason,
            checkpoint_confirmed=checkpoint_confirmed,
            terrain_reason=terrain_reason,
        )
        self.last_reading = reading
        return reading

    def classify_current(
        self,
        drop_confirmed: Optional[bool] = None,
        drop_detail: str = "",
    ) -> TerrainReading:
        """Read current floor colour + GPS Y from SensorSuite and classify."""
        colour = self.sensors.read_colour()
        gps = self.sensors.read_gps()
        gps_y = gps.y if gps is not None else None
        return self.classify_colour(colour, gps_y=gps_y, drop_confirmed=drop_confirmed, drop_detail=drop_detail)

    def record_trap_position(
        self,
        x: float,
        z: float,
        min_sep_m: float = 0.08,
        force: bool = False,
    ) -> bool:
        """Remember a confirmed trap location `(x, z)`, refusing unconfirmed transient events."""
        if not force and not (self.last_reading is not None and self.last_reading.trap_confirmed):
            return False
        for kx, kz in self.known_traps:
            if ((kx - x) ** 2 + (kz - z) ** 2) ** 0.5 < min_sep_m:
                return False
        self.known_traps.append((x, z))
        return True


# ==========================================================================
# Module: rescue_bot/obstacle_detection.py
# ==========================================================================
@dataclass(frozen=True)
class DirectionReading:
    """Range reading and wall/open classification for one direction."""

    distance_m: Optional[float]
    status: str  # "wall", "open", "uncertain", "unknown"
    is_blocked: bool
    is_open: bool
    confidence: float


@dataclass(frozen=True)
class ObstacleObservation:
    """Complete multi-directional wall, obstacle, and corridor-centering observation."""

    source: str
    front: DirectionReading
    left: DirectionReading
    back: DirectionReading
    right: DirectionReading
    front_left_diag_m: Optional[float]
    front_right_diag_m: Optional[float]
    corridor_centering_bias_rad: float  # +turn left (CCW) or -turn right (CW) toward corridor center
    yaw_rad: Optional[float]


class ObstacleObserver:
    """Sensor-agnostic wall/passage observer supporting both LiDAR+IMU and IR+Gyro profiles."""

    def __init__(self, hal: RobotHAL, sensors: SensorSuite) -> None:
        self.hal = hal
        self.sensors = sensors

    def _thresholds(self, source: str) -> Tuple[float, float]:
        if source == "lidar":
            return OBSTACLE_WALL_MAX_LIDAR_M, OBSTACLE_OPEN_MIN_LIDAR_M
        return OBSTACLE_WALL_MAX_IR_M, OBSTACLE_OPEN_MIN_IR_M

    def _classify_distance(self, dist: Optional[float], wall_max: float, open_min: float) -> DirectionReading:
        if dist is None:
            return DirectionReading(None, "unknown", False, False, 0.0)
        if dist <= wall_max:
            conf = min(1.0, max(0.65, (wall_max - dist) / max(wall_max, 1e-6) + 0.60))
            return DirectionReading(dist, "wall", True, False, conf)
        if dist >= open_min:
            conf = min(1.0, max(0.65, (dist - open_min) / 0.25 + 0.65))
            return DirectionReading(dist, "open", False, True, conf)
        return DirectionReading(dist, "uncertain", False, False, 0.40)

    def _compute_centering_bias(
        self,
        left: DirectionReading,
        right: DirectionReading,
        source: str,
        diag_bias_rad: float = 0.0,
    ) -> float:
        """Compute small heading trim (rad) keeping the robot centered inside narrow corridors."""
        l_d = left.distance_m
        r_d = right.distance_m
        lat_bias = 0.0
        if l_d is not None and r_d is not None:
            # Only center against nearby lateral walls (ignore wide open side rooms)
            wall_cap = 0.100 if source == "lidar" else 0.115
            left_near = l_d <= wall_cap
            right_near = r_d <= wall_cap
            if left_near and right_near:
                # If left is closer than right (l_d < r_d), steer RIGHT (-yaw): gain*(l_d - r_d) < 0
                gain = 1.6 if source == "lidar" else 0.75
                lat_bias = max(-0.18, min(0.18, gain * (l_d - r_d)))
            else:
                nominal = 0.055 if source == "lidar" else 0.058
                if left_near and l_d < nominal - 0.008:
                    gain = 1.4 if source == "lidar" else 0.70
                    lat_bias = max(-0.14, min(0.0, gain * (l_d - nominal)))
                elif right_near and r_d < nominal - 0.008:
                    gain = 1.4 if source == "lidar" else 0.70
                    lat_bias = min(0.14, max(0.0, gain * (nominal - r_d)))
        return max(-0.20, min(0.20, lat_bias + diag_bias_rad))

    def observe(self) -> ObstacleObservation:
        """Sample LiDAR or IR range sensors and produce unified ObstacleObservation."""
        orient = self.sensors.read_orientation()
        yaw_rad = orient.yaw if orient is not None else None

        scan = self.sensors.read_lidar()
        if scan is not None:
            # Project LiDAR rays onto the robot's ~8.0 cm footprint corridor (+protruding front cameras)
            f_eff = scan.get_corridor_clearance(0.0, half_width_m=0.040, max_angle_deg=55.0)
            l_dist = scan.get_sector_min(90.0, 14.0)
            b_dist = scan.get_corridor_clearance(180.0, half_width_m=0.040, max_angle_deg=55.0)
            r_dist = scan.get_sector_min(-90.0, 14.0)
            fl_diag = scan.get_sector_min(38.0, 10.0)
            fr_diag = scan.get_sector_min(-38.0, 10.0)
            w_max, o_min = self._thresholds("lidar")

            front = self._classify_distance(f_eff, w_max, o_min)
            left = self._classify_distance(l_dist, w_max, o_min)
            back = self._classify_distance(b_dist, w_max, o_min)
            right = self._classify_distance(r_dist, w_max, o_min)
            diag_bias = 0.0
            if fl_diag is not None and fl_diag < 0.056 and (fr_diag is None or fl_diag < fr_diag - 0.004):
                diag_bias = max(-0.14, min(0.0, 2.8 * (fl_diag - 0.056)))
            elif fr_diag is not None and fr_diag < 0.056 and (fl_diag is None or fr_diag < fl_diag - 0.004):
                diag_bias = min(0.14, max(0.0, 2.8 * (0.056 - fr_diag)))
            return ObstacleObservation(
                source="lidar",
                front=front,
                left=left,
                back=back,
                right=right,
                front_left_diag_m=fl_diag,
                front_right_diag_m=fr_diag,
                corridor_centering_bias_rad=self._compute_centering_bias(left, right, "lidar", diag_bias_rad=diag_bias),
                yaw_rad=yaw_rad,
            )

        ir: Dict[str, float] = self.sensors.read_distance_sensors()
        if ir:
            w_max, o_min = self._thresholds("ir_sensors")

            def _min_of(*names: str) -> Optional[float]:
                vals = [ir[n] for n in names if n in ir]
                return min(vals) if vals else None

            if any(k in ir for k in ("ps0", "ps2", "ps5", "ps7")):
                assess = self.sensors.assess_ir_front_hazard(front_stop_thresh_m=w_max)
                b_raw = _min_of("ps3", "ps4")

                front = self._classify_distance(assess.effective_front_m, w_max, o_min)
                left = self._classify_distance(assess.l_raw_m, w_max, o_min)
                # Diagonal rear IRs (ps3/ps4 at +-150 deg) see nearby side walls around ~0.077m;
                # use stricter rear-wall cutoff (0.070m) so side corridor walls do not look like rear walls.
                back = self._classify_distance(b_raw, min(w_max, 0.070), o_min)
                right = self._classify_distance(assess.r_raw_m, w_max, o_min)
                bias = self._compute_centering_bias(
                    left, right, "ir_sensors", diag_bias_rad=assess.centering_bias_rad
                )
                return ObstacleObservation(
                    source="ir_sensors",
                    front=front,
                    left=left,
                    back=back,
                    right=right,
                    front_left_diag_m=assess.fl_diag_m,
                    front_right_diag_m=assess.fr_diag_m,
                    corridor_centering_bias_rad=bias,
                    yaw_rad=yaw_rad,
                )

            vals = list(ir.values())
            front = self._classify_distance(vals[0] if vals else None, w_max, o_min)
            unk = DirectionReading(None, "unknown", False, False, 0.0)
            return ObstacleObservation(
                source="ir_custom",
                front=front,
                left=unk,
                back=unk,
                right=unk,
                front_left_diag_m=None,
                front_right_diag_m=None,
                corridor_centering_bias_rad=0.0,
                yaw_rad=yaw_rad,
            )

        unk = DirectionReading(None, "unknown", False, False, 0.0)
        return ObstacleObservation(
            source="none",
            front=unk,
            left=unk,
            back=unk,
            right=unk,
            front_left_diag_m=None,
            front_right_diag_m=None,
            corridor_centering_bias_rad=0.0,
            yaw_rad=yaw_rad,
        )

    def map_to_world_cardinals(
        self,
        obs: ObstacleObservation,
        heading_yaw_rad: Optional[float] = None,
    ) -> Dict[int, DirectionReading]:
        """Map robot-relative (front, left, back, right) readings to world cardinal indices.

        World cardinal convention matching Webots NUE and MazeMap:
        0 = NORTH (-Z, yaw=0), 1 = WEST (-X, yaw=+90deg), 2 = SOUTH (+Z, yaw=180deg), 3 = EAST (+X, yaw=-90deg).
        Only maps when yaw is within 25 deg of a cardinal axis to prevent diagonal cross-cell corruption.
        """
        yaw = heading_yaw_rad if heading_yaw_rad is not None else obs.yaw_rad
        if yaw is None:
            return {}
        # Compute nearest cardinal: N=0, W=1, S=2, E=3 (+CCW order: +90 deg steps)
        # yaw ~ 0 -> 0 (N), +pi/2 -> 1 (W), +-pi -> 2 (S), -pi/2 -> 3 (E)
        card_idx = int(round(wrap_angle_rad(yaw) / (math.pi / 2.0))) % 4
        card_yaw = wrap_angle_rad(card_idx * (math.pi / 2.0))
        if abs(wrap_angle_rad(yaw - card_yaw)) > math.radians(MAP_HEADING_ALIGN_TOL_DEG):
            return {}

        return {
            card_idx: obs.front,
            (card_idx + 1) % 4: obs.left,
            (card_idx + 2) % 4: obs.back,
            (card_idx + 3) % 4: obs.right,
        }

    def observe_settled(
        self,
        settle_steps: int = SENSOR_SETTLE_STEPS_AFTER_TURN,
        sample_steps: int = 2,
    ) -> ObstacleObservation:
        """Stop motors, wait for sensors/physics to settle after a turn, and return median-filtered reading."""
        self.hal.stop_motors()
        for _ in range(max(0, settle_steps)):
            self.hal.stop_motors()
            if not self.hal.step():
                return self.observe()

        samples: List[ObstacleObservation] = [self.observe()]
        for _ in range(max(0, sample_steps - 1)):
            self.hal.stop_motors()
            if not self.hal.step():
                break
            samples.append(self.observe())

        if len(samples) == 1:
            return samples[0]

        src = samples[-1].source
        w_max, o_min = self._thresholds("lidar" if src == "lidar" else "ir_sensors")

        def _combine_dir(attr: str, wall_cap: Optional[float] = None) -> DirectionReading:
            dists = [getattr(s, attr).distance_m for s in samples if getattr(s, attr).distance_m is not None]
            if not dists:
                return getattr(samples[-1], attr)
            med_d = float(median(dists))
            eff_w = min(w_max, wall_cap) if wall_cap is not None else w_max
            return self._classify_distance(med_d, eff_w, o_min)

        back_cap = 0.070 if src == "ir_sensors" else None
        front = _combine_dir("front")
        left = _combine_dir("left")
        back = _combine_dir("back", wall_cap=back_cap)
        right = _combine_dir("right")

        fl_vals = [s.front_left_diag_m for s in samples if s.front_left_diag_m is not None]
        fr_vals = [s.front_right_diag_m for s in samples if s.front_right_diag_m is not None]
        biases = [s.corridor_centering_bias_rad for s in samples]
        orient = self.sensors.read_orientation()

        return ObstacleObservation(
            source=src,
            front=front,
            left=left,
            back=back,
            right=right,
            front_left_diag_m=float(median(fl_vals)) if fl_vals else None,
            front_right_diag_m=float(median(fr_vals)) if fr_vals else None,
            corridor_centering_bias_rad=float(median(biases)) if biases else 0.0,
            yaw_rad=orient.yaw if orient is not None else samples[-1].yaw_rad,
        )

    @staticmethod
    def is_constricted_corridor(obs: ObstacleObservation) -> bool:
        """Detect genuinely narrow corridors or close corner geometry requiring split incremental steps."""
        l_d = obs.left.distance_m
        r_d = obs.right.distance_m
        crit_side = min(NARROW_LATERAL_CLEARANCE_M, 0.042)
        if l_d is not None and l_d < crit_side:
            return True
        if r_d is not None and r_d < crit_side:
            return True
        if l_d is not None and r_d is not None and (l_d + r_d) < 0.098:
            return True
        front_d = obs.front.distance_m
        front_near = front_d is None or front_d < 0.145
        if front_near and obs.front_left_diag_m is not None and obs.front_left_diag_m < TIGHT_DIAG_CLEARANCE_M:
            return True
        if front_near and obs.front_right_diag_m is not None and obs.front_right_diag_m < TIGHT_DIAG_CLEARANCE_M:
            return True
        return False


# ==========================================================================
# Module: rescue_bot/maze_map.py
# ==========================================================================
class CardinalDirection(IntEnum):
    """World cardinal headings matching Webots NUE (+Y up, 0 rad = -Z North, +CCW)."""

    NORTH = 0  # (dx=0, dz=-1), yaw = 0 rad
    WEST = 1   # (dx=-1, dz=0), yaw = +pi/2 rad
    SOUTH = 2  # (dx=0, dz=+1), yaw = +-pi rad
    EAST = 3   # (dx=+1, dz=0), yaw = -pi/2 rad

    @property
    def delta(self) -> Tuple[int, int]:
        """Return `(dx, dz)` tile grid offset for moving one full tile in this direction."""
        return _DIR_DELTAS[int(self)]

    @property
    def yaw_rad(self) -> float:
        """Canonical Webots NUE yaw in radians for this cardinal direction."""
        return wrap_angle_rad(int(self) * (math.pi / 2.0))

    @property
    def short_name(self) -> str:
        return ("N", "W", "S", "E")[int(self)]

    @property
    def opposite(self) -> "CardinalDirection":
        return CardinalDirection((int(self) + 2) % 4)


_DIR_DELTAS: Tuple[Tuple[int, int], ...] = (
    (0, -1),   # NORTH (-Z)
    (-1, 0),   # WEST (-X)
    (0, 1),    # SOUTH (+Z)
    (1, 0),    # EAST (+X)
)


class EdgeState(str, Enum):
    """Connectivity state along the shared border between two adjacent tiles."""

    UNKNOWN = "unknown"
    OPEN = "open"
    WALL = "wall"
    OBSTACLE = "obstacle"


@dataclass
class EdgeRecord:
    """Evidence-backed boundary state between two neighboring tile coordinates."""

    state: EdgeState = EdgeState.UNKNOWN
    wall_votes: int = 0
    open_votes: int = 0
    obstacle_votes: int = 0
    fail_count: int = 0
    traversed: bool = False
    traversal_count: int = 0
    last_observed_step: int = 0
    confidence: float = 0.0
    temporarily_blocked: bool = False
    history: List[str] = field(default_factory=list)

    @property
    def confirmed_wall(self) -> bool:
        return self.state == EdgeState.WALL and self.wall_votes >= WALL_CONFIRM_OBSERVATIONS

    @property
    def is_blocked(self) -> bool:
        return self.state in (EdgeState.WALL, EdgeState.OBSTACLE)

    def record_event(self, event: str) -> None:
        self.history.append(event)
        if len(self.history) > 12:
            self.history.pop(0)

    def recompute_confidence(self) -> float:
        total = self.wall_votes + self.open_votes + self.obstacle_votes
        if total <= 0:
            self.confidence = 1.0 if self.traversed else 0.0
        elif self.state == EdgeState.OPEN:
            self.confidence = max(1.0 if self.traversed else 0.0, self.open_votes / float(total))
        elif self.state == EdgeState.WALL:
            self.confidence = self.wall_votes / float(total)
        elif self.state == EdgeState.OBSTACLE:
            self.confidence = (self.obstacle_votes + self.fail_count) / float(total + self.fail_count)
        else:
            self.confidence = 0.25
        self.confidence = max(0.0, min(1.0, self.confidence))
        return self.confidence


@dataclass
class TileNode:
    """State accumulated from robot observations for one 0.120 m Erebus tile."""

    gx: int
    gz: int
    visited: bool = False
    visit_count: int = 0
    terrain: TerrainType = TerrainType.UNKNOWN
    is_start: bool = False
    is_checkpoint: bool = False
    is_trap: bool = False
    is_swamp: bool = False
    room_connection: Optional[str] = None
    first_visited_step: Optional[int] = None
    last_visited_step: Optional[int] = None
    checkpoint_votes: int = 0
    checkpoint_candidate_hits: int = 0
    normal_votes: int = 0
    subtile_blocked: List[List[bool]] = field(default_factory=lambda: [[False, False], [False, False]])


EdgeKey = Tuple[Tuple[int, int], Tuple[int, int]]


def make_edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> EdgeKey:
    """Return canonical undirected edge key sorted lexicographically."""
    return (a, b) if a <= b else (b, a)


def direction_from_delta(dx: int, dz: int) -> Optional[CardinalDirection]:
    """Convert unit step `(dx, dz)` to CardinalDirection, or None if non-cardinal."""
    for d in CardinalDirection:
        if d.delta == (dx, dz):
            return d
    return None


def nearest_cardinal_direction(yaw_rad: float) -> CardinalDirection:
    """Snap continuous Webots NUE yaw in radians to the closest CardinalDirection."""
    idx = int(round(wrap_angle_rad(yaw_rad) / (math.pi / 2.0))) % 4
    return CardinalDirection(idx)


class MazeMap:
    """Dynamic world-anchored tile+edge graph built strictly from sensor observations.

    Supports both full-tile navigation (`0.120 m`) and `2x2` half-tile sub-cell obstacle marks
    (`0.060 m`) so it directly supports Phase 5 official `4x4`-per-tile `MapAnswer` matrix export.
    """

    def __init__(
        self,
        origin_x: float = 0.0,
        origin_z: float = 0.0,
        tile_size_m: float = TILE_SIZE_M,
    ) -> None:
        self.origin_x = float(origin_x)
        self.origin_z = float(origin_z)
        self.tile_size_m = float(tile_size_m)

        self.tiles: Dict[Tuple[int, int], TileNode] = {}
        self.edges: Dict[EdgeKey, EdgeRecord] = {}
        self.history: List[Tuple[int, int]] = []
        self.traversed_edges: Set[EdgeKey] = set()
        self.traversed_history: List[EdgeKey] = []
        self.invalidated_traversed_edges: Set[EdgeKey] = set()
        self.edge_events: List[str] = []
        self.confirmed_traps: Set[Tuple[int, int]] = set()
        self.checkpoints: Set[Tuple[int, int]] = set()
        self.swamps: Set[Tuple[int, int]] = set()
        self.room_connections: Dict[Tuple[int, int], str] = {}
        self.subgrid_wall_hits: Dict[Tuple[int, int, int, int], int] = {}
        self.subgrid_free_hits: Dict[Tuple[int, int, int, int], int] = {}
        self._subtile_free_hits: Dict[Tuple[int, int, int, int], int] = {}
        self._remote_wall_hits: Dict[Tuple[EdgeKey, int], int] = {}
        self._step_counter: int = 0
        self._obs_counter: int = 0

        # Ensure start node exists at (0, 0) anchored to origin
        self.get_or_create_tile((0, 0), is_start=True)

    def set_origin(self, origin_x: float, origin_z: float) -> None:
        """Anchor coordinate transform to the runtime starting world coordinates."""
        self.origin_x = float(origin_x)
        self.origin_z = float(origin_z)

    def world_to_tile(self, x_m: float, z_m: float) -> Tuple[int, int]:
        """Convert Webots world `(x, z)` meters to integer tile coordinates `(gx, gz)`."""
        gx = int(round((x_m - self.origin_x) / self.tile_size_m))
        gz = int(round((z_m - self.origin_z) / self.tile_size_m))
        return gx, gz

    def tile_to_world(self, tile: Tuple[int, int]) -> Tuple[float, float]:
        """Convert integer tile `(gx, gz)` to world center coordinates `(x_m, z_m)`."""
        return (
            self.origin_x + tile[0] * self.tile_size_m,
            self.origin_z + tile[1] * self.tile_size_m,
        )

    def world_to_subtile_index(self, x_m: float, z_m: float) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Map world `(x, z)` to `((gx, gz), (sub_row, sub_col))` for 0.060 m half-tile resolution."""
        tile = self.world_to_tile(x_m, z_m)
        cx, cz = self.tile_to_world(tile)
        sub_col = 1 if x_m >= cx else 0
        sub_row = 1 if z_m >= cz else 0
        return tile, (sub_row, sub_col)

    def neighbor_tile(self, tile: Tuple[int, int], direction: CardinalDirection) -> Tuple[int, int]:
        """Return adjacent tile coordinates in `direction`."""
        dx, dz = direction.delta
        return (tile[0] + dx, tile[1] + dz)

    def get_or_create_tile(self, tile: Tuple[int, int], is_start: bool = False) -> TileNode:
        node = self.tiles.get(tile)
        if node is None:
            node = TileNode(gx=tile[0], gz=tile[1], is_start=is_start)
            self.tiles[tile] = node
        elif is_start:
            node.is_start = True
        return node

    def get_edge(self, tile: Tuple[int, int], direction: CardinalDirection) -> EdgeRecord:
        nb = self.neighbor_tile(tile, direction)
        key = make_edge_key(tile, nb)
        rec = self.edges.get(key)
        if rec is None:
            rec = EdgeRecord()
            self.edges[key] = rec
        return rec

    def mark_visited(
        self,
        tile: Tuple[int, int],
        terrain: TerrainType = TerrainType.NORMAL,
        confirmed: bool = True,
    ) -> TileNode:
        """Record that the robot physically reached `tile` and update terrain metadata."""
        self._step_counter += 1
        node = self.get_or_create_tile(tile)
        if not node.visited:
            node.visited = True
            node.first_visited_step = self._step_counter
        node.visit_count += 1
        node.last_visited_step = self._step_counter
        if terrain != TerrainType.UNKNOWN:
            self.update_tile_terrain(tile, terrain, confirmed=confirmed)
        if not self.history or self.history[-1] != tile:
            self.history.append(tile)
        return node

    def update_tile_terrain(
        self,
        tile: Tuple[int, int],
        terrain: TerrainType,
        confirmed: bool = True,
    ) -> TileNode:
        """Update persistent terrain attributes with voting & contradictory normal correction."""
        node = self.get_or_create_tile(tile)
        if terrain == TerrainType.TRAP:
            node.terrain = TerrainType.TRAP
            node.is_trap = True
            self.confirmed_traps.add(tile)
        elif terrain == TerrainType.CHECKPOINT:
            if node.is_start or node.is_trap:
                return node
            if not confirmed:
                node.checkpoint_candidate_hits += 1
                if node.checkpoint_candidate_hits < 2:
                    return node
                node.checkpoint_votes = max(node.checkpoint_votes + 1, 2)
            else:
                node.checkpoint_votes += 1
                node.checkpoint_candidate_hits = max(node.checkpoint_candidate_hits, node.checkpoint_votes)
            node.terrain = TerrainType.CHECKPOINT
            node.is_checkpoint = True
            self.checkpoints.add(tile)
        elif terrain == TerrainType.SWAMP:
            if not node.is_trap:
                node.terrain = TerrainType.SWAMP
            node.is_swamp = True
            self.swamps.add(tile)
        elif terrain in (
            TerrainType.PASSAGE_BLUE,
            TerrainType.PASSAGE_YELLOW,
            TerrainType.PASSAGE_GREEN,
            TerrainType.PASSAGE_PURPLE,
            TerrainType.PASSAGE_ORANGE,
            TerrainType.PASSAGE_RED,
        ):
            sym = TERRAIN_TO_MAP_SYMBOL[terrain]
            if not (node.is_trap or node.is_checkpoint or node.is_swamp):
                node.terrain = terrain
            node.room_connection = sym
            self.room_connections[tile] = sym
        elif terrain == TerrainType.NORMAL:
            node.normal_votes += 1
            # Correct previously weak 1-hit false checkpoint when contradictory NORMAL frames dominate;
            # once >=2 genuine CHECKPOINT hits accumulate on the tile, preserve it across subsequent grey reads.
            if (
                node.is_checkpoint
                and (not node.is_start)
                and node.checkpoint_votes < 2
                and node.checkpoint_candidate_hits < 2
                and node.normal_votes >= 4
            ):
                node.is_checkpoint = False
                node.checkpoint_votes = 0
                node.checkpoint_candidate_hits = 0
                self.checkpoints.discard(tile)
                node.terrain = TerrainType.NORMAL
                self._log_map_event(
                    f"Tile {tile} false checkpoint corrected -> normal (normal_votes={node.normal_votes})"
                )
            elif not (
                node.is_trap
                or node.is_checkpoint
                or node.is_swamp
                or node.room_connection is not None
            ):
                node.terrain = TerrainType.NORMAL
        return node

    def mark_trap(self, tile: Tuple[int, int], from_tile: Optional[Tuple[int, int]] = None) -> None:
        """Mark `tile` as a confirmed impassable trap hazard."""
        self.update_tile_terrain(tile, TerrainType.TRAP)
        if from_tile is not None:
            key = make_edge_key(from_tile, tile)
            rec = self.edges.setdefault(key, EdgeRecord())
            # Keep edge blocked as obstacle so path planner never enters trap
            rec.state = EdgeState.OBSTACLE
            rec.obstacle_votes += 2

    def mark_subtile_obstacle(self, x_m: float, z_m: float) -> None:
        """Mark the 0.060 m sub-quadrant corresponding to `(x_m, z_m)` as blocked."""
        tile, (sr, sc) = self.world_to_subtile_index(x_m, z_m)
        node = self.get_or_create_tile(tile)
        node.subtile_blocked[sr][sc] = True

    def record_lidar_scan(
        self,
        robot_x_m: float,
        robot_z_m: float,
        yaw_rad: float,
        scan: Any,
    ) -> None:
        """Fuse settled LiDAR rays into 4x4 sub-grid free/wall evidence and remote trap/boundary walls."""
        if scan is None or not getattr(scan, "ranges", None):
            return
        max_r = float(getattr(scan, "max_range_m", 1.0))
        min_r = max(0.022, float(getattr(scan, "min_range_m", 0.01)))
        cell_step = self.tile_size_m / 4.0  # 0.030 m MapAnswer lattice

        for idx, dist in enumerate(scan.ranges):
            if not math.isfinite(dist) or dist < min_r or dist > 0.44:
                continue
            rel = scan.ray_angle_rad(idx)
            wyaw = wrap_angle_rad(yaw_rad + rel)
            ux = -math.sin(wyaw)
            uz = -math.cos(wyaw)

            # 1. Free-space ray carving along [0.030 .. min(dist - 0.028, 0.30)]
            clear_end = min(dist - 0.028, 0.30)
            s = cell_step
            while s <= clear_end:
                px = robot_x_m + ux * s
                pz = robot_z_m + uz * s
                ftile, (q_r, q_c) = self.world_to_subtile_index(px, pz)
                fcx, fcz = self.tile_to_world(ftile)
                flx = (px - fcx) / cell_step + 2.0
                flz = (pz - fcz) / cell_step + 2.0
                fsc = max(0, min(4, int(round(flx))))
                fsr = max(0, min(4, int(round(flz))))
                # Count subgrid free hits on lattice lines only when sample passes close to center of that cell
                if abs(flx - fsc) <= 0.30 and abs(flz - fsr) <= 0.30:
                    self.subgrid_free_hits[(ftile[0], ftile[1], fsr, fsc)] = (
                        self.subgrid_free_hits.get((ftile[0], ftile[1], fsr, fsc), 0) + 1
                    )
                fnode = self.tiles.get(ftile)
                if fnode is not None and fnode.visited and fnode.subtile_blocked[q_r][q_c]:
                    fk = (ftile[0], ftile[1], q_r, q_c)
                    self._subtile_free_hits[fk] = self._subtile_free_hits.get(fk, 0) + 1
                    if self._subtile_free_hits[fk] >= 3:
                        fnode.subtile_blocked[q_r][q_c] = False
                s += cell_step

            # 2. Endpoint wall hit projection (ignore near-max-range non-hits)
            if dist > min(max_r - 0.03, 0.42):
                continue
            hx = robot_x_m + ux * dist
            hz = robot_z_m + uz * dist
            htile = self.world_to_tile(hx, hz)
            hcx, hcz = self.tile_to_world(htile)
            lx = (hx - hcx) / cell_step + 2.0
            lz = (hz - hcz) / cell_step + 2.0
            sc_h = max(0, min(4, int(round(lx))))
            sr_h = max(0, min(4, int(round(lz))))

            # Record on MapAnswer sub-wall lattice (0, 2, 4 lines) for close/mid hits
            if (
                dist <= 0.34
                and (sr_h in (0, 2, 4) or sc_h in (0, 2, 4))
                and abs(lx - sc_h) <= 0.36
                and abs(lz - sr_h) <= 0.36
            ):
                sk = (htile[0], htile[1], sr_h, sc_h)
                self.subgrid_wall_hits[sk] = self.subgrid_wall_hits.get(sk, 0) + 1

            # Project onto unvisited/trap outer boundary walls (only if NOT traversed/OPEN)
            wall_dir: Optional[CardinalDirection] = None
            if sr_h == 0 and abs(lz - 0.0) <= 0.40 and abs(hx - hcx) <= 0.038:
                wall_dir = CardinalDirection.NORTH
            elif sr_h == 4 and abs(lz - 4.0) <= 0.40 and abs(hx - hcx) <= 0.038:
                wall_dir = CardinalDirection.SOUTH
            elif sc_h == 0 and abs(lx - 0.0) <= 0.40 and abs(hz - hcz) <= 0.038:
                wall_dir = CardinalDirection.WEST
            elif sc_h == 4 and abs(lx - 4.0) <= 0.40 and abs(hz - hcz) <= 0.038:
                wall_dir = CardinalDirection.EAST

            if wall_dir is not None:
                nb = self.neighbor_tile(htile, wall_dir)
                if htile in self.tiles or nb in self.tiles:
                    ek = make_edge_key(htile, nb)
                    rec = self.edges.get(ek)
                    if rec is None or (rec.state == EdgeState.UNKNOWN and not rec.traversed):
                        rk = (ek, int(wall_dir))
                        self._remote_wall_hits[rk] = self._remote_wall_hits.get(rk, 0) + 1
                        if self._remote_wall_hits[rk] >= 4:
                            self.record_edge_observation(
                                htile,
                                wall_dir,
                                DirectionReading(dist, "wall", True, False, 0.85),
                                force_confirm=True,
                            )

    def record_edge_observation(
        self,
        tile: Tuple[int, int],
        direction: CardinalDirection,
        reading: DirectionReading,
        force_confirm: bool = False,
    ) -> EdgeRecord:
        """Fuse a range observation into the canonical reciprocal EdgeRecord between `tile` and neighbor."""
        nb = self.neighbor_tile(tile, direction)
        self.get_or_create_tile(nb)
        key = make_edge_key(tile, nb)
        rec = self.edges.setdefault(key, EdgeRecord())
        self._obs_counter += 1
        rec.last_observed_step = self._obs_counter
        prev_state = rec.state
        prev_conf = rec.confidence

        if reading.status == "wall":
            # Critical safeguard: a previously physically traversed edge must NEVER become WALL on noisy range checks
            if rec.traversed:
                rec.record_event("wall_reading_ignored_on_traversed")
                self._log_map_event(
                    f"Edge {key} previously traversed (count={rec.traversal_count}); ignored spurious wall reading."
                )
                rec.recompute_confidence()
                return rec
            if rec.state == EdgeState.OBSTACLE:
                rec.recompute_confidence()
                return rec
            rec.wall_votes += 2 if force_confirm else 1
            # Require stronger wall majority if the edge was already strongly voted OPEN
            required_votes = WALL_CONFIRM_OBSERVATIONS
            if rec.state == EdgeState.OPEN and rec.open_votes >= WALL_CONFIRM_OBSERVATIONS:
                required_votes = max(WALL_CONFIRM_OBSERVATIONS + 2, rec.open_votes + 2)
            if rec.wall_votes >= required_votes or rec.open_votes == 0:
                rec.state = EdgeState.WALL
        elif reading.status == "open":
            # Never overwrite an edge that physically blocked/failed traversal with passive range votes
            if rec.state == EdgeState.OBSTACLE or rec.fail_count > 0:
                rec.recompute_confidence()
                return rec
            rec.open_votes += 2 if force_confirm else 1
            if rec.state == EdgeState.WALL and rec.confirmed_wall and rec.open_votes <= rec.wall_votes:
                rec.recompute_confidence()
                return rec
            if rec.open_votes >= rec.wall_votes:
                rec.state = EdgeState.OPEN
        # "uncertain" or "unknown" leaves existing confirmed state intact (does not assume free!)
        new_conf = rec.recompute_confidence()
        if rec.state != prev_state or abs(new_conf - prev_conf) >= 0.25:
            msg = f"{prev_state.value}->{rec.state.value} (conf={prev_conf:.2f}->{new_conf:.2f})"
            rec.record_event(msg)
            if rec.state != prev_state:
                self._log_map_event(f"Edge {key} observation: {msg}")
        return rec

    def _log_map_event(self, msg: str) -> None:
        self.edge_events.append(msg)
        if len(self.edge_events) > 100:
            self.edge_events.pop(0)

    def consume_edge_events(self) -> List[str]:
        """Return and clear pending edge confidence and traversed-edge diagnostic messages."""
        events = list(self.edge_events)
        self.edge_events.clear()
        return events

    def get_edge_between(self, tile_a: Tuple[int, int], tile_b: Tuple[int, int]) -> Optional[EdgeRecord]:
        """Fetch canonical reciprocal EdgeRecord between two tiles, if present."""
        return self.edges.get(make_edge_key(tile_a, tile_b))

    def was_edge_traversed(self, tile_a: Tuple[int, int], tile_b: Tuple[int, int]) -> bool:
        """Return True when the robot has previously physically crossed `tile_a <-> tile_b`."""
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.get(key)
        return bool(key in self.traversed_edges or (rec is not None and rec.traversed))

    def mark_edge_blocked(
        self,
        tile_a: Tuple[int, int],
        tile_b: Tuple[int, int],
        permanent_wall: bool = False,
    ) -> EdgeRecord:
        """Mark traversal edge between `tile_a` and `tile_b` as blocked, protecting traversed history."""
        self.get_or_create_tile(tile_a)
        self.get_or_create_tile(tile_b)
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.setdefault(key, EdgeRecord())
        prev_state = rec.state
        rec.fail_count += 1

        if rec.traversed or key in self.traversed_edges:
            # Never seal a verified traversed edge into a permanent WALL; mark temporary obstacle & record event
            rec.state = EdgeState.OBSTACLE
            rec.obstacle_votes += 1
            rec.temporarily_blocked = True
            self.invalidated_traversed_edges.add(key)
            rec.record_event(f"traversed_blocked(fails={rec.fail_count})")
            self._log_map_event(
                f"Previously traversed edge {key} temporarily invalidated ({prev_state.value}->obstacle, fails={rec.fail_count})."
            )
        elif permanent_wall:
            rec.state = EdgeState.WALL
            rec.wall_votes = max(rec.wall_votes, WALL_CONFIRM_OBSERVATIONS)
            rec.temporarily_blocked = False
            rec.record_event(f"blocked_wall(fails={rec.fail_count})")
            self._log_map_event(f"Edge {key} blocked as confirmed WALL ({prev_state.value}->wall).")
        else:
            rec.state = EdgeState.OBSTACLE
            rec.obstacle_votes += 1
            rec.temporarily_blocked = True
            rec.record_event(f"blocked_obstacle(fails={rec.fail_count})")
            self._log_map_event(f"Edge {key} blocked as OBSTACLE ({prev_state.value}->obstacle, fails={rec.fail_count}).")
        rec.recompute_confidence()
        return rec

    def mark_traversal_success(self, tile_a: Tuple[int, int], tile_b: Tuple[int, int]) -> EdgeRecord:
        """Confirm `tile_a <-> tile_b` edge is genuinely traversable after actual robot arrival."""
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.setdefault(key, EdgeRecord())
        rec.open_votes = max(rec.open_votes + 1, WALL_CONFIRM_OBSERVATIONS)
        rec.state = EdgeState.OPEN
        rec.fail_count = 0
        rec.traversed = True
        rec.traversal_count += 1
        rec.temporarily_blocked = False
        self.traversed_edges.add(key)
        self.invalidated_traversed_edges.discard(key)
        if not self.traversed_history or self.traversed_history[-1] != key:
            self.traversed_history.append(key)
        rec.record_event(f"traversed_ok(count={rec.traversal_count})")
        rec.recompute_confidence()
        return rec

    def mark_edge_reopened_for_revalidation(
        self,
        tile_a: Tuple[int, int],
        tile_b: Tuple[int, int],
        reason: str = "reconciled",
    ) -> Optional[EdgeRecord]:
        """Reopen a previously traversed or uncertain non-trap edge for revalidation."""
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.get(key)
        if rec is None:
            return None
        node_a = self.tiles.get(key[0])
        node_b = self.tiles.get(key[1])
        if (node_a is not None and node_a.is_trap) or (node_b is not None and node_b.is_trap):
            return None
        if rec.state == EdgeState.WALL and not rec.traversed and rec.wall_votes >= WALL_CONFIRM_OBSERVATIONS:
            return None
        prev = rec.state
        rec.state = EdgeState.OPEN
        rec.temporarily_blocked = False
        rec.fail_count = 0
        rec.open_votes = max(rec.open_votes, WALL_CONFIRM_OBSERVATIONS)
        rec.record_event(f"reopened:{reason}({prev.value}->open)")
        rec.recompute_confidence()
        self.invalidated_traversed_edges.discard(key)
        self._log_map_event(f"Reopened edge {key} ({prev.value}->open, reason={reason}).")
        return rec

    def reconcile_traversed_edges(
        self,
        excluded_edges: Optional[Set[EdgeKey]] = None,
    ) -> List[EdgeKey]:
        """Restore any non-trap previously traversed edges that became temporarily blocked/unknown."""
        blocked_set = excluded_edges or set()
        reopened: List[EdgeKey] = []
        for key in sorted(self.traversed_edges):
            if key in blocked_set:
                continue
            rec = self.edges.get(key)
            if rec is None or rec.state == EdgeState.OPEN:
                continue
            node_a = self.tiles.get(key[0])
            node_b = self.tiles.get(key[1])
            if (node_a is not None and node_a.is_trap) or (node_b is not None and node_b.is_trap):
                continue
            if self.mark_edge_reopened_for_revalidation(key[0], key[1], reason="traversed_history") is not None:
                reopened.append(key)
        return reopened

    def verify_edge_consistency(self) -> bool:
        """Verify canonical reciprocal edge keys between all neighboring tile pairs."""
        for key, rec in self.edges.items():
            a, b = key
            canon = make_edge_key(a, b)
            if key != canon:
                return False
            d = direction_from_delta(b[0] - a[0], b[1] - a[1])
            if d is None:
                return False
            if self.get_edge(a, d) is not rec or self.get_edge(b, d.opposite) is not rec:
                return False
        return True

    def is_edge_traversable(self, tile: Tuple[int, int], direction: CardinalDirection) -> bool:
        """Return True ONLY when boundary is confirmed OPEN and neighbor is not a trap."""
        nb = self.neighbor_tile(tile, direction)
        rec = self.edges.get(make_edge_key(tile, nb))
        if rec is None or rec.state != EdgeState.OPEN:
            return False
        nb_node = self.tiles.get(nb)
        if nb_node is not None and nb_node.is_trap:
            return False
        return True

    def get_frontiers(self) -> List[Tuple[int, int]]:
        """Return deterministically sorted list of reachable, unvisited non-trap frontier tiles."""
        frontiers: Set[Tuple[int, int]] = set()
        for coord, node in self.tiles.items():
            if not node.visited or node.is_trap:
                continue
            for d in CardinalDirection:
                if self.is_edge_traversable(coord, d):
                    nb = self.neighbor_tile(coord, d)
                    nb_node = self.tiles.get(nb)
                    if nb_node is not None and not nb_node.visited and not nb_node.is_trap:
                        frontiers.add(nb)
        return sorted(frontiers)

    def visited_count(self) -> int:
        return sum(1 for t in self.tiles.values() if t.visited)

    def confirmed_wall_count(self) -> int:
        return sum(1 for e in self.edges.values() if e.state == EdgeState.WALL)

    def render_ascii(
        self,
        robot_tile: Tuple[int, int] = (0, 0),
        robot_dir: Optional[CardinalDirection] = None,
    ) -> str:
        """Render an ASCII map built exclusively from observed tiles and walls."""
        relevant = [
            coord
            for coord, node in self.tiles.items()
            if node.visited or node.is_trap or coord in self.get_frontiers()
        ]
        if not relevant:
            relevant = [(0, 0)]
        min_x = min(c[0] for c in relevant)
        max_x = max(c[0] for c in relevant)
        min_z = min(c[1] for c in relevant)
        max_z = max(c[1] for c in relevant)

        frontiers = set(self.get_frontiers())
        robot_glyph = "^"
        if robot_dir == CardinalDirection.WEST:
            robot_glyph = "<"
        elif robot_dir == CardinalDirection.SOUTH:
            robot_glyph = "v"
        elif robot_dir == CardinalDirection.EAST:
            robot_glyph = ">"

        lines: List[str] = []
        for gz in range(min_z, max_z + 1):
            # Top boundary row for this tile row
            top_chars: List[str] = []
            for gx in range(min_x, max_x + 1):
                top_chars.append("+")
                rec = self.edges.get(make_edge_key((gx, gz), (gx, gz - 1)))
                if rec is not None and rec.state == EdgeState.WALL:
                    top_chars.append("---")
                elif rec is not None and rec.state == EdgeState.OBSTACLE:
                    top_chars.append("-x-")
                elif rec is not None and rec.state == EdgeState.OPEN:
                    top_chars.append("   ")
                else:
                    top_chars.append(" ? ")
            top_chars.append("+")
            lines.append("".join(top_chars))

            # Center tile row
            mid_chars: List[str] = []
            for gx in range(min_x, max_x + 1):
                rec_w = self.edges.get(make_edge_key((gx, gz), (gx - 1, gz)))
                if rec_w is not None and rec_w.state == EdgeState.WALL:
                    mid_chars.append("|")
                elif rec_w is not None and rec_w.state == EdgeState.OBSTACLE:
                    mid_chars.append("x")
                elif rec_w is not None and rec_w.state == EdgeState.OPEN:
                    mid_chars.append(" ")
                else:
                    mid_chars.append(":")

                coord = (gx, gz)
                node = self.tiles.get(coord)
                cell = " "
                if coord == robot_tile:
                    cell = robot_glyph
                elif node is not None:
                    if node.is_trap:
                        cell = "T"
                    elif node.is_start:
                        cell = "S"
                    elif node.is_checkpoint:
                        cell = "C"
                    elif node.is_swamp:
                        cell = "~"
                    elif node.room_connection:
                        cell = node.room_connection
                    elif coord in frontiers:
                        cell = "?"
                    elif node.visited:
                        cell = "."
                mid_chars.append(f" {cell} ")

            rec_e = self.edges.get(make_edge_key((max_x, gz), (max_x + 1, gz)))
            if rec_e is not None and rec_e.state == EdgeState.WALL:
                mid_chars.append("|")
            elif rec_e is not None and rec_e.state == EdgeState.OBSTACLE:
                mid_chars.append("x")
            elif rec_e is not None and rec_e.state == EdgeState.OPEN:
                mid_chars.append(" ")
            else:
                mid_chars.append(":")
            lines.append("".join(mid_chars))

        # Bottom perimeter boundary
        bot_chars: List[str] = []
        for gx in range(min_x, max_x + 1):
            bot_chars.append("+")
            rec_s = self.edges.get(make_edge_key((gx, max_z), (gx, max_z + 1)))
            if rec_s is not None and rec_s.state == EdgeState.WALL:
                bot_chars.append("---")
            elif rec_s is not None and rec_s.state == EdgeState.OBSTACLE:
                bot_chars.append("-x-")
            elif rec_s is not None and rec_s.state == EdgeState.OPEN:
                bot_chars.append("   ")
            else:
                bot_chars.append(" ? ")
        bot_chars.append("+")
        lines.append("".join(bot_chars))
        return "\n".join(lines)

    def to_official_answer_matrix(
        self,
        target_entries: Optional[List[object]] = None,
    ) -> List[List[str]]:
        """Export discovered map + targets into Erebus MapAnswer 4x4-per-tile submission matrix.

        Verified against `MapAnswer.py` & `MapScorer.py`:
        - Dimensions: `(z_tiles * 4 + 1) rows x (x_tiles * 4 + 1) cols`
        - Tokens: `'0'` normal/unknown, `'1'` wall, `'2'` trap, `'3'` swamp, `'4'` checkpoint,
          `'5'` start tile, `'x'` interior obstacle, `'b'/'y'/'g'/'p'/'o'/'r'` room passages,
          and `'H'/'S'/'U'/'F'/'P'/'C'/'O'` placed on wall/boundary cells.
        """
        relevant = [
            coord
            for coord, node in self.tiles.items()
            if (
                node.visited
                or node.is_trap
                or node.is_start
                or node.is_checkpoint
                or node.is_swamp
                or node.room_connection is not None
            )
        ]
        if not relevant:
            relevant = [(0, 0)]

        min_x = min(c[0] for c in relevant)
        max_x = max(c[0] for c in relevant)
        min_z = min(c[1] for c in relevant)
        max_z = max(c[1] for c in relevant)

        rows = (max_z - min_z + 1) * 4 + 1
        cols = (max_x - min_x + 1) * 4 + 1
        matrix: List[List[str]] = [["0"] * cols for _ in range(rows)]

        for gx, gz in relevant:
            node = self.tiles.get((gx, gz))
            if node is None:
                continue
            x0 = (gx - min_x) * 4
            z0 = (gz - min_z) * 4

            cell_val = TERRAIN_TO_MAP_SYMBOL.get(node.terrain, "0")
            if node.room_connection:
                cell_val = str(node.room_connection)
            if node.is_checkpoint:
                cell_val = "4"
            if node.is_swamp:
                cell_val = "3"
            if node.is_trap:
                cell_val = "2"
            if node.is_start or (gx == 0 and gz == 0):
                cell_val = "5"

            for dr in (1, 3):
                for dc in (1, 3):
                    matrix[z0 + dr][x0 + dc] = cell_val

            for sr in (0, 1):
                for sc in (0, 1):
                    if node.subtile_blocked[sr][sc] and cell_val != "5":
                        matrix[z0 + 1 + 2 * sr][x0 + 1 + 2 * sc] = "x"

            # Confirmed walls along tile perimeter edges
            n_rec = self.edges.get(make_edge_key((gx, gz), (gx, gz - 1)))
            if n_rec is not None and n_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0][x0 + k] = "1"
            s_rec = self.edges.get(make_edge_key((gx, gz), (gx, gz + 1)))
            if s_rec is not None and s_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0 + 4][x0 + k] = "1"
            w_rec = self.edges.get(make_edge_key((gx, gz), (gx - 1, gz)))
            if w_rec is not None and w_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0 + k][x0] = "1"
            e_rec = self.edges.get(make_edge_key((gx, gz), (gx + 1, gz)))
            if e_rec is not None and e_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0 + k][x0 + 4] = "1"

            # Confirmed interior LiDAR half-tile / curved wall subgrid segments (sub-wall lattice 0,2,4)
            ew_trav = (
                (w_rec is not None and w_rec.state == EdgeState.OPEN and w_rec.traversed)
                and (e_rec is not None and e_rec.state == EdgeState.OPEN and e_rec.traversed)
            )
            ns_trav = (
                (n_rec is not None and n_rec.state == EdgeState.OPEN and n_rec.traversed)
                and (s_rec is not None and s_rec.state == EdgeState.OPEN and s_rec.traversed)
            )
            for sr_h in range(5):
                for sc_h in range(5):
                    if not (sr_h in (0, 2, 4) or sc_h in (0, 2, 4)):
                        continue
                    if (sr_h in (0, 4) and sc_h in (0, 4)) or (sr_h == 2 and sc_h == 2 and (ew_trav or ns_trav)):
                        continue
                    if sr_h == 0 and sc_h in (1, 2, 3) and n_rec is not None and n_rec.state == EdgeState.OPEN:
                        continue
                    if sr_h == 4 and sc_h in (1, 2, 3) and s_rec is not None and s_rec.state == EdgeState.OPEN:
                        continue
                    if sc_h == 0 and sr_h in (1, 2, 3) and w_rec is not None and w_rec.state == EdgeState.OPEN:
                        continue
                    if sc_h == 4 and sr_h in (1, 2, 3) and e_rec is not None and e_rec.state == EdgeState.OPEN:
                        continue
                    wh = self.subgrid_wall_hits.get((gx, gz, sr_h, sc_h), 0)
                    fh = self.subgrid_free_hits.get((gx, gz, sr_h, sc_h), 0)
                    if wh >= 3 and (wh > (fh * 2 + 1) or (wh >= 6 and wh > fh + 1)) and matrix[z0 + sr_h][x0 + sc_h] == "0":
                        matrix[z0 + sr_h][x0 + sc_h] = "1"

        if target_entries:
            valid_codes = {"H", "S", "U", "F", "P", "C", "O"}
            x_left = self.origin_x + (min_x - 0.5) * self.tile_size_m
            z_top = self.origin_z + (min_z - 0.5) * self.tile_size_m

            for entry in target_entries:
                status_val = getattr(getattr(entry, "status", None), "value", str(getattr(entry, "status", "")))
                if status_val in ("NEWLY_DETECTED", "AMBIGUOUS_OR_REJECTED"):
                    continue
                if getattr(entry, "report_outcome", "not_transmitted") == "observed_penalty":
                    continue
                if hasattr(entry, "recognition_confidence"):
                    cat_val = str(getattr(entry, "category", ""))
                    rec_conf = float(getattr(entry, "recognition_confidence", 0.0))
                    obs_cnt = int(getattr(entry, "observation_count", 0))
                    loc_conf = float(getattr(entry, "localization_confidence", 1.0))
                    dry_ok = bool(getattr(entry, "dry_run_completed", False))
                    tx_cnt = int(getattr(entry, "transmitted_count", 0))
                    aborted_flag = bool(getattr(entry, "approach_aborted", False) or getattr(entry, "rescue_state_outcome", "") == "aborted")
                    # Preserve genuinely well-observed targets on the official map even when obstacle prevented 9cm approach
                    if aborted_flag and (obs_cnt < 4 or loc_conf < 0.70):
                        continue
                    if cat_val == "cognitive_target" and rec_conf < (COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE - (0.04 if aborted_flag else 0.0)):
                        continue
                    if not dry_ok and tx_cnt == 0 and obs_cnt < 3 and rec_conf < 0.60:
                        continue
                code = str(getattr(entry, "report_code", "")).upper().strip()
                if code not in valid_codes:
                    continue
                wx = float(getattr(entry, "world_x_m", 0.0))
                wz = float(getattr(entry, "world_z_m", 0.0))
                max_w_m = (max_x - min_x + 1) * self.tile_size_m
                max_h_m = (max_z - min_z + 1) * self.tile_size_m
                tx = wx - x_left
                tz = wz - z_top
                if tx < -0.05 or tz < -0.05 or tx > (max_w_m + 0.05) or tz > (max_h_m + 0.05):
                    continue
                tx = max(0.0, min(max_w_m, tx))
                tz = max(0.0, min(max_h_m, tz))

                nx, nz = getattr(entry, "inferred_surface_normal_xz", (0.0, 1.0))
                if abs(nx) >= 0.52 and abs(nz) >= 0.52:
                    # Curved / 45-degree wall matching MapAnswer.py:522-546
                    tile_x_idx = max(0, min((cols - 1) // 4 - 1, int(tx / self.tile_size_m)))
                    x_center = tile_x_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    col_idx = tile_x_idx * 4 + 2
                    if tx < x_center - 0.01:
                        col_idx -= 1
                    elif tx > x_center + 0.01:
                        col_idx += 1
                    tile_z_idx = max(0, min((rows - 1) // 4 - 1, int(tz / self.tile_size_m)))
                    z_center = tile_z_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    row_idx = tile_z_idx * 4 + 2
                    if (tz - z_center) < -0.03:
                        row_idx -= 2
                    elif (tz - z_center) > 0.03:
                        row_idx += 2
                    col_idx = max(0, min(cols - 1, col_idx))
                    row_idx = max(0, min(rows - 1, row_idx))
                elif abs(nx) > abs(nz):
                    # Vertical wall facing East/West
                    col_idx = max(0, min(cols - 1, int(round(tx / self.tile_size_m)) * 4))
                    tile_z_idx = max(0, min((rows - 1) // 4 - 1, int(tz / self.tile_size_m)))
                    z_center = tile_z_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    row_idx = tile_z_idx * 4 + 2
                    if (tz - z_center) < -0.02:
                        row_idx -= 1
                    elif (tz - z_center) > 0.02:
                        row_idx += 1
                    row_idx = max(0, min(rows - 1, row_idx))
                else:
                    # Horizontal wall facing North/South
                    row_idx = max(0, min(rows - 1, int(round(tz / self.tile_size_m)) * 4))
                    tile_x_idx = max(0, min((cols - 1) // 4 - 1, int(tx / self.tile_size_m)))
                    x_center = tile_x_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    col_idx = tile_x_idx * 4 + 2
                    if (tx - x_center) < -0.02:
                        col_idx -= 1
                    elif (tx - x_center) > 0.02:
                        col_idx += 1
                    col_idx = max(0, min(cols - 1, col_idx))

                # Snap target token onto adjacent confirmed wall cell ('1') when localization drifted 1 subcell into floor ('0')
                if matrix[row_idx][col_idx] == "0":
                    best_wall_rc: Optional[Tuple[int, int]] = None
                    best_wall_score = 1e9
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = row_idx + dr, col_idx + dc
                            if 0 <= nr < rows and 0 <= nc < cols and matrix[nr][nc] == "1":
                                step_dist = abs(dr) + abs(dc)
                                # Prefer moving opposite to surface normal (toward backing wall)
                                align = dc * (-nx) + dr * (-nz)
                                sc_w = step_dist - 0.35 * align
                                if sc_w < best_wall_score:
                                    best_wall_score = sc_w
                                    best_wall_rc = (nr, nc)
                    if best_wall_rc is not None:
                        row_idx, col_idx = best_wall_rc

                cur = matrix[row_idx][col_idx]
                if cur in ("0", "1"):
                    matrix[row_idx][col_idx] = code
                elif code not in cur and len(cur) < 2 and all(ch in valid_codes for ch in cur):
                    matrix[row_idx][col_idx] = cur + code

        return matrix

    @staticmethod
    def format_official_matrix_preview(matrix: List[List[str]]) -> str:
        """Render the official 4x4-per-tile MapAnswer matrix as aligned readable rows."""
        return "\n".join("".join(str(cell).rjust(1) for cell in row) for row in matrix)


# ==========================================================================
# Module: rescue_bot/path_planner.py
# ==========================================================================
@dataclass(frozen=True)
class PlannedRoute:
    """Turn-and-terrain-aware safe route through confirmed traversable maze edges."""

    found: bool
    tiles: List[Tuple[int, int]]
    directions: List[CardinalDirection]
    total_cost: float
    estimated_time_s: float
    reason: str
    estimated_game_time_s: float = 0.0


class PathPlanner:
    """Deterministic Dijkstra path planner operating strictly on known safe traversable edges."""

    def __init__(
        self,
        step_cost: float = 1.0,
        turn_90_cost: float = 0.35,
        swamp_penalty: float = 6.0,
    ) -> None:
        self.step_cost = step_cost
        self.turn_90_cost = turn_90_cost
        self.swamp_penalty = swamp_penalty

    @staticmethod
    def _turn_steps(d1: CardinalDirection, d2: CardinalDirection) -> int:
        diff = abs(int(d1) - int(d2)) % 4
        return min(diff, 4 - diff)

    def plan_path(
        self,
        maze: MazeMap,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        start_dir: Optional[CardinalDirection] = None,
        allow_goal_unvisited: bool = False,
        require_visited_intermediates: bool = True,
    ) -> PlannedRoute:
        """Compute minimum-cost safe route from `start` to `goal` over OPEN, non-trap edges."""
        return self._run_dijkstra(
            maze=maze,
            start=start,
            goal=goal,
            start_dir=start_dir,
            allow_goal_unvisited=allow_goal_unvisited,
            require_visited_intermediates=require_visited_intermediates,
            allow_traversed_blocked=False,
            allow_uncertain_between_visited=False,
        )

    def plan_fallback_return(
        self,
        maze: MazeMap,
        start: Tuple[int, int],
        goal: Tuple[int, int] = (0, 0),
        start_dir: Optional[CardinalDirection] = None,
        allow_traversed_blocked: bool = True,
        allow_uncertain_between_visited: bool = True,
    ) -> PlannedRoute:
        """Bounded fallback planner for return-to-start using traversed/uncertain non-wall non-trap edges."""
        return self._run_dijkstra(
            maze=maze,
            start=start,
            goal=goal,
            start_dir=start_dir,
            allow_goal_unvisited=False,
            require_visited_intermediates=True,
            allow_traversed_blocked=allow_traversed_blocked,
            allow_uncertain_between_visited=allow_uncertain_between_visited,
        )

    def _edge_fallback_penalty(
        self,
        maze: MazeMap,
        cur_tile: Tuple[int, int],
        direction: CardinalDirection,
        allow_traversed_blocked: bool,
        allow_uncertain_between_visited: bool,
    ) -> Optional[float]:
        """Return extra traversal penalty if edge is usable in current planning mode, else None."""
        if maze.is_edge_traversable(cur_tile, direction):
            return 0.0
        nb = maze.neighbor_tile(cur_tile, direction)
        nb_node = maze.tiles.get(nb)
        if nb_node is None or nb_node.is_trap or not nb_node.visited:
            return None
        key = make_edge_key(cur_tile, nb)
        rec: Optional[EdgeRecord] = maze.edges.get(key)
        if rec is None:
            return 12.0 if allow_uncertain_between_visited else None
        if rec.state == EdgeState.WALL:
            # Never cross a confirmed wall; allow only if edge was physically traversed AND wall was unconfirmed noise
            if allow_traversed_blocked and rec.traversed:
                return 8.0
            return None
        if rec.state == EdgeState.OBSTACLE:
            if allow_traversed_blocked and rec.traversed:
                return 8.0 + min(4.0, rec.fail_count * 1.5)
            return None
        if rec.state == EdgeState.UNKNOWN:
            if allow_uncertain_between_visited and rec.wall_votes < WALL_CONFIRM_OBSERVATIONS:
                return 12.0
            return None
        return None

    def _run_dijkstra(
        self,
        maze: MazeMap,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        start_dir: Optional[CardinalDirection],
        allow_goal_unvisited: bool,
        require_visited_intermediates: bool,
        allow_traversed_blocked: bool,
        allow_uncertain_between_visited: bool,
    ) -> PlannedRoute:
        start_node = maze.tiles.get(start)
        goal_node = maze.tiles.get(goal)
        if start_node is None or goal_node is None:
            return PlannedRoute(False, [], [], 0.0, 0.0, "unknown_endpoint", 0.0)
        if start_node.is_trap or goal_node.is_trap:
            return PlannedRoute(False, [], [], 0.0, 0.0, "trap_endpoint", 0.0)
        if not allow_goal_unvisited and not goal_node.visited:
            return PlannedRoute(False, [], [], 0.0, 0.0, "goal_unvisited", 0.0)
        if start == goal:
            return PlannedRoute(True, [start], [], 0.0, 0.0, "already_at_goal", 0.0)

        init_dir = start_dir if start_dir is not None else CardinalDirection.NORTH
        start_state: Tuple[Tuple[int, int], CardinalDirection] = (start, init_dir)

        best_cost: Dict[Tuple[Tuple[int, int], CardinalDirection], float] = {start_state: 0.0}
        parent: Dict[Tuple[Tuple[int, int], CardinalDirection], Tuple[Tuple[int, int], CardinalDirection]] = {}

        # Priority queue key: (cost, steps, tie_rank, tile_coord, dir_int)
        pq: List[Tuple[float, int, int, Tuple[int, int], int]] = [(0.0, 0, 0, start, int(init_dir))]
        visited_states: Set[Tuple[Tuple[int, int], CardinalDirection]] = set()
        goal_state: Optional[Tuple[Tuple[int, int], CardinalDirection]] = None
        goal_steps = 0
        used_fallback_traversed = False
        used_fallback_uncertain = False

        while pq:
            cost, steps, _, cur_tile, cur_dir_int = heapq.heappop(pq)
            cur_dir = CardinalDirection(cur_dir_int)
            state = (cur_tile, cur_dir)
            if state in visited_states:
                continue
            visited_states.add(state)

            if cur_tile == goal:
                goal_state = state
                goal_steps = steps
                break

            for d in CardinalDirection:
                extra_pen = self._edge_fallback_penalty(
                    maze,
                    cur_tile,
                    d,
                    allow_traversed_blocked=allow_traversed_blocked,
                    allow_uncertain_between_visited=allow_uncertain_between_visited,
                )
                if extra_pen is None:
                    continue
                nb = maze.neighbor_tile(cur_tile, d)
                nb_node = maze.tiles.get(nb)
                if nb_node is None or nb_node.is_trap:
                    continue
                if nb != goal and require_visited_intermediates and not nb_node.visited:
                    continue

                turns = self._turn_steps(cur_dir, d) if (steps > 0 or start_dir is not None) else 0
                move_cost = self.step_cost + turns * self.turn_90_cost + extra_pen
                if nb_node.is_swamp:
                    move_cost += self.swamp_penalty

                next_cost = cost + move_cost
                next_state = (nb, d)
                if next_cost + 1e-9 < best_cost.get(next_state, 1e18):
                    best_cost[next_state] = next_cost
                    parent[next_state] = state
                    heapq.heappush(pq, (next_cost, steps + 1, int(d), nb, int(d)))

        if goal_state is None:
            return PlannedRoute(False, [], [], 0.0, 0.0, "unreachable", 0.0)

        # Reconstruct path
        tiles_rev: List[Tuple[int, int]] = []
        dirs_rev: List[CardinalDirection] = []
        cur: Optional[Tuple[Tuple[int, int], CardinalDirection]] = goal_state
        swamp_hops = 0
        total_turns = 0
        while cur is not None and cur != start_state:
            t_coord, d_used = cur
            tiles_rev.append(t_coord)
            dirs_rev.append(d_used)
            node = maze.tiles.get(t_coord)
            if node is not None and node.is_swamp:
                swamp_hops += 1
            prev = parent.get(cur)
            if prev is not None:
                rec = maze.edges.get(make_edge_key(prev[0], t_coord))
                if rec is not None and rec.state != EdgeState.OPEN:
                    if rec.traversed:
                        used_fallback_traversed = True
                    else:
                        used_fallback_uncertain = True
                elif rec is None:
                    used_fallback_uncertain = True
                if prev[1] != d_used:
                    total_turns += self._turn_steps(prev[1], d_used)
            cur = prev
        tiles_rev.append(start)

        tiles = list(reversed(tiles_rev))
        directions = list(reversed(dirs_rev))
        if start_dir is not None and directions and directions[0] != start_dir:
            total_turns += self._turn_steps(start_dir, directions[0])

        est_real_s = goal_steps * 1.35 + total_turns * 0.70 + swamp_hops * 1.5
        est_game_s = goal_steps * 1.35 + total_turns * 0.70 + swamp_hops * SWAMP_GAME_TIME_PENALTY_S
        reason = "ok"
        if used_fallback_traversed:
            reason = "fallback_traversed_reconcile"
        elif used_fallback_uncertain:
            reason = "fallback_uncertain_reval"
        return PlannedRoute(
            found=True,
            tiles=tiles,
            directions=directions,
            total_cost=best_cost[goal_state],
            estimated_time_s=est_real_s,
            reason=reason,
            estimated_game_time_s=est_game_s,
        )

    def find_best_frontier(
        self,
        maze: MazeMap,
        current: Tuple[int, int],
        current_dir: Optional[CardinalDirection] = None,
        frontiers: Optional[Iterable[Tuple[int, int]]] = None,
    ) -> PlannedRoute:
        """Select lowest-cost reachable unvisited frontier tile using safe shortest paths."""
        candidates = list(frontiers) if frontiers is not None else maze.get_frontiers()
        if not candidates:
            return PlannedRoute(False, [], [], 0.0, 0.0, "no_frontiers")

        best_route: Optional[PlannedRoute] = None
        for goal in sorted(candidates):
            route = self.plan_path(
                maze=maze,
                start=current,
                goal=goal,
                start_dir=current_dir,
                allow_goal_unvisited=True,
                require_visited_intermediates=True,
            )
            if not route.found:
                continue
            if best_route is None or (
                route.total_cost + 1e-9 < best_route.total_cost
                or (
                    abs(route.total_cost - best_route.total_cost) <= 1e-9
                    and len(route.tiles) < len(best_route.tiles)
                )
            ):
                best_route = route

        if best_route is None:
            return PlannedRoute(False, [], [], 0.0, 0.0, "no_reachable_frontiers")
        return best_route


# ==========================================================================
# Module: rescue_bot/kinematics.py
# ==========================================================================
@dataclass(frozen=True)
class MotionResult:
    """Outcome and telemetry summary of a closed-loop motion primitive."""

    success: bool
    reason: str
    elapsed_s: float
    traveled_m: float
    final_yaw_rad: Optional[float]
    gps_delta_m: Optional[float] = None
    yaw_delta_rad: Optional[float] = None
    directional_progress_m: Optional[float] = None
    slip_detected: bool = False
    target_error_m: Optional[float] = None


class MotionController:
    """Closed-loop differential-drive controller built on RobotHAL and SensorSuite."""

    def __init__(
        self,
        hal: RobotHAL,
        sensors: SensorSuite,
        localizer: Optional[RobotLocalizer] = None,
        terrain: Optional[TerrainClassifier] = None,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.terrain = terrain
        self._terrain_obs_callback: Optional[Callable[[float, float, TerrainReading], None]] = None

    def set_terrain_observation_callback(
        self,
        callback: Optional[Callable[[float, float, TerrainReading], None]],
    ) -> None:
        """Register per-step floor terrain callback invoked with world colour-sensor (x, z)."""
        self._terrain_obs_callback = callback

    def wheel_speeds_for_twist(self, linear_m_s: float, angular_rad_s: float) -> Tuple[float, float]:
        """Convert (v, omega) twist to (left_rad_s, right_rad_s) with curvature-preserving scaling.

        Positive angular_rad_s turns LEFT (+yaw around +Y up axis).
        """
        r = self.hal.params.wheel_radius_m
        half_track = self.hal.params.axle_track_m / 2.0
        left = (linear_m_s - angular_rad_s * half_track) / r
        right = (linear_m_s + angular_rad_s * half_track) / r

        max_speed = self.hal.params.max_wheel_speed_rad_s
        peak = max(abs(left), abs(right))
        if peak > max_speed and peak > 1e-9:
            scale = max_speed / peak
            left *= scale
            right *= scale
        return left, right

    def drive_twist(self, linear_m_s: float, angular_rad_s: float) -> Tuple[float, float]:
        """Command a continuous (linear, angular) body velocity."""
        left, right = self.wheel_speeds_for_twist(linear_m_s, angular_rad_s)
        return self.hal.set_wheel_velocities(left, right)

    def drive_wheels(self, left_rad_s: float, right_rad_s: float) -> Tuple[float, float]:
        """Command individual wheel speeds clamped to hardware limits."""
        return self.hal.set_wheel_velocities(left_rad_s, right_rad_s)

    def stop(self, hold_steps: int = 1) -> bool:
        """Stop drive motors and step simulation `hold_steps` times."""
        self.hal.stop_motors()
        for _ in range(max(0, hold_steps)):
            self.hal.stop_motors()
            if not self.hal.step():
                return False
        return True

    def wait(self, duration_s: float) -> bool:
        """Keep motors stopped and step simulation for `duration_s` seconds."""
        start_t = self.hal.get_time()
        while (self.hal.get_time() - start_t) < duration_s:
            self.hal.stop_motors()
            if not self.hal.step():
                return False
        return True

    @staticmethod
    def _measure_gps_delta_m(
        start_gps: Optional[GpsReading],
        end_gps: Optional[GpsReading],
    ) -> Optional[float]:
        """Compute 2D planar (X, Z) displacement between two GPS readings."""
        if start_gps is None or end_gps is None:
            return None
        return math.hypot(end_gps.x - start_gps.x, end_gps.z - start_gps.z)

    def _check_directional_obstacle(self, direction: float) -> Optional[str]:
        """Return stop reason if a nearby obstacle blocks forward (>0) or reverse (<0) motion."""
        scan = self.sensors.read_lidar()
        if scan is not None:
            _, stop_thresh = self.sensors.clearance_thresholds("lidar")
            center_deg = 0.0 if direction > 0.0 else 180.0
            sweep = scan.get_corridor_clearance(center_deg, half_width_m=0.040, max_angle_deg=55.0)
            if sweep is None:
                label = "obstacle_front" if direction > 0.0 else "obstacle_back"
                return f"{label}(invalid_lidar_sector)"
            if sweep <= stop_thresh:
                label = "obstacle_front" if direction > 0.0 else "obstacle_back"
                return f"{label}({sweep:.3f}m<={stop_thresh:.3f}m,lidar)"
            if direction > 0.0:
                shoulder_thresh = min(stop_thresh * 0.72, 0.046)
                fl_s = scan.get_sector_min(38.0, 10.0)
                fr_s = scan.get_sector_min(-38.0, 10.0)
                if fl_s is not None and fl_s <= shoulder_thresh:
                    return f"obstacle_front_diag(left={fl_s:.3f}m<={shoulder_thresh:.3f}m,lidar)"
                if fr_s is not None and fr_s <= shoulder_thresh:
                    return f"obstacle_front_diag(right={fr_s:.3f}m<={shoulder_thresh:.3f}m,lidar)"
            return None

        cardinal = self.sensors.get_cardinal_distances()
        if cardinal.source == "none":
            return None
        _, stop_thresh = self.sensors.clearance_thresholds(cardinal.source)
        if direction > 0.0:
            if cardinal.source == "ir_sensors":
                assess = self.sensors.assess_ir_front_hazard(front_stop_thresh_m=stop_thresh)
                if assess.blocked:
                    self.hal.logger.warn(f"Obstacle IR stop: {assess.reason} | {assess.ir_snapshot_str}")
                    return assess.reason
                return None
            if cardinal.front is not None and cardinal.front <= stop_thresh:
                return f"obstacle_front({cardinal.front:.3f}m<={stop_thresh:.3f}m,{cardinal.source})"
        if direction < 0.0 and cardinal.back is not None and cardinal.back <= stop_thresh:
            return f"obstacle_back({cardinal.back:.3f}m<={stop_thresh:.3f}m,{cardinal.source})"
        return None

    def _localizer_drop_state(self) -> Tuple[Optional[bool], str]:
        """Query calibrated vertical drop confirmation state from RobotLocalizer if attached."""
        if self.localizer is None:
            return None, ""
        pose = self.localizer.current_pose()
        drop_flag = self.localizer.has_fallen_into_trap()
        detail = (
            f"gps_vertical_drop(raw_y={pose.raw_gps_y:.4f}m, filt_y={pose.y:.4f}m, "
            f"base_y={pose.ground_y:.4f}m, drop={pose.vertical_drop_m:.4f}m, "
            f"frames={pose.drop_confirm_steps}/{TRAP_DROP_CONFIRM_STEPS})"
        )
        return drop_flag, detail

    def _classify_terrain_with_localizer(self) -> Optional[TerrainReading]:
        if self.terrain is None:
            return None
        drop_flag, drop_detail = self._localizer_drop_state()
        return self.terrain.classify_current(drop_confirmed=drop_flag, drop_detail=drop_detail)

    def _check_trap_ahead(self) -> Optional[TerrainReading]:
        """Inspect downward colour sensor and calibrated GPS drop for confirmed trap hazard."""
        if self.terrain is None:
            return None
        reading = self._classify_terrain_with_localizer()
        if reading is None:
            return None
        if reading.terrain == TerrainType.TRAP and not reading.is_hazard:
            self.hal.logger.debug(
                f"Candidate trap before move start ({reading.hazard_reason}); stepping once to confirm."
            )
            if not self.hal.step():
                return None
            reading = self._classify_terrain_with_localizer()
            if reading is None:
                return None
        if reading.is_hazard:
            pose = self.localizer.current_pose() if self.localizer is not None else None
            if pose is not None:
                self.terrain.record_trap_position(pose.x, pose.z)
            else:
                gps = self.sensors.read_gps()
                if gps is not None:
                    self.terrain.record_trap_position(gps.x, gps.z)
            return reading
        return None

    def move_distance(
        self,
        distance_m: float,
        speed_rad_s: float = 4.5,
        tolerance_m: float = 0.003,
        timeout_s: float = 10.0,
        hold_heading: bool = True,
        kp_heading: float = 3.0,
        stop_on_obstacle: bool = True,
        stop_on_trap: bool = True,
        adapt_speed_to_terrain: bool = False,
        step_callback: Optional[Callable[[], Optional[bool]]] = None,
        heading_trim_fn: Optional[Callable[[], float]] = None,
        hold_yaw_rad: Optional[float] = None,
        target_xz: Optional[Tuple[float, float]] = None,
        target_tolerance_m: float = TILE_ARRIVAL_TOLERANCE_M,
        validate_gps_progress: bool = True,
    ) -> MotionResult:
        """Drive forward (>0) or backward (<0) by `distance_m` with GPS+encoder validation."""
        if not self.hal.capabilities.has_drive_motors:
            self.hal.logger.warn("Cannot move_distance: drive motors missing (reason=no_motors).")
            return MotionResult(False, "no_motors", 0.0, 0.0, None)

        if abs(distance_m) <= tolerance_m:
            self.stop(1)
            orient = self.sensors.read_orientation()
            gps_now = self.sensors.read_gps()
            t_err = (
                math.hypot(gps_now.x - target_xz[0], gps_now.z - target_xz[1])
                if (gps_now is not None and target_xz is not None)
                else None
            )
            return MotionResult(
                True,
                "within_tolerance",
                0.0,
                0.0,
                orient.yaw if orient else None,
                0.0,
                0.0,
                directional_progress_m=0.0,
                slip_detected=False,
                target_error_m=t_err,
            )

        base_speed = min(abs(speed_rad_s), self.hal.params.max_wheel_speed_rad_s)
        min_speed = 1.2
        direction = 1.0 if distance_m > 0.0 else -1.0
        target_abs = abs(distance_m)

        start_t = self.hal.get_time()
        last_t = start_t
        last_debug_t = start_t - 1.0
        start_gps = self.sensors.read_gps()
        start_enc = self.sensors.read_encoders()
        start_orient = self.sensors.read_orientation()
        if hold_yaw_rad is not None:
            target_yaw: Optional[float] = wrap_angle_rad(hold_yaw_rad)
        else:
            target_yaw = start_orient.yaw if start_orient is not None else None

        start_anchor_xz: Optional[Tuple[float, float]] = None
        if start_gps is not None:
            loc_filt = self.localizer.gps_filtered_position() if self.localizer is not None else None
            if loc_filt is not None and math.hypot(loc_filt[0] - start_gps.x, loc_filt[1] - start_gps.z) <= 0.015:
                start_anchor_xz = loc_filt
            else:
                start_anchor_xz = (start_gps.x, start_gps.z)

        gps_filt_x = start_anchor_xz[0] if start_anchor_xz is not None else 0.0
        gps_filt_z = start_anchor_xz[1] if start_anchor_xz is not None else 0.0

        intended_unit: Optional[Tuple[float, float]] = None
        if target_xz is not None and start_anchor_xz is not None:
            tdx = target_xz[0] - start_anchor_xz[0]
            tdz = target_xz[1] - start_anchor_xz[1]
            tdist = math.hypot(tdx, tdz)
            if tdist > 0.008:
                intended_unit = (tdx / tdist, tdz / tdist)
        if intended_unit is None:
            world_aligned = (
                hold_yaw_rad is not None
                or (start_orient is not None and start_orient.source == "inertial_unit")
                or (self.localizer is not None and self.localizer.is_world_yaw_calibrated)
            )
            if world_aligned:
                ref_yaw = (
                    target_yaw
                    if target_yaw is not None
                    else (self.localizer.current_pose().yaw_rad if self.localizer is not None else 0.0)
                )
                intended_unit = (-direction * math.sin(ref_yaw), -direction * math.cos(ref_yaw))

        def _dir_prog_from(gx: float, gz: float) -> float:
            if start_anchor_xz is None:
                return 0.0
            dx = gx - start_anchor_xz[0]
            dz = gz - start_anchor_xz[1]
            if intended_unit is not None:
                return dx * intended_unit[0] + dz * intended_unit[1]
            return math.hypot(dx, dz)

        traveled_signed = 0.0
        reason = "completed"
        success = False
        enc_completed = False
        slip_detected = False
        slip_confirm_steps = 0
        slip_throttle = False
        rolling_samples: Deque[Tuple[float, float, float]] = deque()
        if start_anchor_xz is not None:
            rolling_samples.append((0.0, gps_filt_x, gps_filt_z))
        last_cmd: Tuple[float, float] = (0.0, 0.0)

        gps_start_str = f"({start_gps.x:.3f}, {start_gps.z:.3f})" if start_gps else "N/A"
        yaw_start_str = f"{math.degrees(target_yaw):.1f}deg" if target_yaw is not None else "N/A"
        self.hal.logger.debug(
            f"Starting move_distance({distance_m:+.3f}m, speed={base_speed:.2f}rad/s) | "
            f"start_xz={gps_start_str} | start_yaw={yaw_start_str}"
        )

        if stop_on_obstacle:
            initial_block = self._check_directional_obstacle(direction)
            if initial_block is not None:
                self.stop(1)
                final_gps = self.sensors.read_gps()
                final_orient = self.sensors.read_orientation()
                gps_delta = self._measure_gps_delta_m(start_gps, final_gps)
                yaw_delta = (
                    wrap_angle_rad(final_orient.yaw - target_yaw)
                    if (final_orient is not None and target_yaw is not None)
                    else None
                )
                self.hal.logger.warn(
                    f"Aborted move_distance({distance_m:+.3f}m) before start: {initial_block}"
                )
                return MotionResult(
                    success=False,
                    reason=initial_block,
                    elapsed_s=self.hal.get_time() - start_t,
                    traveled_m=0.0,
                    final_yaw_rad=final_orient.yaw if final_orient else None,
                    gps_delta_m=gps_delta,
                    yaw_delta_rad=yaw_delta,
                    directional_progress_m=0.0,
                    slip_detected=False,
                )

        if stop_on_trap and direction > 0.0:
            initial_trap = self._check_trap_ahead()
            if initial_trap is not None:
                self.stop(1)
                final_gps = self.sensors.read_gps()
                final_orient = self.sensors.read_orientation()
                self.hal.logger.warn(
                    f"Aborted move_distance({distance_m:+.3f}m): CONFIRMED TRAP ahead "
                    f"[{initial_trap.hazard_reason}]"
                )
                return MotionResult(
                    success=False,
                    reason="trap_detected",
                    elapsed_s=self.hal.get_time() - start_t,
                    traveled_m=0.0,
                    final_yaw_rad=final_orient.yaw if final_orient else None,
                    gps_delta_m=self._measure_gps_delta_m(start_gps, final_gps),
                    yaw_delta_rad=(
                        wrap_angle_rad(final_orient.yaw - target_yaw)
                        if (final_orient is not None and target_yaw is not None)
                        else None
                    ),
                    directional_progress_m=0.0,
                    slip_detected=False,
                )

        while True:
            now = self.hal.get_time()
            dt = max(0.0, now - last_t)
            last_t = now
            elapsed = now - start_t

            enc = self.sensors.read_encoders()
            if start_enc is not None and enc is not None:
                dl = (enc[0] - start_enc[0]) * self.hal.params.wheel_radius_m
                dr = (enc[1] - start_enc[1]) * self.hal.params.wheel_radius_m
                traveled_signed = 0.5 * (dl + dr)
            else:
                # Open-loop fallback if encoders are unavailable
                traveled_signed += direction * (base_speed * self.hal.params.wheel_radius_m) * dt

            enc_abs = max(0.0, direction * traveled_signed)

            cur_gps = self.sensors.read_gps()
            if cur_gps is not None:
                if start_anchor_xz is None or (
                    enc_abs <= 0.015
                    and math.hypot(cur_gps.x - gps_filt_x, cur_gps.z - gps_filt_z) > 0.045
                ):
                    start_anchor_xz = (cur_gps.x, cur_gps.z)
                    gps_filt_x, gps_filt_z = cur_gps.x, cur_gps.z
                    rolling_samples.clear()
                    rolling_samples.append((enc_abs, gps_filt_x, gps_filt_z))
                elif math.hypot(cur_gps.x - gps_filt_x, cur_gps.z - gps_filt_z) <= 0.050:
                    gps_filt_x += 0.45 * (cur_gps.x - gps_filt_x)
                    gps_filt_z += 0.45 * (cur_gps.z - gps_filt_z)
                else:
                    # Confirmed jump or rapid snap fallback
                    gps_filt_x, gps_filt_z = cur_gps.x, cur_gps.z
                if intended_unit is None and start_anchor_xz is not None:
                    dx0 = gps_filt_x - start_anchor_xz[0]
                    dz0 = gps_filt_z - start_anchor_xz[1]
                    d0 = math.hypot(dx0, dz0)
                    if d0 >= 0.015:
                        intended_unit = (dx0 / d0, dz0 / d0)

            remaining = target_abs - (direction * traveled_signed)
            if remaining <= tolerance_m:
                enc_completed = True
                reason = "completed"
                break
            if elapsed >= timeout_s:
                reason = "timeout"
                break
            if stop_on_obstacle:
                obstacle_reason = self._check_directional_obstacle(direction)
                if obstacle_reason is not None:
                    reason = obstacle_reason
                    self.hal.logger.warn(
                        f"Stopping move_distance({distance_m:+.3f}m) early due to {obstacle_reason} "
                        f"after {traveled_signed:+.4f}m"
                    )
                    break

            if validate_gps_progress and start_anchor_xz is not None and cur_gps is not None and target_abs >= MOTION_VALIDATION_MIN_DIST_M:
                rolling_samples.append((enc_abs, gps_filt_x, gps_filt_z))
                while len(rolling_samples) >= 2 and (enc_abs - rolling_samples[1][0]) >= MOTION_SLIP_ROLLING_ENC_M:
                    rolling_samples.popleft()

                step_slip = False
                if rolling_samples and (enc_abs - rolling_samples[0][0]) >= MOTION_SLIP_ROLLING_ENC_M:
                    o_enc, o_gx, o_gz = rolling_samples[0]
                    d_enc = enc_abs - o_enc
                    if intended_unit is not None:
                        d_prog = (gps_filt_x - o_gx) * intended_unit[0] + (gps_filt_z - o_gz) * intended_unit[1]
                    else:
                        d_prog = math.hypot(gps_filt_x - o_gx, gps_filt_z - o_gz)
                    if d_prog < max(0.008, d_enc * 0.30 - 0.010):
                        step_slip = True

                cum_prog = _dir_prog_from(gps_filt_x, gps_filt_z)
                if enc_abs >= MOTION_SLIP_CHECK_MIN_ENC_M:
                    min_cum = max(0.010, enc_abs * MOTION_SLIP_MIN_RATIO - MOTION_SLIP_NOISE_MARGIN_M)
                    if cum_prog < min_cum:
                        step_slip = True

                if step_slip:
                    slip_confirm_steps += 1
                    slip_throttle = True
                    if slip_confirm_steps >= MOTION_SLIP_CONFIRM_STEPS:
                        slip_detected = True
                        reason = "suspected_slip"
                        self.hal.logger.warn(
                            f"Stopping move_distance({distance_m:+.3f}m): SUSPECTED_SLIP | "
                            f"enc={enc_abs:.4f}m, dir_prog={cum_prog:.4f}m"
                        )
                        break
                else:
                    slip_confirm_steps = 0
                    slip_throttle = False

            active_speed = base_speed
            if slip_throttle:
                active_speed = min(active_speed, 2.8)
            diag_assess: Optional[IrFrontAssessment] = None
            if direction > 0.0 and self.hal.lidar is not None:
                l_scan = self.sensors.read_lidar()
                if l_scan is not None:
                    l_fl = l_scan.get_sector_min(38.0, 10.0)
                    l_fr = l_scan.get_sector_min(-38.0, 10.0)
                    l_diag_min = min((v for v in (l_fl, l_fr) if v is not None), default=1.0)
                    if l_diag_min <= 0.056:
                        active_speed = min(active_speed, 2.8)
            if direction > 0.0 and self.hal.lidar is None and self.hal.distance_sensors:
                diag_assess = self.sensors.assess_ir_front_hazard()
                if diag_assess.speed_cap_rad_s is not None:
                    active_speed = min(active_speed, diag_assess.speed_cap_rad_s)
            if self.terrain is not None and (stop_on_trap or adapt_speed_to_terrain or self._terrain_obs_callback is not None):
                t_read = self._classify_terrain_with_localizer()
                if t_read is not None:
                    if self._terrain_obs_callback is not None and not t_read.is_hazard:
                        pose_t = self.localizer.current_pose() if self.localizer is not None else None
                        if pose_t is not None:
                            sens_fwd = 0.030 if self.hal.capabilities.profile != "default_epuck" else 0.025
                            sx = pose_t.x + sens_fwd * (-math.sin(pose_t.yaw_rad))
                            sz = pose_t.z + sens_fwd * (-math.cos(pose_t.yaw_rad))
                            try:
                                self._terrain_obs_callback(sx, sz, t_read)
                            except Exception:
                                pass
                    if stop_on_trap and direction > 0.0 and t_read.is_hazard:
                        pose = self.localizer.current_pose() if self.localizer is not None else None
                        px, pz = (pose.x, pose.z) if pose is not None else (0.0, 0.0)
                        if pose is not None:
                            self.terrain.record_trap_position(pose.x, pose.z)
                        reason = "trap_detected"
                        self.hal.logger.warn(
                            f"Stopping move_distance({distance_m:+.3f}m): CONFIRMED TRAP at "
                            f"d={traveled_signed:+.4f}m pose=({px:.3f},{pz:.3f}) | trigger={t_read.hazard_reason}"
                        )
                        break
                    if t_read.terrain == TerrainType.TRAP and not t_read.is_hazard and stop_on_trap and direction > 0.0:
                        self.hal.logger.debug(
                            f"Pending trap confirmation ({t_read.hazard_reason}); slowing to "
                            f"{t_read.recommended_speed_rad_s:.2f} rad/s."
                        )
                        active_speed = min(active_speed, t_read.recommended_speed_rad_s)
                    elif adapt_speed_to_terrain and t_read.recommended_speed_rad_s > 0.0:
                        active_speed = min(active_speed, self.hal.params.max_wheel_speed_rad_s, t_read.recommended_speed_rad_s)

            # Smooth deceleration ramp over the final 2.5 cm
            ramp = min(1.0, max(min_speed / max(active_speed, 1e-6), remaining / 0.025))
            wheel_cmd = direction * max(min_speed, active_speed * ramp)

            turn_trim = 0.0
            orient = self.sensors.read_orientation()
            if hold_heading and target_yaw is not None and orient is not None:
                yaw_err = wrap_angle_rad(target_yaw - orient.yaw)
                if heading_trim_fn is not None and direction > 0.0:
                    yaw_err = wrap_angle_rad(yaw_err + float(heading_trim_fn()))
                elif diag_assess is not None and diag_assess.centering_bias_rad != 0.0 and direction > 0.0:
                    yaw_err = wrap_angle_rad(yaw_err + diag_assess.centering_bias_rad)
                turn_trim = max(-1.5, min(1.5, kp_heading * yaw_err))

            # Maintain heading: positive yaw_err -> need positive (left) rotation -> left slower, right faster
            left_cmd = wheel_cmd - turn_trim
            right_cmd = wheel_cmd + turn_trim
            peak = max(abs(left_cmd), abs(right_cmd))
            max_limit = self.hal.params.max_wheel_speed_rad_s
            if peak > max_limit:
                scale = max_limit / peak
                left_cmd *= scale
                right_cmd *= scale

            last_cmd = self.hal.set_wheel_velocities(left_cmd, right_cmd)
            if (now - last_debug_t) >= 0.25:
                cur_d = _dir_prog_from(gps_filt_x, gps_filt_z) if start_anchor_xz is not None else None
                cur_yaw = f"{orient.yaw_deg:.1f}deg" if orient else "N/A"
                cur_d_str = f"{cur_d:.4f}m" if cur_d is not None else "N/A"
                self.hal.logger.debug(
                    f"Move tick | cmd=(L={last_cmd[0]:+.2f}, R={last_cmd[1]:+.2f})rad/s | "
                    f"enc={traveled_signed:+.4f}m/{distance_m:+.3f}m | dir_gps={cur_d_str} | yaw={cur_yaw}"
                )
                last_debug_t = now

            if not self.hal.step():
                reason = "sim_ended"
                break
            if step_callback is not None:
                cb_keep_going = step_callback()
                if cb_keep_going is False:
                    reason = "aborted_by_callback"
                    break

        self.stop(2)
        final_gps = self.sensors.read_gps()
        final_orient = self.sensors.read_orientation()
        if final_gps is not None and start_anchor_xz is not None:
            if math.hypot(final_gps.x - gps_filt_x, final_gps.z - gps_filt_z) <= 0.025:
                settled_x = 0.5 * (gps_filt_x + final_gps.x)
                settled_z = 0.5 * (gps_filt_z + final_gps.z)
            else:
                settled_x, settled_z = final_gps.x, final_gps.z
            gps_delta: Optional[float] = math.hypot(settled_x - start_anchor_xz[0], settled_z - start_anchor_xz[1])
            dir_prog: Optional[float] = _dir_prog_from(settled_x, settled_z)
            target_error_m: Optional[float] = (
                math.hypot(settled_x - target_xz[0], settled_z - target_xz[1])
                if target_xz is not None
                else None
            )
        else:
            gps_delta = self._measure_gps_delta_m(start_gps, final_gps)
            dir_prog = gps_delta
            target_error_m = None

        enc_abs_final = abs(traveled_signed)
        if enc_completed:
            success = True
            if (
                validate_gps_progress
                and start_anchor_xz is not None
                and final_gps is not None
                and dir_prog is not None
                and target_abs >= MOTION_VALIDATION_MIN_DIST_M
            ):
                min_slip_prog = max(0.010, enc_abs_final * MOTION_SLIP_MIN_RATIO - MOTION_SLIP_NOISE_MARGIN_M)
                min_goal_prog = max(0.015, target_abs * MOTION_PROGRESS_MIN_RATIO - 0.014)
                if enc_abs_final >= MOTION_SLIP_CHECK_MIN_ENC_M and dir_prog < min_slip_prog:
                    success = False
                    reason = "suspected_slip"
                    slip_detected = True
                elif dir_prog < min_goal_prog:
                    success = False
                    reason = "insufficient_progress"
                elif target_error_m is not None and target_error_m > target_tolerance_m:
                    success = False
                    reason = "target_not_reached"
        elif reason == "timeout" and validate_gps_progress and dir_prog is not None and target_abs >= MOTION_VALIDATION_MIN_DIST_M:
            if enc_abs_final >= MOTION_SLIP_CHECK_MIN_ENC_M and dir_prog < max(0.010, enc_abs_final * MOTION_SLIP_MIN_RATIO - MOTION_SLIP_NOISE_MARGIN_M):
                reason = "suspected_slip"
                slip_detected = True
            elif dir_prog < max(0.015, target_abs * MOTION_PROGRESS_MIN_RATIO - 0.014):
                reason = "insufficient_progress"

        yaw_delta = (
            wrap_angle_rad(final_orient.yaw - target_yaw)
            if (final_orient is not None and target_yaw is not None)
            else None
        )
        elapsed_total = self.hal.get_time() - start_t
        gps_delta_str = f"{gps_delta:.4f}m" if gps_delta is not None else "N/A"
        dir_prog_str = f"{dir_prog:+.4f}m" if dir_prog is not None else "N/A"
        terr_str = f"{target_error_m:.4f}m" if target_error_m is not None else "N/A"
        yaw_delta_str = f"{math.degrees(yaw_delta):+.1f}deg" if yaw_delta is not None else "N/A"
        self.hal.logger.info(
            f"Move done ({distance_m:+.3f}m) | success={success} | reason={reason} | t={elapsed_total:.2f}s | "
            f"enc_d={traveled_signed:+.4f}m | gps_d={gps_delta_str} | dir_prog={dir_prog_str} | "
            f"slip={slip_detected} | target_err={terr_str} | yaw_delta={yaw_delta_str} | "
            f"last_cmd=(L={last_cmd[0]:+.2f}, R={last_cmd[1]:+.2f})rad/s"
        )
        return MotionResult(
            success=success,
            reason=reason,
            elapsed_s=elapsed_total,
            traveled_m=traveled_signed,
            final_yaw_rad=final_orient.yaw if final_orient else None,
            gps_delta_m=gps_delta,
            yaw_delta_rad=yaw_delta,
            directional_progress_m=dir_prog,
            slip_detected=slip_detected,
            target_error_m=target_error_m,
        )

    def turn_to_yaw(
        self,
        target_yaw_rad: float,
        max_omega_rad_s: float = 3.2,
        tolerance_rad: float = math.radians(1.5),
        timeout_s: float = 8.0,
        kp: float = 4.0,
        settle_steps: int = 2,
    ) -> MotionResult:
        """Rotate in place to an absolute yaw angle in radians."""
        if not self.hal.capabilities.has_drive_motors:
            self.hal.logger.warn("Cannot turn_to_yaw: drive motors missing (reason=no_motors).")
            return MotionResult(False, "no_motors", 0.0, 0.0, None)

        orient = self.sensors.read_orientation()
        if orient is None:
            self.hal.logger.warn("Cannot turn_to_yaw: no yaw sensor or encoder feedback (reason=no_orientation_sensor).")
            return MotionResult(False, "no_orientation_sensor", 0.0, 0.0, None)

        start_yaw = orient.yaw
        start_gps = self.sensors.read_gps()
        target = wrap_angle_rad(target_yaw_rad)
        start_t = self.hal.get_time()
        last_debug_t = start_t - 1.0
        in_band_count = 0
        reason = "completed"
        success = False
        min_omega = 0.6
        last_cmd: Tuple[float, float] = (0.0, 0.0)

        self.hal.logger.debug(
            f"Starting turn_to_yaw: {math.degrees(start_yaw):.1f}deg -> {math.degrees(target):.1f}deg "
            f"(delta={math.degrees(wrap_angle_rad(target - start_yaw)):+.1f}deg, src={orient.source})"
        )

        while True:
            now = self.hal.get_time()
            elapsed = now - start_t
            orient = self.sensors.read_orientation()
            if orient is None:
                reason = "orientation_lost"
                break

            err = wrap_angle_rad(target - orient.yaw)
            if abs(err) <= tolerance_rad:
                in_band_count += 1
                self.hal.stop_motors()
                if in_band_count >= settle_steps:
                    success = True
                    reason = "completed"
                    break
            else:
                in_band_count = 0
                if elapsed >= timeout_s:
                    reason = "timeout"
                    break
                raw_omega = kp * err
                mag = max(min_omega, min(abs(max_omega_rad_s), abs(raw_omega)))
                omega = math.copysign(mag, err)
                last_cmd = self.drive_twist(0.0, omega)
                if (now - last_debug_t) >= 0.25:
                    self.hal.logger.debug(
                        f"Turn tick | cmd=(L={last_cmd[0]:+.2f}, R={last_cmd[1]:+.2f})rad/s | "
                        f"yaw={orient.yaw_deg:.1f}deg | err={math.degrees(err):+.1f}deg"
                    )
                    last_debug_t = now

            if not self.hal.step():
                reason = "sim_ended"
                break

        self.stop(2)
        final_gps = self.sensors.read_gps()
        final_orient = self.sensors.read_orientation()
        gps_delta = self._measure_gps_delta_m(start_gps, final_gps)
        yaw_delta = wrap_angle_rad(final_orient.yaw - start_yaw) if final_orient is not None else None
        elapsed_total = self.hal.get_time() - start_t
        end_yaw_str = f"{final_orient.yaw_deg:.1f}deg" if final_orient else "N/A"
        yaw_delta_str = f"{math.degrees(yaw_delta):+.1f}deg" if yaw_delta is not None else "N/A"
        gps_delta_str = f"{gps_delta:.4f}m" if gps_delta is not None else "N/A"
        self.hal.logger.info(
            f"Turn done (target={math.degrees(target):.1f}deg) | success={success} | reason={reason} | t={elapsed_total:.2f}s | "
            f"yaw={math.degrees(start_yaw):.1f}deg->{end_yaw_str} (delta={yaw_delta_str}) | gps_d={gps_delta_str} | "
            f"last_cmd=(L={last_cmd[0]:+.2f}, R={last_cmd[1]:+.2f})rad/s"
        )
        return MotionResult(
            success=success,
            reason=reason,
            elapsed_s=elapsed_total,
            traveled_m=0.0,
            final_yaw_rad=final_orient.yaw if final_orient else None,
            gps_delta_m=gps_delta,
            yaw_delta_rad=yaw_delta,
        )

    def turn_by_angle(
        self,
        angle_rad: float,
        max_omega_rad_s: float = 3.2,
        tolerance_rad: float = math.radians(1.5),
        timeout_s: float = 8.0,
    ) -> MotionResult:
        """Rotate in place by `angle_rad` (+left/CCW, -right/CW)."""
        orient = self.sensors.read_orientation()
        if orient is None:
            self.hal.logger.warn("Cannot turn_by_angle: no orientation or encoder source.")
            return MotionResult(False, "no_orientation_sensor", 0.0, 0.0, None)
        target_yaw = wrap_angle_rad(orient.yaw + angle_rad)
        return self.turn_to_yaw(
            target_yaw_rad=target_yaw,
            max_omega_rad_s=max_omega_rad_s,
            tolerance_rad=tolerance_rad,
            timeout_s=timeout_s,
        )

    def turn_left_deg(self, degrees: float, max_omega_rad_s: float = 3.2) -> MotionResult:
        """Rotate left (CCW) by `degrees`."""
        return self.turn_by_angle(math.radians(abs(degrees)), max_omega_rad_s=max_omega_rad_s)

    def turn_right_deg(self, degrees: float, max_omega_rad_s: float = 3.2) -> MotionResult:
        """Rotate right (CW) by `degrees`."""
        return self.turn_by_angle(-math.radians(abs(degrees)), max_omega_rad_s=max_omega_rad_s)


# ==========================================================================
# Module: rescue_bot/comms.py
# ==========================================================================
@dataclass(frozen=True)
class GameInfo:
    """Parsed 16-byte game telemetry packet ('c f i i') from MainSupervisor."""

    score: float
    remaining_game_time_s: int
    remaining_real_time_s: int
    received_at_sim_time_s: float


class SupervisorComms:
    """Implements Erebus v26.1 supervisor protocol verified against MainSupervisor.py & Robot.py."""

    def __init__(self, hal: RobotHAL) -> None:
        self.hal = hal
        self.latest_game_info: Optional[GameInfo] = None
        self.lop_count: int = 0
        self._pending_lop_event: bool = False

    def poll_packets(self) -> int:
        """Drain receiver queue and process all supervisor messages. Returns count processed."""
        receiver = self.hal.receiver
        if receiver is None:
            return 0
        processed = 0
        while receiver.getQueueLength() > 0:
            raw = receiver.getBytes()
            processed += 1
            try:
                self._handle_packet(raw)
            except Exception as exc:
                self.hal.logger.warn(f"Failed to parse supervisor packet ({len(raw)}B): {exc}")
            receiver.nextPacket()
        return processed

    def _handle_packet(self, data: bytes) -> None:
        length = len(data)
        if length == 16:
            tag_b, score, game_left, real_left = struct.unpack("c f i i", data)
            if tag_b.decode("utf-8", errors="ignore") == "G":
                self.latest_game_info = GameInfo(
                    score=float(score),
                    remaining_game_time_s=int(game_left),
                    remaining_real_time_s=int(real_left),
                    received_at_sim_time_s=self.hal.get_time(),
                )
        elif length == 1:
            (tag_b,) = struct.unpack("c", data)
            if tag_b.decode("utf-8", errors="ignore") == "L":
                self.lop_count += 1
                self._pending_lop_event = True
                self.hal.logger.warn(f"Lack of Progress notification received (count={self.lop_count}).")

    def consume_lop_event(self) -> bool:
        """Return True once if a new Lack of Progress packet was received since last check."""
        flag = self._pending_lop_event
        self._pending_lop_event = False
        return flag

    def _send_bytes(self, payload: bytes, label: str) -> bool:
        if self.hal.emitter is None:
            self.hal.logger.error(f"Cannot send {label}: emitter device not available.")
            return False
        self.hal.emitter.send(payload)
        return True

    def request_game_info(self) -> bool:
        """Send 'G' packet requesting score and timers."""
        return self._send_bytes(struct.pack("c", b"G"), "game_info_request")

    def wait_for_fresh_game_info(self, timeout_s: float = 0.5) -> Tuple[Optional[GameInfo], bool]:
        """Request 'G' and step simulation until a fresh GameInfo packet arrives; returns (info, fresh)."""
        prev_time = self.latest_game_info.received_at_sim_time_s if self.latest_game_info else -1.0
        if not self.request_game_info():
            return None, False
        start_t = self.hal.get_time()
        while (self.hal.get_time() - start_t) < timeout_s:
            self.hal.refresh_wheel_velocities()
            if not self.hal.step():
                break
            self.poll_packets()
            if self.latest_game_info and self.latest_game_info.received_at_sim_time_s > prev_time:
                return self.latest_game_info, True
        return self.latest_game_info, False

    def wait_for_game_info(self, timeout_s: float = 0.5) -> Optional[GameInfo]:
        """Request 'G' and step simulation until a fresh GameInfo response arrives."""
        info, _fresh = self.wait_for_fresh_game_info(timeout_s=timeout_s)
        return info

    def request_lop(self) -> bool:
        """Send 'L' packet requesting Lack of Progress relocation to last checkpoint."""
        return self._send_bytes(struct.pack("c", b"L"), "lack_of_progress")

    def send_exit(self) -> bool:
        """Send 'E' packet signaling run completion (call on start tile for exit bonus)."""
        return self._send_bytes(struct.pack("c", b"E"), "exit_command")

    @staticmethod
    def pack_victim_or_target(x_m: float, z_m: float, symbol: str) -> bytes:
        """Pack 9-byte identification packet ('i i c') using integer centimeters."""
        sym = symbol.upper().strip()
        if sym not in ALL_REPORT_TYPES:
            raise ValueError(f"Unsupported victim/target symbol '{symbol}'. Expected one of {ALL_REPORT_TYPES}.")
        x_cm = int(round(x_m * 100.0))
        z_cm = int(round(z_m * 100.0))
        return struct.pack("i i c", x_cm, z_cm, sym.encode("utf-8"))

    def send_victim_or_target(
        self,
        x_m: float,
        z_m: float,
        symbol: str,
        motion: Optional[MotionController] = None,
        settle_stop: bool = True,
    ) -> bool:
        """Submit a victim or cognitive target report, enforcing >= 1.0 s stop rule if `motion` is given."""
        payload = self.pack_victim_or_target(x_m, z_m, symbol)
        if settle_stop and motion is not None:
            if not motion.wait(STOP_SETTLE_TIME_S):
                return False
        ok = self._send_bytes(payload, f"identification({symbol})")
        if ok and settle_stop and motion is not None:
            motion.wait(POST_EMIT_HOLD_S)
        return ok

    @staticmethod
    def pack_map_matrix(matrix: Sequence[Sequence[str]]) -> Tuple[bytes, Tuple[int, int]]:
        """Encode 2D map matrix into Erebus header ('2i') + UTF-8 comma-separated payload."""
        rows = len(matrix)
        if rows == 0:
            raise ValueError("Map matrix cannot be empty.")
        cols = len(matrix[0])
        if cols == 0 or any(len(r) != cols for r in matrix):
            raise ValueError("Map matrix must be rectangular and non-empty.")
        flat_tokens = [str(cell) for row in matrix for cell in row]
        header = struct.pack("2i", rows, cols)
        body = ",".join(flat_tokens).encode("utf-8")
        return header + body, (rows, cols)

    def evaluate_map(self) -> bool:
        """Send 'M' packet instructing MainSupervisor to evaluate previously transmitted map_data."""
        return self._send_bytes(struct.pack("c", b"M"), "map_evaluate")

    def submit_map(self, matrix: Sequence[Sequence[str]], evaluate: bool = True) -> bool:
        """Transmit map matrix to supervisor and optionally trigger 'M' evaluation."""
        payload, shape = self.pack_map_matrix(matrix)
        if not self._send_bytes(payload, f"map_data{shape}"):
            return False
        if evaluate:
            return self.evaluate_map()
        return True


# ==========================================================================
# Module: rescue_bot/rescue_reporting.py
# ==========================================================================
@dataclass(frozen=True)
class ReportingDecision:
    """Outcome of evaluating and (optionally) dry-run/mock submitting one target."""

    target_id: str
    report_code: str
    eligible: bool
    reason: str
    dry_run: bool
    transmitted: bool
    x_cm: int
    z_cm: int
    packet_bytes: Optional[bytes]
    robot_distance_m: float
    reported_distance_from_robot_m: float
    stationary_s: float
    same_side_cos: float


class StationaryTracker:
    """Tracks continuous zero-velocity stationary duration safely below auto-LoP threshold."""

    def __init__(
        self,
        vel_threshold_rad_s: float = STOP_VELOCITY_THRESHOLD,
        max_planar_jitter_m: float = 0.0025,
    ) -> None:
        self.vel_threshold_rad_s = float(vel_threshold_rad_s)
        self.max_planar_jitter_m = float(max_planar_jitter_m)
        self._stop_start_s: Optional[float] = None
        self._anchor_xz: Optional[Tuple[float, float]] = None
        self._stationary_s: float = 0.0

    def update(
        self,
        sim_time_s: float,
        left_vel_rad_s: float,
        right_vel_rad_s: float,
        pose: Optional[PoseEstimate] = None,
    ) -> float:
        """Update continuous stationary dwell time in simulation seconds."""
        motors_stopped = (
            abs(left_vel_rad_s) < self.vel_threshold_rad_s
            and abs(right_vel_rad_s) < self.vel_threshold_rad_s
        )
        moved = False
        if pose is not None:
            if self._anchor_xz is None:
                self._anchor_xz = (pose.x, pose.z)
            elif math.hypot(pose.x - self._anchor_xz[0], pose.z - self._anchor_xz[1]) > self.max_planar_jitter_m:
                moved = True

        if not motors_stopped or moved:
            self._stop_start_s = None
            self._anchor_xz = (pose.x, pose.z) if pose is not None else None
            self._stationary_s = 0.0
            return 0.0

        if self._stop_start_s is None:
            self._stop_start_s = float(sim_time_s)
            self._anchor_xz = (pose.x, pose.z) if pose is not None else None
            self._stationary_s = 0.0
        else:
            self._stationary_s = max(0.0, float(sim_time_s) - self._stop_start_s)
        return self._stationary_s

    @property
    def stationary_s(self) -> float:
        return self._stationary_s

    @property
    def meets_reporting_dwell(self) -> bool:
        return self._stationary_s >= VICTIM_STATIONARY_MIN_S

    @property
    def near_auto_lop(self) -> bool:
        return self._stationary_s >= (AUTO_LOP_STATIONARY_LIMIT_S - 3.0)


class RescueReportingManager:
    """Validates official Erebus v26.1 constraints, packs 9-byte reports, and prevents duplicates."""

    def __init__(
        self,
        comms: Optional[SupervisorComms] = None,
        registry: Optional[TargetRegistry] = None,
        dry_run: bool = True,
        enable_live_emitter: bool = False,
        min_recog_confidence: float = REPORT_MIN_RECOG_CONFIDENCE,
        min_loc_confidence: float = REPORT_MIN_LOC_CONFIDENCE,
        max_uncertainty_m: float = REPORT_MAX_POSITION_UNCERTAINTY_M,
        min_observations: int = 2,
        cooldown_s: float = REPORT_COOLDOWN_S,
        same_side_min_cos: float = REPORT_SAME_SIDE_MIN_COS,
    ) -> None:
        self.comms = comms
        self.registry = registry or TargetRegistry()
        # Safety gate: emitter transmission is strictly disabled in dry_run or without explicit opt-in
        self.dry_run = bool(dry_run)
        self.enable_live_emitter = bool(enable_live_emitter)
        self.min_recog_confidence = float(min_recog_confidence)
        self.min_loc_confidence = float(min_loc_confidence)
        self.max_uncertainty_m = float(max_uncertainty_m)
        self.min_observations = max(1, int(min_observations))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.same_side_min_cos = float(same_side_min_cos)

        self._last_submit_s: float = -1e9
        self._transmitted_records: List[ReportedTargetRecord] = []
        self._transmitted_normals: List[Tuple[float, float]] = []
        self._dry_run_evaluated_ids: set[str] = set()
        self.decisions_history: List[ReportingDecision] = []

    @staticmethod
    def build_verified_packet(x_m: float, z_m: float, symbol: str) -> Tuple[bytes, int, int]:
        """Pack and strictly verify exact 9-byte Erebus ('i i c') payload in integer centimeters."""
        sym = symbol.strip().upper()
        if sym not in ALL_REPORT_TYPES:
            raise ValueError(f"Unsupported report symbol '{symbol}'.")
        x_cm = int(round(x_m * 100.0))
        z_cm = int(round(z_m * 100.0))
        payload = SupervisorComms.pack_victim_or_target(x_m, z_m, sym)
        if len(payload) != 9:
            raise ValueError(f"Expected 9-byte payload, got {len(payload)} bytes.")
        ux, uz, uc = struct.unpack("i i c", payload)
        if ux != x_cm or uz != z_cm or uc.decode("utf-8") != sym:
            raise ValueError("Packed payload verification mismatch.")
        return payload, x_cm, z_cm

    def _has_spatial_duplicate_record(self, entry: TargetRegistryEntry) -> bool:
        nx_e, nz_e = entry.inferred_surface_normal_xz
        ne_len = math.hypot(nx_e, nz_e)
        for idx, rec in enumerate(self._transmitted_records):
            d = math.hypot(rec.world_xz[0] - entry.world_x_m, rec.world_xz[1] - entry.world_z_m)
            # Check surface-normal agreement so targets on OPPOSITE sides of a thin 1cm wall stay distinct
            same_wall_side = True
            if idx < len(self._transmitted_normals) and ne_len > 1e-6:
                rx, rz = self._transmitted_normals[idx]
                rl = math.hypot(rx, rz)
                if rl > 1e-6:
                    same_wall_side = ((nx_e * rx + nz_e * rz) / (ne_len * rl)) > -0.25
            if rec.report_code == entry.report_code and same_wall_side and d <= 0.095:
                return True
            if rec.category == entry.category and same_wall_side and d <= 0.098:
                return True
        return False

    def evaluate_entry(
        self,
        entry: TargetRegistryEntry,
        robot_x_m: float,
        robot_z_m: float,
        stationary_s: float,
        sim_time_s: float,
    ) -> ReportingDecision:
        """Check every safety, protocol, confidence, and spatial rule without transmitting."""
        x_cm = int(round(entry.world_x_m * 100.0))
        z_cm = int(round(entry.world_z_m * 100.0))
        rep_x_m = x_cm / 100.0
        rep_z_m = z_cm / 100.0

        d_robot = math.hypot(entry.world_x_m - robot_x_m, entry.world_z_m - robot_z_m)
        d_quant = math.hypot(rep_x_m - robot_x_m, rep_z_m - robot_z_m)

        # Surface-normal same-side alignment: vector from target to robot must agree with inferred normal
        to_bot_x = robot_x_m - entry.world_x_m
        to_bot_z = robot_z_m - entry.world_z_m
        to_bot_len = math.hypot(to_bot_x, to_bot_z)
        if to_bot_len > 1e-6:
            nx, nz = entry.inferred_surface_normal_xz
            nlen = math.hypot(nx, nz)
            if nlen > 1e-6:
                same_side_cos = ((nx / nlen) * (to_bot_x / to_bot_len)) + (
                    (nz / nlen) * (to_bot_z / to_bot_len)
                )
            else:
                same_side_cos = 0.0
        else:
            same_side_cos = 1.0

        def _reject(reason: str) -> ReportingDecision:
            return ReportingDecision(
                target_id=entry.target_id,
                report_code=entry.report_code,
                eligible=False,
                reason=reason,
                dry_run=(self.dry_run or not self.enable_live_emitter),
                transmitted=False,
                x_cm=x_cm,
                z_cm=z_cm,
                packet_bytes=None,
                robot_distance_m=d_robot,
                reported_distance_from_robot_m=d_quant,
                stationary_s=stationary_s,
                same_side_cos=same_side_cos,
            )

        if entry.report_code not in ALL_REPORT_TYPES:
            return _reject(f"invalid_code({entry.report_code})")
        if entry.status == RegistryStatus.TRANSMITTED or entry.transmitted_count > 0:
            return _reject("already_transmitted")
        if self._has_spatial_duplicate_record(entry):
            return _reject("spatial_duplicate_suppressed")
        if entry.status == RegistryStatus.AMBIGUOUS_OR_REJECTED or entry.report_outcome == "observed_penalty":
            return _reject(entry.last_rejection_reason or "ambiguous_target")
        if entry.observation_count < self.min_observations:
            return _reject(f"insufficient_observations({entry.observation_count}<{self.min_observations})")
        req_recog = (
            max(self.min_recog_confidence, COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE)
            if entry.category == "cognitive_target"
            else self.min_recog_confidence
        )
        if entry.recognition_confidence < req_recog:
            return _reject(f"low_recog_confidence({entry.recognition_confidence:.2f}<{req_recog:.2f})")
        if entry.localization_confidence < self.min_loc_confidence:
            return _reject(f"low_loc_confidence({entry.localization_confidence:.2f})")
        if entry.position_uncertainty_m > self.max_uncertainty_m:
            return _reject(f"high_pos_uncertainty({entry.position_uncertainty_m:.3f}m)")
        if d_robot > VICTIM_REPORT_MAX_DIST_M or d_quant > VICTIM_REPORT_MAX_DIST_M:
            return _reject(f"outside_9cm_radius(est={d_robot:.3f}m,cm={d_quant:.3f}m)")
        eff_bound_dist = max(d_robot, d_quant) + 0.84 * entry.position_uncertainty_m
        if eff_bound_dist > VICTIM_REPORT_MAX_DIST_M:
            return _reject(
                f"insufficient_loc_margin(d={max(d_robot, d_quant):.3f}m,unc={entry.position_uncertainty_m:.3f}m,eff={eff_bound_dist:.3f}m)"
            )
        if same_side_cos < self.same_side_min_cos:
            return _reject(f"wrong_side_geometry(cos={same_side_cos:.2f})")
        if stationary_s < VICTIM_STATIONARY_MIN_S:
            return _reject(f"stationary_unmet({stationary_s:.2f}s<{VICTIM_STATIONARY_MIN_S:.1f}s)")
        if stationary_s >= (AUTO_LOP_STATIONARY_LIMIT_S - 2.0):
            return _reject(f"near_auto_lop({stationary_s:.2f}s)")
        if (sim_time_s - self._last_submit_s) < self.cooldown_s:
            return _reject("cooldown_active")

        try:
            payload, p_x_cm, p_z_cm = self.build_verified_packet(
                entry.world_x_m, entry.world_z_m, entry.report_code
            )
        except Exception as exc:
            return _reject(f"packet_error({exc})")

        return ReportingDecision(
            target_id=entry.target_id,
            report_code=entry.report_code,
            eligible=True,
            reason="eligible_for_report",
            dry_run=(self.dry_run or not self.enable_live_emitter),
            transmitted=False,
            x_cm=p_x_cm,
            z_cm=p_z_cm,
            packet_bytes=payload,
            robot_distance_m=d_robot,
            reported_distance_from_robot_m=d_quant,
            stationary_s=stationary_s,
            same_side_cos=same_side_cos,
        )

    def process_submission(
        self,
        entry: TargetRegistryEntry,
        robot_x_m: float,
        robot_z_m: float,
        stationary_s: float,
        sim_time_s: float,
    ) -> ReportingDecision:
        """Evaluate entry and either perform dry-run logging or emit via comms when explicitly enabled."""
        decision = self.evaluate_entry(
            entry=entry,
            robot_x_m=robot_x_m,
            robot_z_m=robot_z_m,
            stationary_s=stationary_s,
            sim_time_s=sim_time_s,
        )
        if not decision.eligible or decision.packet_bytes is None:
            return decision

        # Safe dry-run mode (default): never emit real packets to supervisor
        if self.dry_run or not self.enable_live_emitter or self.comms is None:
            if entry.target_id not in self._dry_run_evaluated_ids:
                self._dry_run_evaluated_ids.add(entry.target_id)
                self._last_submit_s = float(sim_time_s)
                rec = ReportedTargetRecord(
                    category="victim" if entry.category == "victim" else "cognitive_target",
                    report_code=entry.report_code,
                    world_xz=(decision.x_cm / 100.0, decision.z_cm / 100.0),
                    reported_sim_time_s=float(sim_time_s),
                    packet_sent=False,
                )
                self._transmitted_records.append(rec)
                self._transmitted_normals.append(entry.inferred_surface_normal_xz)
                self.decisions_history.append(decision)
            return decision

        # Explicit non-dry-run path (mocked emitter tests or future Phase 5E)
        # Send once using settle_stop=False because stationary_s >= 1.0s has already been verified.
        sent = self.comms.send_victim_or_target(
            x_m=decision.x_cm / 100.0,
            z_m=decision.z_cm / 100.0,
            symbol=decision.report_code,
            motion=None,
            settle_stop=False,
        )
        final_decision = ReportingDecision(
            target_id=decision.target_id,
            report_code=decision.report_code,
            eligible=decision.eligible,
            reason="transmitted_pending_supervisor" if sent else "emitter_send_failed",
            dry_run=False,
            transmitted=bool(sent),
            x_cm=decision.x_cm,
            z_cm=decision.z_cm,
            packet_bytes=decision.packet_bytes,
            robot_distance_m=decision.robot_distance_m,
            reported_distance_from_robot_m=decision.reported_distance_from_robot_m,
            stationary_s=decision.stationary_s,
            same_side_cos=decision.same_side_cos,
        )
        self._last_submit_s = float(sim_time_s)
        if sent:
            # Never auto-retry because MainSupervisor gives no victim acceptance ACK
            self.registry.mark_transmitted(entry.target_id, sim_time_s)
            self._transmitted_records.append(
                ReportedTargetRecord(
                    category="victim" if entry.category == "victim" else "cognitive_target",
                    report_code=entry.report_code,
                    world_xz=(decision.x_cm / 100.0, decision.z_cm / 100.0),
                    reported_sim_time_s=float(sim_time_s),
                    packet_sent=True,
                )
            )
            self._transmitted_normals.append(entry.inferred_surface_normal_xz)
        self.decisions_history.append(final_decision)
        return final_decision

    @property
    def transmitted_count(self) -> int:
        return sum(1 for r in self._transmitted_records if r.packet_sent)

    @property
    def dry_run_record_count(self) -> int:
        return sum(1 for r in self._transmitted_records if not r.packet_sent)


# ==========================================================================
# Module: rescue_bot/watchdog.py
# ==========================================================================
@dataclass(frozen=True)
class WatchdogStatus:
    """Instantaneous health and anti-LoP monitoring summary."""

    stuck: bool
    stall_type: str  # "ok", "translational_stall", "rotational_stall", "trap_drop"
    progress_m: float
    yaw_progress_rad: float
    idle_s: float
    recoveries_in_window: int
    total_recoveries: int
    loop_prevented: bool
    official_lop_count: int


class AntiLopWatchdog:
    """Monitors commanded vs actual progress, recovers from traps/stalls, and handles official LoP."""

    def __init__(
        self,
        hal: RobotHAL,
        sensors: SensorSuite,
        localizer: RobotLocalizer,
        terrain: TerrainClassifier,
        motion: MotionController,
        comms: SupervisorComms,
        translation_stall_s: float = WATCHDOG_TRANSLATION_STALL_S,
        min_progress_m: float = WATCHDOG_MIN_PROGRESS_M,
        rotation_stall_s: float = WATCHDOG_ROTATION_STALL_S,
        min_turn_rad: float = WATCHDOG_MIN_TURN_RAD,
        max_consecutive_recoveries: int = WATCHDOG_MAX_CONSECUTIVE_RECOVERIES,
        recovery_window_s: float = WATCHDOG_RECOVERY_WINDOW_S,
        recovery_cooldown_s: float = WATCHDOG_RECOVERY_COOLDOWN_S,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.terrain = terrain
        self.motion = motion
        self.comms = comms

        self.translation_stall_s = translation_stall_s
        self.min_progress_m = min_progress_m
        self.rotation_stall_s = rotation_stall_s
        self.min_turn_rad = min_turn_rad
        self.max_consecutive_recoveries = max_consecutive_recoveries
        self.recovery_window_s = recovery_window_s
        self.recovery_cooldown_s = recovery_cooldown_s

        self._window_mode: str = "idle"
        self._window_start_t: Optional[float] = None
        self._window_anchor_xz: Optional[Tuple[float, float]] = None
        self._window_anchor_yaw: Optional[float] = None
        self._idle_start_t: Optional[float] = None
        self._idle_warned: bool = False

        self._recovery_timestamps: Deque[float] = deque()
        self._total_recoveries: int = 0
        self._trap_recoveries: int = 0
        self._last_recovery_t: float = -1e9
        self._loop_prevented: bool = False
        self._in_recovery: bool = False

    def reset_stall_window(self) -> None:
        """Reset motion progress anchors (call after intentional mode switch or recovery)."""
        now = self.hal.get_time()
        pose = self.localizer.update()
        self._window_mode = "idle"
        self._window_start_t = now
        self._window_anchor_xz = (pose.x, pose.z)
        self._window_anchor_yaw = pose.yaw_rad
        self._idle_start_t = None
        self._idle_warned = False

    def reset_loop_guard(self) -> None:
        """Clear consecutive recovery history once sustained progress resumes."""
        self._recovery_timestamps.clear()
        self._loop_prevented = False

    def _prune_recovery_window(self, now: float) -> None:
        while self._recovery_timestamps and (now - self._recovery_timestamps[0]) > self.recovery_window_s:
            self._recovery_timestamps.popleft()

    def _can_attempt_recovery(self, now: float) -> bool:
        if self._in_recovery:
            return False
        self._prune_recovery_window(now)
        if len(self._recovery_timestamps) >= self.max_consecutive_recoveries:
            if not self._loop_prevented:
                self.hal.logger.warn(
                    f"Anti-LoP loop prevention active ({len(self._recovery_timestamps)} recoveries within "
                    f"{self.recovery_window_s:.1f}s); stopping recovery retries."
                )
            self._loop_prevented = True
            return False
        if (now - self._last_recovery_t) < self.recovery_cooldown_s:
            return False
        return True

    def check_progress(self) -> WatchdogStatus:
        """Evaluate commanded wheel state vs fused localization motion and return WatchdogStatus."""
        now = self.hal.get_time()
        pose = self.localizer.update()
        self._prune_recovery_window(now)

        left_cmd = getattr(self.hal, "_last_left_vel", 0.0)
        right_cmd = getattr(self.hal, "_last_right_vel", 0.0)
        translating_cmd = abs(left_cmd + right_cmd) > 1.0 and (left_cmd * right_cmd >= -0.25)
        turning_cmd = (not translating_cmd) and (abs(right_cmd - left_cmd) > 1.2)

        if translating_cmd:
            mode = "translate"
        elif turning_cmd:
            mode = "turn"
        else:
            mode = "idle"

        if mode != self._window_mode or self._window_start_t is None or self._window_anchor_xz is None:
            self._window_mode = mode
            self._window_start_t = now
            self._window_anchor_xz = (pose.x, pose.z)
            self._window_anchor_yaw = pose.yaw_rad

        idle_s = 0.0
        if mode == "idle":
            if self._idle_start_t is None:
                self._idle_start_t = now
            idle_s = now - self._idle_start_t
            if idle_s >= WATCHDOG_IDLE_WARN_S and not self._idle_warned:
                self.hal.logger.warn(
                    f"Robot idle for {idle_s:.1f}s (Erebus auto-LoP triggers at {AUTO_LOP_STATIONARY_LIMIT_S:.0f}s)."
                )
                self._idle_warned = True
        else:
            self._idle_start_t = None
            self._idle_warned = False

        ax, az = self._window_anchor_xz
        ayaw = self._window_anchor_yaw if self._window_anchor_yaw is not None else pose.yaw_rad
        disp_m = math.hypot(pose.x - ax, pose.z - az)
        dyaw_rad = abs(wrap_angle_rad(pose.yaw_rad - ayaw))
        elapsed = max(0.0, now - self._window_start_t)

        stuck = False
        stall_type = "ok"

        if self.localizer.has_fallen_into_trap():
            stuck = True
            stall_type = "trap_drop"
            self.hal.logger.warn(
                f"Watchdog trap_drop diagnostic | raw_y={pose.raw_gps_y:.4f}m, "
                f"filt_y={pose.y:.4f}m, base_y={pose.ground_y:.4f}m, "
                f"drop={pose.vertical_drop_m:.4f}m, frames={pose.drop_confirm_steps}"
            )
        elif mode == "translate":
            if disp_m >= self.min_progress_m:
                self._window_start_t = now
                self._window_anchor_xz = (pose.x, pose.z)
                self._window_anchor_yaw = pose.yaw_rad
                self._loop_prevented = False
            elif elapsed >= self.translation_stall_s:
                stuck = True
                stall_type = "translational_stall"
        elif mode == "turn":
            if dyaw_rad >= self.min_turn_rad:
                self._window_start_t = now
                self._window_anchor_xz = (pose.x, pose.z)
                self._window_anchor_yaw = pose.yaw_rad
            elif elapsed >= self.rotation_stall_s:
                stuck = True
                stall_type = "rotational_stall"

        return WatchdogStatus(
            stuck=stuck,
            stall_type=stall_type,
            progress_m=disp_m,
            yaw_progress_rad=dyaw_rad,
            idle_s=idle_s,
            recoveries_in_window=len(self._recovery_timestamps),
            total_recoveries=self._total_recoveries,
            loop_prevented=self._loop_prevented,
            official_lop_count=self.comms.lop_count,
        )

    def poll_and_handle_official_lop(self, align_if_blocked: bool = False) -> bool:
        """Process official receiver packets and resync localizer on supervisor `'L'` LoP events."""
        self.comms.poll_packets()
        if not self.comms.consume_lop_event():
            return False

        self.hal.logger.warn(
            f"Handling official Erebus Lack of Progress (count={self.comms.lop_count}); "
            "resynchronizing pose and clearing motion anchors."
        )
        self.hal.stop_motors()
        self.localizer.notify_relocation(known_yaw_rad=0.0)
        self.terrain.reset_vertical_baseline(self.localizer.current_pose().y)
        self.reset_stall_window()
        self.reset_loop_guard()

        if align_if_blocked and not self._in_recovery:
            self._turn_toward_best_clearance()
            self.reset_stall_window()
        return True

    def _turn_toward_best_clearance(self, reverse_bias: int = 0) -> MotionResult:
        """Choose open left/right/back opening cleanly from live distance sensors."""
        card = self.sensors.get_cardinal_distances()
        left_d = card.left if card.left is not None else 0.0
        right_d = card.right if card.right is not None else 0.0
        back_d = card.back if card.back is not None else 0.0

        # Alternate sign on repeated attempts to escape corners/chatter
        if reverse_bias % 2 == 1 and max(left_d, right_d) >= 0.08:
            if right_d >= left_d:
                return self.motion.turn_left_deg(90.0)
            return self.motion.turn_right_deg(90.0)

        if right_d >= left_d and right_d >= 0.095:
            return self.motion.turn_right_deg(90.0)
        if left_d > right_d and left_d >= 0.095:
            return self.motion.turn_left_deg(90.0)
        if back_d >= 0.095:
            return self.motion.turn_by_angle(math.pi)
        if left_d >= right_d:
            return self.motion.turn_left_deg(90.0)
        return self.motion.turn_right_deg(90.0)

    def recover_from_trap(self, back_up_m: float = 0.055) -> bool:
        """Safely back away from a confirmed trap/hole and orient toward non-blocked clearance."""
        now = self.hal.get_time()
        pose = self.localizer.update()
        drop_active = self.localizer.has_fallen_into_trap()
        last_read = self.terrain.last_reading
        confirmed = drop_active or (last_read is not None and last_read.trap_confirmed)
        reason_detail = (
            last_read.hazard_reason
            if (last_read is not None and last_read.hazard_reason)
            else f"gps_drop(drop={pose.vertical_drop_m:.4f}m, frames={pose.drop_confirm_steps})"
        )
        if confirmed:
            self.terrain.record_trap_position(pose.x, pose.z, force=drop_active)
        else:
            self.hal.logger.warn(
                "Skipping known_traps entry during trap recovery: no confirmed trap reading active."
            )

        if not self._can_attempt_recovery(now):
            self.hal.stop_motors()
            return False

        self._in_recovery = True
        try:
            self._recovery_timestamps.append(now)
            self._total_recoveries += 1
            self._trap_recoveries += 1
            self._last_recovery_t = now
            self.hal.logger.warn(
                f"Executing safe trap avoidance/recovery #{self._trap_recoveries}: "
                f"reversing {back_up_m:.3f}m away from hazard near ({pose.x:.3f}, {pose.z:.3f}) | "
                f"trigger={reason_detail}"
            )
            # Back away without triggering forward trap guard, while still checking rear wall obstacle guard
            self.motion.move_distance(
                -abs(back_up_m),
                speed_rad_s=3.5,
                stop_on_obstacle=True,
                stop_on_trap=False,
            )
            self._turn_toward_best_clearance(reverse_bias=self._trap_recoveries - 1)
            self.hal.step()
            self.reset_stall_window()
            return True
        finally:
            self._in_recovery = False

    def record_external_recovery(self, label: str = "nav_recovery") -> bool:
        """Record a managed recovery cycle and check bounded loop prevention."""
        now = self.hal.get_time()
        self._prune_recovery_window(now)
        if len(self._recovery_timestamps) >= self.max_consecutive_recoveries:
            if not self._loop_prevented:
                self.hal.logger.warn(
                    f"Anti-LoP loop prevention active after {len(self._recovery_timestamps)} recoveries "
                    f"(label={label})."
                )
            self._loop_prevented = True
            return False
        self._recovery_timestamps.append(now)
        self._total_recoveries += 1
        self._last_recovery_t = now
        self.reset_stall_window()
        return True

    def perform_stuck_recovery(self, status: Optional[WatchdogStatus] = None) -> bool:
        """Run bounded anti-stall recovery maneuver unless rate/loop guard prevents thrashing."""
        now = self.hal.get_time()
        if not self._can_attempt_recovery(now):
            self.hal.stop_motors()
            return False

        drop_flag = self.localizer.has_fallen_into_trap()
        t_read = self.terrain.classify_current(drop_confirmed=drop_flag)
        if (status is not None and status.stall_type == "trap_drop") or t_read.is_hazard:
            return self.recover_from_trap()

        self._in_recovery = True
        try:
            attempt = len(self._recovery_timestamps)
            self._recovery_timestamps.append(now)
            self._total_recoveries += 1
            self._last_recovery_t = now
            stall_label = status.stall_type if status is not None else "manual"
            self.hal.logger.warn(
                f"Anti-LoP Watchdog recovery #{self._total_recoveries} (trigger={stall_label}, attempt={attempt + 1})"
            )

            card = self.sensors.get_cardinal_distances()
            if card.back is None or card.back >= 0.085:
                self.motion.move_distance(
                    -0.045,
                    speed_rad_s=3.5,
                    stop_on_obstacle=True,
                    stop_on_trap=False,
                )
            self._turn_toward_best_clearance(reverse_bias=attempt)

            # Small verification nudge forward if newly faced direction is clear and non-trap
            card_after = self.sensors.get_cardinal_distances()
            min_clear, _ = self.sensors.clearance_thresholds(card_after.source)
            if (card_after.front is None or card_after.front >= min_clear) and (
                self.terrain.classify_current().terrain != TerrainType.TRAP
            ):
                self.motion.move_distance(
                    0.020,
                    speed_rad_s=3.5,
                    stop_on_obstacle=True,
                    stop_on_trap=True,
                )
            self.reset_stall_window()
            return True
        finally:
            self._in_recovery = False

    @property
    def total_recoveries(self) -> int:
        return self._total_recoveries

    @property
    def trap_recoveries(self) -> int:
        return self._trap_recoveries

    @property
    def loop_prevented(self) -> bool:
        return self._loop_prevented


# ==========================================================================
# Module: rescue_bot/rescue_coordinator.py
# ==========================================================================
class RescuePhaseState(str, Enum):
    """Explicit bounded sub-states executed safely during autonomous target rescue."""

    IDLE = "IDLE"
    TARGET_SELECTION = "TARGET_SELECTION"
    SAFE_APPROACH_PLANNING = "SAFE_APPROACH_PLANNING"
    TARGET_ALIGNMENT = "TARGET_ALIGNMENT"
    CLOSE_RANGE_REACQUISITION = "CLOSE_RANGE_REACQUISITION"
    POSITION_REFINEMENT = "POSITION_REFINEMENT"
    STATIONARY_VERIFICATION = "STATIONARY_VERIFICATION"
    REPORT_ELIGIBILITY_VALIDATION = "REPORT_ELIGIBILITY_VALIDATION"
    REPORTING = "REPORTING"
    RESUME_EXPLORATION = "RESUME_EXPLORATION"
    SAFE_ABORT = "SAFE_ABORT"


@dataclass(frozen=True)
class RescueCycleOutcome:
    """Structured result of one bounded rescue sequence."""

    outcome: str
    target_id: Optional[str]
    report_code: str
    reported_or_dry_run: bool
    transmitted: bool
    final_tile: Tuple[int, int]
    final_dir: CardinalDirection
    reason: str
    approach_tile: Optional[Tuple[int, int]] = None
    x_cm: int = 0
    z_cm: int = 0
    robot_distance_m: Optional[float] = None
    stationary_s: float = 0.0
    score_before: Optional[float] = None
    score_after: Optional[float] = None
    score_delta: Optional[float] = 0.0
    supervisor_status: str = "not_transmitted"


class RescueCoordinator:
    """Safely integrates passive perception with geometry-aware rescue approach and scheduling."""

    def __init__(
        self,
        hal: Any,
        sensors: SensorSuite,
        localizer: RobotLocalizer,
        terrain: TerrainClassifier,
        motion: MotionController,
        observer: ObstacleObserver,
        maze: MazeMap,
        planner: PathPlanner,
        comms: SupervisorComms,
        logger: RobotLogger,
        camera_acq: Optional[CameraAcquisition] = None,
        pipeline: Optional[UnifiedPerceptionPipeline] = None,
        target_localizer: Optional[TargetLocalizer] = None,
        registry: Optional[TargetRegistry] = None,
        reporter: Optional[RescueReportingManager] = None,
        dry_run: bool = True,
        enable_live_emitter: bool = False,
        max_attempts_per_target: int = 3,
        max_total_failed_cycles: int = 8,
        process_interval_s: float = 0.064,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.terrain = terrain
        self.motion = motion
        self.observer = observer
        self.maze = maze
        self.planner = planner
        self.comms = comms
        self.logger = logger

        self.camera_acq = camera_acq or CameraAcquisition(hal)
        self.pipeline = pipeline or UnifiedPerceptionPipeline(process_interval_s=process_interval_s)
        self.target_localizer = target_localizer or TargetLocalizer(
            robot_profile=hal.capabilities.profile
        )
        self.registry = registry or TargetRegistry()
        self.stationary = StationaryTracker()
        self.dry_run = bool(dry_run)
        self.enable_live_emitter = bool(enable_live_emitter) and (not self.dry_run)
        self.reporter = reporter or RescueReportingManager(
            comms=comms if self.enable_live_emitter else None,
            registry=self.registry,
            dry_run=self.dry_run,
            enable_live_emitter=self.enable_live_emitter,
        )
        self.max_attempts_per_target = max(1, int(max_attempts_per_target))
        self.max_total_failed_cycles = max(1, int(max_total_failed_cycles))

        self.state: RescuePhaseState = RescuePhaseState.IDLE
        self.cycle_history: List[RescueCycleOutcome] = []
        self._in_rescue_cycle: bool = False
        self.total_failed_cycles: int = 0
        self.attempted_live_reports: int = 0
        self.confirmed_score_gain_reports: int = 0
        self.penalized_reports: int = 0
        self.unverified_reports: int = 0

    def observe_step(self) -> None:
        """Non-blocking HAL post-step hook: acquires frames and updates target registry only."""
        pose = self.localizer.current_pose()
        now = float(self.hal.get_time())
        l_vel = float(getattr(self.hal, "_last_left_vel", 0.0))
        r_vel = float(getattr(self.hal, "_last_right_vel", 0.0))
        self.stationary.update(now, l_vel, r_vel, pose=pose)

        if self._in_rescue_cycle or not self.camera_acq.has_cameras:
            return
        frames = self.camera_acq.capture_all(timestamp_s=now, copy_data=False)
        if not frames:
            return
        res = self.pipeline.process_frames(frames, timestamp_s=now, robot_yaw_rad=pose.yaw_rad)
        if res.skipped_by_interval:
            return

        self.registry.refresh_distances(pose.x, pose.z)
        for det in res.detections:
            meta = self.camera_acq.get_metadata(det.camera_name)
            if meta is None:
                continue
            est = self.target_localizer.localize_detection(
                det, meta, pose, sensors=self.sensors, maze_map=self.maze
            )
            self.registry.update(det, est, pose.x, pose.z)

    def _safe_approach_candidates_for_entry(
        self,
        entry: TargetRegistryEntry,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
    ) -> List[Tuple[float, Tuple[int, int], PlannedRoute]]:
        """Enumerate safe non-trap candidate approach tiles ordered by geometric + route score."""
        tx, tz = self.maze.world_to_tile(entry.world_x_m, entry.world_z_m)
        nx, nz = entry.inferred_surface_normal_xz
        nx_sign = 1 if nx >= 0.0 else -1
        nz_sign = 1 if nz >= 0.0 else -1

        raw_tiles: List[Tuple[int, int]] = [
            (tx, tz),
            (tx + nx_sign, tz),
            (tx, tz + nz_sign),
            (tx + nx_sign, tz + nz_sign),
            (tx - 1, tz),
            (tx + 1, tz),
            (tx, tz - 1),
            (tx, tz + 1),
            (tx - 1, tz - 1),
            (tx - 1, tz + 1),
            (tx + 1, tz - 1),
            (tx + 1, tz + 1),
        ]

        candidates: List[Tuple[float, Tuple[int, int], PlannedRoute]] = []
        seen: set[Tuple[int, int]] = set()
        failed_set = set(entry.failed_approach_tiles)

        for ctile in raw_tiles:
            if ctile in seen:
                continue
            seen.add(ctile)
            if ctile in self.maze.confirmed_traps:
                continue
            node = self.maze.tiles.get(ctile)
            if node is not None and node.is_trap:
                continue
            wx, wz = self.maze.tile_to_world(ctile)
            tile_dist = math.hypot(wx - entry.world_x_m, wz - entry.world_z_m)
            if tile_dist > 0.175:
                continue

            # Reject if a confirmed WALL lies directly between approach tile and target tile
            dx_t = tx - ctile[0]
            dz_t = tz - ctile[1]
            if abs(dx_t) + abs(dz_t) == 1:
                step_to_t = direction_from_delta(dx_t, dz_t)
                if step_to_t is not None:
                    edge_rec = self.maze.edges.get(make_edge_key(ctile, (tx, tz)))
                    # Note: if target is inside a wall face on ctile's border, that wall is visible side!
                    # Only penalize crossing a DIFFERENT wall if dist to center > 0.075m away on opposite side.
                    if (
                        edge_rec is not None
                        and edge_rec.state == EdgeState.WALL
                        and tile_dist > 0.085
                    ):
                        continue

            if ctile == current_tile:
                route = PlannedRoute(
                    found=True,
                    tiles=[current_tile],
                    directions=[],
                    total_cost=0.0,
                    estimated_time_s=0.0,
                    reason="already_on_approach_tile",
                    estimated_game_time_s=0.0,
                )
            else:
                route = self.planner.plan_path(
                    self.maze,
                    current_tile,
                    ctile,
                    start_dir=current_dir,
                    allow_goal_unvisited=False,
                )
                # Phase 8B: allow safe traversal via known OPEN/reachable neighbor tiles when no visited
                # approach tile exists yet (e.g., distant confirmed target observed down an open corridor)
                if not route.found and abs(dx_t) + abs(dz_t) <= 1 and tile_dist <= 0.165:
                    has_open_entry = (node is not None) or any(
                        self.maze.is_edge_traversable(nb, d.opposite)
                        for d in CardinalDirection
                        for nb in (self.maze.neighbor_tile(ctile, d),)
                        if nb in self.maze.tiles
                    )
                    if has_open_entry:
                        if ctile not in self.maze.tiles:
                            # Ensure unvisited neighbor node attached to a known OPEN edge can be planned safely
                            self.maze.get_or_create_tile(ctile)
                        route = self.planner.plan_path(
                            self.maze,
                            current_tile,
                            ctile,
                            start_dir=current_dir,
                            allow_goal_unvisited=True,
                        )
            if not route.found:
                continue

            # Filter out external approach tiles strictly behind the target surface plane (wrong_side_geometry),
            # while retaining the target's own host tile (tx, tz) with a mild side tiebreak instead of dropping it.
            dot_side = nx * (wx - entry.world_x_m) + nz * (wz - entry.world_z_m)
            nlen = math.hypot(nx, nz)
            side_pen = 0.0
            if nlen > 1e-6 and tile_dist > 0.020:
                cos_side = dot_side / (nlen * tile_dist)
                if ctile == (tx, tz) and cos_side > -0.75:
                    if cos_side < 0.0:
                        side_pen = 0.4
                elif cos_side < 0.05:
                    continue
            boundary_pen = 2.2 if (ctile != (tx, tz) and tile_dist > 0.095) else 0.0
            unvisited_pen = 1.6 if (node is None or not node.visited) else 0.0
            repeat_pen = 100.0 if ctile in failed_set else 0.0
            geom_score = route.total_cost + tile_dist * 4.0 + side_pen + boundary_pen + unvisited_pen + repeat_pen
            candidates.append((geom_score, ctile, route))

        candidates.sort(key=lambda item: item[0])
        return candidates

    def _sync_maze_after_pose(
        self,
        prev_tile: Tuple[int, int],
        pose: Any,
        obs: Optional[Any] = None,
    ) -> Tuple[Tuple[int, int], CardinalDirection]:
        """Synchronize MazeMap visited tiles, traversed edges, terrain, and cardinals with validated GPS arrival."""
        dest_tile = self.maze.world_to_tile(pose.x, pose.z)
        dest_dir = nearest_cardinal_direction(pose.yaw_rad)
        tx, tz = self.maze.tile_to_world(dest_tile)
        err_m = math.hypot(pose.x - tx, pose.z - tz)
        arrived = (err_m <= max(TILE_ARRIVAL_TOLERANCE_M, 0.048)) or (self.hal.gps is None)
        if not arrived:
            return dest_tile, dest_dir

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_read.is_hazard or dest_tile in self.maze.confirmed_traps:
            return prev_tile, dest_dir

        if dest_tile != prev_tile and (abs(dest_tile[0] - prev_tile[0]) + abs(dest_tile[1] - prev_tile[1]) == 1):
            self.maze.mark_traversal_success(prev_tile, dest_tile)
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or bool(getattr(t_read, "checkpoint_confirmed", False))
        self.maze.mark_visited(dest_tile, terrain=t_read.terrain, confirmed=cp_ok)

        obs_now = obs if obs is not None else self.observer.observe()
        mapped = self.observer.map_to_world_cardinals(obs_now, pose.yaw_rad)
        for d_idx, reading in mapped.items():
            d = CardinalDirection(d_idx)
            confirm_front = (d == dest_dir) and (obs_now.source == "lidar")
            self.maze.record_edge_observation(dest_tile, d, reading, force_confirm=confirm_front)
        return dest_tile, dest_dir

    def has_pending_target(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        max_hops: Optional[int] = None,
        endgame_mode: bool = False,
    ) -> bool:
        """Return True if a reachable confirmed target merits rescue within safe time reserve."""
        return (
            self._pick_next_target(
                current_tile,
                current_dir,
                remaining_budget_s,
                return_reserve_s,
                max_hops=max_hops,
                endgame_mode=endgame_mode,
            )
            is not None
        )

    def get_pending_rescue_queue(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        endgame_mode: bool = False,
    ) -> List[Tuple[float, TargetRegistryEntry, Tuple[int, int], PlannedRoute]]:
        """Return priority-ordered pending rescue queue without suppressing skip diagnostics."""
        now_s = float(self.hal.get_time())
        available_margin = remaining_budget_s - return_reserve_s
        frontiers_left = len(self.maze.get_frontiers())
        queued: List[Tuple[float, TargetRegistryEntry, Tuple[int, int], PlannedRoute]] = []
        max_attempts_eff = self.max_attempts_per_target

        for entry in self.registry.entries():
            if entry.status == RegistryStatus.TRANSMITTED or entry.transmitted_count > 0:
                self.registry.record_scheduler_status(entry.target_id, "reported", None)
                continue
            if getattr(entry, "report_outcome", "not_transmitted") == "observed_penalty" or entry.rescue_state_outcome == "penalized":
                self.registry.record_scheduler_status(entry.target_id, "penalized", "observed_score_penalty")
                continue
            if entry.dry_run_completed:
                self.registry.record_scheduler_status(entry.target_id, "dry_run_success", None)
                continue
            if entry.status in (RegistryStatus.NEWLY_DETECTED, RegistryStatus.OBSERVED):
                self.registry.record_scheduler_status(
                    entry.target_id, "unconfirmed", f"obs={entry.observation_count}"
                )
                continue
            if entry.status == RegistryStatus.AMBIGUOUS_OR_REJECTED:
                self.registry.record_scheduler_status(
                    entry.target_id, "rejected", entry.last_rejection_reason or "ambiguous"
                )
                continue
            if entry.approach_aborted:
                self.registry.record_scheduler_status(
                    entry.target_id, "aborted", entry.last_rejection_reason or "approach_aborted"
                )
                continue
            if entry.approach_attempts >= max_attempts_eff:
                self.registry.record_scheduler_status(
                    entry.target_id, "aborted", f"max_attempts({entry.approach_attempts})"
                )
                continue
            if self.total_failed_cycles >= self.max_total_failed_cycles and entry.approach_attempts > 0:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "global_retry_budget_exhausted",
                    f"failed_cycles={self.total_failed_cycles}/{self.max_total_failed_cycles}",
                )
                continue
            if not endgame_mode and self._is_entry_currently_deferred(entry, now_s):
                self.registry.record_scheduler_status(
                    entry.target_id, "deferred", entry.last_rejection_reason or "deferred_cooldown"
                )
                continue

            if entry.category == "cognitive_target":
                total_v = sum(entry.code_votes.values()) if entry.code_votes else entry.observation_count
                top_v = entry.code_votes.get(entry.report_code, total_v) if entry.code_votes else total_v
                purity = top_v / float(max(1, total_v))
                if (
                    self.camera_acq.has_cameras
                    and entry.observation_count >= 4
                    and purity >= 0.85
                    and entry.position_uncertainty_m <= 0.030
                ):
                    # Allow approaching distant unanimous cognitive targets when cameras can reacquire >=0.72 closely
                    min_approach_conf = max(COGNITIVE_MIN_CONFIDENCE + 0.03, 0.65)
                else:
                    min_approach_conf = (
                        COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE - 0.01
                        if entry.observation_count >= 5
                        else (COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE - 0.04)
                    )
            else:
                min_approach_conf = max(0.46, REPORT_MIN_RECOG_CONFIDENCE - 0.12)
            if entry.recognition_confidence < min_approach_conf:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "skipped_low_recog_conf",
                    f"recog_conf={entry.recognition_confidence:.2f}<{min_approach_conf:.2f}",
                )
                continue
            if entry.position_uncertainty_m > REPORT_MAX_POSITION_UNCERTAINTY_M + 0.020:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "skipped_weak_localization",
                    f"unc={entry.position_uncertainty_m:.3f}m",
                )
                continue

            candidates = self._safe_approach_candidates_for_entry(entry, current_tile, current_dir)
            if not candidates:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "no_safe_approach_route",
                    f"no_open_approach_near_tile{self.maze.world_to_tile(entry.world_x_m, entry.world_z_m)}",
                )
                continue

            untried = [c for c in candidates if c[1] not in entry.failed_approach_tiles]
            untried_visited = [
                c
                for c in untried
                if (self.maze.tiles.get(c[1]) is not None and self.maze.tiles[c[1]].visited)
            ]
            best_untried_hops = len(untried[0][2].directions) if untried else 999

            hard_obs_blocks = any(
                k in str(r)
                for r in entry.failed_reasons
                for k in ("lidar_intervening_obstacle", "obstacle_during_approach", "wrong_side_geometry")
            )
            if not untried:
                if hard_obs_blocks:
                    self.registry.record_scheduler_status(
                        entry.target_id,
                        "deferred",
                        "all_approaches_obstructed",
                    )
                    continue

            if entry.rescue_state_outcome == "deferred":
                if endgame_mode:
                    is_radius_retry = any(
                        tok in (entry.last_rejection_reason or "")
                        for tok in ("outside_9cm_radius", "margin_too_thin", "close_range_reacquire_unconfirmed")
                    )
                    if not untried and not is_radius_retry:
                        self.registry.record_scheduler_status(
                            entry.target_id,
                            "deferred",
                            "no_new_approach_or_fine_pos_gain",
                        )
                        continue
                elif not self._has_retry_justification(
                    entry=entry,
                    now_s=now_s,
                    has_untried_visited_approach=bool(untried_visited),
                    best_untried_hops=best_untried_hops,
                    frontiers_left=frontiers_left,
                ):
                    self.registry.record_scheduler_status(
                        entry.target_id,
                        "deferred",
                        entry.last_rejection_reason or "awaiting_better_route_or_evidence",
                    )
                    continue

            chosen = untried[0] if untried else candidates[0]
            _, approach_tile, route = chosen
            hops = len(route.directions)

            if self._is_weakly_localized(entry) and frontiers_left > 0:
                adj_visited = (
                    hops <= 1
                    and self.maze.tiles.get(approach_tile) is not None
                    and self.maze.tiles[approach_tile].visited
                )
                strong_visual = entry.observation_count >= 5 and entry.recognition_confidence >= 0.68
                if not (adj_visited and strong_visual):
                    self.registry.record_scheduler_status(
                        entry.target_id,
                        "skipped_weak_localization",
                        f"deferred_during_exploration(loc={entry.localization_confidence:.2f},hops={hops})",
                    )
                    continue

            # Account for return path delta from approach_tile rather than penalizing targets closer to start
            min_cycle_margin = 5.5 if hops <= 2 else 7.5
            est_needed = route.estimated_time_s + 5.2
            # Reward being closer to (0,0) when estimating extra reserve from approach_tile
            cur_home_manhattan = abs(current_tile[0]) + abs(current_tile[1])
            app_home_manhattan = abs(approach_tile[0]) + abs(approach_tile[1])
            home_savings_s = max(0.0, (cur_home_manhattan - app_home_manhattan) * 0.6)
            eff_margin = available_margin + home_savings_s
            if eff_margin < min_cycle_margin or est_needed > eff_margin:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "insufficient_time_margin",
                    f"need={est_needed:.1f}s>avail_margin={eff_margin:.1f}s(hops={hops})",
                )
                continue
            if hops >= 6 and entry.recognition_confidence < 0.72 and eff_margin < 24.0:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "low_value_margin_reserve",
                    f"speculative(hops={hops},recog={entry.recognition_confidence:.2f},margin={eff_margin:.1f}s)",
                )
                continue

            expected_reward = 2.0 if entry.category == "cognitive_target" else 1.25
            reacq_pen = (
                3.0
                if (
                    entry.category == "cognitive_target"
                    and entry.recognition_confidence < COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE
                )
                else 0.0
            )
            utility = (
                expected_reward * entry.recognition_confidence * (1.0 - min(0.5, entry.position_uncertainty_m * 4.0))
                - route.estimated_time_s * 0.22
                - entry.approach_attempts * 0.65
                - reacq_pen
            )
            self.registry.record_scheduler_status(entry.target_id, "queued", None)
            queued.append((utility, entry, approach_tile, route))

        queued.sort(key=lambda item: item[0], reverse=True)
        return queued

    def execute_active_reacquisition_scan(
        self,
        entry: TargetRegistryEntry,
        max_turn_rad: float = math.radians(155.0),
        allow_one_hop_step: bool = True,
    ) -> Optional[TargetRegistryEntry]:
        """Perform bounded multi-angle glance + optional 1-hop safe approach for promising obs=1 targets.

        Guarantees at most one reacquisition sequence per entry (`reacquire_scanned=True`), never
        auto-promotes single-frame detections, and preserves full collision & trap guards.
        """
        pose0 = self.localizer.resync_from_gps()
        tile0 = self.maze.world_to_tile(pose0.x, pose0.z)
        dir0 = nearest_cardinal_direction(pose0.yaw_rad)
        now0 = float(self.hal.get_time())
        self.registry.mark_reacquire_scanned(entry.target_id, reason="scan_started", tile=tile0, sim_time_s=now0)
        if not self.camera_acq.has_cameras:
            self.registry.mark_reacquire_scanned(entry.target_id, reason="no_cameras", tile=tile0, sim_time_s=now0)
            self.logger.info(f"ActiveReacquire [{entry.target_id}] skipped: no_cameras")
            return self.registry.get(entry.target_id)
        aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose0.x), -(entry.world_z_m - pose0.z)))
        cam_names = set(self.camera_acq.camera_names)
        best_cam_yaw = min(
            (
                wrap_angle_rad(aim_yaw - m.yaw_offset_rad)
                for m in (self.camera_acq.get_metadata(cn) for cn in sorted(cam_names))
                if m is not None
            ),
            key=lambda cy: abs(wrap_angle_rad(cy - pose0.yaw_rad)),
            default=aim_yaw,
        )
        turn_delta = abs(wrap_angle_rad(best_cam_yaw - pose0.yaw_rad))
        if turn_delta > max_turn_rad:
            self.registry.mark_reacquire_scanned(
                entry.target_id, reason=f"turn_too_large({math.degrees(turn_delta):.1f}deg)"
            )
            self.logger.info(
                f"ActiveReacquire [{entry.target_id}] skipped: turn={math.degrees(turn_delta):.1f}deg "
                f"> limit={math.degrees(max_turn_rad):.0f}deg"
            )
            return self.registry.get(entry.target_id)

        self.logger.info(
            f"ActiveReacquire [{entry.target_id}] scanning ({entry.report_code}, "
            f"recog={entry.recognition_confidence:.2f}, loc={entry.localization_confidence:.2f}, "
            f"dist={entry.last_robot_distance_m:.2f}m, turn={math.degrees(turn_delta):.1f}deg)"
        )

        # Phase 1: Stationary multi-angle sweep capturing fresh frames (wider when no centre cam)
        has_centre_cam = ("camera_centre" in cam_names) or ("camera_center" in cam_names)
        sweep_offsets = (0.0, 6.0, -6.0, 12.0, -12.0) if has_centre_cam else (0.0, 8.0, -8.0, 20.0, -20.0)
        for sweep_off_deg in sweep_offsets:
            sweep_yaw = wrap_angle_rad(best_cam_yaw + math.radians(sweep_off_deg))
            cur_pose = self.localizer.resync_from_gps()
            if abs(wrap_angle_rad(sweep_yaw - cur_pose.yaw_rad)) > math.radians(3.0):
                self.motion.turn_to_yaw(sweep_yaw)
            self.hal.stop_motors()
            updated = self._settle_and_reacquire(entry.target_id)
            if updated is not None and updated.observation_count >= 2:
                self.registry.mark_reacquire_scanned(
                    entry.target_id,
                    reason=f"confirmed_stationary(obs={updated.observation_count},sweep={sweep_off_deg:+.0f}deg)",
                    tile=tile0,
                    sim_time_s=float(self.hal.get_time()),
                )
                self.logger.info(
                    f"ActiveReacquire [{entry.target_id}] CONFIRMED via stationary sweep "
                    f"({sweep_off_deg:+.0f}deg, obs={updated.observation_count}, status={updated.status.value})"
                )
                self.motion.turn_to_yaw(pose0.yaw_rad)
                self.hal.stop_motors()
                return updated

        # Phase 2: Bounded 1-hop safe approach only for strongly localized promising candidates (e.g. T-0003/T-0004)
        cur_entry = self.registry.get(entry.target_id)
        if (
            allow_one_hop_step
            and cur_entry is not None
            and cur_entry.observation_count == 1
            and cur_entry.recognition_confidence >= 0.55
            and cur_entry.localization_confidence >= 0.52
            and cur_entry.last_robot_distance_m <= 0.42
        ):
            candidates = self._safe_approach_candidates_for_entry(cur_entry, tile0, dir0)
            one_hop = [c for c in candidates if len(c[2].directions) == 1]
            if one_hop:
                _, app_tile, route = one_hop[0]
                step_dir = route.directions[0]
                if self.maze.is_edge_traversable(tile0, step_dir):
                    self.motion.turn_to_yaw(step_dir.yaw_rad)
                    obs_pre = self.observer.observe_settled()
                    if not obs_pre.front.is_blocked:
                        nx, nz = self.maze.tile_to_world(app_tile)
                        p_pre = self.localizer.resync_from_gps()
                        step_m = max(0.03, min(0.14, math.hypot(nx - p_pre.x, nz - p_pre.z)))
                        mv = self.motion.move_distance(
                            step_m,
                            speed_rad_s=3.6,
                            hold_heading=True,
                            hold_yaw_rad=step_dir.yaw_rad,
                            stop_on_obstacle=True,
                            stop_on_trap=True,
                            adapt_speed_to_terrain=True,
                            validate_gps_progress=True,
                        )
                        pose_post = self.localizer.resync_from_gps()
                        if mv.reason == "trap_detected":
                            self.maze.mark_trap(app_tile, from_tile=tile0)
                            self.motion.move_distance(-0.040, speed_rad_s=2.8, stop_on_obstacle=True, stop_on_trap=False)
                        else:
                            self._sync_maze_after_pose(tile0, pose_post)
                            aim2 = wrap_angle_rad(
                                math.atan2(-(cur_entry.world_x_m - pose_post.x), -(cur_entry.world_z_m - pose_post.z))
                            )
                            cam2_yaw = min(
                                (
                                    wrap_angle_rad(aim2 - m.yaw_offset_rad)
                                    for m in (self.camera_acq.get_metadata(cn) for cn in sorted(cam_names))
                                    if m is not None
                                ),
                                key=lambda cy: abs(wrap_angle_rad(cy - pose_post.yaw_rad)),
                                default=aim2,
                            )
                            if abs(wrap_angle_rad(cam2_yaw - pose_post.yaw_rad)) > math.radians(4.0):
                                self.motion.turn_to_yaw(cam2_yaw)
                            for off2_deg in (0.0, 5.0, -5.0):
                                if off2_deg != 0.0:
                                    self.motion.turn_to_yaw(wrap_angle_rad(cam2_yaw + math.radians(off2_deg)))
                                upd2 = self._settle_and_reacquire(entry.target_id)
                                if upd2 is not None and upd2.observation_count >= 2:
                                    self.registry.mark_reacquire_scanned(
                                        entry.target_id,
                                        reason=f"confirmed_1hop(obs={upd2.observation_count},tile={app_tile})",
                                    )
                                    self.logger.info(
                                        f"ActiveReacquire [{entry.target_id}] CONFIRMED after safe 1-hop -> {app_tile} "
                                        f"(obs={upd2.observation_count}, status={upd2.status.value})"
                                    )
                                    self.hal.stop_motors()
                                    return upd2

        # Restore original yaw only when still on original tile
        pose_end = self.localizer.resync_from_gps()
        if self.maze.world_to_tile(pose_end.x, pose_end.z) == tile0:
            self.motion.turn_to_yaw(pose0.yaw_rad)
        self.hal.stop_motors()
        final_entry = self.registry.get(entry.target_id)
        final_obs = final_entry.observation_count if final_entry is not None else 1
        fail_reason = f"still_unconfirmed(obs={final_obs})"
        self.registry.mark_reacquire_scanned(
            entry.target_id, reason=fail_reason, tile=tile0, sim_time_s=float(self.hal.get_time())
        )
        self.logger.info(f"ActiveReacquire [{entry.target_id}] finished without confirmation ({fail_reason})")
        return final_entry

    def _is_weakly_localized(self, entry: TargetRegistryEntry) -> bool:
        return (
            entry.localization_confidence < max(0.42, REPORT_MIN_LOC_CONFIDENCE - 0.08)
            or entry.position_uncertainty_m > (REPORT_MAX_POSITION_UNCERTAINTY_M + 0.008)
        )

    def _has_retry_justification(
        self,
        entry: TargetRegistryEntry,
        now_s: float,
        has_untried_visited_approach: bool,
        best_untried_hops: int,
        frontiers_left: int,
    ) -> bool:
        """Return True when a deferred target earned meaningful new evidence or a materially better safe route."""
        if entry.rescue_state_outcome != "deferred":
            return True

        cur_visited = self.maze.visited_count()
        loc_improved = (
            entry.localization_confidence >= (entry.deferred_loc_conf + 0.12)
            or (
                entry.deferred_loc_conf < REPORT_MIN_LOC_CONFIDENCE
                and entry.localization_confidence >= REPORT_MIN_LOC_CONFIDENCE
            )
        )
        recog_improved = (
            entry.observation_count >= (entry.deferred_obs_count + 2)
            and entry.recognition_confidence >= (entry.deferred_recog_conf + 0.03)
        ) or (entry.observation_count >= (entry.deferred_obs_count + 4))
        if loc_improved or recog_improved:
            return True

        weak_loc = self._is_weakly_localized(entry)
        # Newly discovered untried visited tile can unlock well-localized targets once new tiles were explored
        if not weak_loc and has_untried_visited_approach and cur_visited > entry.deferred_until_visited_count:
            return True

        # Visiting 1 unrelated tile alone must NOT trigger re-chasing weak or identical deferred routes
        if now_s < entry.deferred_until_sim_s:
            return False
        if weak_loc:
            # Weak targets retry only after substantial exploration OR when frontiers are exhausted with new approach
            if frontiers_left == 0 and has_untried_visited_approach:
                return True
            if (cur_visited >= entry.deferred_until_visited_count + 4) and (
                has_untried_visited_approach or best_untried_hops < entry.deferred_best_hops
            ):
                return True
            return False

        # Well-localized target after cooldown: require either new untried route, shorter route, or progress
        if has_untried_visited_approach and (cur_visited >= entry.deferred_until_visited_count + 2 or frontiers_left == 0):
            return True
        if best_untried_hops < entry.deferred_best_hops:
            return True
        return False

    def _is_entry_currently_deferred(self, entry: TargetRegistryEntry, now_s: float) -> bool:
        if entry.rescue_state_outcome != "deferred":
            return False
        cur_visited = self.maze.visited_count()
        if cur_visited <= entry.deferred_until_visited_count and now_s < entry.deferred_until_sim_s:
            return True
        return False

    def _pick_next_target(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        max_hops: Optional[int] = None,
        endgame_mode: bool = False,
    ) -> Optional[Tuple[TargetRegistryEntry, Tuple[int, int], PlannedRoute]]:
        queue = self.get_pending_rescue_queue(
            current_tile=current_tile,
            current_dir=current_dir,
            remaining_budget_s=remaining_budget_s,
            return_reserve_s=return_reserve_s,
            endgame_mode=endgame_mode,
        )
        for _utility, entry, approach_tile, route in queue:
            if max_hops is not None and len(route.directions) > max_hops:
                continue
            return entry, approach_tile, route
        return None

    def _settle_and_reacquire(self, target_id: str) -> Optional[TargetRegistryEntry]:
        """Pause briefly on approach tile and capture fresh frontal camera + IR/LiDAR observations."""
        self.hal.stop_motors()
        for _ in range(2):
            if not self.hal.step():
                return None
            self.comms.poll_packets()

        pose = self.localizer.resync_from_gps()
        now = float(self.hal.get_time())
        frames = self.camera_acq.capture_all(timestamp_s=now, copy_data=False)
        if frames:
            res = self.pipeline.process_frames(
                frames, timestamp_s=now, robot_yaw_rad=pose.yaw_rad, force=True
            )
            self.registry.refresh_distances(pose.x, pose.z)
            for det in res.detections:
                meta = self.camera_acq.get_metadata(det.camera_name)
                if meta is None:
                    continue
                est = self.target_localizer.localize_detection(
                    det, meta, pose, sensors=self.sensors, maze_map=self.maze
                )
                self.registry.update(det, est, pose.x, pose.z)
        else:
            self.registry.refresh_distances(pose.x, pose.z)
        return self.registry.get(target_id)

    def _safe_close_range_creep(
        self,
        aim_yaw: float,
        desired_crawl_m: float,
    ) -> None:
        """Perform a slow, strictly collision/trap-guarded micro-step to enter 9 cm reporting radius.

        When straight-ahead IR (`ps0/ps7`) is open (`> MIN_SAFE_FRONT_IR_M`), a corner/angled
        diagonal IR reading (e.g. `0.047 m` wall beside the target) will steer gently away from
        the closer side and only emergency-stop if front <= 0.048 m or diagonal <= 0.030 m.
        """
        t_now = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_now.is_hazard:
            return
        dist_m = max(0.0, min(0.055, float(desired_crawl_m)))
        if dist_m < 0.010:
            return

        start_pose = self.localizer.resync_from_gps()
        sx0, sz0 = start_pose.x, start_pose.z

        def _gps_creep_reached(target_d: float) -> bool:
            if self.hal.gps is None:
                return False
            p_cur = self.localizer.current_pose()
            return math.hypot(p_cur.x - sx0, p_cur.z - sz0) >= max(0.004, target_d - 0.002)

        if self.hal.lidar is not None:
            scan0 = self.sensors.read_lidar()
            if scan0 is not None:
                clr0 = scan0.get_corridor_clearance(0.0, half_width_m=0.036, max_angle_deg=45.0)
                if clr0 is not None and clr0 <= 0.050:
                    return
                if clr0 is not None:
                    dist_m = min(dist_m, max(0.0, clr0 - 0.048))
                    if dist_m < 0.010:
                        return

            def _lidar_creep_guard() -> bool:
                if _gps_creep_reached(dist_m):
                    return False
                sc = self.sensors.read_lidar()
                if sc is None:
                    return True
                f_clr = sc.get_corridor_clearance(0.0, half_width_m=0.036, max_angle_deg=45.0)
                if f_clr is not None and f_clr <= 0.048:
                    return False
                return True

            self.motion.move_distance(
                dist_m,
                speed_rad_s=1.9,
                hold_heading=True,
                hold_yaw_rad=aim_yaw,
                stop_on_obstacle=False,  # Guarded continuously at 48mm physical margin via _lidar_creep_guard
                stop_on_trap=True,
                step_callback=_lidar_creep_guard,
                validate_gps_progress=False,
            )
            return

        # Pre-check IR clearances before starting slow micro-step
        ir = self.sensors.read_distance_sensors()
        front_min = min((ir[k] for k in ("ps0", "ps7") if k in ir), default=1.0)
        fl = ir.get("ps6")
        fr = ir.get("ps1")
        if front_min <= MIN_SAFE_FRONT_IR_M + 0.005:
            return
        if min((v for v in (fl, fr) if v is not None), default=1.0) <= MIN_ISOLATED_CORNER_DIAG_IR_M:
            return

        # Compute bounded lateral stand-off aim bias away from closer side wall
        bias_rad = 0.0
        if fl is not None and fl < 0.055 and (fr is None or fl < fr - 0.005):
            bias_rad = -math.radians(8.0)  # Turn gently right away from left wall
        elif fr is not None and fr < 0.055 and (fl is None or fr < fl - 0.005):
            bias_rad = math.radians(8.0)   # Turn gently left away from right wall

        safe_yaw = wrap_angle_rad(aim_yaw + bias_rad)
        safe_dist = min(dist_m, max(0.0, front_min - (MIN_SAFE_FRONT_IR_M + 0.006)))
        if safe_dist < 0.010:
            return

        def _rescue_creep_guard() -> bool:
            if _gps_creep_reached(safe_dist):
                return False
            cur_ir = self.sensors.read_distance_sensors()
            f_now = min((cur_ir[k] for k in ("ps0", "ps7") if k in cur_ir), default=1.0)
            d_now = min((cur_ir[k] for k in ("ps1", "ps6") if k in cur_ir), default=1.0)
            if f_now <= MIN_SAFE_FRONT_IR_M:
                return False
            if d_now <= MIN_ISOLATED_CORNER_DIAG_IR_M:
                return False
            return True

        self.motion.move_distance(
            safe_dist,
            speed_rad_s=1.9,
            hold_heading=True,
            hold_yaw_rad=safe_yaw,
            stop_on_obstacle=False,  # Enforced explicitly via _rescue_creep_guard with full front+30mm corner guard
            stop_on_trap=True,
            step_callback=_rescue_creep_guard,
            validate_gps_progress=False,
        )

    def _has_intervening_obstacle_to_target(
        self,
        pose: Any,
        entry: TargetRegistryEntry,
    ) -> Tuple[bool, str]:
        """Verify no mapped wall or physical LiDAR obstacle lies between robot and target pose."""
        dx = entry.world_x_m - pose.x
        dz = entry.world_z_m - pose.z
        dist = math.hypot(dx, dz)
        if dist <= 0.025:
            return True, "ok_close"

        pose_tile = self.maze.world_to_tile(pose.x, pose.z)
        target_tile = self.maze.world_to_tile(entry.world_x_m, entry.world_z_m)
        if pose_tile != target_tile and (abs(target_tile[0] - pose_tile[0]) + abs(target_tile[1] - pose_tile[1])) == 1:
            edge_rec = self.maze.edges.get(make_edge_key(pose_tile, target_tile))
            if edge_rec is not None and edge_rec.state == EdgeState.WALL:
                # Targets mounted on a shared wall face sit near the tile boundary (~6cm from pose_tile center).
                # Flag if target penetrates deeply (>2.5cm) behind that wall plane into target_tile.
                pcx, pcz = self.maze.tile_to_world(pose_tile)
                half_tile = self.maze.tile_size_m * 0.5
                penetration_x = max(0.0, abs(entry.world_x_m - pcx) - half_tile) if target_tile[0] != pose_tile[0] else 0.0
                penetration_z = max(0.0, abs(entry.world_z_m - pcz) - half_tile) if target_tile[1] != pose_tile[1] else 0.0
                if max(penetration_x, penetration_z) > 0.025:
                    return False, f"intervening_mapped_wall({pose_tile}->{target_tile})"

        if self.hal.lidar is not None:
            scan = self.sensors.read_lidar()
            if scan is not None:
                bearing_rad = wrap_angle_rad(math.atan2(-dx, -dz) - pose.yaw_rad)
                ray_r = scan.get_sector_min(math.degrees(bearing_rad), 7.5)
                if ray_r is not None and 0.015 < ray_r < (dist - 0.024):
                    return False, f"lidar_intervening_obstacle(ray={ray_r:.3f}m<target={dist:.3f}m)"

        return True, "clear"

    def execute_rescue_cycle(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        max_hops: Optional[int] = None,
        endgame_mode: bool = False,
    ) -> RescueCycleOutcome:
        """Execute one complete bounded Phase 5E/5F rescue cycle safely."""
        self.state = RescuePhaseState.TARGET_SELECTION
        choice = self._pick_next_target(
            current_tile,
            current_dir,
            remaining_budget_s,
            return_reserve_s,
            max_hops=max_hops,
            endgame_mode=endgame_mode,
        )
        if choice is None:
            self.state = RescuePhaseState.IDLE
            return RescueCycleOutcome(
                outcome="none",
                target_id=None,
                report_code="",
                reported_or_dry_run=False,
                transmitted=False,
                final_tile=current_tile,
                final_dir=current_dir,
                reason="no_reachable_target",
            )

        entry, approach_tile, route = choice
        planned_hops = len(route.directions)
        entry.approach_attempts += 1
        entry.last_approach_s = float(self.hal.get_time())
        self._in_rescue_cycle = True

        tile_cur = current_tile
        dir_cur = current_dir

        try:
            # 1. SAFE_APPROACH_PLANNING: traverse safe known open path to `approach_tile`
            self.state = RescuePhaseState.SAFE_APPROACH_PLANNING
            self.logger.info(
                f"Rescue [{entry.target_id}] selected ({entry.report_code}) at "
                f"({entry.world_x_m:.3f},{entry.world_z_m:.3f}); planning {planned_hops} hop(s) -> {approach_tile}."
            )
            for step_dir in route.directions:
                if not self.maze.is_edge_traversable(tile_cur, step_dir):
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, "route_edge_blocked", best_hops=planned_hops
                    )
                self.motion.turn_to_yaw(step_dir.yaw_rad)
                obs_pre = self.observer.observe_settled()
                next_tile_pre = self.maze.neighbor_tile(tile_cur, step_dir)
                if obs_pre.front.is_blocked and self.maze.was_edge_traversed(tile_cur, next_tile_pre):
                    # Gently recenter on current tile if previous turn left robot clipped near a corridor edge
                    p_off = self.localizer.resync_from_gps()
                    c_x, c_z = self.maze.tile_to_world(tile_cur)
                    dx_c, dz_c = c_x - p_off.x, c_z - p_off.z
                    d_off = math.hypot(dx_c, dz_c)
                    if 0.010 < d_off <= 0.075 and self.hal.gps is not None:
                        c_yaw = wrap_angle_rad(math.atan2(-dx_c, -dz_c))
                        self.motion.turn_to_yaw(c_yaw)
                        self.motion.move_distance(min(d_off, 0.055), speed_rad_s=2.6, hold_heading=True, hold_yaw_rad=c_yaw, stop_on_obstacle=True, stop_on_trap=False, validate_gps_progress=False)
                        self.motion.turn_to_yaw(step_dir.yaw_rad)
                        obs_pre = self.observer.observe_settled()
                if obs_pre.front.is_blocked:
                    self.maze.mark_edge_blocked(tile_cur, next_tile_pre, False)
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, "obstacle_during_approach", best_hops=planned_hops
                    )
                prev_tile = tile_cur
                next_tile = self.maze.neighbor_tile(prev_tile, step_dir)
                nx, nz = self.maze.tile_to_world(next_tile)
                pose_pre = self.localizer.resync_from_gps()
                dist_step = max(0.03, min(0.15, math.hypot(nx - pose_pre.x, nz - pose_pre.z)))
                mv = self.motion.move_distance(
                    dist_step,
                    speed_rad_s=3.8,
                    hold_heading=True,
                    hold_yaw_rad=step_dir.yaw_rad,
                    stop_on_obstacle=True,
                    stop_on_trap=True,
                    adapt_speed_to_terrain=True,
                    validate_gps_progress=True,
                )
                pose_post = self.localizer.resync_from_gps()
                if mv.reason == "trap_detected":
                    self.maze.mark_trap(next_tile, from_tile=prev_tile)
                    self.motion.move_distance(-0.045, speed_rad_s=2.8, stop_on_obstacle=True, stop_on_trap=False)
                    pose_safe = self.localizer.resync_from_gps()
                    tile_cur = self.maze.world_to_tile(pose_safe.x, pose_safe.z)
                    dir_cur = nearest_cardinal_direction(pose_safe.yaw_rad)
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, "trap_during_approach", best_hops=planned_hops
                    )

                closest_tile = self.maze.world_to_tile(pose_post.x, pose_post.z)
                err_to_next = math.hypot(pose_post.x - nx, pose_post.z - nz)
                arrived_next = mv.success and (
                    err_to_next <= TILE_ARRIVAL_TOLERANCE_M
                    or (closest_tile == next_tile and err_to_next <= 0.048)
                    or (self.hal.gps is None)
                )
                if not arrived_next:
                    if mv.reason.startswith("obstacle_front"):
                        self.maze.mark_edge_blocked(prev_tile, next_tile, False)
                    if closest_tile != next_tile and self.maze.get_or_create_tile(closest_tile).visited:
                        tile_cur = closest_tile
                    else:
                        tile_cur = prev_tile
                    dir_cur = nearest_cardinal_direction(pose_post.yaw_rad)
                    fail_reason = f"approach_move_{mv.reason}" if not mv.success else "approach_incomplete_arrival"
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, fail_reason, best_hops=planned_hops
                    )

                # Physical arrival into next_tile confirmed: synchronize shared MazeMap immediately
                tile_cur, dir_cur = self._sync_maze_after_pose(prev_tile, pose_post)

            # 2. TARGET_ALIGNMENT: center target in frontal camera (or closest +/-25 deg camera if no centre cam)
            self.state = RescuePhaseState.TARGET_ALIGNMENT
            pose = self.localizer.resync_from_gps()
            aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
            cam_names = set(self.camera_acq.camera_names)
            has_centre = ("camera_centre" in cam_names) or ("camera_center" in cam_names)

            def _aim_best_camera_yaw(target_aim_yaw: float, ref_yaw: float) -> float:
                if has_centre or not cam_names:
                    return target_aim_yaw
                return min(
                    (
                        wrap_angle_rad(target_aim_yaw - m.yaw_offset_rad)
                        for m in (self.camera_acq.get_metadata(cn) for cn in sorted(cam_names))
                        if m is not None
                    ),
                    key=lambda cy: abs(wrap_angle_rad(cy - ref_yaw)),
                    default=target_aim_yaw,
                )

            self.motion.turn_to_yaw(_aim_best_camera_yaw(aim_yaw, pose.yaw_rad))

            # 3. CLOSE_RANGE_REACQUISITION: capture & refine target pose with closest camera optical axis
            self.state = RescuePhaseState.CLOSE_RANGE_REACQUISITION
            obs_before_reacq = entry.observation_count
            recog_before_reacq = entry.recognition_confidence
            updated_entry = self._settle_and_reacquire(entry.target_id)
            if updated_entry is None:
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, "reacquire_lost", best_hops=planned_hops
                )
            entry = updated_entry
            if self.camera_acq.has_cameras and entry.observation_count == obs_before_reacq and planned_hops >= 1:
                pose_peek = self.localizer.resync_from_gps()
                aim_peek = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose_peek.x), -(entry.world_z_m - pose_peek.z)))
                base_cam_yaw = _aim_best_camera_yaw(aim_peek, pose_peek.yaw_rad)
                for off_deg in (0.0, 6.0, -6.0, 12.0, -12.0):
                    if off_deg == 0.0 and abs(wrap_angle_rad(base_cam_yaw - pose_peek.yaw_rad)) <= math.radians(3.5):
                        continue
                    self.motion.turn_to_yaw(wrap_angle_rad(base_cam_yaw + math.radians(off_deg)))
                    chk_entry = self._settle_and_reacquire(entry.target_id)
                    if chk_entry is not None:
                        entry = chk_entry
                        if entry.observation_count > obs_before_reacq:
                            break
            if not has_centre:
                pose = self.localizer.resync_from_gps()
                aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
                self.motion.turn_to_yaw(aim_yaw)

            # 4. POSITION_REFINEMENT: bounded iterative fine-positioning comfortably inside 9 cm limit
            self.state = RescuePhaseState.POSITION_REFINEMENT
            pose = self.localizer.resync_from_gps()
            dist_to_target = math.hypot(entry.world_x_m - pose.x, entry.world_z_m - pose.z)
            fine_target_dist = VICTIM_REPORT_MAX_DIST_M - 0.028  # 0.062 m safety margin inside 9 cm rule
            creep_performed = False
            for _step_idx in range(3):
                if dist_to_target <= fine_target_dist or dist_to_target > 0.22:
                    break
                aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
                self.motion.turn_to_yaw(aim_yaw)
                prev_creep_tile = tile_cur
                prev_pose = pose
                desired_creep = max(0.012, min(0.050, dist_to_target - 0.056))
                self._safe_close_range_creep(aim_yaw, desired_creep)
                pose_creep = self.localizer.resync_from_gps()
                moved_creep = math.hypot(pose_creep.x - prev_pose.x, pose_creep.z - prev_pose.z)
                tile_cur, dir_cur = self._sync_maze_after_pose(prev_creep_tile, pose_creep)
                pose = pose_creep
                creep_performed = True
                if not has_centre and entry.observation_count == obs_before_reacq:
                    aim_post = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
                    self.motion.turn_to_yaw(_aim_best_camera_yaw(aim_post, pose.yaw_rad))
                refreshed = self._settle_and_reacquire(entry.target_id)
                if refreshed is not None:
                    entry = refreshed
                dist_to_target = math.hypot(entry.world_x_m - pose.x, entry.world_z_m - pose.z)
                if moved_creep < 0.004:
                    break
            if creep_performed:
                self.logger.info(
                    f"RescueFinePos [{entry.target_id}] final_dist={dist_to_target:.3f}m "
                    f"(target<={fine_target_dist:.3f}m, limit={VICTIM_REPORT_MAX_DIST_M:.3f}m)"
                )

            had_unstable_history = any("unstable_votes" in str(r) for r in entry.failed_reasons)
            # Enforce close-range reacquisition for unproven/low-confidence or previously unstable candidates
            needs_close_reacq = obs_before_reacq < 4 or recog_before_reacq < 0.78 or had_unstable_history
            if (
                self.camera_acq.has_cameras
                and needs_close_reacq
                and entry.observation_count == obs_before_reacq
                and (entry.last_robot_distance_m > 0.085 or had_unstable_history)
            ):
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, "close_range_reacquire_unconfirmed", best_hops=planned_hops
                )
            if (
                entry.category == "victim"
                and entry.observation_count <= 2
                and entry.recognition_confidence < 0.64
            ):
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, "weak_2obs_victim_unconfirmed", best_hops=planned_hops
                )
            if entry.category == "victim" and had_unstable_history:
                total_w = sum(entry.code_weighted_votes.values()) if entry.code_weighted_votes else 0.0
                top_w = entry.code_weighted_votes.get(entry.report_code, 0.0) if entry.code_weighted_votes else 0.0
                cur_purity = (top_w / max(1e-6, total_w)) if total_w > 0.0 else 0.0
                if cur_purity < 0.72:
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry,
                        tile_cur,
                        dir_cur,
                        approach_tile,
                        f"unstable_victim_purity({cur_purity:.2f}<0.72)",
                        best_hops=planned_hops,
                    )

            clear_los, los_reason = self._has_intervening_obstacle_to_target(pose, entry)
            if not clear_los:
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, los_reason, best_hops=planned_hops
                )
            self.registry.mark_close_range_confirmed(entry.target_id, float(self.hal.get_time()))

            # 5. STATIONARY_VERIFICATION: hold zero velocity >= 1.35s so Webots physics vel < 0.001 for >= 1.0s (< 20.0s LoP)
            self.state = RescuePhaseState.STATIONARY_VERIFICATION
            self.hal.stop_motors()
            pose = self.localizer.resync_from_gps()
            self.stationary.update(float(self.hal.get_time()), 0.0, 0.0, pose=pose)
            dwell_start = float(self.hal.get_time())
            target_dwell = VICTIM_STATIONARY_MIN_S + 0.35
            while (float(self.hal.get_time()) - dwell_start) < target_dwell:
                self.hal.stop_motors()
                if not self.hal.step():
                    break
                self.comms.poll_packets()
                pose_d = self.localizer.current_pose()
                self.stationary.update(float(self.hal.get_time()), 0.0, 0.0, pose=pose_d)
                if self.stationary.near_auto_lop:
                    break

            pose = self.localizer.resync_from_gps()
            now_t = float(self.hal.get_time())
            self.registry.refresh_distances(pose.x, pose.z)

            # Defer BEFORE reporting if margin is dangerously close to 9cm limit (>0.074m) and a closer approach tile exists
            est_margin_dist = math.hypot(entry.world_x_m - pose.x, entry.world_z_m - pose.z)
            if est_margin_dist > 0.074:
                alt_cands = self._safe_approach_candidates_for_entry(entry, tile_cur, dir_cur)
                closer_untried = [
                    c for c in alt_cands
                    if c[1] != tile_cur
                    and c[1] not in entry.failed_approach_tiles
                    and math.hypot(
                        self.maze.tile_to_world(c[1])[0] - entry.world_x_m,
                        self.maze.tile_to_world(c[1])[1] - entry.world_z_m,
                    ) < 0.072
                ]
                if closer_untried:
                    self.logger.warn(
                        f"Rescue [{entry.target_id}] deferring thin margin at {tile_cur} "
                        f"(dist={est_margin_dist:.3f}m > 0.074m); closer approach {closer_untried[0][1]} available."
                    )
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, tile_cur, "margin_too_thin_for_safe_report", best_hops=planned_hops
                    )

            # 6. REPORT_ELIGIBILITY_VALIDATION & REPORTING
            self.state = RescuePhaseState.REPORT_ELIGIBILITY_VALIDATION
            stat_s = max(self.stationary.stationary_s, now_t - dwell_start)
            self.state = RescuePhaseState.REPORTING

            score_before: Optional[float] = None
            if self.enable_live_emitter:
                # Refresh exact score immediately before emitting (keeps motors stopped)
                self.hal.stop_motors()
                pre_info = self.comms.wait_for_game_info(timeout_s=0.18)
                if pre_info is not None:
                    score_before = float(pre_info.score)
                elif self.comms.latest_game_info is not None:
                    score_before = float(self.comms.latest_game_info.score)
            elif self.comms.latest_game_info is not None:
                score_before = float(self.comms.latest_game_info.score)

            dec = self.reporter.process_submission(
                entry=entry,
                robot_x_m=pose.x,
                robot_z_m=pose.z,
                stationary_s=stat_s,
                sim_time_s=now_t,
            )

            score_after: Optional[float] = None
            score_delta: Optional[float] = 0.0
            supervisor_status = "not_transmitted"
            if dec.transmitted:
                self.attempted_live_reports += 1
                entry.rescue_state_outcome = "reported"
                # MainSupervisor handles at most 1 queued packet per tick: step twice before requesting 'G'
                for _ in range(2):
                    self.hal.stop_motors()
                    if not self.hal.step():
                        break
                    self.comms.poll_packets()
                post_info = self.comms.wait_for_game_info(timeout_s=0.22)
                if post_info is not None:
                    score_after = float(post_info.score)
                if score_before is not None and score_after is not None:
                    score_delta = round(score_after - score_before, 2)
                    if score_delta > 0.0:
                        self.confirmed_score_gain_reports += 1
                        supervisor_status = "observed_score_gain"
                        self.registry.mark_report_outcome(entry.target_id, "positive_score_gain", score_delta)
                    elif score_delta < 0.0:
                        self.penalized_reports += 1
                        supervisor_status = "observed_score_penalty"
                        self.registry.mark_report_outcome(entry.target_id, "observed_penalty", score_delta)
                    else:
                        self.unverified_reports += 1
                        supervisor_status = "unverified_zero_score_delta"
                        self.registry.mark_report_outcome(entry.target_id, "unverified", score_delta)
                else:
                    score_delta = None
                    self.unverified_reports += 1
                    supervisor_status = "unverified_no_game_info"
                    self.registry.mark_report_outcome(entry.target_id, "unverified", None)
                sb_str = f"{score_before:.2f}" if score_before is not None else "N/A"
                sa_str = f"{score_after:.2f}" if score_after is not None else "N/A"
                sd_str = f"{score_delta:+.2f}" if score_delta is not None else "N/A"
                self.logger.info(
                    f"LiveScore | target={entry.target_id} code={entry.report_code} "
                    f"coords_cm=({dec.x_cm},{dec.z_cm}) dist={dec.robot_distance_m:.3f}m dwell={stat_s:.2f}s | "
                    f"transmitted=True | score_before={sb_str} -> score_after={sa_str} (delta={sd_str}) | "
                    f"status={supervisor_status} (verify itemization in Erebus game panel)"
                )
            elif dec.eligible and dec.dry_run:
                self.registry.mark_dry_run_completed(entry.target_id)
                supervisor_status = "dry_run_only"
            else:
                # Failed eligibility check: log detailed diagnostics (uncertainty, side cos, margin, reason) & defer cleanly
                self.logger.info(
                    f"RescueReject [{entry.target_id}] code={entry.report_code} | reason={dec.reason} | "
                    f"dist={dec.robot_distance_m:.3f}m cm_dist={dec.reported_distance_from_robot_m:.3f}m "
                    f"unc={entry.position_uncertainty_m:.3f}m same_side_cos={dec.same_side_cos:.2f} "
                    f"views={getattr(entry, 'distinct_viewpoint_count', entry.observation_count)} dwell={stat_s:.2f}s"
                )
                pose_fail = self.localizer.resync_from_gps()
                cur_t = self.maze.world_to_tile(pose_fail.x, pose_fail.z)
                cur_d = nearest_cardinal_direction(pose_fail.yaw_rad)
                return self._finish_failed_or_defer(
                    entry,
                    cur_t,
                    cur_d,
                    approach_tile,
                    dec.reason,
                    best_hops=planned_hops,
                )

            self.state = RescuePhaseState.RESUME_EXPLORATION
            tile_cur, dir_cur = self._sync_maze_after_pose(tile_cur, pose)
            res_outcome = RescueCycleOutcome(
                outcome=(
                    "penalized"
                    if supervisor_status == "observed_score_penalty"
                    else ("reported" if dec.transmitted else "dry_run_ready")
                ),
                target_id=entry.target_id,
                report_code=entry.report_code,
                reported_or_dry_run=dec.eligible,
                transmitted=dec.transmitted,
                final_tile=tile_cur,
                final_dir=dir_cur,
                reason=dec.reason,
                approach_tile=approach_tile,
                x_cm=dec.x_cm,
                z_cm=dec.z_cm,
                robot_distance_m=round(dec.robot_distance_m, 4),
                stationary_s=round(stat_s, 3),
                score_before=score_before,
                score_after=score_after,
                score_delta=score_delta,
                supervisor_status=supervisor_status,
            )
            self.cycle_history.append(res_outcome)
            sd_log = f"{score_delta:+.2f}" if score_delta is not None else "N/A"
            self.logger.info(
                f"Rescue [{entry.target_id}] finished | outcome={res_outcome.outcome} | "
                f"reason={dec.reason} | dist={dec.robot_distance_m:.3f}m | dwell={stat_s:.2f}s | "
                f"transmitted={dec.transmitted} | score_delta={sd_log} | status={supervisor_status}"
            )
            self.state = RescuePhaseState.IDLE
            return res_outcome
        finally:
            self._in_rescue_cycle = False

    def _finish_failed_or_defer(
        self,
        entry: TargetRegistryEntry,
        tile: Tuple[int, int],
        cur_dir: CardinalDirection,
        approach_tile: Optional[Tuple[int, int]],
        reason: str,
        best_hops: int = 999,
    ) -> RescueCycleOutcome:
        now_s = float(self.hal.get_time())
        if reason != "close_range_reacquire_unconfirmed":
            self.total_failed_cycles += 1
        if entry.approach_attempts >= self.max_attempts_per_target:
            self.registry.mark_aborted(entry.target_id, reason)
            outcome_lbl = "aborted"
        else:
            self.registry.mark_deferred(
                entry.target_id,
                failed_tile=approach_tile,
                current_visited_count=self.maze.visited_count(),
                sim_time_s=now_s,
                reason=reason,
                cooldown_s=12.0,
                best_hops=best_hops,
            )
            outcome_lbl = "deferred"
        out = RescueCycleOutcome(
            outcome=outcome_lbl,
            target_id=entry.target_id,
            report_code=entry.report_code,
            reported_or_dry_run=False,
            transmitted=False,
            final_tile=tile,
            final_dir=cur_dir,
            reason=reason,
            approach_tile=approach_tile,
        )
        self.cycle_history.append(out)
        self.logger.warn(
            f"Rescue [{entry.target_id}] {outcome_lbl} ({reason}) at {tile} "
            f"(attempt {entry.approach_attempts}/{self.max_attempts_per_target}, approach={approach_tile})."
        )
        self.state = RescuePhaseState.IDLE
        return out


# ==========================================================================
# Module: rescue_bot/exploration.py
# ==========================================================================
class NavigationState(str, Enum):
    """Explicit bounded state machine states for Phase 4 autonomous exploration."""

    INITIALIZE = "INITIALIZE"
    CALIBRATE = "CALIBRATE"
    OBSERVE = "OBSERVE"
    SELECT_DIRECTION = "SELECT_DIRECTION"
    ALIGN = "ALIGN"
    MOVE_FORWARD = "MOVE_FORWARD"
    UPDATE_MAP = "UPDATE_MAP"
    HANDLE_OBSTACLE = "HANDLE_OBSTACLE"
    HANDLE_TRAP = "HANDLE_TRAP"
    RECOVER = "RECOVER"
    BACKTRACK = "BACKTRACK"
    RETURN_TO_START = "RETURN_TO_START"
    RESCUE_TARGET = "RESCUE_TARGET"
    ENDGAME_OPTIMIZATION = "ENDGAME_OPTIMIZATION"
    FINISHED = "FINISHED"


@dataclass(frozen=True)
class ExplorationSummary:
    """Structured final outcome and metrics of a Phase 4 autonomous run."""

    finish_reason: str
    profile: str
    visited_tiles: int
    frontier_count: int
    confirmed_walls: int
    confirmed_traps: int
    checkpoints_found: int
    swamps_seen: int
    room_connections_found: int
    backtrack_count: int
    recovery_count: int
    obstacle_events: int
    trap_events: int
    lop_count: int
    state_transitions: int
    elapsed_sim_s: float
    returned_to_start: bool
    final_tile: Tuple[int, int]
    final_distance_from_start_m: float
    ascii_map: str
    map_matrix_shape: Tuple[int, int] = (0, 0)
    rescue_cycles: int = 0
    rescue_eligible_or_reported: int = 0
    live_reports_sent: int = 0
    live_map_submitted: bool = False
    live_exit_sent: bool = False
    score_before_finish: Optional[float] = None
    score_after_finish: Optional[float] = None
    real_elapsed_s: float = 0.0
    map_matrix_preview: str = ""
    official_map_matrix: Tuple[Tuple[str, ...], ...] = ()
    endgame_cycles: int = 0
    map_score_before: Optional[float] = None
    map_score_after: Optional[float] = None
    exit_score_before: Optional[float] = None
    exit_score_after: Optional[float] = None


class AutonomousExplorer:
    """Orchestrates sensor observation, mapping, hybrid DFS/frontier planning, and recovery."""

    def __init__(
        self,
        hal: RobotHAL,
        sensors: SensorSuite,
        localizer: RobotLocalizer,
        terrain: TerrainClassifier,
        motion: MotionController,
        comms: SupervisorComms,
        watchdog: AntiLopWatchdog,
        logger: RobotLogger,
        observer: Optional[ObstacleObserver] = None,
        maze: Optional[MazeMap] = None,
        planner: Optional[PathPlanner] = None,
        max_explore_sim_s: Optional[float] = None,
        custom_config_path: Optional[str] = None,
        print_ascii_map: bool = True,
        telemetry_interval_s: float = 2.0,
        rescue_coordinator: Optional[object] = None,
        enable_live_scoring: bool = False,
        submit_map_on_finish: bool = False,
        send_exit_on_finish: bool = False,
        allow_map_scoring_only: bool = False,
        diagnostic_callback: Optional[Callable[[str, ExplorationSummary], None]] = None,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.terrain = terrain
        self.motion = motion
        self.comms = comms
        self.watchdog = watchdog
        self.logger = logger
        self.observer = observer or ObstacleObserver(hal, sensors)
        self.maze = maze or MazeMap()
        self.planner = planner or PathPlanner()
        self.max_explore_sim_s = max_explore_sim_s
        self.custom_config_path = custom_config_path
        self.print_ascii_map = print_ascii_map
        self.telemetry_interval_s = telemetry_interval_s
        self.rescue_coordinator: Optional[Any] = rescue_coordinator
        self.enable_live_scoring = bool(enable_live_scoring)
        self.allow_map_scoring_only = bool(allow_map_scoring_only)
        self.submit_map_on_finish = bool(submit_map_on_finish) and (
            self.enable_live_scoring or self.allow_map_scoring_only
        )
        self.send_exit_on_finish = bool(send_exit_on_finish) and self.enable_live_scoring
        self.diagnostic_callback = diagnostic_callback

        self.state: NavigationState = NavigationState.INITIALIZE
        self.current_tile: Tuple[int, int] = (0, 0)
        self.current_dir: CardinalDirection = CardinalDirection.NORTH
        self.target_tile: Optional[Tuple[int, int]] = None
        self.target_dir: Optional[CardinalDirection] = None

        self._active_route: Optional[PlannedRoute] = None
        self._route_cursor: int = 0
        self._returning_to_start: bool = False
        self._decision_reason: str = "startup"
        self._finish_reason: str = "running"

        self._last_obs: Optional[ObstacleObservation] = None
        self._last_move_result: Optional[MotionResult] = None
        self._last_lop_seen: int = comms.lop_count

        self._start_sim_t: float = 0.0
        self._start_wall_t: float = time.perf_counter()
        self._last_telemetry_t: float = -10.0
        self._last_game_info_req_t: float = -10.0
        self._state_transitions: int = 0
        self._backtrack_count: int = 0
        self._obstacle_events: int = 0
        self._trap_events: int = 0
        self._reconcile_attempts: int = 0
        self._already_at_goal_retries: int = 0
        self._consecutive_recoveries_no_tile: int = 0
        self._last_return_available: bool = True
        self._edge_failures: Dict[EdgeKey, int] = {}
        self._return_edge_blacklist: Set[EdgeKey] = set()
        self._live_map_submitted: bool = False
        self._live_exit_sent: bool = False
        self._endgame_cycles_attempted: int = 0
        self._endgame_reacquire_scans: int = 0
        self._endgame_done: bool = False

        if hasattr(self.motion, "set_terrain_observation_callback"):
            self.motion.set_terrain_observation_callback(self._on_motion_terrain_reading)

    def _on_motion_terrain_reading(self, sx_m: float, sz_m: float, reading: Any) -> None:
        """Continuously map special floor terrains and validate/correct tile terrain from sensor pose."""
        t_type = getattr(reading, "terrain", TerrainType.UNKNOWN)
        tile = self.maze.world_to_tile(sx_m, sz_m)
        cx, cz = self.maze.tile_to_world(tile)
        if abs(sx_m - cx) > 0.050 or abs(sz_m - cz) > 0.050:
            return

        if t_type == TerrainType.NORMAL:
            # Feed clear normal readings near tile center to contradict any transient checkpoint vote
            if abs(sx_m - cx) <= 0.042 and abs(sz_m - cz) <= 0.042:
                node_pre = self.maze.tiles.get(tile)
                was_cp = bool(node_pre is not None and node_pre.is_checkpoint)
                self.maze.update_tile_terrain(tile, TerrainType.NORMAL, confirmed=True)
                if was_cp and node_pre is not None and not node_pre.is_checkpoint:
                    self.logger.info(
                        f"TerrainCorrected | tile={tile} false_checkpoint -> normal | "
                        f"RGB=({reading.r},{reading.g},{reading.b}) conf={reading.confidence:.2f}"
                    )
            return

        if t_type not in (
            TerrainType.CHECKPOINT,
            TerrainType.SWAMP,
            TerrainType.PASSAGE_BLUE,
            TerrainType.PASSAGE_YELLOW,
            TerrainType.PASSAGE_GREEN,
            TerrainType.PASSAGE_PURPLE,
            TerrainType.PASSAGE_ORANGE,
            TerrainType.PASSAGE_RED,
        ):
            return

        cp_ok = t_type != TerrainType.CHECKPOINT or bool(getattr(reading, "checkpoint_confirmed", False))
        if t_type == TerrainType.CHECKPOINT and (abs(sx_m - cx) > 0.056 or abs(sz_m - cz) > 0.056):
            return

        node = self.maze.tiles.get(tile)
        was_cp = bool(node is not None and node.is_checkpoint)
        already_recorded = (
            node is not None
            and (
                (t_type == TerrainType.CHECKPOINT and node.is_checkpoint)
                or (t_type == TerrainType.SWAMP and node.is_swamp)
                or (node.room_connection is not None and t_type not in (TerrainType.CHECKPOINT, TerrainType.SWAMP))
            )
        )
        updated_node = self.maze.update_tile_terrain(tile, t_type, confirmed=cp_ok)
        if t_type == TerrainType.CHECKPOINT and not updated_node.is_start:
            self.logger.info(
                f"CheckpointSample | tile={tile} sensor=({sx_m:.3f},{sz_m:.3f}) | "
                f"RGB=({reading.r},{reading.g},{reading.b}) conf={reading.confidence:.2f} | "
                f"confirmed_flag={cp_ok} hits={updated_node.checkpoint_candidate_hits} "
                f"votes={updated_node.checkpoint_votes} tile_is_cp={updated_node.is_checkpoint}"
            )
        became_cp = t_type == TerrainType.CHECKPOINT and (not was_cp) and updated_node.is_checkpoint
        if (t_type != TerrainType.CHECKPOINT and not already_recorded) or became_cp:
            if t_type != TerrainType.CHECKPOINT or not updated_node.is_start:
                reason = getattr(reading, "terrain_reason", "") or t_type.value
                if became_cp and not cp_ok:
                    reason = f"spatial_multi_hit(hits={updated_node.checkpoint_candidate_hits})"
                self.logger.info(
                    f"Continuous terrain mapped | tile={tile} terrain={t_type.value} | "
                    f"sensor=({sx_m:.3f},{sz_m:.3f}) | RGB=({reading.r},{reading.g},{reading.b}) | "
                    f"conf={reading.confidence:.2f} | reason={reason}"
                )

    def _run_bounded_reacquisition_if_promising(self) -> None:
        """Scan promising obs=1 targets safely when margin permits; keeps tile/heading synced."""
        if self.rescue_coordinator is None or self._returning_to_start:
            return
        if (self._remaining_time_budget_s() - self._return_reserve_s()) < 10.0:
            return
        now_s = float(self.hal.get_time())
        promising = self.rescue_coordinator.registry.get_promising_unconfirmed_targets(now_s)
        if not promising:
            return
        cand = promising[0]
        pre_tile = self.current_tile
        # Allow stationary multi-angle reacquisition during active exploration without hijacking DFS routes
        allow_hop = len(self.maze.get_frontiers()) == 0
        self.rescue_coordinator.execute_active_reacquisition_scan(cand, allow_one_hop_step=allow_hop)
        pose_r = self.localizer.resync_from_gps()
        new_tile = self.maze.world_to_tile(pose_r.x, pose_r.z)
        self.current_dir = nearest_cardinal_direction(pose_r.yaw_rad)
        if new_tile != pre_tile:
            self.current_tile = new_tile
            self._active_route = None
            self._route_cursor = 0

    def _transition(self, new_state: NavigationState, reason: str = "") -> None:
        if new_state != self.state:
            self.logger.debug(
                f"State {self.state.value} -> {new_state.value}"
                + (f" ({reason})" if reason else "")
            )
            self.state = new_state
        self._state_transitions += 1

    def _refresh_game_info_if_due(self) -> None:
        now = self.hal.get_time()
        self.comms.poll_packets()
        if (now - self._last_game_info_req_t) >= 1.5:
            self.comms.request_game_info()
            self._last_game_info_req_t = now

    def _remaining_time_budgets(self) -> Tuple[Optional[float], float]:
        """Return `(official_game_time_left_s_or_None, real_sim_budget_left_s)`."""
        self._refresh_game_info_if_due()
        now = self.hal.get_time()
        elapsed_run = max(0.0, now - self._start_sim_t)

        info = self.comms.latest_game_info
        game_left: Optional[float] = float(info.remaining_game_time_s) if info is not None else None
        real_limits: List[float] = []
        wall_elapsed = max(0.0, time.perf_counter() - self._start_wall_t)
        real_limits.append(max(0.0, 560.0 - wall_elapsed))
        if info is not None:
            real_limits.append(float(info.remaining_real_time_s))
        else:
            real_limits.append(max(0.0, DEFAULT_MATCH_TIME_LIMIT_S - elapsed_run))
        if self.max_explore_sim_s is not None:
            real_limits.append(max(0.0, self.max_explore_sim_s - elapsed_run))
        return game_left, min(real_limits)

    def _remaining_time_budget_s(self) -> float:
        """Compute minimum effective remaining exploration time budget."""
        game_left, real_left = self._remaining_time_budgets()
        if game_left is None:
            return real_left
        return min(game_left, real_left)

    def _estimate_return_reserves(self) -> Tuple[float, float, bool]:
        """Return `(real_reserve_s, game_reserve_s, return_path_available)`."""
        if self.current_tile == (0, 0):
            return 4.0, 4.0, True

        ret = self.planner.plan_path(
            self.maze, self.current_tile, (0, 0), self.current_dir, allow_goal_unvisited=False
        )
        avail = ret.found
        if not ret.found:
            fb = self.planner.plan_fallback_return(
                self.maze, self.current_tile, (0, 0), self.current_dir
            )
            if fb.found:
                ret = fb
                avail = True

        if ret.found:
            hops = max(0, len(ret.tiles) - 1)
            est_real = ret.estimated_time_s * 1.40 + hops * 0.35
            est_game = max(est_real, ret.estimated_game_time_s * 1.35 + hops * 0.35)
            if self.max_explore_sim_s is not None and self.max_explore_sim_s <= 90.0:
                base = min(self.max_explore_sim_s * 0.25, 14.0)
            else:
                base = min(RETURN_TO_START_RESERVE_BASE_S + 4.0, 10.0 + hops * 0.45 + 3.0)
            return base + est_real, base + est_game, avail

        manhattan = abs(self.current_tile[0]) + abs(self.current_tile[1])
        est = manhattan * RETURN_TO_START_PER_STEP_S
        if self.max_explore_sim_s is not None and self.max_explore_sim_s <= 90.0:
            base = min(self.max_explore_sim_s * 0.25, 14.0)
        else:
            base = RETURN_TO_START_RESERVE_BASE_S
        return base + est, base + est, False

    def _return_reserve_s(self) -> float:
        """Reserve conservative real time to traverse known shortest path safely back to start."""
        real_res, _, _ = self._estimate_return_reserves()
        return real_res

    def _should_return_to_start(self) -> bool:
        game_left, real_left = self._remaining_time_budgets()
        real_res, game_res, avail = self._estimate_return_reserves()
        self._last_return_available = avail
        if real_left <= real_res:
            return True
        if game_left is not None and game_left <= game_res:
            return True
        return False

    def _flush_edge_events(self) -> None:
        for ev in self.maze.consume_edge_events():
            if "traversed" in ev or "Reopened" in ev:
                self.logger.warn(f"MapEdge | {ev}")
            else:
                self.logger.debug(f"MapEdge | {ev}")

    def _log_status(self, force: bool = False) -> None:
        self._flush_edge_events()
        now = self.hal.get_time()
        if not force and (now - self._last_telemetry_t) < self.telemetry_interval_s:
            return
        self._last_telemetry_t = now
        self._refresh_game_info_if_due()
        obs = self._last_obs
        f_s = f"{obs.front.distance_m:.3f}m" if (obs and obs.front.distance_m is not None) else "N/A"
        l_s = f"{obs.left.distance_m:.3f}m" if (obs and obs.left.distance_m is not None) else "N/A"
        r_s = f"{obs.right.distance_m:.3f}m" if (obs and obs.right.distance_m is not None) else "N/A"
        info = self.comms.latest_game_info
        t_left = f"{info.remaining_game_time_s}s" if info else f"~{self._remaining_time_budget_s():.0f}s"
        frontiers = self.maze.get_frontiers()
        pose = self.localizer.current_pose()
        sel = self.target_dir.short_name if self.target_dir is not None else "-"
        t_read = self.terrain.last_reading
        t_name = t_read.terrain.value if t_read is not None else "unknown"
        _, _, ret_avail = self._estimate_return_reserves()
        self._last_return_available = ret_avail
        self.logger.info(
            f"Nav | state={self.state.value} | tile={self.current_tile} pos=({pose.x:.3f},{pose.z:.3f}) "
            f"hdg={self.current_dir.short_name}({pose.yaw_deg:.1f}deg) terrain={t_name} | "
            f"CLR(F={f_s},L={l_s},R={r_s}) | next={sel} ({self._decision_reason}) | "
            f"visited={self.maze.visited_count()} frontiers={len(frontiers)} "
            f"walls={self.maze.confirmed_wall_count()} traversed_edges={len(self.maze.traversed_edges)} "
            f"traps={len(self.maze.confirmed_traps)} return_ok={ret_avail} | "
            f"backtracks={self._backtrack_count} recoveries={self.watchdog.total_recoveries} "
            f"LoP={self.comms.lop_count} | t_rem={t_left}"
        )

    def _snap_to_nearest_cardinal(self) -> bool:
        pose = self.localizer.update()
        target_d = nearest_cardinal_direction(pose.yaw_rad)
        diff = abs(wrap_angle_rad(target_d.yaw_rad - pose.yaw_rad))
        # Stay strictly tighter than MAP_HEADING_ALIGN_TOL_DEG so map_to_world_cardinals() never returns {}
        snap_thresh_rad = math.radians(max(2.0, MAP_HEADING_ALIGN_TOL_DEG - 2.0))
        if diff > snap_thresh_rad:
            res = self.motion.turn_to_yaw(target_d.yaw_rad)
            if not res.success and res.reason == "sim_ended":
                return False
            self.hal.step()
        self.current_dir = nearest_cardinal_direction(self.localizer.update().yaw_rad)
        return True

    def _record_current_surroundings(self, obs: ObstacleObservation) -> None:
        pose = self.localizer.update()
        mapped = self.observer.map_to_world_cardinals(obs, pose.yaw_rad)
        if not mapped:
            if not self._snap_to_nearest_cardinal():
                return
            obs = self.observer.observe()
            self._last_obs = obs
            pose = self.localizer.update()
            mapped = self.observer.map_to_world_cardinals(obs, pose.yaw_rad)

        for d_idx, reading in mapped.items():
            d = CardinalDirection(d_idx)
            # Weight current-front observations higher since IR ps0/ps7 & LiDAR front cone are widest/cleanest
            confirm_front = d == self.current_dir and obs.source == "lidar"
            self.maze.record_edge_observation(self.current_tile, d, reading, force_confirm=confirm_front)
        if obs.source == "lidar":
            scan_l = self.sensors.read_lidar()
            if scan_l is not None:
                self.maze.record_lidar_scan(pose.x, pose.z, pose.yaw_rad, scan_l)

    def _select_adjacent_unvisited(self) -> Optional[CardinalDirection]:
        """Choose best immediately reachable unvisited non-trap neighbor deterministically."""
        best_dir: Optional[CardinalDirection] = None
        best_score: float = 1e9

        # Deterministic cardinal order: prefer straight ahead, then right/left 90, then back
        for d in CardinalDirection:
            if not self.maze.is_edge_traversable(self.current_tile, d):
                continue
            nb = self.maze.neighbor_tile(self.current_tile, d)
            nb_node = self.maze.get_or_create_tile(nb)
            if nb_node.visited or nb_node.is_trap:
                continue

            turns = min(abs(int(self.current_dir) - int(d)) % 4, 4 - (abs(int(self.current_dir) - int(d)) % 4))
            score = 0.0 if turns == 0 else (0.35 if turns == 1 else 0.80)
            if nb_node.is_swamp:
                score += 4.0
            edge = self.maze.get_edge(self.current_tile, d)
            if edge.open_votes < WALL_CONFIRM_OBSERVATIONS:
                score += 0.15
            # Deterministic directional rank favors N -> E -> S -> W on exact ties
            tie_rank = (0, 3, 2, 1)[int(d)] * 1e-4
            total = score + tie_rank
            if total < best_score:
                best_score = total
                best_dir = d
        return best_dir

    def _handle_initialize(self) -> None:
        if not self.hal.step():
            self._finish_reason = "sim_ended"
            self._transition(NavigationState.FINISHED, "sim_ended")
            return
        self.comms.poll_packets()
        self.comms.wait_for_game_info(timeout_s=0.5)
        self._start_sim_t = self.hal.get_time()

        if self.custom_config_path:
            audit, missing = audit_hal_against_custom_config(self.hal, self.custom_config_path)
            self.logger.info(
                f"Custom config check: valid={audit.valid} ({audit.total_cost}/{audit.budget} pts), "
                f"active_profile={self.hal.capabilities.profile}, missing={missing if missing else 'none'}"
            )
        self._transition(NavigationState.CALIBRATE, "hardware_ready")

    def _calibrate_initial_world_heading_via_gps(self) -> None:
        """Calibrate world NUE heading on IMU-less robots (e.g. default_epuck) via short 5 cm probe."""
        if self.hal.imu is not None or self.hal.gps is None:
            return
        obs = self.observer.observe()
        # Ensure ~5.5 cm safe forward space inside current tile / opening before probing
        if obs.front.is_blocked:
            if obs.right.is_open:
                self.motion.turn_right_deg(90.0)
            elif obs.left.is_open:
                self.motion.turn_left_deg(90.0)
            elif obs.back.is_open:
                self.motion.turn_by_angle(math.pi)
            else:
                self.logger.warn("GPS heading probe skipped: all directions blocked at start tile.")
                return
            self.hal.step()

        g0 = self.sensors.read_gps()
        o0 = self.sensors.read_orientation()
        if g0 is None or o0 is None:
            return
        res = self.motion.move_distance(
            0.055,
            speed_rad_s=3.8,
            hold_heading=True,
            stop_on_obstacle=True,
            stop_on_trap=True,
        )
        self.hal.step()
        g1 = self.sensors.read_gps()
        o1 = self.sensors.read_orientation()
        if g1 is not None and o1 is not None:
            dx = g1.x - g0.x
            dz = g1.z - g0.z
            moved = math.hypot(dx, dz)
            if moved >= 0.025:
                measured_yaw = wrap_angle_rad(math.atan2(-dx, -dz))
                calibrated_yaw = wrap_angle_rad(measured_yaw + wrap_angle_rad(o1.yaw - o0.yaw))
                self.localizer.set_world_yaw(calibrated_yaw, sync_start_yaw=True)
                self.logger.info(
                    f"GPS heading calibrated ({moved:.3f}m probe): world_yaw={math.degrees(calibrated_yaw):.1f}deg"
                )
        # Return smoothly back to start position
        if abs(res.traveled_m) >= 0.010:
            self.motion.move_distance(
                -abs(res.traveled_m),
                speed_rad_s=3.8,
                hold_heading=True,
                stop_on_obstacle=True,
                stop_on_trap=False,
            )
        # Snap cleanly onto exact cardinal orientation if slightly tilted
        pose_now = self.localizer.update()
        card_now = nearest_cardinal_direction(pose_now.yaw_rad)
        if abs(wrap_angle_rad(card_now.yaw_rad - pose_now.yaw_rad)) > math.radians(3.0):
            self.motion.turn_to_yaw(card_now.yaw_rad)

    def _handle_calibrate(self) -> None:
        for _ in range(4):
            if not self.hal.step():
                self._finish_reason = "sim_ended"
                self._transition(NavigationState.FINISHED, "sim_ended")
                return
        self._calibrate_initial_world_heading_via_gps()
        pose = self.localizer.update()
        self.maze.set_origin(pose.start_x, pose.start_z)
        self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
        self.current_dir = nearest_cardinal_direction(pose.yaw_rad)
        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
        self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)
        self.watchdog.reset_stall_window()
        self.logger.info(
            f"Calibrated start pose=({pose.start_x:.3f}, {pose.start_y:.3f}, {pose.start_z:.3f}), "
            f"yaw={pose.yaw_deg:.1f}deg [{pose.heading_source}], origin_tile={self.current_tile}"
        )
        self._transition(NavigationState.OBSERVE, "calibrated")

    def _handle_observe(self) -> None:
        if self.watchdog.poll_and_handle_official_lop(align_if_blocked=False):
            self._transition(NavigationState.RECOVER, "official_lop")
            return

        pose = self.localizer.resync_from_gps()
        self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
        self.current_dir = nearest_cardinal_direction(pose.yaw_rad)

        if (self._returning_to_start or (self._active_route is not None and self._route_cursor < len(self._active_route.directions))) and (
            self.maze.get_or_create_tile(self.current_tile).visited
        ):
            obs = self.observer.observe()
        else:
            obs = self.observer.observe_settled(settle_steps=1, sample_steps=1)
        self._last_obs = obs
        self._record_current_surroundings(obs)

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
        self.maze.update_tile_terrain(self.current_tile, t_read.terrain, confirmed=cp_ok)

        self._log_status(force=False)

        if self._returning_to_start:
            self._transition(NavigationState.RETURN_TO_START, "returning_start")
            return

        # Scan promising obs=1 candidates before backtracking/leaving the corridor
        self._run_bounded_reacquisition_if_promising()

        if self._active_route is not None and self._route_cursor < len(self._active_route.directions):
            self._transition(NavigationState.BACKTRACK, "continue_backtrack")
            return

        self._transition(NavigationState.SELECT_DIRECTION, "observed")

    def _reconcile_current_frontier_tile(self) -> bool:
        """Observe, center if safely needed, and validate arrival before marking `current_tile` visited."""
        pose = self.localizer.resync_from_gps()
        cx, cz = self.maze.tile_to_world(self.current_tile)
        err = math.hypot(pose.x - cx, pose.z - cz)
        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_read.is_hazard or self.current_tile in self.maze.confirmed_traps:
            return False

        if self.hal.gps is not None and 0.048 < err <= 0.095:
            self._recenter_on_tile(self.current_tile)
            pose = self.localizer.resync_from_gps()
            err = math.hypot(pose.x - cx, pose.z - cz)

        if self.hal.gps is None or err <= max(TILE_ARRIVAL_TOLERANCE_M, 0.048):
            cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
            self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)
            obs = self.observer.observe_settled(settle_steps=1, sample_steps=1)
            self._last_obs = obs
            self._record_current_surroundings(obs)
            return True
        return False

    def _handle_select_direction(self) -> None:
        if not self.maze.get_or_create_tile(self.current_tile).visited:
            self._reconcile_current_frontier_tile()

        if self._should_return_to_start():
            self._active_route = None
            if self.current_tile == (0, 0):
                self._finish_reason = "time_limit_at_start"
                self._transition(NavigationState.FINISHED, self._finish_reason)
            else:
                self._returning_to_start = True
                self._decision_reason = "time_budget_return"
                self._log_status(force=True)
                self._transition(NavigationState.RETURN_TO_START, "time_budget")
            return

        # Active reacquisition + rescue opportunity prioritization within safe return reserve
        if self.rescue_coordinator is not None and not self._returning_to_start:
            self._run_bounded_reacquisition_if_promising()

            if self.rescue_coordinator.has_pending_target(
                self.current_tile,
                self.current_dir,
                self._remaining_time_budget_s(),
                self._return_reserve_s(),
            ):
                self._decision_reason = "rescue_confirmed_target"
                self._transition(NavigationState.RESCUE_TARGET, self._decision_reason)
                return

        adj_dir = self._select_adjacent_unvisited()
        if adj_dir is not None:
            self._already_at_goal_retries = 0
            self.target_dir = adj_dir
            self.target_tile = self.maze.neighbor_tile(self.current_tile, adj_dir)
            self._decision_reason = f"dfs_adjacent_{adj_dir.short_name}"
            self._transition(NavigationState.ALIGN, self._decision_reason)
            return

        # Junction exhausted or dead end: plan shortest safe path to nearest open frontier
        route = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir)
        while (
            route.found
            and (route.reason == "already_at_goal" or not route.directions)
            and self._already_at_goal_retries < 3
        ):
            self._already_at_goal_retries += 1
            self.logger.warn(
                f"Frontier planner returned {route.reason} at {self.current_tile}; "
                f"reconciling tile & recomputing frontiers ({self._already_at_goal_retries}/3)."
            )
            self._reconcile_current_frontier_tile()
            adj_dir = self._select_adjacent_unvisited()
            if adj_dir is not None:
                self._already_at_goal_retries = 0
                self.target_dir = adj_dir
                self.target_tile = self.maze.neighbor_tile(self.current_tile, adj_dir)
                self._decision_reason = f"reconcile_adjacent_{adj_dir.short_name}"
                self._transition(NavigationState.ALIGN, self._decision_reason)
                return
            rem_frontiers = [f for f in self.maze.get_frontiers() if f != self.current_tile]
            if not rem_frontiers:
                route = PlannedRoute(False, [], [], 0.0, 0.0, "no_frontiers")
                break
            route = self.planner.find_best_frontier(
                self.maze, self.current_tile, self.current_dir, frontiers=rem_frontiers
            )

        if route.found and route.directions:
            self._already_at_goal_retries = 0
            self._active_route = route
            self._route_cursor = 0
            self._backtrack_count += 1
            self._decision_reason = f"frontier_backtrack->{route.tiles[-1]}"
            self._log_status(force=True)
            self._transition(NavigationState.BACKTRACK, self._decision_reason)
            return

        # Reconcile previously traversed edges before giving up if frontiers remain & time allows
        remaining_frontiers = self.maze.get_frontiers()
        if (
            remaining_frontiers
            and not self._should_return_to_start()
            and self._reconcile_attempts < EDGE_RECONCILE_MAX_ATTEMPTS
        ):
            self._reconcile_attempts += 1
            reopened = self.maze.reconcile_traversed_edges(excluded_edges=self._return_edge_blacklist)
            self.logger.warn(
                f"Frontier route failed (reason={route.reason}, remaining_frontiers={len(remaining_frontiers)}); "
                f"reconciled traversed edges={reopened if reopened else 'none'}."
            )
            if reopened:
                route = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir)
                if route.found and route.directions:
                    self._active_route = route
                    self._route_cursor = 0
                    self._backtrack_count += 1
                    self._decision_reason = f"frontier_reconcile->{route.tiles[-1]}"
                    self._log_status(force=True)
                    self._transition(NavigationState.BACKTRACK, self._decision_reason)
                    return

        if remaining_frontiers:
            self.logger.warn(
                f"Ending exploration with {len(remaining_frontiers)} unreachable frontier(s) (route_reason={route.reason})."
            )

        # Final rescue & endgame optimization sweep before committing to RETURN_TO_START
        if self.rescue_coordinator is not None and not self._should_return_to_start():
            if self.rescue_coordinator.has_pending_target(
                self.current_tile,
                self.current_dir,
                self._remaining_time_budget_s(),
                self._return_reserve_s(),
            ):
                self._decision_reason = "rescue_before_return"
                self._transition(NavigationState.RESCUE_TARGET, self._decision_reason)
                return

            margin_s = self._remaining_time_budget_s() - self._return_reserve_s()
            if (not self._endgame_done) and margin_s >= 8.0 and (not remaining_frontiers):
                self._decision_reason = "endgame_optimization"
                self._transition(NavigationState.ENDGAME_OPTIMIZATION, self._decision_reason)
                return

        # No reachable frontiers left anywhere in discovered graph
        self._decision_reason = "exploration_complete"
        if self.current_tile == (0, 0):
            self._finish_reason = "maze_explored"
            self._transition(NavigationState.FINISHED, self._finish_reason)
        else:
            self._returning_to_start = True
            self._transition(NavigationState.RETURN_TO_START, "maze_explored_return")

    def _handle_backtrack(self) -> None:
        if self._should_return_to_start():
            self._active_route = None
            self._returning_to_start = True
            self._decision_reason = "time_budget_return"
            self._transition(NavigationState.RETURN_TO_START, "time_budget")
            return

        route = self._active_route
        if route is None or self._route_cursor >= len(route.directions):
            self._active_route = None
            self._transition(NavigationState.SELECT_DIRECTION, "backtrack_done")
            return

        next_dir = route.directions[self._route_cursor]
        next_tile = self.maze.neighbor_tile(self.current_tile, next_dir)
        if not self.maze.is_edge_traversable(self.current_tile, next_dir):
            self._active_route = None
            self._transition(NavigationState.SELECT_DIRECTION, "route_invalidated")
            return

        self.target_dir = next_dir
        self.target_tile = next_tile
        self._decision_reason = f"backtrack->{route.tiles[-1]}"
        self._transition(NavigationState.ALIGN, "backtrack_step")

    def _recenter_on_tile(self, tile: Tuple[int, int]) -> None:
        """Safely nudge robot back toward `tile` center using GPS feedback."""
        pose = self.localizer.resync_from_gps()
        cx, cz = self.maze.tile_to_world(tile)
        dx = cx - pose.x
        dz = cz - pose.z
        dist = math.hypot(dx, dz)
        if dist <= 0.008 or dist > 0.095:
            return
        home_yaw = wrap_angle_rad(math.atan2(-dx, -dz))
        yaw_err = wrap_angle_rad(home_yaw - pose.yaw_rad)
        self.logger.debug(f"Recentering on tile {tile}: offset={dist:.3f}m")
        if abs(yaw_err) <= math.radians(32.0):
            self.motion.move_distance(
                min(dist, 0.065),
                speed_rad_s=3.0,
                hold_heading=True,
                hold_yaw_rad=home_yaw,
                stop_on_obstacle=True,
                stop_on_trap=False,
                validate_gps_progress=False,
            )
        elif abs(yaw_err) >= math.radians(148.0):
            self.motion.move_distance(
                -min(dist, 0.065),
                speed_rad_s=3.0,
                hold_heading=True,
                hold_yaw_rad=wrap_angle_rad(home_yaw + math.pi),
                stop_on_obstacle=True,
                stop_on_trap=False,
                validate_gps_progress=False,
            )
        else:
            self.motion.turn_to_yaw(home_yaw)
            self.motion.move_distance(
                min(dist, 0.065),
                speed_rad_s=3.0,
                hold_heading=True,
                hold_yaw_rad=home_yaw,
                stop_on_obstacle=True,
                stop_on_trap=False,
                validate_gps_progress=False,
            )
        self.localizer.resync_from_gps()

    def _handle_return_to_start(self) -> None:
        if self.current_tile == (0, 0):
            dist = self.localizer.distance_from_start()
            if dist > TILE_ARRIVAL_TOLERANCE_M:
                pose = self.localizer.resync_from_gps()
                heading_home = self.localizer.heading_to(pose.start_x, pose.start_z)
                self.motion.turn_to_yaw(heading_home)
                self.motion.move_distance(
                    min(dist, 0.080),
                    speed_rad_s=3.5,
                    stop_on_obstacle=True,
                    stop_on_trap=True,
                    hold_yaw_rad=heading_home,
                    validate_gps_progress=False,
                )
            self._finish_reason = "returned_to_start"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        # Respect hard controller runtime ceiling if return takes too long
        if self.max_explore_sim_s is not None and (self.hal.get_time() - self._start_sim_t) >= (self.max_explore_sim_s + 8.0):
            self._finish_reason = "time_limit_reached"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        info = self.comms.latest_game_info
        if info is not None and info.remaining_game_time_s <= 3:
            self._finish_reason = "match_time_low_stop"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        # Opportunistic nearby rescue during return-to-start ONLY when generous margin remains
        if self.rescue_coordinator is not None:
            margin_s = self._remaining_time_budget_s() - self._return_reserve_s()
            if margin_s >= 14.0 and self.rescue_coordinator.has_pending_target(
                self.current_tile,
                self.current_dir,
                self._remaining_time_budget_s(),
                self._return_reserve_s(),
                max_hops=2,
            ):
                self._decision_reason = "opportunistic_return_rescue"
                self._transition(NavigationState.RESCUE_TARGET, self._decision_reason)
                return

        # Tier 1: Primary planner over confirmed OPEN non-trap edges
        route = self.planner.plan_path(
            self.maze,
            self.current_tile,
            (0, 0),
            start_dir=self.current_dir,
            allow_goal_unvisited=False,
        )

        # Tier 2: Reconcile any previously traversed edges temporarily invalidated during recovery
        if (not route.found or not route.directions) and self._reconcile_attempts < EDGE_RECONCILE_MAX_ATTEMPTS:
            self._reconcile_attempts += 1
            reopened = self.maze.reconcile_traversed_edges(excluded_edges=self._return_edge_blacklist)
            self.logger.warn(
                f"Return planner failed from {self.current_tile} (reason={route.reason}); "
                f"map reconciliation attempt {self._reconcile_attempts}/{EDGE_RECONCILE_MAX_ATTEMPTS} "
                f"reopened={reopened if reopened else 'none'}."
            )
            if reopened:
                route = self.planner.plan_path(
                    self.maze,
                    self.current_tile,
                    (0, 0),
                    start_dir=self.current_dir,
                    allow_goal_unvisited=False,
                )

        # Tier 3: Bounded fallback return allowing uncertain or blocked traversed edges (never confirmed WALL/TRAP)
        if not route.found or not route.directions:
            fb_route = self.planner.plan_fallback_return(
                self.maze,
                self.current_tile,
                (0, 0),
                start_dir=self.current_dir,
                allow_traversed_blocked=True,
                allow_uncertain_between_visited=True,
            )
            if fb_route.found and fb_route.directions:
                self.logger.warn(
                    f"Using bounded fallback return route ({fb_route.reason}, {len(fb_route.directions)} hops) "
                    f"from {self.current_tile}."
                )
                first_dir = fb_route.directions[0]
                first_nb = self.maze.neighbor_tile(self.current_tile, first_dir)
                ek = make_edge_key(self.current_tile, first_nb)
                if ek not in self._return_edge_blacklist:
                    self.maze.mark_edge_reopened_for_revalidation(
                        self.current_tile, first_nb, reason=fb_route.reason
                    )
                    route = fb_route

        if not route.found or not route.directions:
            blocked_trav = sorted(
                ek for ek in self.maze.traversed_edges
                if (self.maze.edges.get(ek) is not None and self.maze.edges[ek].is_blocked)
            )
            self.logger.error(
                f"Return-to-start unreachable from {self.current_tile} (primary_reason={route.reason}, "
                f"visited={self.maze.visited_count()}, traversed_edges={len(self.maze.traversed_edges)}, "
                f"blocked_traversed={blocked_trav}, reconcile_attempts={self._reconcile_attempts}, "
                f"frontiers={len(self.maze.get_frontiers())})."
            )
            self._finish_reason = "start_unreachable"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        self._active_route = route
        self._route_cursor = 0
        self.target_dir = route.directions[0]
        self.target_tile = self.maze.neighbor_tile(self.current_tile, self.target_dir)
        self._decision_reason = f"return_to_start({len(route.directions)}hops,{route.reason})"
        self._transition(NavigationState.ALIGN, "return_step")

    def _handle_align(self) -> None:
        if self.target_dir is None or self.target_tile is None:
            self._transition(NavigationState.OBSERVE, "missing_target")
            return

        target_yaw = self.target_dir.yaw_rad
        pose = self.localizer.update()
        did_turn = abs(wrap_angle_rad(target_yaw - pose.yaw_rad)) > math.radians(5.5)
        if did_turn:
            turn_res = self.motion.turn_to_yaw(target_yaw)
            if self.watchdog.poll_and_handle_official_lop(align_if_blocked=False):
                self._transition(NavigationState.RECOVER, "lop_during_align")
                return
            if not turn_res.success:
                if turn_res.reason == "sim_ended":
                    self._finish_reason = "sim_ended"
                    self._transition(NavigationState.FINISHED, "sim_ended")
                    return
                actual_pose = self.localizer.update()
                self.current_dir = nearest_cardinal_direction(actual_pose.yaw_rad)
                self.logger.warn(
                    f"Align turn incomplete toward {self.target_dir.short_name} "
                    f"(reason={turn_res.reason}, target={math.degrees(target_yaw):.1f}deg, "
                    f"actual={actual_pose.yaw_deg:.1f}deg); keeping dir={self.current_dir.short_name}."
                )
                self._transition(NavigationState.RECOVER, f"align_{turn_res.reason}")
                return

        self.current_dir = self.target_dir
        # Only dwell for chassis/sensor settling when an actual turn occurred
        obs = self.observer.observe_settled() if did_turn else self.observer.observe()
        self._last_obs = obs
        self.maze.record_edge_observation(self.current_tile, self.current_dir, obs.front, force_confirm=True)
        if did_turn and obs.source == "lidar":
            scan_a = self.sensors.read_lidar()
            if scan_a is not None:
                pose_a = self.localizer.update()
                self.maze.record_lidar_scan(pose_a.x, pose_a.z, pose_a.yaw_rad, scan_a)

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_read.is_hazard:
            self._trap_events += 1
            self._transition(NavigationState.HANDLE_TRAP, "trap_after_align")
            return

        # Revalidate suspicious front block on traversed/return edges OR when laterally offset after slip/recovery
        cur_cx, cur_cz = self.maze.tile_to_world(self.current_tile)
        off_center = self.hal.gps is not None and math.hypot(pose.x - cur_cx, pose.z - cur_cz) > 0.012
        if obs.front.is_blocked and (
            self.maze.was_edge_traversed(self.current_tile, self.target_tile)
            or self._returning_to_start
            or off_center
        ):
            self.logger.warn(
                f"Suspicious post-turn front block ({obs.front.distance_m}) toward {self.target_tile} "
                f"(off_center={off_center}); recentering & revalidating."
            )
            self._recenter_on_tile(self.current_tile)
            self.motion.turn_to_yaw(target_yaw)
            obs = self.observer.observe_settled()
            self._last_obs = obs

        if obs.front.is_blocked:
            self._obstacle_events += 1
            self._transition(NavigationState.HANDLE_OBSTACLE, "blocked_after_align")
            return

        self._transition(NavigationState.MOVE_FORWARD, "aligned_clear")

    def _compute_bounded_speed_and_mode(self, proj_dist: float) -> Tuple[float, bool]:
        """Select terrain-and-geometry-bounded wheel speed and incremental stepping mode."""
        t_cur = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        obs = self._last_obs or self.observer.observe()
        constricted = self.observer.is_constricted_corridor(obs)
        ek = make_edge_key(self.current_tile, self.target_tile) if self.target_tile is not None else None
        fails = self._edge_failures.get(ek, 0) if ek is not None else 0

        raw_v = min(t_cur.recommended_speed_rad_s, self.hal.params.max_wheel_speed_rad_s)
        if t_cur.terrain == TerrainType.SWAMP:
            # Keep full steering authority headroom inside max_wheel_speed while capping tight turns
            if constricted or fails > 0:
                raw_v = min(raw_v, 3.4)
            else:
                raw_v = min(raw_v, 4.8)
        elif t_cur.terrain in (
            TerrainType.CHECKPOINT,
            TerrainType.PASSAGE_BLUE,
            TerrainType.PASSAGE_YELLOW,
            TerrainType.PASSAGE_GREEN,
            TerrainType.PASSAGE_PURPLE,
            TerrainType.PASSAGE_ORANGE,
            TerrainType.PASSAGE_RED,
        ):
            raw_v = min(raw_v, 3.8 if constricted or fails > 0 else 4.5)
        elif constricted or fails > 0:
            raw_v = min(raw_v, 3.6)
        elif t_cur.terrain == TerrainType.NORMAL:
            # High-speed safe corridor traversal scaled by LiDAR/IR stopping clearance
            diag_open = (obs.front_left_diag_m is None or obs.front_left_diag_m >= 0.058) and (
                obs.front_right_diag_m is None or obs.front_right_diag_m >= 0.058
            )
            diag_ok = (obs.front_left_diag_m is None or obs.front_left_diag_m >= 0.052) and (
                obs.front_right_diag_m is None or obs.front_right_diag_m >= 0.052
            )
            front_d = obs.front.distance_m
            if diag_open and (front_d is None or front_d >= 0.240):
                raw_v = min(6.0, self.hal.params.max_wheel_speed_rad_s)
            elif diag_ok and (front_d is None or front_d >= 0.145):
                raw_v = min(5.5, self.hal.params.max_wheel_speed_rad_s)

        incremental = (proj_dist > 0.080) and (
            fails > 0 or constricted or t_cur.terrain == TerrainType.SWAMP
        )
        return raw_v, incremental

    def _handle_move_forward(self) -> None:
        if self.target_dir is None or self.target_tile is None:
            self._transition(NavigationState.OBSERVE, "missing_target")
            return

        pose = self.localizer.resync_from_gps()
        tx, tz = self.maze.tile_to_world(self.target_tile)
        cardinal_yaw = self.target_dir.yaw_rad
        # Aim gently back onto tile centerline if laterally offset after turns or recovery
        direct_yaw = wrap_angle_rad(math.atan2(-(tx - pose.x), -(tz - pose.z)))
        yaw_correction = max(-math.radians(22.0), min(math.radians(22.0), wrap_angle_rad(direct_yaw - cardinal_yaw)))
        target_yaw = wrap_angle_rad(cardinal_yaw + yaw_correction)
        # Project vector to target center along cardinal direction axis
        fx = -math.sin(cardinal_yaw)
        fz = -math.cos(cardinal_yaw)
        proj_dist = (tx - pose.x) * fx + (tz - pose.z) * fz
        move_dist = max(0.030, min(0.165, math.hypot(tx - pose.x, tz - pose.z) if proj_dist > 0.0 else 0.030))

        t_cur = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_cur.recommended_speed_rad_s <= 0.0:
            self._trap_events += 1
            self._transition(NavigationState.HANDLE_TRAP, "trap_on_move_start")
            return
        cruise_v, use_incremental = self._compute_bounded_speed_and_mode(proj_dist)

        lop_flag = {"triggered": False}
        stall_flag = {"triggered": False}

        def _on_move_step() -> bool:
            if self.watchdog.poll_and_handle_official_lop(align_if_blocked=False):
                lop_flag["triggered"] = True
                return False
            st = self.watchdog.check_progress()
            if st.stuck:
                stall_flag["triggered"] = True
                self.logger.warn(
                    f"Nav stall trigger during move -> {st.stall_type} "
                    f"(disp={st.progress_m:.3f}m, dyaw={math.degrees(st.yaw_progress_rad):.1f}deg)"
                )
                return False
            return True

        def _centering_trim() -> float:
            return self.observer.observe().corridor_centering_bias_rad

        self.watchdog.reset_stall_window()
        if use_incremental:
            half_step = max(0.048, min(0.065, move_dist * 0.5))
            self.logger.debug(
                f"Incremental move toward {self.target_tile}: leg1={half_step:.3f}m at {cruise_v:.2f}rad/s "
                f"(terrain={t_cur.terrain.value})"
            )
            res1 = self.motion.move_distance(
                half_step,
                speed_rad_s=cruise_v,
                hold_heading=True,
                stop_on_obstacle=True,
                stop_on_trap=True,
                adapt_speed_to_terrain=True,
                step_callback=_on_move_step,
                heading_trim_fn=_centering_trim,
                hold_yaw_rad=target_yaw,
                validate_gps_progress=True,
            )
            if not res1.success:
                res = res1
            else:
                pose_mid = self.localizer.resync_from_gps()
                rem_dx = tx - pose_mid.x
                rem_dz = tz - pose_mid.z
                rem_dist = math.hypot(rem_dx, rem_dz)
                if rem_dist <= TILE_ARRIVAL_TOLERANCE_M:
                    res = res1
                else:
                    mid_direct = wrap_angle_rad(math.atan2(-rem_dx, -rem_dz))
                    mid_trim = max(-math.radians(22.0), min(math.radians(22.0), wrap_angle_rad(mid_direct - cardinal_yaw)))
                    mid_yaw = wrap_angle_rad(cardinal_yaw + mid_trim)
                    if abs(wrap_angle_rad(mid_yaw - pose_mid.yaw_rad)) > math.radians(5.0):
                        self.motion.turn_to_yaw(mid_yaw)
                    res = self.motion.move_distance(
                        max(0.030, min(0.110, rem_dist)),
                        speed_rad_s=cruise_v,
                        hold_heading=True,
                        stop_on_obstacle=True,
                        stop_on_trap=True,
                        adapt_speed_to_terrain=True,
                        step_callback=_on_move_step,
                        heading_trim_fn=_centering_trim,
                        hold_yaw_rad=mid_yaw,
                        target_xz=(tx, tz),
                        target_tolerance_m=0.046,
                        validate_gps_progress=True,
                    )
        else:
            res = self.motion.move_distance(
                move_dist,
                speed_rad_s=cruise_v,
                hold_heading=True,
                stop_on_obstacle=True,
                stop_on_trap=True,
                adapt_speed_to_terrain=True,
                step_callback=_on_move_step,
                heading_trim_fn=_centering_trim,
                hold_yaw_rad=target_yaw,
                target_xz=(tx, tz),
                target_tolerance_m=0.046,
                validate_gps_progress=True,
            )
        self._last_move_result = res

        if res.reason == "sim_ended":
            self._finish_reason = "sim_ended"
            self._transition(NavigationState.FINISHED, "sim_ended")
            return

        if res.reason == "trap_detected":
            self._trap_events += 1
            self._transition(NavigationState.HANDLE_TRAP, "trap_mid_move")
            return

        if lop_flag["triggered"]:
            self._transition(NavigationState.RECOVER, "official_lop_mid_move")
            return

        if stall_flag["triggered"]:
            self._transition(NavigationState.RECOVER, "watchdog_stall")
            return

        # Re-anchor localization to settled GPS so wheel slip cannot fake entry into target_tile!
        end_pose = self.localizer.resync_from_gps()
        err_to_target = math.hypot(end_pose.x - tx, end_pose.z - tz)
        closest_tile = self.maze.world_to_tile(end_pose.x, end_pose.z)

        if res.reason in ("suspected_slip", "insufficient_progress"):
            self.logger.warn(
                f"Validated move failure toward {self.target_tile}: reason={res.reason}, "
                f"enc={res.traveled_m:.4f}m, gps={res.gps_delta_m or 0.0:.4f}m, "
                f"dir_prog={res.directional_progress_m or 0.0:.4f}m, err={err_to_target:.3f}m, "
                f"terrain={t_cur.terrain.value}"
            )
            self.current_tile = closest_tile
            self._transition(NavigationState.RECOVER, res.reason)
            return

        if err_to_target <= TILE_ARRIVAL_TOLERANCE_M or (closest_tile == self.target_tile and err_to_target <= 0.048):
            self._transition(NavigationState.UPDATE_MAP, "arrived_at_tile")
            return

        if res.reason.startswith("obstacle_front"):
            self._obstacle_events += 1
            self._transition(NavigationState.HANDLE_OBSTACLE, res.reason)
            return

        # Incomplete move / target_not_reached: do NOT mark target visited
        self.logger.warn(
            f"Incomplete move toward {self.target_tile}: reason={res.reason}, err={err_to_target:.3f}m, "
            f"enc={res.traveled_m:.4f}m, gps={res.gps_delta_m or 0.0:.4f}m, closest={closest_tile}"
        )
        self.current_tile = closest_tile
        self._transition(NavigationState.RECOVER, res.reason or "incomplete_step")

    def _handle_update_map(self) -> None:
        if self.target_tile is not None:
            prev_tile = self.current_tile
            self.maze.mark_traversal_success(prev_tile, self.target_tile)
            self._edge_failures.pop(make_edge_key(prev_tile, self.target_tile), None)
            self.current_tile = self.target_tile
            self._consecutive_recoveries_no_tile = 0
            self._already_at_goal_retries = 0
            self.watchdog.reset_loop_guard()
            if self._active_route is not None and self._route_cursor < len(self._active_route.directions):
                self._route_cursor += 1
                if self._route_cursor >= len(self._active_route.directions):
                    self._active_route = None

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
        self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)

        if self._returning_to_start and self.current_tile == (0, 0):
            self._log_status(force=True)
            self._finish_reason = "returned_to_start"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        self._transition(NavigationState.OBSERVE, "map_updated")

    def _handle_obstacle(self) -> None:
        obs = self.observer.observe_settled(settle_steps=2, sample_steps=2)
        self._last_obs = obs
        pose = self.localizer.resync_from_gps()
        if obs.source.startswith("ir"):
            ir_snap = self.sensors.format_ir_snapshot(self.sensors.read_distance_sensors())
            self.logger.info(
                f"HandleObstacle diagnostics | target={self.target_tile} | front={obs.front.distance_m} "
                f"(status={obs.front.status}) | {ir_snap}"
            )

        if self.target_tile is not None and self.target_dir is not None:
            closest_tile = self.maze.world_to_tile(pose.x, pose.z)
            tx, tz = self.maze.tile_to_world(self.target_tile)
            err_target = math.hypot(pose.x - tx, pose.z - tz)
            # Do not confuse a far wall inside target_tile with an obstacle blocking entry into target_tile!
            if closest_tile == self.target_tile and err_target <= 0.048:
                self.logger.info(
                    f"Stopped inside target {self.target_tile} (err={err_target:.3f}m); treating far reading as interior/far wall."
                )
                self._transition(NavigationState.UPDATE_MAP, "arrived_before_far_wall")
                return

            front_d = obs.front.distance_m
            cx, cz = self.maze.tile_to_world(self.current_tile)
            fx = -math.sin(self.target_dir.yaw_rad)
            fz = -math.cos(self.target_dir.yaw_rad)
            overshoot = (pose.x - cx) * fx + (pose.z - cz) * fz
            hit_proj = overshoot + (front_d if front_d is not None else 0.0)

            # A hit deeper inside target_tile (> 0.095 m from current center) or on a traversed edge is obstacle, not border wall
            deeper_inside_target = front_d is not None and hit_proj > (TILE_SIZE_M - 0.025)
            traversed = self.maze.was_edge_traversed(self.current_tile, self.target_tile)
            is_boundary_wall = (
                front_d is not None
                and front_d <= 0.095
                and not deeper_inside_target
                and not traversed
            )
            self.maze.mark_edge_blocked(
                self.current_tile, self.target_tile, permanent_wall=is_boundary_wall
            )
            if not is_boundary_wall and front_d is not None:
                hx = pose.x + fx * front_d
                hz = pose.z + fz * front_d
                ht = self.maze.world_to_tile(hx, hz)
                hcx, hcz = self.maze.tile_to_world(ht)
                near_wall_line = (
                    min(abs(hx - hcx), abs(abs(hx - hcx) - 0.060)) <= 0.012
                    or min(abs(hz - hcz), abs(abs(hz - hcz) - 0.060)) <= 0.012
                )
                if not near_wall_line:
                    self.maze.mark_subtile_obstacle(hx, hz)

            if self._returning_to_start and traversed:
                ek = make_edge_key(self.current_tile, self.target_tile)
                fails = self._edge_failures.get(ek, 0) + 1
                self._edge_failures[ek] = fails
                if fails >= 2:
                    self._return_edge_blacklist.add(ek)

            # Safely back/recenter to current tile center so next turn has clean wall clearance
            if overshoot > 0.020:
                self.motion.move_distance(
                    -min(overshoot, 0.075),
                    speed_rad_s=3.2,
                    stop_on_obstacle=True,
                    stop_on_trap=False,
                    hold_yaw_rad=self.target_dir.yaw_rad,
                    validate_gps_progress=False,
                )

        self._active_route = None
        self.current_tile = self.maze.world_to_tile(self.localizer.resync_from_gps().x, self.localizer.resync_from_gps().z)
        self.watchdog.reset_stall_window()
        self._log_status(force=True)
        self._transition(NavigationState.OBSERVE, "obstacle_handled")

    def _handle_trap(self) -> None:
        pose = self.localizer.resync_from_gps()
        if self.target_tile is not None:
            self.maze.mark_trap(self.target_tile, from_tile=self.current_tile)
        else:
            ahead_tile = self.maze.neighbor_tile(self.current_tile, self.current_dir)
            self.maze.mark_trap(ahead_tile, from_tile=self.current_tile)

        cx, cz = self.maze.tile_to_world(self.current_tile)
        fx = -math.sin(self.current_dir.yaw_rad)
        fz = -math.cos(self.current_dir.yaw_rad)
        fwd_offset = max(0.035, min(0.080, (pose.x - cx) * fx + (pose.z - cz) * fz + 0.030))
        self.watchdog.recover_from_trap(back_up_m=fwd_offset)

        post = self.localizer.resync_from_gps()
        self.current_tile = self.maze.world_to_tile(post.x, post.z)
        self.current_dir = nearest_cardinal_direction(post.yaw_rad)
        self._active_route = None
        self._log_status(force=True)
        self._transition(NavigationState.OBSERVE, "trap_recovered")

    def _handle_recover(self) -> None:
        self._active_route = None
        lop_happened = self.comms.lop_count > self._last_lop_seen
        if lop_happened:
            self._last_lop_seen = self.comms.lop_count
            pose = self.localizer.resync_from_gps()
            self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
            self.current_dir = nearest_cardinal_direction(pose.yaw_rad)
            self._consecutive_recoveries_no_tile = 0
            self._return_edge_blacklist.clear()
            obs = self.observer.observe_settled()
            if obs.front.is_blocked:
                if obs.right.is_open:
                    self.motion.turn_right_deg(90.0)
                elif obs.left.is_open:
                    self.motion.turn_left_deg(90.0)
                elif obs.back.is_open:
                    self.motion.turn_by_angle(math.pi)
            post = self.localizer.update()
            self.current_dir = nearest_cardinal_direction(post.yaw_rad)
            self.watchdog.reset_stall_window()
            self._transition(NavigationState.OBSERVE, "post_lop_resynced")
            return

        # Step 1: Determine actual settled position & safely anchor onto visited safe tile
        pose = self.localizer.resync_from_gps()
        gps_tile = self.maze.world_to_tile(pose.x, pose.z)
        if self.maze.get_or_create_tile(gps_tile).visited:
            safe_anchor_tile = gps_tile
        else:
            safe_anchor_tile = self.current_tile

        fails = 0
        if self.target_tile is not None:
            ek = make_edge_key(self.current_tile, self.target_tile)
            fails = self._edge_failures.get(ek, 0) + 1
            self._edge_failures[ek] = fails
            was_traversed = self.maze.was_edge_traversed(ek[0], ek[1])
            if fails >= 2:
                self.maze.mark_edge_blocked(self.current_tile, self.target_tile, permanent_wall=False)
                self.logger.warn(
                    f"Edge {ek} failed {fails} times (traversed={was_traversed}); "
                    "marked OBSTACLE to replan around difficulty."
                )
                if self._returning_to_start:
                    self._return_edge_blacklist.add(ek)

        self._consecutive_recoveries_no_tile += 1
        allow_recovery = self.watchdog.record_external_recovery(
            label=f"tile={safe_anchor_tile},fails={fails}"
        )

        # Step 2: Recenter cleanly onto safe anchor tile & settle sensors before replanning
        self.current_tile = safe_anchor_tile
        if allow_recovery:
            self._recenter_on_tile(safe_anchor_tile)
            post_rec = self.localizer.resync_from_gps()
            self.current_tile = self.maze.world_to_tile(post_rec.x, post_rec.z)
            self.current_dir = nearest_cardinal_direction(post_rec.yaw_rad)
            # Only perform stuck wiggle turn if STILL not blocked vs trying an alternate direction cleanly
            obs_after = self.observer.observe_settled()
            self._last_obs = obs_after
            self._record_current_surroundings(obs_after)
            if fails >= 2 and obs_after.front.is_blocked:
                if obs_after.right.is_open:
                    self.motion.turn_right_deg(90.0)
                elif obs_after.left.is_open:
                    self.motion.turn_left_deg(90.0)
                elif obs_after.back.is_open:
                    self.motion.turn_by_angle(math.pi)
                self.current_dir = nearest_cardinal_direction(self.localizer.update().yaw_rad)

        self._log_status(force=True)

        # Step 3: Bounded loop guard - only force return/stop when genuinely stuck or all frontiers unreachable
        if self.watchdog.loop_prevented or self._consecutive_recoveries_no_tile >= 5:
            alt_frontier = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir)
            if (
                not self._returning_to_start
                and alt_frontier.found
                and self._consecutive_recoveries_no_tile < 5
                and not self._should_return_to_start()
            ):
                self.logger.warn(
                    f"Watchdog recovery window tight near {self.current_tile}; "
                    f"replanning cleanly toward alternate frontier {alt_frontier.tiles[-1]}."
                )
                self.watchdog.reset_loop_guard()
                self._transition(NavigationState.OBSERVE, "replan_alternate_frontier")
                return

            self.logger.warn(
                f"Watchdog loop guard active (recoveries_without_tile={self._consecutive_recoveries_no_tile}); "
                "transitioning safely."
            )
            if self.current_tile != (0, 0) and not self._returning_to_start:
                self._returning_to_start = True
                self._transition(NavigationState.RETURN_TO_START, "loop_guard_return")
            else:
                self._finish_reason = "loop_prevented_safe_stop"
                self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        self.watchdog.reset_stall_window()
        self._transition(NavigationState.OBSERVE, "recovered")

    def _sync_tile_after_rescue(self, pre_tile: Tuple[int, int], fallback_tile: Tuple[int, int], fallback_dir: CardinalDirection) -> None:
        pose = self.localizer.resync_from_gps()
        if self.hal.gps is not None:
            self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
            self.current_dir = nearest_cardinal_direction(pose.yaw_rad)
        else:
            self.current_tile = fallback_tile
            self.current_dir = fallback_dir

        if self.current_tile != pre_tile:
            cx, cz = self.maze.tile_to_world(self.current_tile)
            err = math.hypot(pose.x - cx, pose.z - cz) if self.hal.gps is not None else 0.0
            t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
            if (err <= max(TILE_ARRIVAL_TOLERANCE_M, 0.048)) and not t_read.is_hazard and (
                self.current_tile not in self.maze.confirmed_traps
            ):
                if abs(self.current_tile[0] - pre_tile[0]) + abs(self.current_tile[1] - pre_tile[1]) == 1:
                    self.maze.mark_traversal_success(pre_tile, self.current_tile)
                cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
                self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)
            self._consecutive_recoveries_no_tile = 0

        self.target_tile = None
        self.target_dir = None
        self._active_route = None
        self._route_cursor = 0
        self._already_at_goal_retries = 0
        self.watchdog.reset_stall_window()
        scan_r = self.sensors.read_lidar()
        if scan_r is not None:
            self.maze.record_lidar_scan(pose.x, pose.z, pose.yaw_rad, scan_r)

    def _build_current_summary(
        self,
        pose: Any,
        score_before_finish: Optional[float] = None,
        score_after_finish: Optional[float] = None,
        map_score_before: Optional[float] = None,
        map_score_after: Optional[float] = None,
        exit_score_before: Optional[float] = None,
        exit_score_after: Optional[float] = None,
    ) -> ExplorationSummary:
        elapsed = max(0.0, self.hal.get_time() - self._start_sim_t)
        real_elapsed = max(0.0, time.perf_counter() - self._start_wall_t)
        ascii_map = self.maze.render_ascii(robot_tile=self.current_tile, robot_dir=self.current_dir)
        frontiers = self.maze.get_frontiers()
        reg_entries = self.rescue_coordinator.registry.entries() if self.rescue_coordinator else []
        official_matrix = self.maze.to_official_answer_matrix(target_entries=reg_entries)
        _, map_shape = self.comms.pack_map_matrix(official_matrix)
        map_preview = MazeMap.format_official_matrix_preview(official_matrix)
        cycles = len(self.rescue_coordinator.cycle_history) if self.rescue_coordinator else 0
        elig_or_rep = (
            sum(1 for c in self.rescue_coordinator.cycle_history if c.reported_or_dry_run)
            if self.rescue_coordinator
            else 0
        )
        live_rep_sent = self.rescue_coordinator.reporter.transmitted_count if self.rescue_coordinator else 0
        return ExplorationSummary(
            finish_reason=self._finish_reason,
            profile=self.hal.capabilities.profile,
            visited_tiles=self.maze.visited_count(),
            frontier_count=len(frontiers),
            confirmed_walls=self.maze.confirmed_wall_count(),
            confirmed_traps=len(self.maze.confirmed_traps),
            checkpoints_found=len(self.maze.checkpoints),
            swamps_seen=len(self.maze.swamps),
            room_connections_found=len(self.maze.room_connections),
            backtrack_count=self._backtrack_count,
            recovery_count=self.watchdog.total_recoveries,
            obstacle_events=self._obstacle_events,
            trap_events=self._trap_events,
            lop_count=self.comms.lop_count,
            state_transitions=self._state_transitions,
            elapsed_sim_s=elapsed,
            returned_to_start=(self.current_tile == (0, 0)),
            final_tile=self.current_tile,
            final_distance_from_start_m=pose.distance_from_start_m,
            ascii_map=ascii_map,
            map_matrix_shape=map_shape,
            rescue_cycles=cycles,
            rescue_eligible_or_reported=elig_or_rep,
            live_reports_sent=live_rep_sent,
            live_map_submitted=self._live_map_submitted,
            live_exit_sent=self._live_exit_sent,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            real_elapsed_s=real_elapsed,
            map_matrix_preview=map_preview,
            official_map_matrix=tuple(tuple(str(c) for c in row) for row in official_matrix),
            endgame_cycles=self._endgame_cycles_attempted,
            map_score_before=map_score_before if self._live_map_submitted else None,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before if self._live_exit_sent else None,
            exit_score_after=exit_score_after,
        )

    def _emit_diagnostic_snapshot(
        self,
        stage: str,
        pose: Optional[Any] = None,
        score_before_finish: Optional[float] = None,
        score_after_finish: Optional[float] = None,
        map_score_before: Optional[float] = None,
        map_score_after: Optional[float] = None,
        exit_score_before: Optional[float] = None,
        exit_score_after: Optional[float] = None,
    ) -> Optional[ExplorationSummary]:
        if self.diagnostic_callback is None:
            return None
        cur_pose = pose if pose is not None else self.localizer.current_pose()
        snap = self._build_current_summary(
            cur_pose,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            map_score_before=map_score_before,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before,
            exit_score_after=exit_score_after,
        )
        try:
            self.diagnostic_callback(stage, snap)
        except Exception as exc:
            self.logger.warn(f"Diagnostic snapshot warning ({stage}): {exc}")
        return snap

    def _handle_rescue_target(self) -> None:
        if self.rescue_coordinator is None:
            self._transition(NavigationState.SELECT_DIRECTION, "no_rescue_coordinator")
            return
        pre_tile = self.current_tile
        res = self.rescue_coordinator.execute_rescue_cycle(
            current_tile=self.current_tile,
            current_dir=self.current_dir,
            remaining_budget_s=self._remaining_time_budget_s(),
            return_reserve_s=self._return_reserve_s(),
        )
        self._sync_tile_after_rescue(pre_tile, res.final_tile, res.final_dir)
        self.logger.info(
            f"RescueSync | outcome={res.outcome} ({res.reason}) | tile={pre_tile}->{self.current_tile} | "
            f"visited={self.maze.visited_count()} | frontiers={len(self.maze.get_frontiers())}"
        )
        self._emit_diagnostic_snapshot("rescue_cycle")
        self._transition(NavigationState.OBSERVE, f"rescue_{res.outcome}")

    def _handle_endgame_optimization(self) -> None:
        """Reconsider deferred targets & promising unconfirmed victims from new viewpoints before return."""
        if self.rescue_coordinator is None or self._should_return_to_start() or self._endgame_cycles_attempted >= 8:
            self._endgame_done = True
            if self.current_tile == (0, 0):
                self._finish_reason = "maze_explored"
                self._transition(NavigationState.FINISHED, self._finish_reason)
            else:
                self._returning_to_start = True
                self._transition(NavigationState.RETURN_TO_START, "endgame_budget_return")
            return

        margin_s = self._remaining_time_budget_s() - self._return_reserve_s()
        if margin_s < 8.0:
            self._endgame_done = True
            self._returning_to_start = self.current_tile != (0, 0)
            target_state = NavigationState.FINISHED if self.current_tile == (0, 0) else NavigationState.RETURN_TO_START
            if target_state == NavigationState.FINISHED:
                self._finish_reason = "maze_explored"
            self._transition(target_state, "endgame_margin_low")
            return

        # 1. Reconsider deferred/pending confirmed targets (e.g. near-threshold fine positioning)
        if self.rescue_coordinator.has_pending_target(
            self.current_tile,
            self.current_dir,
            self._remaining_time_budget_s(),
            self._return_reserve_s(),
            endgame_mode=True,
        ):
            self._endgame_cycles_attempted += 1
            pre_tile = self.current_tile
            res = self.rescue_coordinator.execute_rescue_cycle(
                current_tile=self.current_tile,
                current_dir=self.current_dir,
                remaining_budget_s=self._remaining_time_budget_s(),
                return_reserve_s=self._return_reserve_s(),
                endgame_mode=True,
            )
            self._sync_tile_after_rescue(pre_tile, res.final_tile, res.final_dir)
            self.logger.info(
                f"EndgameRescue | target={res.target_id} outcome={res.outcome} ({res.reason}) | "
                f"tile={pre_tile}->{self.current_tile} | margin={self._remaining_time_budget_s() - self._return_reserve_s():.1f}s"
            )
            self._emit_diagnostic_snapshot("endgame_rescue_cycle")
            self._transition(NavigationState.ENDGAME_OPTIMIZATION, f"endgame_rescue_{res.outcome}")
            return

        # 2. Revisit promising obs=1 unconfirmed victims & endgame tiebreaker ambiguous victims from new viewpoints
        max_endgame_scans = 5 if margin_s >= 22.0 else 3
        if self._endgame_reacquire_scans < max_endgame_scans and margin_s >= 10.0:
            now_s = float(self.hal.get_time())
            unconf = self.rescue_coordinator.registry.get_promising_unconfirmed_targets(
                now_s,
                current_tile=self.current_tile,
                allow_revisit_new_viewpoint=True,
                include_ambiguous_victims=(margin_s >= 18.0),
            )
            for cand in unconf:
                tx, tz = self.maze.world_to_tile(cand.world_x_m, cand.world_z_m)
                view_tiles: List[Tuple[int, int]] = [
                    (tx + dx, tz + dz)
                    for dx in (-1, 0, 1)
                    for dz in (-1, 0, 1)
                    if (dx != 0 or dz != 0) or (tx, tz) != self.current_tile
                ]
                chosen_route: Optional[PlannedRoute] = None
                for vt in view_tiles:
                    if vt in cand.reacquire_positions or vt in self.maze.confirmed_traps:
                        continue
                    vnode = self.maze.tiles.get(vt)
                    if vnode is None or not vnode.visited or vnode.is_trap:
                        continue
                    wx, wz = self.maze.tile_to_world(vt)
                    d_v = math.hypot(wx - cand.world_x_m, wz - cand.world_z_m)
                    if d_v > 0.28:
                        continue
                    if vt == self.current_tile:
                        chosen_route = PlannedRoute(True, [vt], [], 0.0, 0.0, "endgame_here")
                        break
                    r = self.planner.plan_path(self.maze, self.current_tile, vt, start_dir=self.current_dir, allow_goal_unvisited=False)
                    if r.found and (r.estimated_time_s + 5.0) <= margin_s:
                        chosen_route = r
                        break
                if chosen_route is None:
                    continue

                self._endgame_reacquire_scans += 1
                self._endgame_cycles_attempted += 1
                moved_ok = True
                for step_dir in chosen_route.directions:
                    if not self.maze.is_edge_traversable(self.current_tile, step_dir):
                        moved_ok = False
                        break
                    self.motion.turn_to_yaw(step_dir.yaw_rad)
                    obs_pre = self.observer.observe_settled()
                    if obs_pre.front.is_blocked:
                        self.maze.mark_edge_blocked(self.current_tile, self.maze.neighbor_tile(self.current_tile, step_dir), False)
                        moved_ok = False
                        break
                    prev_t = self.current_tile
                    nxt_t = self.maze.neighbor_tile(prev_t, step_dir)
                    nx_w, nz_w = self.maze.tile_to_world(nxt_t)
                    p_pre = self.localizer.resync_from_gps()
                    step_m = max(0.03, min(0.15, math.hypot(nx_w - p_pre.x, nz_w - p_pre.z)))
                    mv = self.motion.move_distance(
                        step_m,
                        speed_rad_s=3.8,
                        hold_heading=True,
                        hold_yaw_rad=step_dir.yaw_rad,
                        stop_on_obstacle=True,
                        stop_on_trap=True,
                        adapt_speed_to_terrain=True,
                        validate_gps_progress=True,
                    )
                    p_post = self.localizer.resync_from_gps()
                    if mv.reason == "trap_detected":
                        self.maze.mark_trap(nxt_t, from_tile=prev_t)
                        self.motion.move_distance(-0.045, speed_rad_s=2.8, stop_on_obstacle=True, stop_on_trap=False)
                        moved_ok = False
                        break
                    self._sync_tile_after_rescue(prev_t, nxt_t, step_dir)
                    if not mv.success:
                        moved_ok = False
                        break

                if moved_ok and not self._should_return_to_start():
                    self.logger.info(
                        f"EndgameViewpoint | scanning {cand.target_id} ({cand.report_code}) from {self.current_tile} "
                        f"(prior={cand.reacquire_positions})"
                    )
                    pre_scan_t = self.current_tile
                    self.rescue_coordinator.execute_active_reacquisition_scan(cand, allow_one_hop_step=True)
                    self._sync_tile_after_rescue(pre_scan_t, self.current_tile, self.current_dir)
                self._transition(NavigationState.ENDGAME_OPTIMIZATION, "endgame_viewpoint_done")
                return

        # 3. Resume exploration only if a reachable frontier re-opened
        rem_f = self.maze.get_frontiers()
        if rem_f and not self._should_return_to_start():
            f_route = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir, frontiers=rem_f)
            if f_route.found and f_route.directions:
                self._active_route = f_route
                self._route_cursor = 0
                self._transition(NavigationState.BACKTRACK, f"endgame_frontier->{f_route.tiles[-1]}")
                return

        self._endgame_done = True
        self._decision_reason = "endgame_complete"
        if self.current_tile == (0, 0):
            self._finish_reason = "maze_explored"
            self._transition(NavigationState.FINISHED, self._finish_reason)
        else:
            self._returning_to_start = True
            self._transition(NavigationState.RETURN_TO_START, "endgame_complete_return")

    def run(self, max_transitions: int = EXPLORE_MAX_STATE_TRANSITIONS) -> ExplorationSummary:
        """Execute bounded autonomous maze exploration loop until FINISHED or simulation end."""
        handlers = {
            NavigationState.INITIALIZE: self._handle_initialize,
            NavigationState.CALIBRATE: self._handle_calibrate,
            NavigationState.OBSERVE: self._handle_observe,
            NavigationState.SELECT_DIRECTION: self._handle_select_direction,
            NavigationState.ALIGN: self._handle_align,
            NavigationState.MOVE_FORWARD: self._handle_move_forward,
            NavigationState.UPDATE_MAP: self._handle_update_map,
            NavigationState.HANDLE_OBSTACLE: self._handle_obstacle,
            NavigationState.HANDLE_TRAP: self._handle_trap,
            NavigationState.RECOVER: self._handle_recover,
            NavigationState.BACKTRACK: self._handle_backtrack,
            NavigationState.RETURN_TO_START: self._handle_return_to_start,
            NavigationState.RESCUE_TARGET: self._handle_rescue_target,
            NavigationState.ENDGAME_OPTIMIZATION: self._handle_endgame_optimization,
        }

        while self.state != NavigationState.FINISHED and self._state_transitions < max_transitions:
            handler = handlers.get(self.state)
            if handler is None:
                self._finish_reason = "invalid_state"
                self._transition(NavigationState.FINISHED, self._finish_reason)
                break
            handler()

        if self.state != NavigationState.FINISHED:
            self._finish_reason = "max_transitions_reached"
            self._transition(NavigationState.FINISHED, self._finish_reason)

        self.hal.stop_motors()
        for _ in range(2):
            if not self.hal.step():
                break
            self.comms.poll_packets()
        self._flush_edge_events()
        pose = self.localizer.resync_from_gps()

        # Verify robot is safely centered inside official start exit box before exit/map submit
        if self.current_tile == (0, 0) and pose.distance_from_start_m > 0.036 and self.hal.gps is not None:
            home_yaw = self.localizer.heading_to(pose.start_x, pose.start_z)
            self.motion.turn_to_yaw(home_yaw)
            self.motion.move_distance(
                min(pose.distance_from_start_m, 0.060),
                speed_rad_s=2.8,
                hold_heading=True,
                hold_yaw_rad=home_yaw,
                stop_on_obstacle=True,
                stop_on_trap=True,
                validate_gps_progress=False,
            )
            self.hal.stop_motors()
            for _ in range(2):
                if not self.hal.step():
                    break
                self.comms.poll_packets()
            pose = self.localizer.resync_from_gps()

        elapsed = max(0.0, self.hal.get_time() - self._start_sim_t)
        real_elapsed = max(0.0, time.perf_counter() - self._start_wall_t)
        ascii_map = self.maze.render_ascii(robot_tile=self.current_tile, robot_dir=self.current_dir)
        frontiers = self.maze.get_frontiers()

        reg_entries = self.rescue_coordinator.registry.entries() if self.rescue_coordinator else []
        official_matrix = self.maze.to_official_answer_matrix(target_entries=reg_entries)
        _, map_shape = self.comms.pack_map_matrix(official_matrix)
        map_preview = MazeMap.format_official_matrix_preview(official_matrix)

        score_before_finish: Optional[float] = (
            float(self.comms.latest_game_info.score) if self.comms.latest_game_info is not None else None
        )
        score_after_finish: Optional[float] = score_before_finish
        if self.submit_map_on_finish or self.send_exit_on_finish:
            for _ in range(2):
                self.hal.stop_motors()
                if not self.hal.step():
                    break
                self.comms.poll_packets()
            pre_finish_info, _ = self.comms.wait_for_fresh_game_info(timeout_s=0.35)
            if pre_finish_info is not None:
                score_before_finish = float(pre_finish_info.score)
                score_after_finish = score_before_finish

        # Phase 8.5 sequential completion: MainSupervisor processes 1 packet per tick.
        # Isolate map_data, 'M', 'G', and 'E' on distinct simulation ticks so map_data never races 'M'.
        map_score_before: Optional[float] = score_before_finish
        map_score_after: Optional[float] = None
        if self.submit_map_on_finish and (not self._live_map_submitted):
            if self.comms.submit_map(official_matrix, evaluate=False):
                for _ in range(4):
                    self.hal.stop_motors()
                    if not self.hal.step():
                        break
                    self.comms.poll_packets()
                if self.comms.evaluate_map():
                    self._live_map_submitted = True
                    self.logger.info(
                        f"MapSubmit | Official map transmitted ({map_shape[0]}x{map_shape[1]}) & 'M' evaluation requested."
                    )
                    for _ in range(5):
                        self.hal.stop_motors()
                        if not self.hal.step():
                            break
                        self.comms.poll_packets()
                    map_post_info, map_g_fresh = self.comms.wait_for_fresh_game_info(timeout_s=0.45)
                    if map_post_info is not None:
                        map_score_after = float(map_post_info.score)
                    self.logger.info(
                        f"MapSubmitResult | fresh_g={map_g_fresh} score_before={map_score_before} -> score_after={map_score_after}"
                    )
                    self._emit_diagnostic_snapshot(
                        "after_map_submit",
                        pose=pose,
                        score_before_finish=score_before_finish,
                        score_after_finish=map_score_after if map_score_after is not None else score_after_finish,
                        map_score_before=map_score_before,
                        map_score_after=map_score_after,
                    )

        exit_score_before: Optional[float] = map_score_after if map_score_after is not None else score_before_finish
        exit_score_after: Optional[float] = None
        in_exit_box = (self.current_tile == (0, 0)) and (
            pose.distance_from_start_m <= 0.045 or self.hal.gps is None
        )
        if (
            self.send_exit_on_finish
            and self.enable_live_scoring
            and (not self._live_exit_sent)
            and in_exit_box
        ):
            # Flush complete diagnostics to disk BEFORE sending 'E' since MainSupervisor calls
            # _robot_quit(False) -> remove_node() immediately on 'E' and can terminate controller.
            self._emit_diagnostic_snapshot(
                "pre_exit",
                pose=pose,
                score_before_finish=score_before_finish,
                score_after_finish=score_after_finish,
                map_score_before=map_score_before,
                map_score_after=map_score_after,
                exit_score_before=exit_score_before,
            )
            if self.comms.send_exit():
                self._live_exit_sent = True
                self.logger.info(
                    f"ExitBonus | Official 'E' exit packet transmitted at start tile (d_start={pose.distance_from_start_m:.3f}m)."
                )
                self._emit_diagnostic_snapshot(
                    "after_exit_send",
                    pose=pose,
                    score_before_finish=score_before_finish,
                    score_after_finish=score_after_finish,
                    map_score_before=map_score_before,
                    map_score_after=map_score_after,
                    exit_score_before=exit_score_before,
                )
                for _ in range(3):
                    self.hal.stop_motors()
                    if not self.hal.step():
                        break
                    self.comms.poll_packets()
                exit_post_info = self.comms.wait_for_game_info(timeout_s=0.35)
                if exit_post_info is not None:
                    exit_score_after = float(exit_post_info.score)
                self.logger.info(
                    f"ExitBonusResult | score_before={exit_score_before} -> score_after={exit_score_after}"
                )
        elif self.send_exit_on_finish and not in_exit_box:
            self.logger.warn(
                f"ExitBonus skipped | robot not inside start tile (tile={self.current_tile}, d_start={pose.distance_from_start_m:.3f}m)."
            )

        if exit_score_after is not None:
            score_after_finish = exit_score_after
        elif map_score_after is not None:
            score_after_finish = map_score_after
        elif self._live_map_submitted or self._live_exit_sent:
            post_finish_info = self.comms.wait_for_game_info(timeout_s=0.35)
            if post_finish_info is not None:
                score_after_finish = float(post_finish_info.score)

        summary = self._build_current_summary(
            pose,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            map_score_before=map_score_before,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before,
            exit_score_after=exit_score_after,
        )
        self._emit_diagnostic_snapshot(
            "final",
            pose=pose,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            map_score_before=map_score_before,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before,
            exit_score_after=exit_score_after,
        )
        ascii_map = summary.ascii_map
        map_shape = summary.map_matrix_shape
        cycles = summary.rescue_cycles
        elig_or_rep = summary.rescue_eligible_or_reported
        live_rep_sent = summary.live_reports_sent
        live_map_sent = summary.live_map_submitted
        live_exit_sent = summary.live_exit_sent

        self.logger.info(
            "=== Phase 4/6 Autonomous Exploration & Mapping Summary ===\n"
            f"  reason={summary.finish_reason} | profile={summary.profile} | elapsed={summary.elapsed_sim_s:.1f}s\n"
            f"  visited_tiles={summary.visited_tiles} | frontiers_remaining={summary.frontier_count} | "
            f"walls={summary.confirmed_walls} | traversed_edges={len(self.maze.traversed_edges)} | "
            f"reconciles={self._reconcile_attempts} | traps={summary.confirmed_traps}\n"
            f"  checkpoints={summary.checkpoints_found} | swamps={summary.swamps_seen} | "
            f"passages={summary.room_connections_found} | map_matrix={map_shape[0]}x{map_shape[1]}\n"
            f"  backtracks={summary.backtrack_count} | obstacle_events={summary.obstacle_events} | "
            f"trap_events={summary.trap_events} | recoveries={summary.recovery_count} | LoP_count={summary.lop_count}\n"
            f"  rescue_cycles={cycles} (eligible_or_reported={elig_or_rep}, live_reports_sent={live_rep_sent}, "
            f"map_submitted={live_map_sent}, exit_sent={live_exit_sent})\n"
            f"  final_tile={summary.final_tile} | returned_to_start={summary.returned_to_start} | "
            f"d_start={summary.final_distance_from_start_m:.3f}m | transitions={summary.state_transitions}"
        )
        if self.print_ascii_map:
            self.logger.info("Discovered Maze (ASCII):\n" + ascii_map)

        return summary


# ==========================================================================
# Module: rescue_bot/perception_eval.py
# ==========================================================================
try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore



def render_synthetic_victim_scene(
    code: str,
    symbol_style: str = "official",
    card_px: int = 16,
    angle_deg: float = 0.0,
    perspective_x_scale: float = 1.0,
    brightness_scale: float = 1.0,
    wall_bgr: Tuple[int, int, int] = (90, 95, 50),
    noise_std: float = 0.0,
    seed: int = 7,
) -> Any:
    """Render an independent 64x40 BGR maze camera scene containing one victim card or clutter."""
    rng = np.random.default_rng(seed)
    canvas = np.full((40, 64, 3), wall_bgr, dtype=np.uint8)
    # Render a neutral white floor band at bottom rows matching live Webots frames
    canvas[30:, :] = (185, 185, 185)

    # Create high-resolution 128x128 sign first, transform independently, then downsample cleanly to 64x40
    hi = np.full((128, 128), 245, dtype=np.uint8)
    if symbol_style == "latin" and code in ("H", "S", "U", "O", "X", "T"):
        font = cv2.FONT_HERSHEY_DUPLEX
        (tw, th), _ = cv2.getTextSize(code, font, 3.1, 10)
        org = ((128 - tw) // 2, (128 + th) // 2)
        cv2.putText(hi, code, org, font, 3.1, 12, 10, cv2.LINE_AA)
    elif symbol_style == "official":
        # Vector-drawn independent Phi ('H'), Psi ('S'), Omega ('U') silhouettes (not copied from classifier)
        if code == "H":
            cv2.circle(hi, (64, 64), 34, 10, 12)
            cv2.line(hi, (64, 18), (64, 110), 10, 12)
            cv2.line(hi, (46, 18), (82, 18), 10, 8)
            cv2.line(hi, (46, 110), (82, 110), 10, 8)
        elif code == "S":
            cv2.ellipse(hi, (64, 46), (34, 32), 0, 0, 180, 10, 12)
            cv2.line(hi, (30, 20), (30, 48), 10, 12)
            cv2.line(hi, (98, 20), (98, 48), 10, 12)
            cv2.line(hi, (64, 18), (64, 110), 10, 12)
            cv2.line(hi, (46, 110), (82, 110), 10, 8)
        elif code == "U":
            cv2.ellipse(hi, (64, 62), (34, 40), 0, 160, 380, 10, 12)
            cv2.line(hi, (22, 102), (48, 102), 10, 10)
            cv2.line(hi, (80, 102), (106, 102), 10, 10)
        elif code == "BLANK":
            pass
    elif symbol_style == "blank":
        pass

    if abs(angle_deg) > 1e-2:
        mat = cv2.getRotationMatrix2D((64.0, 64.0), angle_deg, 1.0)
        hi = cv2.warpAffine(hi, mat, (128, 128), borderValue=245)

    w_px = max(6, int(round(card_px * max(0.55, min(1.25, perspective_x_scale)))))
    h_px = max(6, int(card_px))
    small = cv2.resize(hi, (w_px, h_px), interpolation=cv2.INTER_AREA)
    patch_bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    x0 = max(1, (64 - w_px) // 2)
    y0 = max(1, (30 - h_px) // 2)
    canvas[y0 : y0 + h_px, x0 : x0 + w_px] = patch_bgr

    if abs(brightness_scale - 1.0) > 1e-3:
        canvas = np.clip(canvas.astype(np.float32) * brightness_scale, 0.0, 255.0).astype(np.uint8)
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return canvas


def render_synthetic_cognitive_scene(
    sequence: str,
    diameter_px: int = 22,
    perspective_x_scale: float = 1.0,
    tilt_deg: float = 0.0,
    brightness_scale: float = 1.0,
    wall_bgr: Tuple[int, int, int] = (94, 112, 55),
    noise_std: float = 0.0,
    clip_left_px: int = 0,
    seed: int = 11,
) -> Any:
    """Render an independent 64x40 BGR maze frame containing a 5-ring cognitive target."""
    color_map = {
        "K": (0, 0, 0),
        "R": (0, 0, 255),
        "Y": (0, 255, 255),
        "G": (0, 255, 0),
        "B": (255, 0, 0),
    }
    rng = np.random.default_rng(seed)
    canvas = np.full((40, 64, 3), wall_bgr, dtype=np.uint8)
    canvas[31:, :] = (188, 188, 188)

    hi_size = 200
    hi = np.full((hi_size, hi_size, 3), wall_bgr, dtype=np.uint8)
    mask_alpha = np.zeros((hi_size, hi_size), dtype=np.uint8)
    rad = hi_size // 2 - 4
    ring_w = rad // 5
    for idx in range(5):
        col = color_map.get(sequence[idx], (128, 128, 128))
        r_curr = max(2, rad - idx * ring_w)
        cv2.circle(hi, (hi_size // 2, hi_size // 2), r_curr, col, -1)
        if idx == 0:
            cv2.circle(mask_alpha, (hi_size // 2, hi_size // 2), r_curr, 255, -1)

    rx = max(6, int(round(diameter_px * max(0.50, min(1.2, perspective_x_scale)))))
    ry = max(6, int(diameter_px))
    small = cv2.resize(hi, (rx, ry), interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(mask_alpha, (rx, ry), interpolation=cv2.INTER_NEAREST)

    if abs(tilt_deg) > 1e-2:
        pad = max(rx, ry) + 8
        sq = np.full((pad, pad, 3), wall_bgr, dtype=np.uint8)
        sq_a = np.zeros((pad, pad), dtype=np.uint8)
        ox = (pad - rx) // 2
        oy = (pad - ry) // 2
        sq[oy : oy + ry, ox : ox + rx] = small
        sq_a[oy : oy + ry, ox : ox + rx] = small_a
        mat = cv2.getRotationMatrix2D((pad * 0.5, pad * 0.5), tilt_deg, 1.0)
        small = cv2.warpAffine(sq, mat, (pad, pad), borderValue=wall_bgr)
        small_a = cv2.warpAffine(sq_a, mat, (pad, pad), borderValue=0)

    sh, sw = small.shape[:2]
    x0 = (64 - sw) // 2 - clip_left_px
    y0 = max(1, (31 - sh) // 2)
    for py in range(sh):
        dy = y0 + py
        if dy < 0 or dy >= 40:
            continue
        for px in range(sw):
            dx = x0 + px
            if dx < 0 or dx >= 64:
                continue
            if small_a[py, px] > 0:
                canvas[dy, dx] = small[py, px]

    if abs(brightness_scale - 1.0) > 1e-3:
        canvas = np.clip(canvas.astype(np.float32) * brightness_scale, 0.0, 255.0).astype(np.uint8)
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return canvas


def _bgr_to_frame(
    bgr: Any,
    camera_name: str = "camera_centre",
    fov_rad: float = 1.0,
    yaw_offset_rad: float = 0.0,
    timestamp_s: float = 0.0,
) -> CapturedCameraFrame:
    h, w = bgr.shape[:2]
    return CapturedCameraFrame(
        camera_name=camera_name,
        width=w,
        height=h,
        timestamp_s=timestamp_s,
        fov_rad=fov_rad,
        yaw_offset_rad=yaw_offset_rad,
        bgra=None,
        bgr=bgr,
        valid=True,
        error=None,
    )


def run_phase5_perception_offline_test(logger: RobotLogger) -> Dict[str, Any]:
    """Run independent offline Phase 5B/5C/5D verification suite without Webots."""
    if np is None or cv2 is None:
        raise RuntimeError("NumPy and OpenCV are required for offline perception verification.")

    victim_rec = VictimRecognizer()
    cog_rec = CognitiveRecognizer()
    pipeline = UnifiedPerceptionPipeline(
        victim_recognizer=victim_rec,
        cognitive_recognizer=cog_rec,
        process_interval_s=0.0,
        temporal_confirm_count=2,
    )

    # --- 1. Victim synthetic benchmark (H, S, U + negatives/ambiguous) ---
    victim_classes = ("H", "S", "U", "NEG")
    v_cm: Dict[str, Dict[str, int]] = {gt: {p: 0 for p in victim_classes} for gt in victim_classes}
    v_rejected = 0
    latencies_ms: List[float] = []

    victim_cases: List[Tuple[str, Any]] = []
    for gt in ("H", "S", "U"):
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=15, angle_deg=0.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=13, angle_deg=180.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=14, angle_deg=7.0, perspective_x_scale=0.72, brightness_scale=0.68)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "latin", card_px=15, angle_deg=0.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "latin", card_px=12, angle_deg=-8.0, brightness_scale=1.12, noise_std=4.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=10, angle_deg=0.0)))
    # Independent negative clutter cases (should predict NEG, never H/S/U)
    victim_cases.append(("NEG", render_synthetic_victim_scene("O", "latin", card_px=15)))
    victim_cases.append(("NEG", render_synthetic_victim_scene("X", "latin", card_px=15)))
    victim_cases.append(("NEG", render_synthetic_victim_scene("BLANK", "official", card_px=15)))
    victim_cases.append(("NEG", np.full((40, 64, 3), (94, 112, 32), dtype=np.uint8)))  # Plain wall

    for idx, (gt, bgr) in enumerate(victim_cases):
        frame = _bgr_to_frame(bgr, timestamp_s=idx * 0.1)
        t0 = time.perf_counter()
        acc, rej = victim_rec.detect_frame(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        v_rejected += len(rej)
        pred = acc[0].report_code if acc else "NEG"
        v_cm[gt][pred] += 1

    v_total = len(victim_cases)
    v_correct = sum(v_cm[c][c] for c in victim_classes)
    v_fp = sum(v_cm["NEG"][c] for c in ("H", "S", "U"))
    v_fn = sum(v_cm[c]["NEG"] for c in ("H", "S", "U"))

    # --- 2. Cognitive target benchmark (F, P, C, O + invalid sums + clutter -> INV) ---
    cog_classes = ("F", "P", "C", "O", "INV")
    c_cm: Dict[str, Dict[str, int]] = {gt: {p: 0 for p in cog_classes} for gt in cog_classes}
    c_rejected = 0

    cog_cases: List[Tuple[str, Any]] = [
        ("F", render_synthetic_cognitive_scene("YYYYY", diameter_px=20)),
        ("F", render_synthetic_cognitive_scene("KRYGB", diameter_px=20, tilt_deg=12.0)),
        ("F", render_synthetic_cognitive_scene("KRGBY", diameter_px=18, perspective_x_scale=0.68)),
        ("F", render_synthetic_cognitive_scene("GRYYY", diameter_px=18, brightness_scale=0.62)),  # +1-1+0+0+0=0 -> F
        ("F", render_synthetic_cognitive_scene("YKRBG", diameter_px=16)),  # 0-2-1+2+1=0 -> F
        ("P", render_synthetic_cognitive_scene("BYYRY", diameter_px=20)),  # Repeated Y adjacent rings (+2+0+0-1+0=+1 -> P)
        ("P", render_synthetic_cognitive_scene("RGGYY", diameter_px=18)),  # -1+1+1+0+0=+1 -> P
        ("C", render_synthetic_cognitive_scene("GGYYY", diameter_px=20)),  # Adjacent G & Y (+2 -> C)
        ("C", render_synthetic_cognitive_scene("BGYRY", diameter_px=18, brightness_scale=0.70)),  # +2+1+0-1+0=+2 -> C
        ("C", render_synthetic_cognitive_scene("BYYYY", diameter_px=14, perspective_x_scale=0.75)),  # +2 -> C
        ("O", render_synthetic_cognitive_scene("GGGYY", diameter_px=20)),  # +3 -> O
        ("O", render_synthetic_cognitive_scene("BRRBG", diameter_px=19, noise_std=5.0)),  # +2-1-1+2+1=+3 -> O
        ("O", render_synthetic_cognitive_scene("BYGYY", diameter_px=13)),  # Low-res 13 px (+2+0+1+0+0=+3 -> O)
        ("INV", render_synthetic_cognitive_scene("KKRYY", diameter_px=20)),  # Sum = -5 (< 0 invalid)
        ("INV", render_synthetic_cognitive_scene("BBGGY", diameter_px=20)),  # Sum = +6 (> 3 invalid)
        ("INV", render_synthetic_cognitive_scene("YKRBG", diameter_px=18, clip_left_px=28)),  # Actually clipped off left border (x0=-5)
        ("INV", np.full((40, 64, 3), (111, 100, 160), dtype=np.uint8)),  # Sky/wall clutter
    ]

    for idx, (gt, bgr) in enumerate(cog_cases):
        frame = _bgr_to_frame(bgr, timestamp_s=idx * 0.1)
        t0 = time.perf_counter()
        acc, rej = cog_rec.detect_frame(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        c_rejected += len(rej)
        pred = acc[0].report_code if acc else "INV"
        c_cm[gt][pred] += 1

    c_total = len(cog_cases)
    c_correct = sum(c_cm[c][c] for c in cog_classes)
    c_fp = sum(c_cm["INV"][c] for c in ("F", "P", "C", "O"))
    c_fn = sum(c_cm[c]["INV"] for c in ("F", "P", "C", "O"))

    # --- 3. Localization, Registry Duplicate Suppression, & Dry-Run Reporting Verification ---
    localizer = TargetLocalizer(robot_profile="default_epuck")
    registry = TargetRegistry()
    reporter = RescueReportingManager(comms=None, registry=registry, dry_run=True, enable_live_emitter=False)

    # Ground truth fixture: victim 'H' centered at world (0.000, -0.080) -> 8.0 cm ahead of robot at (0,0,yaw=0)
    # Distance from camera_centre (0, -0.035) is 0.045 m. With runtime FOV=1.000 rad, fx = 32 / tan(0.5) = 58.57 px.
    # Physical 0.016 m -> apparent_h_px = 0.016 * 58.57 / 0.045 = 20.8 -> 21 px card cleanly inside 0.09 m limit.
    pose = PoseEstimate(
        x=0.0, y=0.0, z=0.0, yaw_rad=0.0,
        start_x=0.0, start_y=0.0, start_z=0.0, start_yaw_rad=0.0,
        distance_from_start_m=0.0, odometry_total_m=0.0,
        heading_source="inertial_unit", teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.0,
    )
    meta_center = CameraMetadata(
        name="camera_centre", width=64, height=40,
        fov_rad=1.000, fov_deg=math.degrees(1.000), near_m=0.0055,
        sampling_period_ms=32, yaw_offset_deg=0.0, yaw_offset_rad=0.0, expected_buffer_bytes=64 * 40 * 4,
    )
    test_bgr = render_synthetic_victim_scene("H", "official", card_px=21)
    res_p1 = pipeline.process_frames({"camera_centre": _bgr_to_frame(test_bgr, timestamp_s=1.0)}, timestamp_s=1.0)
    res_p2 = pipeline.process_frames({"camera_centre": _bgr_to_frame(test_bgr, timestamp_s=1.1)}, timestamp_s=1.1)

    loc_err_m = -1.0
    dry_run_packet_ok = False
    for det in res_p2.confirmed_detections:
        est = localizer.localize_detection(det, meta_center, pose, sensors=None)
        loc_err_m = math.hypot(est.world_x_m - 0.0, est.world_z_m - (-0.080))
        registry.update(det, est, pose.x, pose.z)
        # Associate second sighting from slight lateral step -> verify single deduplicated registry record
        registry.update(det, est, pose.x, pose.z)

    entries = registry.entries()
    if entries:
        # Unmet stationary (<1.0s) must deny; met stationary (>=1.0s) passes dry-run packet build
        d_unmet = reporter.process_submission(entries[0], pose.x, pose.z, stationary_s=0.5, sim_time_s=1.5)
        d_met = reporter.process_submission(entries[0], pose.x, pose.z, stationary_s=1.2, sim_time_s=2.2)
        dry_run_packet_ok = (
            (not d_unmet.eligible)
            and d_met.eligible
            and d_met.dry_run
            and (not d_met.transmitted)
            and d_met.packet_bytes is not None
            and len(d_met.packet_bytes) == 9
        )

    mean_lat = float(sum(latencies_ms) / max(1, len(latencies_ms)))
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    summary = {
        "victim_accuracy": v_correct / float(v_total),
        "victim_total": v_total,
        "victim_correct": v_correct,
        "victim_fp": v_fp,
        "victim_fn": v_fn,
        "victim_rejected": v_rejected,
        "victim_confusion_matrix": v_cm,
        "cognitive_accuracy": c_correct / float(c_total),
        "cognitive_total": c_total,
        "cognitive_correct": c_correct,
        "cognitive_fp": c_fp,
        "cognitive_fn": c_fn,
        "cognitive_rejected": c_rejected,
        "cognitive_confusion_matrix": c_cm,
        "localization_error_m": loc_err_m,
        "registry_unique_targets": len(entries),
        "dry_run_packet_verified": dry_run_packet_ok,
        "live_reports_sent": 0,
        "mean_frame_latency_ms": mean_lat,
        "p95_frame_latency_ms": p95_lat,
    }

    logger.info(
        "=== Phase 5 Offline Perception Verification Summary (Synthetic Fixtures) ===\n"
        f"  Victims (H/S/U+NEG): {v_correct}/{v_total} ({100.0 * summary['victim_accuracy']:.1f}%), "
        f"FP={v_fp}, FN={v_fn}, rejected_candidates={v_rejected}\n"
        f"  Victim Confusion Matrix: {v_cm}\n"
        f"  Cognitive (F/P/C/O+INV): {c_correct}/{c_total} ({100.0 * summary['cognitive_accuracy']:.1f}%), "
        f"FP={c_fp}, FN={c_fn}, rejected_candidates={c_rejected}\n"
        f"  Cognitive Confusion Matrix: {c_cm}\n"
        f"  Localization Fixture Error (FOV=1.000rad): {loc_err_m:.4f}m | Unique Registry Entries={len(entries)}\n"
        f"  Dry-Run 9B Packet Verified={dry_run_packet_ok} | Live Reports Sent=0\n"
        f"  Latency: mean={mean_lat:.3f}ms/frame, p95={p95_lat:.3f}ms/frame"
    )
    return summary


class PassiveLivePerceptionObserver:
    """Passively observes exploration steps without altering movement, stops, or emitter output."""

    def __init__(
        self,
        hal: Any,
        sensors: Any,
        localizer: RobotLocalizer,
        logger: RobotLogger,
        out_dir: str = PERCEPTION_TEST_DEFAULT_DIR,
        process_interval_s: float = PERCEPTION_DEFAULT_PROCESS_INTERVAL_S,
        maze_map: Optional[Any] = None,
        max_raw_saved: int = 30,
        max_annotated_saved: int = 30,
        max_rejected_saved: int = 20,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.logger = logger
        self.maze_map = maze_map
        self.out_path = Path(out_dir)
        self.camera_acq = CameraAcquisition(hal)
        self.pipeline = UnifiedPerceptionPipeline(process_interval_s=process_interval_s)
        self.target_localizer = TargetLocalizer(robot_profile=hal.capabilities.profile)
        self.registry = TargetRegistry()
        self.stationary = StationaryTracker()
        # Strict dry-run enforcement: never transmit live packets during verification runs
        self.reporter = RescueReportingManager(
            comms=None,
            registry=self.registry,
            dry_run=True,
            enable_live_emitter=False,
        )

        self.max_raw_saved = int(max_raw_saved)
        self.max_annotated_saved = int(max_annotated_saved)
        self.max_rejected_saved = int(max_rejected_saved)
        self._raw_saved = 0
        self._ann_saved = 0
        self._rej_saved = 0

        self.detection_rows: List[Dict[str, Any]] = []
        self.rejected_count: int = 0
        self.frames_processed: int = 0
        self.latencies_ms: List[float] = []
        self.unmet_stationary_count: int = 0

        for sub in ("raw", "annotated", "rejected"):
            (self.out_path / sub).mkdir(parents=True, exist_ok=True)

        self._log_camera_runtime_audit()

    def _log_camera_runtime_audit(self) -> None:
        for name, meta in self.camera_acq.all_metadata().items():
            discrepancy = abs(meta.fov_rad - CAMERA_DEFAULT_FOV_RAD) > 0.02
            note = (
                f" [runtime FOV={meta.fov_rad:.3f}rad overrides proto default {CAMERA_DEFAULT_FOV_RAD:.2f}rad]"
                if discrepancy
                else ""
            )
            self.logger.info(
                f"Perception camera '{name}': {meta.width}x{meta.height}, "
                f"fov={meta.fov_rad:.3f}rad ({meta.fov_deg:.1f}deg), near={meta.near_m:.4f}m, "
                f"sampling={meta.sampling_period_ms}ms, yaw={meta.yaw_offset_deg:+.1f}deg{note}"
            )

    def _annotate_and_save(
        self,
        frame: CapturedCameraFrame,
        dets: List[Any],
        rejs: List[Any],
    ) -> None:
        if cv2 is None or frame.bgr is None:
            return
        ts_ms = max(0, int(round(frame.timestamp_s * 1000.0)))
        cam_tag = frame.camera_name

        if dets and self._raw_saved < self.max_raw_saved:
            self._raw_saved += 1
            cv2.imwrite(
                str(self.out_path / "raw" / f"{cam_tag}_t{ts_ms:07d}ms_{self._raw_saved:03d}.png"),
                frame.bgr,
            )

        if dets and self._ann_saved < self.max_annotated_saved:
            self._ann_saved += 1
            vis = frame.bgr.copy()
            for d in dets:
                x, y, w, h = d.bbox_xywh
                col = (0, 255, 0) if d.temporal_confirmed else (0, 215, 255)
                cv2.rectangle(vis, (x, y), (x + w, y + h), col, 1)
                cv2.putText(
                    vis,
                    f"{d.report_code}:{d.confidence:.2f}",
                    (max(0, x), max(8, y - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.30,
                    col,
                    1,
                )
            cv2.imwrite(
                str(self.out_path / "annotated" / f"{cam_tag}_t{ts_ms:07d}ms_{self._ann_saved:03d}.png"),
                vis,
            )

        if rejs and self._rej_saved < self.max_rejected_saved:
            self._rej_saved += 1
            vis_r = frame.bgr.copy()
            for r in rejs:
                x, y, w, h = r.bbox_xywh
                cv2.rectangle(vis_r, (x, y), (x + w, y + h), (0, 0, 255), 1)
            cv2.imwrite(
                str(self.out_path / "rejected" / f"{cam_tag}_t{ts_ms:07d}ms_{self._rej_saved:03d}.png"),
                vis_r,
            )

    def on_step(self) -> None:
        """HAL post-step observer hook invoked during live exploration."""
        pose = self.localizer.current_pose()
        now = float(self.hal.get_time())
        l_vel = float(getattr(self.hal, "_last_left_vel", 0.0))
        r_vel = float(getattr(self.hal, "_last_right_vel", 0.0))
        stat_s = self.stationary.update(now, l_vel, r_vel, pose=pose)

        if not self.camera_acq.has_cameras:
            return
        frames = self.camera_acq.capture_all(timestamp_s=now, copy_data=False)
        if not frames:
            return

        res = self.pipeline.process_frames(frames, timestamp_s=now, robot_yaw_rad=pose.yaw_rad)
        if res.skipped_by_interval:
            return

        self.frames_processed += len(res.cameras_processed)
        self.latencies_ms.append(res.process_time_ms)
        self.rejected_count += len(res.rejected_candidates)

        self.registry.refresh_distances(pose.x, pose.z)

        per_cam_dets: Dict[str, List[Any]] = {}
        per_cam_rejs: Dict[str, List[Any]] = {}
        for rej in res.rejected_candidates:
            per_cam_rejs.setdefault(rej.camera_name, []).append(rej)

        for det in res.detections:
            per_cam_dets.setdefault(det.camera_name, []).append(det)
            meta = self.camera_acq.get_metadata(det.camera_name)
            if meta is None:
                continue
            est = self.target_localizer.localize_detection(
                det, meta, pose, sensors=self.sensors, maze_map=self.maze_map
            )
            entry = self.registry.update(det, est, pose.x, pose.z)

            dry_dec = self.reporter.process_submission(
                entry=entry,
                robot_x_m=pose.x,
                robot_z_m=pose.z,
                stationary_s=stat_s,
                sim_time_s=now,
            )
            if not dry_dec.eligible and "stationary_unmet" in dry_dec.reason:
                self.unmet_stationary_count += 1

            self.detection_rows.append(
                {
                    "timestamp_s": round(now, 3),
                    "target_id": entry.target_id,
                    "camera": det.camera_name,
                    "category": det.category,
                    "code": det.report_code,
                    "confirmed": det.temporal_confirmed,
                    "conf": round(det.confidence, 3),
                    "world_x_m": round(est.world_x_m, 4),
                    "world_z_m": round(est.world_z_m, 4),
                    "unc_m": round(est.position_uncertainty_m, 4),
                    "robot_dist_m": round(est.distance_to_robot_m, 4),
                    "dry_run_status": dry_dec.reason,
                }
            )
            if det.temporal_confirmed and entry.observation_count == 2:
                self.logger.info(
                    f"Perception CONFIRMED [{entry.target_id}] {det.category} '{entry.report_code}' "
                    f"cam={det.camera_name} pos=({entry.world_x_m:.3f},{entry.world_z_m:.3f}) "
                    f"unc={entry.position_uncertainty_m:.3f}m dry_run={dry_dec.reason}"
                )

        for cname, frame in frames.items():
            dets_c = per_cam_dets.get(cname, [])
            rejs_c = per_cam_rejs.get(cname, [])
            if dets_c or rejs_c:
                self._annotate_and_save(frame, dets_c, rejs_c)

    def finalize_and_write_reports(self, exploration_summary: Any) -> Dict[str, Any]:
        """Persist structured JSON and CSV detection summaries cleanly into `debug/perception_test`."""
        entries = self.registry.entries()
        mean_lat = float(sum(self.latencies_ms) / max(1, len(self.latencies_ms)))
        max_lat = float(max(self.latencies_ms)) if self.latencies_ms else 0.0

        summary_payload = {
            "mode": "phase5_live_perception_test",
            "live_reports_transmitted": 0,
            "exit_command_transmitted": False,
            "camera_metadata": {k: asdict(v) for k, v in self.camera_acq.all_metadata().items()},
            "frames_processed": self.frames_processed,
            "raw_detections_logged": len(self.detection_rows),
            "rejected_candidates": self.rejected_count,
            "unique_targets_registered": len(entries),
            "dry_run_eligible_count": self.reporter.dry_run_record_count,
            "stationary_unmet_events": self.unmet_stationary_count,
            "mean_cycle_latency_ms": round(mean_lat, 3),
            "max_cycle_latency_ms": round(max_lat, 3),
            "saved_images": {
                "raw": self._raw_saved,
                "annotated": self._ann_saved,
                "rejected": self._rej_saved,
            },
            "exploration": asdict(exploration_summary),
            "registry_targets": [
                {
                    "target_id": e.target_id,
                    "category": e.category,
                    "report_code": e.report_code,
                    "ring_sequence": e.ring_sequence,
                    "world_x_m": round(e.world_x_m, 4),
                    "world_z_m": round(e.world_z_m, 4),
                    "x_cm": e.x_cm,
                    "z_cm": e.z_cm,
                    "position_uncertainty_m": round(e.position_uncertainty_m, 4),
                    "recognition_confidence": round(e.recognition_confidence, 3),
                    "localization_confidence": round(e.localization_confidence, 3),
                    "observation_count": e.observation_count,
                    "cameras_seen": e.cameras_seen,
                    "status": e.status.value,
                    "last_rejection_reason": e.last_rejection_reason,
                }
                for e in entries
            ],
        }

        json_path = self.out_path / "perception_summary.json"
        json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        det_csv = self.out_path / "detections_summary.csv"
        if self.detection_rows:
            fieldnames = list(self.detection_rows[0].keys())
            with det_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.detection_rows)

        reg_csv = self.out_path / "registry_summary.csv"
        reg_rows = summary_payload["registry_targets"]
        if reg_rows:
            with reg_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        self.logger.info(
            "=== Phase 5 Live Perception Summary ===\n"
            f"  frames_processed={self.frames_processed} | detections={len(self.detection_rows)} | "
            f"rejected={self.rejected_count} | unique_targets={len(entries)}\n"
            f"  dry_run_eligible={self.reporter.dry_run_record_count} | "
            f"stationary_unmet_events={self.unmet_stationary_count} | live_reports_sent=0\n"
            f"  latency(mean/max)={mean_lat:.2f}ms / {max_lat:.2f}ms | out_dir={self.out_path}"
        )
        return summary_payload


# ==========================================================================
# Module: rescue_bot/main.py
# ==========================================================================
STANDALONE_COMPETITION_DEFAULT: bool = True
CONTROLLER_BUILD_ID: str = "phase8_6_standalone_2950"

_EXPLICIT_DEV_CLI_FLAGS: Tuple[str, ...] = (
    "--phase",
    "--camera-test",
    "--perception-offline-test",
    "--perception-test",
    "--custom-diagnostics",
    "--lidar-test",
    "--rescue-dry-run-test",
    "--live-scoring-test",
    "--live-scoring",
    "--map-scoring-test",
    "--exit-scoring-test",
    "--smoke-60s",
    "--dry-run",
)


def _has_explicit_dev_cli_flag(argv: Sequence[str]) -> bool:
    """Return True only when user explicitly selected a dev/diagnostic mode on CLI."""
    for tok in argv:
        t = str(tok).strip()
        if not t:
            continue
        for fl in _EXPLICIT_DEV_CLI_FLAGS:
            if t == fl or t.startswith(fl + "="):
                return True
    return False




def _fmt(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.3f}m"


def log_sensor_snapshot(logger: RobotLogger, sensors: SensorSuite, comms: SupervisorComms) -> None:
    """Log one complete snapshot of all active hardware sensors and game state."""
    gps = sensors.read_gps()
    orient = sensors.read_orientation()
    cardinal = sensors.get_cardinal_distances()
    colour = sensors.read_colour()
    cams = sensors.read_all_cameras()

    gps_str = f"({gps.x:.3f}, {gps.y:.3f}, {gps.z:.3f})" if gps else "N/A"
    orient_str = f"yaw={orient.yaw_deg:.1f}deg [{orient.source}]" if orient else "N/A"
    dist_str = (
        f"[{cardinal.source}] F={_fmt(cardinal.front)} L={_fmt(cardinal.left)} "
        f"B={_fmt(cardinal.back)} R={_fmt(cardinal.right)}"
    )
    col_str = (
        f"RGB=({colour.r},{colour.g},{colour.b}) HSV=({colour.hue_deg:.0f},{colour.saturation:.2f},{colour.value:.2f})"
        if colour
        else "N/A"
    )
    cam_str = ", ".join(f"{k}:{f.width}x{f.height}" for k, f in cams.items()) or "none"
    info = comms.latest_game_info
    game_str = (
        f"score={info.score:.2f} time_left={info.remaining_game_time_s}s real_left={info.remaining_real_time_s}s"
        if info
        else "pending"
    )
    logger.info(
        f"Telemetry | GPS={gps_str} | {orient_str} | Dist={dist_str} | "
        f"Colour={col_str} | Cams=[{cam_str}] | Game=({game_str})"
    )
    if cardinal.source.startswith("ir"):
        raw_ir = sensors.read_distance_sensors()
        ir_str = ", ".join(f"{k}={v:.3f}" for k, v in sorted(raw_ir.items()))
        logger.debug(f"Raw IR sensors: {ir_str}")


def align_to_open_corridor(
    hal: RobotHAL,
    sensors: SensorSuite,
    motion: MotionController,
    logger: RobotLogger,
) -> bool:
    """If front path is blocked (e.g., facing topWall after start/LoP), turn toward open clearance."""
    cardinal = sensors.get_cardinal_distances()
    if cardinal.source == "none":
        return True
    min_clear_m, _ = sensors.clearance_thresholds(cardinal.source)
    if cardinal.front is None or cardinal.front >= min_clear_m:
        return True

    logger.warn(
        f"Front clearance blocked ({cardinal.front:.3f}m < {min_clear_m:.3f}m via {cardinal.source}); "
        "checking L/R/B openings before moving."
    )
    candidates = [
        ("right", -90.0, cardinal.right if cardinal.right is not None else -1.0),
        ("left", 90.0, cardinal.left if cardinal.left is not None else -1.0),
        ("back", 180.0, cardinal.back if cardinal.back is not None else -1.0),
    ]
    # Prefer a 90-deg turn if either side clears threshold; otherwise choose largest reading
    side_open = [c for c in candidates[:2] if c[2] >= min_clear_m]
    if side_open:
        chosen_name, angle_deg, chosen_dist = max(side_open, key=lambda c: c[2])
    else:
        chosen_name, angle_deg, chosen_dist = max(candidates, key=lambda c: c[2])

    if chosen_dist < min_clear_m:
        logger.warn(
            f"No direction meets min start clearance ({min_clear_m:.3f}m); "
            f"best={chosen_name} ({chosen_dist:.3f}m)."
        )
        return False

    logger.info(
        f"Turning {angle_deg:+.0f}deg toward open '{chosen_name}' direction "
        f"(clearance={chosen_dist:.3f}m >= {min_clear_m:.3f}m)."
    )
    if angle_deg > 0.0 and angle_deg < 179.0:
        turn_res = motion.turn_left_deg(angle_deg)
    elif angle_deg < 0.0:
        turn_res = motion.turn_right_deg(abs(angle_deg))
    else:
        turn_res = motion.turn_by_angle(math.pi)

    if not turn_res.success or not hal.step():
        return False

    new_card = sensors.get_cardinal_distances()
    logger.info(
        f"Post-alignment clearance [{new_card.source}]: F={_fmt(new_card.front)} "
        f"L={_fmt(new_card.left)} B={_fmt(new_card.back)} R={_fmt(new_card.right)}"
    )
    return new_card.front is None or new_card.front >= min_clear_m


def run_phase2_verification(
    hal: RobotHAL,
    sensors: SensorSuite,
    motion: MotionController,
    comms: SupervisorComms,
    logger: RobotLogger,
    post_test_hold_s: float = 8.0,
) -> Dict[str, Any]:
    """Execute safe Phase 2 hardware, movement smoke test, and comms verification."""
    summary: Dict[str, Any] = {
        "profile": hal.capabilities.profile,
        "forward_1_ok": False,
        "backward_ok": False,
        "turn_left_ok": False,
        "turn_right_ok": False,
        "forward_2_ok": False,
        "net_displacement_m": 0.0,
        "lop_count": 0,
    }

    if not hal.step():
        return summary
    comms.poll_packets()
    comms.wait_for_game_info(timeout_s=0.5)
    log_sensor_snapshot(logger, sensors, comms)

    if hal.capabilities.profile != "custom_lidar_imu":
        logger.warn(
            "Default E-puck detected (IR + gyro + 3x 64x40 cameras), NOT custom_robot_2950.json "
            "(LiDAR + InertialUnit + 2x 64x64 cameras). To activate custom_robot_2950.json: load it in "
            "MainSupervisorWindow -> Robot -> Load, enable Settings -> 'Keep controller/robot files', and reload world."
        )

    start_gps = sensors.read_gps()
    start_orient = sensors.read_orientation()
    fwd1_res: Optional[MotionResult] = None
    bwd_res: Optional[MotionResult] = None
    turn_l_res: Optional[MotionResult] = None
    turn_r_res: Optional[MotionResult] = None
    fwd2_res: Optional[MotionResult] = None

    logger.info("=== Phase 2 Movement Smoke Test Starting ===")
    front_clear = align_to_open_corridor(hal, sensors, motion, logger)
    cardinal = sensors.get_cardinal_distances()
    min_start_clear, _ = sensors.clearance_thresholds(cardinal.source)

    if front_clear and (cardinal.front is None or cardinal.front >= min_start_clear):
        logger.info("Smoke Step 1: Forward +0.100 m")
        fwd1_res = motion.move_distance(0.100, speed_rad_s=4.0, stop_on_obstacle=True)
        summary["forward_1_ok"] = fwd1_res.success
    else:
        logger.warn(
            f"Skipping Smoke Step 1 forward: front clearance {_fmt(cardinal.front)} < {min_start_clear:.3f}m."
        )

    # Refresh sensors before backward test
    cardinal = sensors.get_cardinal_distances()
    moved_ahead = fwd1_res is not None and fwd1_res.traveled_m >= 0.055
    if moved_ahead or cardinal.back is None or cardinal.back >= 0.095:
        logger.info("Smoke Step 2: Backward -0.040 m")
        bwd_res = motion.move_distance(-0.040, speed_rad_s=3.5, stop_on_obstacle=True)
        summary["backward_ok"] = bwd_res.success
    else:
        logger.warn(f"Skipping Smoke Step 2 backward: back clearance {_fmt(cardinal.back)} insufficient.")

    logger.info("Smoke Step 3: Turn Left +90 deg")
    turn_l_res = motion.turn_left_deg(90.0)
    summary["turn_left_ok"] = turn_l_res.success

    logger.info("Smoke Step 4: Turn Right -90 deg")
    turn_r_res = motion.turn_right_deg(90.0)
    summary["turn_right_ok"] = turn_r_res.success

    # Move further away from start position so net displacement is clearly non-zero
    if hal.step():
        cardinal = sensors.get_cardinal_distances()
        step5_clear = 0.095
        if cardinal.front is None or cardinal.front >= step5_clear:
            logger.info("Smoke Step 5: Forward departure +0.060 m")
            fwd2_res = motion.move_distance(0.060, speed_rad_s=4.0, stop_on_obstacle=True)
            summary["forward_2_ok"] = fwd2_res.success
        else:
            logger.warn(f"Skipping Smoke Step 5 forward: front clearance {_fmt(cardinal.front)} < {step5_clear:.3f}m.")

    comms.poll_packets()
    comms.wait_for_game_info(timeout_s=0.5)
    log_sensor_snapshot(logger, sensors, comms)

    end_gps = sensors.read_gps()
    end_orient = sensors.read_orientation()
    net_disp_m = 0.0
    if start_gps is not None and end_gps is not None:
        net_disp_m = math.hypot(end_gps.x - start_gps.x, end_gps.z - start_gps.z)
    elif fwd1_res is not None or bwd_res is not None or fwd2_res is not None:
        net_disp_m = abs(
            (fwd1_res.traveled_m if fwd1_res else 0.0)
            + (bwd_res.traveled_m if bwd_res else 0.0)
            + (fwd2_res.traveled_m if fwd2_res else 0.0)
        )
    summary["net_displacement_m"] = net_disp_m

    yaw_start_str = f"{start_orient.yaw_deg:.1f}deg" if start_orient else "N/A"
    yaw_end_str = f"{end_orient.yaw_deg:.1f}deg" if end_orient else "N/A"
    logger.info(
        "=== Phase 2 Smoke Test Summary ===\n"
        f"  profile={hal.capabilities.profile} | net_gps_displacement={net_disp_m:.4f}m | "
        f"yaw={yaw_start_str}->{yaw_end_str}\n"
        f"  fwd1={summary['forward_1_ok']} ({fwd1_res.reason if fwd1_res else 'skipped'}) | "
        f"bwd={summary['backward_ok']} ({bwd_res.reason if bwd_res else 'skipped'}) | "
        f"left={summary['turn_left_ok']} ({turn_l_res.reason}) | "
        f"right={summary['turn_right_ok']} ({turn_r_res.reason}) | "
        f"fwd2={summary['forward_2_ok']} ({fwd2_res.reason if fwd2_res else 'skipped'})"
    )

    if comms.consume_lop_event():
        logger.warn(
            "Lack of Progress occurred during test. Note: MainSupervisor triggers LoP if stationary >= "
            f"{AUTO_LOP_STATIONARY_LIMIT_S:.0f}s and resets rotation to 0 deg (facing -Z wall)."
        )

    hold_limit = max(0.0, float(post_test_hold_s))
    if hold_limit > 0.0:
        logger.info(
            f"Holding stationary for {hold_limit:.1f}s telemetry check "
            f"(exiting before {AUTO_LOP_STATIONARY_LIMIT_S:.0f}s Erebus auto-LoP timer)."
        )
        hold_start = hal.get_time()
        last_log_t = hold_start
        while hal.step():
            hal.stop_motors()
            comms.poll_packets()
            if comms.consume_lop_event():
                logger.warn(
                    "Auto-LoP received during stationary hold (MainSupervisor enforces 20s no-motion reset)."
                )
            now = hal.get_time()
            if (now - last_log_t) >= 2.0:
                comms.request_game_info()
                log_sensor_snapshot(logger, sensors, comms)
                last_log_t = now
            if (now - hold_start) >= hold_limit:
                break

    summary["lop_count"] = comms.lop_count
    logger.info(f"Phase 2 verification controller finished cleanly (LoP count={comms.lop_count}).")
    return summary


def _find_custom_config_path() -> Optional[str]:
    """Locate custom_robot_2950.json when executing from workspace or extern mode."""
    candidates = (
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "robot_config", "custom_robot_2950.json"),
        os.path.join(os.getcwd(), "robot_config", "custom_robot_2950.json"),
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def log_phase3_telemetry(
    logger: RobotLogger,
    localizer: RobotLocalizer,
    terrain: TerrainClassifier,
    sensors: SensorSuite,
    comms: SupervisorComms,
) -> None:
    """Log fused pose, terrain classification, distances, and game status."""
    pose = localizer.update()
    drop_flag = localizer.has_fallen_into_trap()
    drop_detail = (
        f"gps_vertical_drop(raw_y={pose.raw_gps_y:.4f}m, filt_y={pose.y:.4f}m, "
        f"base_y={pose.ground_y:.4f}m, drop={pose.vertical_drop_m:.4f}m, frames={pose.drop_confirm_steps})"
    )
    t_read = terrain.classify_current(drop_confirmed=drop_flag, drop_detail=drop_detail)
    card = sensors.get_cardinal_distances()
    info = comms.latest_game_info
    game_str = f"score={info.score:.2f} t_left={info.remaining_game_time_s}s" if info else "pending"
    logger.info(
        f"Phase3 | Pose=({pose.x:.3f}, {pose.y:.3f} [raw={pose.raw_gps_y:.3f}, base={pose.ground_y:.3f}, "
        f"drop={pose.vertical_drop_m:.4f}m], {pose.z:.3f}) yaw={pose.yaw_deg:.1f}deg [{pose.heading_source}] | "
        f"d_start={pose.distance_from_start_m:.3f}m odom={pose.odometry_total_m:.3f}m | "
        f"Terrain={t_read.terrain.value}({t_read.map_symbol}) RGB=({t_read.r},{t_read.g},{t_read.b}) "
        f"rec_v={t_read.recommended_speed_rad_s:.1f} | "
        f"Dist=[{card.source}] F={_fmt(card.front)} L={_fmt(card.left)} R={_fmt(card.right)} | {game_str}"
    )


def run_phase3_verification(
    hal: RobotHAL,
    sensors: SensorSuite,
    localizer: RobotLocalizer,
    terrain: TerrainClassifier,
    motion: MotionController,
    comms: SupervisorComms,
    watchdog: AntiLopWatchdog,
    logger: RobotLogger,
    max_probe_segments: int = 2,
    segment_distance_m: float = 0.100,
    post_test_hold_s: float = 4.0,
) -> Dict[str, Any]:
    """Execute Phase 3 live smoke test: localization, terrain classification, trap/stall watchdog."""
    summary: Dict[str, Any] = {
        "profile": hal.capabilities.profile,
        "custom_config_valid": None,
        "custom_config_cost": None,
        "segments_attempted": 0,
        "segments_completed": 0,
        "trap_detected": False,
        "trap_recovered": False,
        "turn_check_ok": False,
        "distance_from_start_m": 0.0,
        "odometry_total_m": 0.0,
        "drift_corrections": 0,
        "watchdog_recoveries": 0,
        "loop_prevented": False,
        "lop_count": 0,
        "terrain_seen": [],
    }

    if not hal.step():
        return summary

    comms.poll_packets()
    comms.wait_for_game_info(timeout_s=0.5)
    # Collect a few stationary vertical GPS baseline samples before moving
    for _ in range(4):
        if not hal.step():
            return summary
    pose0 = localizer.update()
    terrain.classify_current(drop_confirmed=localizer.has_fallen_into_trap())
    logger.info(
        f"Vertical GPS baseline calibrated: raw_y={pose0.raw_gps_y:.4f}m, "
        f"filt_y={pose0.y:.4f}m, ground_base_y={pose0.ground_y:.4f}m"
    )

    # Validate proposed custom robot legality and audit active HAL sensors
    cfg_path = _find_custom_config_path()
    if cfg_path is not None:
        audit, missing = audit_hal_against_custom_config(hal, cfg_path)
        summary["custom_config_valid"] = audit.valid
        summary["custom_config_cost"] = audit.total_cost
        logger.info(
            f"Custom robot config audit ({os.path.basename(cfg_path)}): valid={audit.valid}, "
            f"cost={audit.total_cost}/{audit.budget} pts, active_profile={hal.capabilities.profile}, "
            f"missing_on_active_robot={missing if missing else 'none'}"
        )
    if hal.capabilities.profile != "custom_lidar_imu":
        logger.info(
            "Running on default_epuck profile (IR + gyro + encoders + GPS + colour sensor). "
            "Custom LiDAR/IMU profile remains supported when custom_robot_2950.json is loaded."
        )

    log_phase3_telemetry(logger, localizer, terrain, sensors, comms)
    logger.info("=== Phase 3 Localization, Terrain & Anti-LoP Smoke Test Starting ===")

    align_to_open_corridor(hal, sensors, motion, logger)
    watchdog.reset_stall_window()

    def _on_move_step() -> bool:
        if watchdog.poll_and_handle_official_lop(align_if_blocked=True):
            return False
        status = watchdog.check_progress()
        if status.stuck:
            logger.warn(
                f"Watchdog detected '{status.stall_type}' (disp={status.progress_m:.3f}m, "
                f"dyaw={math.degrees(status.yaw_progress_rad):.1f}deg); aborting segment for recovery."
            )
            return False
        return True

    for seg_idx in range(max_probe_segments):
        if watchdog.loop_prevented:
            break
        card = sensors.get_cardinal_distances()
        min_clear, _ = sensors.clearance_thresholds(card.source)
        if card.front is not None and card.front < min_clear:
            logger.info(
                f"Segment {seg_idx + 1}: front clearance {_fmt(card.front)} < {min_clear:.3f}m; "
                "rotating toward open corridor."
            )
            if not align_to_open_corridor(hal, sensors, motion, logger):
                break
            watchdog.reset_stall_window()

        t_now = terrain.classify_current(drop_confirmed=localizer.has_fallen_into_trap())
        if t_now.is_hazard:
            summary["trap_detected"] = True
            logger.warn(f"Pre-segment confirmed trap hazard: {t_now.hazard_reason}")
            summary["trap_recovered"] = watchdog.recover_from_trap(back_up_m=0.055)
            break

        summary["segments_attempted"] += 1
        rec_v = t_now.recommended_speed_rad_s
        logger.info(
            f"Smoke Segment {seg_idx + 1}/{max_probe_segments}: +{segment_distance_m:.3f}m "
            f"(terrain={t_now.terrain.value}, adaptive_v={rec_v:.2f}rad/s)"
        )
        res = motion.move_distance(
            segment_distance_m,
            speed_rad_s=rec_v,
            stop_on_obstacle=True,
            stop_on_trap=True,
            adapt_speed_to_terrain=True,
            step_callback=_on_move_step,
        )

        if res.reason == "trap_detected":
            summary["trap_detected"] = True
            summary["trap_recovered"] = watchdog.recover_from_trap(back_up_m=0.055)
            break
        if res.reason == "aborted_by_callback":
            status = watchdog.check_progress()
            if status.stuck:
                watchdog.perform_stuck_recovery(status)
            continue
        if res.reason == "sim_ended":
            break
        if res.success:
            summary["segments_completed"] += 1
        elif res.reason.startswith("obstacle_front"):
            logger.info(f"Obstacle safety stopped segment cleanly ({res.reason}); turning toward clear opening.")
            align_to_open_corridor(hal, sensors, motion, logger)
            watchdog.reset_stall_window()

    # Orientation & turn tracking check after corridor localization leg
    watchdog.reset_stall_window()
    res_l = motion.turn_left_deg(90.0)
    res_r = motion.turn_right_deg(90.0)
    summary["turn_check_ok"] = bool(res_l.success and res_r.success)

    comms.poll_packets()
    comms.wait_for_game_info(timeout_s=0.5)
    log_phase3_telemetry(logger, localizer, terrain, sensors, comms)

    pose = localizer.update()
    terrain_seen = sorted(k.value for k, v in terrain.counts.items() if v > 0)
    summary["distance_from_start_m"] = pose.distance_from_start_m
    summary["odometry_total_m"] = pose.odometry_total_m
    summary["drift_corrections"] = localizer.drift_corrections
    summary["watchdog_recoveries"] = watchdog.total_recoveries
    summary["loop_prevented"] = watchdog.loop_prevented
    summary["terrain_seen"] = terrain_seen

    counts_str = ", ".join(f"{k.value}:{v}" for k, v in terrain.counts.items() if v > 0) or "none"
    logger.info(
        "=== Phase 3 Smoke Test Summary ===\n"
        f"  profile={hal.capabilities.profile} | heading_src={pose.heading_source} | "
        f"drift_corrections={localizer.drift_corrections} | teleports={localizer.teleport_count}\n"
        f"  start=({pose.start_x:.3f}, {pose.start_z:.3f}) -> current=({pose.x:.3f}, {pose.z:.3f}) | "
        f"yaw={pose.yaw_deg:.1f}deg | d_start={pose.distance_from_start_m:.4f}m | odom={pose.odometry_total_m:.4f}m\n"
        f"  terrain_counts=[{counts_str}] | known_traps={len(terrain.known_traps)} | "
        f"trap_detected={summary['trap_detected']} (recovered={summary['trap_recovered']})\n"
        f"  segments={summary['segments_completed']}/{summary['segments_attempted']} | "
        f"turns_ok={summary['turn_check_ok']} | watchdog_recoveries={watchdog.total_recoveries} | "
        f"loop_prevented={watchdog.loop_prevented} | LoP_count={comms.lop_count}"
    )

    hold_limit = max(0.0, float(post_test_hold_s))
    if hold_limit > 0.0:
        logger.info(
            f"Holding stationary for {hold_limit:.1f}s telemetry check "
            f"(exiting before {AUTO_LOP_STATIONARY_LIMIT_S:.0f}s Erebus auto-LoP timer)."
        )
        hold_start = hal.get_time()
        last_log_t = hold_start
        while hal.step():
            hal.stop_motors()
            watchdog.poll_and_handle_official_lop(align_if_blocked=False)
            now = hal.get_time()
            if (now - last_log_t) >= 2.0:
                comms.request_game_info()
                log_phase3_telemetry(logger, localizer, terrain, sensors, comms)
                last_log_t = now
            if (now - hold_start) >= hold_limit:
                break

    summary["lop_count"] = comms.lop_count
    logger.info(f"Phase 3 verification controller finished cleanly (LoP count={comms.lop_count}).")
    return summary


def run_phase4_exploration(
    hal: RobotHAL,
    sensors: SensorSuite,
    localizer: RobotLocalizer,
    terrain: TerrainClassifier,
    motion: MotionController,
    comms: SupervisorComms,
    watchdog: AntiLopWatchdog,
    logger: RobotLogger,
    max_explore_sim_s: Optional[float] = None,
    print_ascii_map: bool = True,
) -> ExplorationSummary:
    """Execute Phase 4 autonomous maze exploration and safe return-to-start."""
    explorer = AutonomousExplorer(
        hal=hal,
        sensors=sensors,
        localizer=localizer,
        terrain=terrain,
        motion=motion,
        comms=comms,
        watchdog=watchdog,
        logger=logger,
        observer=ObstacleObserver(hal, sensors),
        maze=MazeMap(),
        planner=PathPlanner(),
        max_explore_sim_s=max_explore_sim_s,
        custom_config_path=_find_custom_config_path(),
        print_ascii_map=print_ascii_map,
    )
    return explorer.run()


def run_phase5_camera_test(
    hal: RobotHAL,
    comms: SupervisorComms,
    logger: RobotLogger,
    out_dir: str = CAMERA_TEST_DEFAULT_DIR,
    max_samples: int = CAMERA_TEST_DEFAULT_FRAMES,
    max_sim_s: float = CAMERA_TEST_MAX_SIM_S,
) -> Dict[str, Any]:
    """Stationary Phase 5A camera acquisition verification (no emitter reports, no GUI)."""
    hal.stop_motors()
    camera_acq = CameraAcquisition(hal)
    output_path = Path(out_dir)
    if not output_path.is_absolute():
        output_path = Path(_find_repo_root()) / output_path

    capped_sim_s = min(max(0.5, float(max_sim_s)), CAMERA_TEST_HARD_CAP_S)
    target_samples = max(1, int(max_samples))
    names = camera_acq.camera_names

    logger.info(
        f"Phase 5A camera verification starting | profile={hal.capabilities.profile}, "
        f"cameras={names}, target_samples={target_samples}, max_sim_s={capped_sim_s:.1f}s, "
        f"out_dir={output_path}"
    )

    for name in names:
        meta = camera_acq.get_metadata(name)
        if meta is None:
            continue
        logger.info(
            f"Discovered camera '{meta.name}': {meta.width}x{meta.height}, "
            f"fov={meta.fov_rad:.3f}rad ({meta.fov_deg:.1f}deg), near={meta.near_m:.4f}m, "
            f"sampling={meta.sampling_period_ms}ms, yaw={meta.yaw_offset_deg:+.1f}deg"
        )

    valid_counts: Dict[str, int] = {name: 0 for name in names}
    invalid_counts: Dict[str, int] = {name: 0 for name in names}
    saved_paths: list[str] = []

    if not names:
        logger.warn("Phase 5A camera verification: no vision cameras discovered.")
        hal.stop_motors()
        return {
            "cameras": [],
            "valid_counts": valid_counts,
            "invalid_counts": invalid_counts,
            "saved_files": saved_paths,
            "elapsed_sim_s": 0.0,
            "lop_count": comms.lop_count,
            "reports_sent": 0,
        }

    start_t = hal.get_time()
    dt_s = max(0.001, hal.time_step / 1000.0)
    max_steps = int(capped_sim_s / dt_s) + 5
    steps_done = 0

    # Step once before initial capture so Webots populates camera buffers cleanly
    while steps_done < max_steps and hal.step():
        steps_done += 1
        hal.stop_motors()
        comms.poll_packets()
        now = hal.get_time()
        elapsed = now - start_t
        if elapsed >= capped_sim_s or elapsed >= (AUTO_LOP_STATIONARY_LIMIT_S - 2.0):
            break

        for name in names:
            if valid_counts[name] >= target_samples:
                continue
            frame = camera_acq.capture_diagnostic(name, timestamp_s=now, copy_data=False)
            if frame is None:
                continue
            if frame.valid and frame.bgr is not None:
                valid_counts[name] += 1
                sample_idx = valid_counts[name]
                saved = CameraAcquisition.save_debug_frame(frame, output_path, sample_idx)
                if saved is not None:
                    saved_paths.append(str(saved))
                logger.info(
                    f"Camera '{name}' frame {sample_idx}/{target_samples} valid | "
                    f"shape={frame.bgr.shape}, dtype={frame.bgr.dtype}, "
                    f"saved={saved.name if saved else 'skipped(no-cv2)'}"
                )
            else:
                invalid_counts[name] += 1
                logger.warn(f"Camera '{name}' frame invalid: {frame.error}")

        if all(valid_counts[n] >= target_samples for n in names):
            break

    hal.stop_motors()
    elapsed_total = max(0.0, hal.get_time() - start_t)
    logger.info(
        f"Phase 5A camera verification finished cleanly | elapsed={elapsed_total:.2f}s, "
        f"valid={valid_counts}, invalid={invalid_counts}, saved={len(saved_paths)}, "
        f"LoP={comms.lop_count}, reports_sent=0"
    )
    return {
        "cameras": names,
        "valid_counts": valid_counts,
        "invalid_counts": invalid_counts,
        "saved_files": saved_paths,
        "elapsed_sim_s": elapsed_total,
        "lop_count": comms.lop_count,
        "reports_sent": 0,
    }


def run_phase5_perception_test(
    hal: RobotHAL,
    sensors: SensorSuite,
    localizer: RobotLocalizer,
    terrain: TerrainClassifier,
    motion: MotionController,
    comms: SupervisorComms,
    watchdog: AntiLopWatchdog,
    logger: RobotLogger,
    out_dir: str = PERCEPTION_TEST_DEFAULT_DIR,
    max_explore_sim_s: float = PERCEPTION_TEST_DEFAULT_TIME_S,
    print_ascii_map: bool = True,
) -> Dict[str, Any]:
    """Run live Phase 4.2B exploration with passive Phase 5B/5C/5D perception logging (no live reports)."""
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = Path(_find_repo_root()) / out_path

    maze = MazeMap()
    observer = PassiveLivePerceptionObserver(
        hal=hal,
        sensors=sensors,
        localizer=localizer,
        logger=logger,
        out_dir=str(out_path),
        maze_map=maze,
    )
    hal.register_step_hook(observer.on_step)

    logger.info(
        f"Phase 5 live perception verification starting (exploration preserved unchanged, "
        f"dry_run=True, reports_sent=0, max_time={max_explore_sim_s:.1f}s, out={out_path})"
    )
    explorer = AutonomousExplorer(
        hal=hal,
        sensors=sensors,
        localizer=localizer,
        terrain=terrain,
        motion=motion,
        comms=comms,
        watchdog=watchdog,
        logger=logger,
        observer=ObstacleObserver(hal, sensors),
        maze=maze,
        planner=PathPlanner(),
        max_explore_sim_s=max_explore_sim_s,
        custom_config_path=_find_custom_config_path(),
        print_ascii_map=print_ascii_map,
    )
    summary = explorer.run()
    return observer.finalize_and_write_reports(summary)


def run_phase6_autonomous_rescue(
    hal: RobotHAL,
    sensors: SensorSuite,
    localizer: RobotLocalizer,
    terrain: TerrainClassifier,
    motion: MotionController,
    comms: SupervisorComms,
    watchdog: AntiLopWatchdog,
    logger: RobotLogger,
    dry_run: bool = True,
    enable_live_scoring: bool = False,
    submit_map_on_finish: bool = False,
    send_exit_on_finish: bool = False,
    allow_map_scoring_only: bool = False,
    mode_label: Optional[str] = None,
    out_dir: str = "debug/rescue_dry_run_test",
    max_explore_sim_s: float = 180.0,
    print_ascii_map: bool = True,
) -> ExplorationSummary:
    """Execute integrated Phase 5E/5F/6/8 exploration, rescue approach, competition mapping & exit."""
    maze = MazeMap()
    planner = PathPlanner()
    obs = ObstacleObserver(hal, sensors)
    eff_live = bool(enable_live_scoring) and (not bool(dry_run))
    eff_dry_run = not eff_live
    eff_allow_map_only = bool(allow_map_scoring_only) and bool(submit_map_on_finish)
    eff_submit_map = bool(submit_map_on_finish) and (eff_live or eff_allow_map_only)
    eff_send_exit = bool(send_exit_on_finish) and eff_live

    init_info = comms.wait_for_game_info(timeout_s=0.3) if (eff_live or eff_submit_map) else comms.latest_game_info
    initial_score = float(init_info.score) if init_info is not None else None

    coord = RescueCoordinator(
        hal=hal,
        sensors=sensors,
        localizer=localizer,
        terrain=terrain,
        motion=motion,
        observer=obs,
        maze=maze,
        planner=planner,
        comms=comms,
        logger=logger,
        dry_run=eff_dry_run,
        enable_live_emitter=eff_live,
    )
    hal.register_step_hook(coord.observe_step)

    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = Path(_find_repo_root()) / out_path
    diag_writable = True
    try:
        out_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        diag_writable = False
        logger.warn(f"Diagnostic output directory unavailable ({out_path}: {exc}); continuing without disk logs.")
    run_id = out_path.name
    eff_mode = mode_label or ("phase7b_live_scoring" if eff_live else "phase6_rescue_dry_run")
    explorer: Optional[AutonomousExplorer] = None

    def _atomic_write_text(dest: Path, content: str) -> None:
        if not diag_writable:
            return
        try:
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, dest)
        except OSError as exc:
            logger.warn(f"Diagnostic write skipped ({dest.name}): {exc}")

    def _persist_diagnostics(
        stage: str, cur_summary: ExplorationSummary, query_final: bool = False
    ) -> Tuple[Any, ...]:
        nonlocal initial_score
        if initial_score is None and comms.latest_game_info is not None and not eff_live:
            initial_score = float(comms.latest_game_info.score)
        if query_final and (eff_live or eff_submit_map or eff_send_exit):
            fin_info = comms.wait_for_game_info(timeout_s=0.35)
        else:
            fin_info = comms.latest_game_info
        cur_final_score = float(fin_info.score) if fin_info is not None else cur_summary.score_after_finish
        cur_total_delta = (
            round(cur_final_score - initial_score, 2)
            if (initial_score is not None and cur_final_score is not None)
            else None
        )
        coord.get_pending_rescue_queue(
            current_tile=cur_summary.final_tile,
            current_dir=explorer.current_dir if explorer is not None else CardinalDirection.NORTH,
            remaining_budget_s=max(0.0, float(max_explore_sim_s) - cur_summary.elapsed_sim_s),
            return_reserve_s=explorer._return_reserve_s() if explorer is not None else 18.0,
        )
        target_rows = []
        unattempted_confirmed_targets = []
        attempted_cnt = 0
        deferred_cnt = 0
        success_cnt = 0
        dry_run_success_cnt = 0
        transmitted_cnt = 0
        positive_gain_cnt = 0
        penalized_cnt = 0
        unverified_cnt = 0
        aborted_cnt = 0
        rejected_cnt = 0
        for e in coord.registry.entries():
            if e.approach_attempts > 0:
                attempted_cnt += 1
            if e.rescue_state_outcome == "deferred":
                deferred_cnt += 1
            if e.transmitted_count > 0:
                transmitted_cnt += 1
            if e.report_outcome == "positive_score_gain":
                positive_gain_cnt += 1
            if e.report_outcome == "observed_penalty" or e.rescue_state_outcome == "penalized":
                penalized_cnt += 1
            if e.report_outcome == "unverified":
                unverified_cnt += 1
            if e.dry_run_completed:
                dry_run_success_cnt += 1
            if (e.report_outcome == "positive_score_gain") or e.dry_run_completed:
                success_cnt += 1
            if e.rescue_state_outcome == "aborted" or e.approach_aborted:
                aborted_cnt += 1
            if e.status.value == "AMBIGUOUS_OR_REJECTED" and e.report_outcome != "observed_penalty":
                rejected_cnt += 1
            if e.status.value in ("CONFIRMED", "ELIGIBLE") and e.approach_attempts == 0:
                unattempted_confirmed_targets.append(
                    {
                        "target_id": e.target_id,
                        "code": e.report_code,
                        "x_cm": e.x_cm,
                        "z_cm": e.z_cm,
                        "obs": e.observation_count,
                        "schedule_status": e.schedule_status,
                        "skip_reason": e.schedule_skip_reason or e.last_rejection_reason or "not_scheduled",
                    }
                )
            target_rows.append(
                {
                    "target_id": e.target_id,
                    "category": e.category,
                    "code": e.report_code,
                    "x_cm": e.x_cm,
                    "z_cm": e.z_cm,
                    "unc_m": round(e.position_uncertainty_m, 4),
                    "recog_conf": round(e.recognition_confidence, 3),
                    "loc_conf": round(e.localization_confidence, 3),
                    "obs": e.observation_count,
                    "distinct_views": getattr(e, "distinct_viewpoint_count", e.observation_count),
                    "code_votes": dict(e.code_votes),
                    "last_robot_distance_m": round(e.last_robot_distance_m, 4),
                    "report_distance_margin_m": round(0.09 - e.last_robot_distance_m, 4),
                    "status": e.status.value,
                    "attempts": e.approach_attempts,
                    "rescue_outcome": e.rescue_state_outcome,
                    "report_outcome": e.report_outcome,
                    "observed_score_delta": e.observed_score_delta,
                    "reacquire_scanned": e.reacquire_scanned,
                    "reacquire_reason": e.reacquire_reason,
                    "reacquire_positions": [list(p) for p in e.reacquire_positions],
                    "schedule_status": e.schedule_status,
                    "schedule_skip_reason": e.schedule_skip_reason,
                    "dry_run_completed": e.dry_run_completed,
                    "failed_approach_tiles": [list(t) for t in e.failed_approach_tiles],
                    "failed_reasons": list(e.failed_reasons),
                    "last_rejection_reason": e.last_rejection_reason,
                }
            )
        reporting_events = [
            {
                "target_id": c.target_id,
                "code": c.report_code,
                "x_cm": c.x_cm,
                "z_cm": c.z_cm,
                "packet_size_bytes": 9,
                "robot_distance_m": c.robot_distance_m,
                "stationary_s": c.stationary_s,
                "transmitted": c.transmitted,
                "score_before": c.score_before,
                "score_after": c.score_after,
                "score_delta": c.score_delta,
                "supervisor_status": c.supervisor_status,
                "operator_note": "Official Erebus does not emit per-target ACKs; inspect Robot Window panel to verify item credit.",
            }
            for c in coord.cycle_history
            if c.transmitted
        ]
        terrain_counts = {t.value: int(cnt) for t, cnt in terrain.counts.items() if cnt > 0}
        matrix_lists = [list(r) for r in cur_summary.official_map_matrix]
        report_payload = {
            "run_id": run_id,
            "diagnostic_stage": stage,
            "mode": eff_mode,
            "dry_run": eff_dry_run,
            "live_scoring": eff_live,
            "live_reports_transmitted": cur_summary.live_reports_sent,
            "attempted_live_reports": coord.attempted_live_reports,
            "confirmed_score_gain_reports": coord.confirmed_score_gain_reports,
            "penalized_reports": coord.penalized_reports,
            "unverified_reports": coord.unverified_reports,
            "endgame_cycles": cur_summary.endgame_cycles,
            "live_map_submitted": cur_summary.live_map_submitted,
            "live_exit_sent": cur_summary.live_exit_sent,
            "map_score_before": cur_summary.map_score_before,
            "map_score_after": cur_summary.map_score_after,
            "exit_score_before": cur_summary.exit_score_before,
            "exit_score_after": cur_summary.exit_score_after,
            "finish_scoring_summary": {
                "base_score_before_finish": cur_summary.score_before_finish,
                "positive_target_reports": coord.confirmed_score_gain_reports,
                "penalized_reports": coord.penalized_reports,
                "unverified_reports": coord.unverified_reports,
                "live_map_submitted": cur_summary.live_map_submitted,
                "live_exit_sent": cur_summary.live_exit_sent,
                "map_correctness_official": None,
                "map_bonus_official": None,
                "exit_bonus_official": None,
                "final_official_score_observable": cur_final_score,
                "official_protocol_note": (
                    "MainSupervisor computes Map Correctness on 'M' without emitting a score packet, "
                    "and applies Exit Bonus (+10% on base) and Map Bonus (score * map_pct * 1.2) atomically "
                    "inside 'E' immediately before terminating the controller via _robot_quit(False); "
                    "inspect the Webots Robot Window history for exact post-exit Map/Exit itemization."
                ),
            },
            "score_before_finish": cur_summary.score_before_finish,
            "score_after_finish": cur_summary.score_after_finish,
            "initial_score": initial_score,
            "final_score": cur_final_score,
            "total_score_delta": cur_total_delta,
            "map_matrix_shape": list(cur_summary.map_matrix_shape),
            "map_matrix": matrix_lists,
            "rescue_cycles": cur_summary.rescue_cycles,
            "rescue_eligible_or_reported": cur_summary.rescue_eligible_or_reported,
            "target_metrics": {
                "registered": len(target_rows),
                "attempted": attempted_cnt,
                "unattempted": max(0, len(target_rows) - attempted_cnt),
                "deferred": deferred_cnt,
                "transmitted": transmitted_cnt,
                "positive_score_gains": positive_gain_cnt,
                "penalties": penalized_cnt,
                "unverified": unverified_cnt,
                "dry_run_successful": dry_run_success_cnt,
                "successful": success_cnt,
                "aborted": aborted_cnt,
                "rejected": rejected_cnt,
            },
            "unattempted_confirmed_targets": unattempted_confirmed_targets,
            "visited_tiles": cur_summary.visited_tiles,
            "confirmed_walls": cur_summary.confirmed_walls,
            "traversed_edges": len(maze.traversed_edges),
            "frontiers_remaining": cur_summary.frontier_count,
            "checkpoints_found": cur_summary.checkpoints_found,
            "swamps_seen": cur_summary.swamps_seen,
            "room_connections_found": cur_summary.room_connections_found,
            "confirmed_traps": cur_summary.confirmed_traps,
            "terrain_counts": terrain_counts,
            "lop_count": cur_summary.lop_count,
            "returned_to_start": cur_summary.returned_to_start,
            "final_distance_from_start_m": round(cur_summary.final_distance_from_start_m, 4),
            "finish_reason": cur_summary.finish_reason,
            "elapsed_sim_s": round(cur_summary.elapsed_sim_s, 3),
            "real_elapsed_s": round(cur_summary.real_elapsed_s, 3),
            "reporting_events": reporting_events,
            "reporting_decision_audit": [
                {
                    "target_id": d.target_id,
                    "code": d.report_code,
                    "eligible": d.eligible,
                    "transmitted": d.transmitted,
                    "reason": d.reason,
                    "robot_distance_m": round(d.robot_distance_m, 4),
                    "reported_distance_from_robot_m": round(d.reported_distance_from_robot_m, 4),
                    "distance_margin_to_9cm_m": round(0.09 - max(d.robot_distance_m, d.reported_distance_from_robot_m), 4),
                    "same_side_cos": round(d.same_side_cos, 3),
                    "stationary_s": round(d.stationary_s, 3),
                }
                for d in coord.reporter.decisions_history
            ],
            "rescue_cycle_history": [
                {
                    "target_id": c.target_id,
                    "code": c.report_code,
                    "outcome": c.outcome,
                    "reason": c.reason,
                    "approach_tile": list(c.approach_tile) if c.approach_tile else None,
                    "x_cm": c.x_cm,
                    "z_cm": c.z_cm,
                    "robot_distance_m": c.robot_distance_m,
                    "stationary_s": c.stationary_s,
                    "transmitted": c.transmitted,
                    "score_before": c.score_before,
                    "score_after": c.score_after,
                    "score_delta": c.score_delta,
                    "supervisor_status": c.supervisor_status,
                }
                for c in coord.cycle_history
            ],
            "registry_targets": target_rows,
        }
        _atomic_write_text(out_path / "rescue_summary.json", json.dumps(report_payload, indent=2))
        _atomic_write_text(
            out_path / "map_matrix.json",
            json.dumps({"shape": list(cur_summary.map_matrix_shape), "matrix": matrix_lists}, indent=2),
        )
        _atomic_write_text(
            out_path / "map_preview.txt",
            "=== ASCII MAZE ===\n"
            + cur_summary.ascii_map
            + "\n\n=== OFFICIAL 4x4 MAP MATRIX ===\n"
            + cur_summary.map_matrix_preview
            + "\n",
        )
        return len(target_rows), attempted_cnt, transmitted_cnt, positive_gain_cnt, penalized_cnt, unverified_cnt, success_cnt, deferred_cnt, aborted_cnt, rejected_cnt, cur_final_score, cur_total_delta

    entry_origin = "STANDALONE_COMPETITION_DEFAULT" if STANDALONE_COMPETITION_DEFAULT and eff_live else "CLI_EXPLICIT"
    logger.info(
        "\n==================================================================\n"
        "  RESCUEBOT COMPETITION CONTROLLER STARTUP VERIFICATION\n"
        f"  version_build      : {CONTROLLER_BUILD_ID}\n"
        f"  execution_mode     : {eff_mode} ({entry_origin})\n"
        "  active_phase       : 6\n"
        f"  robot_profile      : {hal.capabilities.profile}\n"
        f"  perception_enabled : True (cameras={hal.capabilities.camera_names})\n"
        "  rescue_coord       : True (step_hook=coord.observe_step)\n"
        f"  live_scoring       : {eff_live}\n"
        f"  map_submission     : {eff_submit_map}\n"
        f"  exit_packet        : {eff_send_exit}\n"
        f"  time_budget_s      : {max_explore_sim_s:.1f}\n"
        f"  out_dir            : {out_path if diag_writable else '<disabled>'}\n"
        "=================================================================="
    )
    explorer = AutonomousExplorer(
        hal=hal,
        sensors=sensors,
        localizer=localizer,
        terrain=terrain,
        motion=motion,
        comms=comms,
        watchdog=watchdog,
        logger=logger,
        observer=obs,
        maze=maze,
        planner=planner,
        max_explore_sim_s=max_explore_sim_s,
        custom_config_path=_find_custom_config_path(),
        print_ascii_map=print_ascii_map,
        rescue_coordinator=coord,
        enable_live_scoring=eff_live,
        submit_map_on_finish=eff_submit_map,
        send_exit_on_finish=eff_send_exit,
        allow_map_scoring_only=eff_allow_map_only,
        diagnostic_callback=lambda stage, snap: _persist_diagnostics(stage, snap, query_final=False),
    )
    summary: Optional[ExplorationSummary] = None
    try:
        summary = explorer.run()
    finally:
        final_snap = summary if summary is not None else explorer._build_current_summary(localizer.current_pose())
        counts_tuple = _persist_diagnostics(
            "final" if summary is not None else "interrupted",
            final_snap,
            query_final=(summary is not None),
        )
    (
        n_reg,
        attempted_cnt,
        transmitted_cnt,
        positive_gain_cnt,
        penalized_cnt,
        unverified_cnt,
        success_cnt,
        deferred_cnt,
        aborted_cnt,
        rejected_cnt,
        final_score,
        total_score_delta,
    ) = counts_tuple

    logger.info(
        f"Target Metrics: registered={n_reg}, attempted={attempted_cnt}, "
        f"transmitted={transmitted_cnt}, positive_gains={positive_gain_cnt}, penalties={penalized_cnt}, "
        f"unverified={unverified_cnt}, successful={success_cnt}, deferred={deferred_cnt}, "
        f"aborted={aborted_cnt}, rejected={rejected_cnt}"
    )
    if eff_live or eff_submit_map or eff_send_exit:
        if eff_submit_map and not final_snap.live_map_submitted:
            logger.error("CRITICAL: Competition controller finished without submitting official map ('M')!")
        if eff_send_exit and final_snap.returned_to_start and not final_snap.live_exit_sent:
            logger.error("CRITICAL: Competition controller returned to start without transmitting official exit ('E')!")
        logger.info(
            f"Live Scoring Summary: initial_score={initial_score}, final_score={final_score}, "
            f"total_score_delta={total_score_delta}, transmitted={final_snap.live_reports_sent}, "
            f"positive_gains={coord.confirmed_score_gain_reports}, penalties={coord.penalized_reports}, "
            f"unverified={coord.unverified_reports}, map_submitted={final_snap.live_map_submitted} "
            f"({final_snap.map_score_before}->{final_snap.map_score_after}), exit_sent={final_snap.live_exit_sent} "
            f"({final_snap.exit_score_before}->{final_snap.exit_score_after}) | Summary written to {out_path / 'rescue_summary.json'}"
        )
    return final_snap


def run_custom_diagnostics_test(
    hal: RobotHAL,
    sensors: SensorSuite,
    comms: SupervisorComms,
    logger: RobotLogger,
) -> Dict[str, Any]:
    """Phase 7C Mode A: Stationary custom-robot hardware, budget & sensor audit (0 reports)."""
    hal.stop_motors()
    for _ in range(3):
        if not hal.step():
            break
    comms.poll_packets()
    comms.wait_for_game_info(timeout_s=0.4)
    caps = hal.capabilities
    cfg_path = _find_custom_config_path()
    audit_valid = None
    audit_cost = None
    missing_devs: list[str] = []
    if cfg_path is not None:
        audit, missing_devs = audit_hal_against_custom_config(hal, cfg_path)
        audit_valid = audit.valid
        audit_cost = audit.total_cost
        logger.info(
            f"Custom Config Audit ({os.path.basename(cfg_path)}): valid={audit.valid} "
            f"({audit.total_cost}/{audit.budget} pts) | errors={audit.errors or 'none'} | missing={missing_devs or 'none'}"
        )

    cam_acq = CameraAcquisition(hal)
    cam_info = {
        n: {
            "width": m.width,
            "height": m.height,
            "fov_rad": round(m.fov_rad, 3),
            "yaw_deg": m.yaw_offset_deg,
            "period_ms": m.sampling_period_ms,
        }
        for n, m in cam_acq.all_metadata().items()
    }
    scan = sensors.read_lidar()
    lidar_info = None
    if scan is not None:
        lidar_info = {
            "rays": len(scan.ranges),
            "invalid_rays": scan.invalid_ray_count(),
            "fov_rad": round(scan.fov_rad, 4),
            "layer": scan.layer_used,
            "min_range_m": scan.min_range_m,
            "max_range_m": scan.max_range_m,
        }
    log_sensor_snapshot(logger, sensors, comms)
    logger.info(
        f"Phase 7C Diagnostics Summary | profile={caps.profile} | lidar={lidar_info} | "
        f"cameras={cam_info} | reports_sent=0 | LoP={comms.lop_count}"
    )
    return {
        "profile": caps.profile,
        "config_valid": audit_valid,
        "config_cost": audit_cost,
        "missing_devices": missing_devs,
        "lidar": lidar_info,
        "cameras": cam_info,
        "reports_sent": 0,
        "lop_count": comms.lop_count,
    }


def run_custom_lidar_test(
    hal: RobotHAL,
    sensors: SensorSuite,
    localizer: RobotLocalizer,
    comms: SupervisorComms,
    logger: RobotLogger,
    samples: int = 5,
) -> Dict[str, Any]:
    """Phase 7C Mode C: LiDAR clearance, diagonal/footprint filtering & centering diagnostic (0 reports)."""
    hal.stop_motors()
    obs_inst = ObstacleObserver(hal, sensors)
    last_summary: Dict[str, Any] = {
        "profile": hal.capabilities.profile,
        "has_lidar": hal.lidar is not None,
        "samples": 0,
        "reports_sent": 0,
        "lop_count": 0,
    }
    count = 0
    for _ in range(max(1, samples)):
        if not hal.step():
            break
        hal.stop_motors()
        comms.poll_packets()
        scan = sensors.read_lidar()
        obs = obs_inst.observe()
        pose = localizer.update()
        count += 1
        if scan is not None:
            fl_diag = scan.get_sector_min(38.0, 10.0)
            fr_diag = scan.get_sector_min(-38.0, 10.0)
            logger.info(
                f"LiDAR Sample {count}/{samples} [layer={scan.layer_used}, rays={len(scan.ranges)}, "
                f"invalid={scan.invalid_ray_count()}] | "
                f"F={_fmt(obs.front.distance_m)}({obs.front.status}) L={_fmt(obs.left.distance_m)}({obs.left.status}) "
                f"B={_fmt(obs.back.distance_m)}({obs.back.status}) R={_fmt(obs.right.distance_m)}({obs.right.status}) | "
                f"Diag(FL={_fmt(fl_diag)}, FR={_fmt(fr_diag)}) | center_bias={math.degrees(obs.corridor_centering_bias_rad):+.1f}deg | "
                f"yaw={pose.yaw_deg:.1f}deg [{pose.heading_source}]"
            )
            last_summary.update(
                {
                    "front_m": obs.front.distance_m,
                    "left_m": obs.left.distance_m,
                    "back_m": obs.back.distance_m,
                    "right_m": obs.right.distance_m,
                    "invalid_rays": scan.invalid_ray_count(),
                    "centering_bias_rad": obs.corridor_centering_bias_rad,
                }
            )
        else:
            logger.warn(
                f"LiDAR Sample {count}/{samples}: no active LiDAR device (source={obs.source}); "
                f"F={_fmt(obs.front.distance_m)} L={_fmt(obs.left.distance_m)} R={_fmt(obs.right.distance_m)}"
            )
    last_summary["samples"] = count
    last_summary["lop_count"] = comms.lop_count
    logger.info(
        f"Phase 7C LiDAR Verification finished | profile={hal.capabilities.profile} | "
        f"samples={count} | reports_sent=0 | LoP={comms.lop_count}"
    )
    return last_summary


def _find_repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _parse_runtime_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--phase", default=os.environ.get("RESCUE_BOT_PHASE", "4"))
    parser.add_argument("--camera-test", action="store_true")
    parser.add_argument("--camera-frames", type=int, default=CAMERA_TEST_DEFAULT_FRAMES)
    parser.add_argument("--camera-out", type=str, default=CAMERA_TEST_DEFAULT_DIR)
    parser.add_argument("--camera-max-time", type=float, default=CAMERA_TEST_MAX_SIM_S)
    parser.add_argument("--perception-offline-test", action="store_true")
    parser.add_argument("--perception-test", action="store_true")
    parser.add_argument("--perception-out", type=str, default=PERCEPTION_TEST_DEFAULT_DIR)
    parser.add_argument("--custom-diagnostics", action="store_true")
    parser.add_argument("--lidar-test", action="store_true")
    parser.add_argument("--rescue-dry-run-test", action="store_true")
    parser.add_argument("--rescue-out", type=str, default=None)
    parser.add_argument("--live-scoring-test", action="store_true")
    parser.add_argument("--live-scoring", action="store_true")
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--map-scoring-test", action="store_true")
    parser.add_argument("--exit-scoring-test", action="store_true")
    parser.add_argument("--submit-map", action="store_true")
    parser.add_argument("--send-exit", action="store_true")
    parser.add_argument("--competition-mode", action="store_true")
    parser.add_argument("--smoke-60s", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-time", type=float, default=None)
    parser.add_argument("--no-ascii", action="store_true")
    args, _ = parser.parse_known_args(list(argv) if argv is not None else None)
    return args


def main(argv: Optional[Sequence[str]] = None, standalone_competition: Optional[bool] = None) -> None:
    """Controller entry point; standalone competition bundle defaults to full live mode unless explicit dev flags pass."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse_runtime_args(raw_argv)
    comp_default = STANDALONE_COMPETITION_DEFAULT if standalone_competition is None else bool(standalone_competition)
    use_competition_default = comp_default and (not _has_explicit_dev_cli_flag(raw_argv))
    if use_competition_default:
        args.phase = "6"
        args.competition_mode = True
        args.confirm_live = True
        args.submit_map = True
        args.send_exit = True
    phase = str(args.phase).strip()
    default_level = "INFO" if phase in ("4", "5", "6") else "DEBUG"
    log_level = os.environ.get("RESCUE_BOT_LOG_LEVEL", default_level)
    logger = RobotLogger(name="RescueBot", level=log_level)

    if args.perception_offline_test:
        run_phase5_perception_offline_test(logger)
        return

    ensure_webots_controller_importable()
    hal = RobotHAL(params=RobotParameters(), logger=logger)
    sensors = SensorSuite(hal)
    comms = SupervisorComms(hal)

    if args.custom_diagnostics:
        run_custom_diagnostics_test(hal=hal, sensors=sensors, comms=comms, logger=logger)
        return

    if args.camera_test or (phase == "5" and not args.perception_test and not args.rescue_dry_run_test and not args.lidar_test):
        if phase == "5" and not args.camera_test:
            logger.info(
                "Phase 5 selected without --perception-test or --perception-offline-test; "
                "running Phase 5A stationary camera verification mode."
            )
        run_phase5_camera_test(
            hal=hal,
            comms=comms,
            logger=logger,
            out_dir=args.camera_out,
            max_samples=args.camera_frames,
            max_sim_s=args.camera_max_time,
        )
        return

    if phase == "2":
        motion = MotionController(hal, sensors)
        run_phase2_verification(hal, sensors, motion, comms, logger)
        return

    localizer = RobotLocalizer(hal, sensors)
    terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
    motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
    watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

    if args.lidar_test:
        run_custom_lidar_test(hal=hal, sensors=sensors, localizer=localizer, comms=comms, logger=logger)
        return

    if phase == "3":
        run_phase3_verification(hal, sensors, localizer, terrain, motion, comms, watchdog, logger)
        return

    max_explore_s: Optional[float] = args.max_time
    if not use_competition_default:
        if args.smoke_60s or os.environ.get("RESCUE_BOT_SMOKE", "").strip().lower() in ("1", "true", "yes"):
            max_explore_s = SMOKE_EXPLORE_TIME_LIMIT_S
        elif "RESCUE_BOT_EXPLORE_TIME_S" in os.environ:
            env_t = os.environ["RESCUE_BOT_EXPLORE_TIME_S"].strip()
            if env_t:
                max_explore_s = float(env_t)

    ascii_env = os.environ.get("RESCUE_BOT_ASCII_MAP", "1").strip().lower()
    show_ascii = (not args.no_ascii) and ascii_env not in ("0", "false", "no")

    if (
        args.rescue_dry_run_test
        or args.live_scoring_test
        or args.map_scoring_test
        or args.exit_scoring_test
        or args.competition_mode
        or phase in ("6", "8")
    ):
        env_live = os.environ.get("RESCUE_BOT_LIVE_SCORING", "").strip().lower() in ("1", "true", "yes")
        explicit_live = (
            bool(args.live_scoring_test)
            or bool(args.exit_scoring_test)
            or bool(args.confirm_live)
            or (bool(args.live_scoring) and (bool(args.competition_mode) or bool(args.map_scoring_test) or env_live))
        ) and (not args.rescue_dry_run_test) and (not args.dry_run)
        if args.live_scoring and not explicit_live and not args.rescue_dry_run_test:
            logger.warn(
                "Legacy --live-scoring requested without RESCUE_BOT_LIVE_SCORING=1 / --confirm-live; "
                "staying in safe dry_run mode. Use --confirm-live or --live-scoring-test for live scoring."
            )

        submit_map_opt = (
            bool(args.map_scoring_test)
            or bool(args.exit_scoring_test)
            or (bool(args.submit_map) and explicit_live)
            or (bool(args.competition_mode) and explicit_live)
        ) and (not args.rescue_dry_run_test)
        send_exit_opt = (
            bool(args.exit_scoring_test)
            or (bool(args.send_exit) and explicit_live)
            or (bool(args.competition_mode) and explicit_live)
        ) and (not args.rescue_dry_run_test)

        if args.competition_mode:
            mode_label = "phase8_competition_live" if explicit_live else "phase8_competition_dry_run"
            default_dir = "debug/competition_live" if explicit_live else "debug/competition_dry_run"
            default_time = 480.0
        elif args.exit_scoring_test:
            mode_label = "phase8f_exit_scoring_test"
            default_dir = "debug/exit_scoring_test"
            default_time = 480.0
        elif args.map_scoring_test:
            mode_label = "phase8e_map_scoring_test"
            default_dir = "debug/map_scoring_test"
            default_time = 180.0
        else:
            mode_label = "phase7b_live_scoring" if explicit_live else "phase6_rescue_dry_run"
            default_dir = "debug/live_scoring_test" if explicit_live else "debug/rescue_dry_run_test"
            default_time = 180.0

        run_stamp = time.strftime("%Y%m%d_%H%M%S")
        candidate_dir = f"{default_dir}/run_{run_stamp}"
        idx = 1
        while (Path(_find_repo_root()) / candidate_dir).exists():
            candidate_dir = f"{default_dir}/run_{run_stamp}_{idx}"
            idx += 1
        out_dir = args.rescue_out or candidate_dir
        eff_time = float(max_explore_s) if max_explore_s is not None else default_time
        run_phase6_autonomous_rescue(
            hal=hal,
            sensors=sensors,
            localizer=localizer,
            terrain=terrain,
            motion=motion,
            comms=comms,
            watchdog=watchdog,
            logger=logger,
            dry_run=(not explicit_live),
            enable_live_scoring=explicit_live,
            submit_map_on_finish=submit_map_opt,
            send_exit_on_finish=send_exit_opt,
            allow_map_scoring_only=bool(args.map_scoring_test) and (not args.rescue_dry_run_test),
            mode_label=mode_label,
            out_dir=out_dir,
            max_explore_sim_s=eff_time,
            print_ascii_map=show_ascii,
        )
        return

    if args.perception_test:
        eff_time = float(max_explore_s) if max_explore_s is not None else PERCEPTION_TEST_DEFAULT_TIME_S
        run_phase5_perception_test(
            hal=hal,
            sensors=sensors,
            localizer=localizer,
            terrain=terrain,
            motion=motion,
            comms=comms,
            watchdog=watchdog,
            logger=logger,
            out_dir=args.perception_out,
            max_explore_sim_s=eff_time,
            print_ascii_map=show_ascii,
        )
        return

    run_phase4_exploration(
        hal,
        sensors,
        localizer,
        terrain,
        motion,
        comms,
        watchdog,
        logger,
        max_explore_sim_s=max_explore_s,
        print_ascii_map=show_ascii,
    )


if __name__ == "__main__":
    main()
