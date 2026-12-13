"""Competition constants, hardware naming profiles, and protocol definitions for Erebus v26.1."""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple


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
