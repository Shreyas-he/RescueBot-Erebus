"""Phase 3 pose estimation, GPS/encoder/orientation fusion, and drift/jump handling."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

from rescue_bot.config import (
    LOCALIZATION_GPS_ALPHA,
    LOCALIZATION_GPS_COURSE_GAIN,
    LOCALIZATION_GPS_COURSE_MIN_DIST_M,
    LOCALIZATION_GPS_Y_ALPHA,
    LOCALIZATION_GPS_Y_BASELINE_ALPHA,
    LOCALIZATION_TELEPORT_JUMP_M,
    TRAP_DROP_CONFIRM_STEPS,
    TRAP_DROP_DELTA_M,
)
from rescue_bot.hal import RobotHAL
from rescue_bot.sensors import GpsReading, SensorSuite, wrap_angle_rad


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
