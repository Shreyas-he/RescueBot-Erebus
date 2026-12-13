"""Differential-drive kinematics, speed control, and closed-loop motion primitives."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Deque, Optional, Tuple

from rescue_bot.config import (
    MOTION_PROGRESS_MIN_RATIO,
    MOTION_SLIP_CHECK_MIN_ENC_M,
    MOTION_SLIP_CONFIRM_STEPS,
    MOTION_SLIP_MIN_RATIO,
    MOTION_SLIP_NOISE_MARGIN_M,
    MOTION_SLIP_ROLLING_ENC_M,
    MOTION_VALIDATION_MIN_DIST_M,
    TILE_ARRIVAL_TOLERANCE_M,
    TRAP_DROP_CONFIRM_STEPS,
    TerrainType,
)
from rescue_bot.hal import RobotHAL
from rescue_bot.localization import RobotLocalizer
from rescue_bot.sensors import GpsReading, IrFrontAssessment, SensorSuite, wrap_angle_rad
from rescue_bot.terrain import TerrainClassifier, TerrainReading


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
