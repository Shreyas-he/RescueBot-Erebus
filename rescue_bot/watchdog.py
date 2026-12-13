"""Phase 3 Anti-Lack-of-Progress watchdog, stall/trap recovery, and official LoP handling."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import (
    AUTO_LOP_STATIONARY_LIMIT_S,
    WATCHDOG_IDLE_WARN_S,
    WATCHDOG_MAX_CONSECUTIVE_RECOVERIES,
    WATCHDOG_MIN_PROGRESS_M,
    WATCHDOG_MIN_TURN_RAD,
    WATCHDOG_RECOVERY_COOLDOWN_S,
    WATCHDOG_RECOVERY_WINDOW_S,
    WATCHDOG_ROTATION_STALL_S,
    WATCHDOG_TRANSLATION_STALL_S,
    TerrainType,
)
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController, MotionResult
from rescue_bot.localization import RobotLocalizer
from rescue_bot.sensors import SensorSuite, wrap_angle_rad
from rescue_bot.terrain import TerrainClassifier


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
