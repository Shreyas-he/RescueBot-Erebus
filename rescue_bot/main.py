"""Phase 2/3/4 RescueBot controller entry point for Erebus v26.1."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Sequence, Tuple

STANDALONE_COMPETITION_DEFAULT: bool = False
CONTROLLER_BUILD_ID: str = "rescue_bot_modular"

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

if __name__ == "__main__" and (__package__ is None or __package__ == ""):
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from rescue_bot.camera import CameraAcquisition
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import (
    AUTO_LOP_STATIONARY_LIMIT_S,
    CAMERA_TEST_DEFAULT_DIR,
    CAMERA_TEST_DEFAULT_FRAMES,
    CAMERA_TEST_HARD_CAP_S,
    CAMERA_TEST_MAX_SIM_S,
    PERCEPTION_TEST_DEFAULT_DIR,
    PERCEPTION_TEST_DEFAULT_TIME_S,
    RobotParameters,
    SMOKE_EXPLORE_TIME_LIMIT_S,
)
from rescue_bot.exploration import AutonomousExplorer, ExplorationSummary
from rescue_bot.hal import (
    RobotHAL,
    audit_hal_against_custom_config,
    ensure_webots_controller_importable,
)
from rescue_bot.kinematics import MotionController, MotionResult
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception_eval import (
    PassiveLivePerceptionObserver,
    run_phase5_perception_offline_test,
)
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog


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
