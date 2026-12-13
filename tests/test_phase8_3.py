"""Phase 8.3 competition performance regression tests: map geometry, checkpoints, rescue consistency, retry limits, and portability."""

from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.camera import CameraMetadata
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase6_autonomous_rescue
from rescue_bot.maze_map import CardinalDirection, EdgeState, MazeMap
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import ColourReading, LidarScan, SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.terrain import TerrainClassifier, TerrainReading, classify_rgb
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_batch2 import _MockCamera, _MockRobot as _MockStaticRobot
from tests.test_batch3 import (
    _MockEncoder as _SimEncoder,
    _MockGPS as _SimGPS,
    _MockIMU as _SimIMU,
    _MockMotor as _SimMotor,
    _build_rig,
)
from tests.test_phase2 import _make_custom_devices
from tests.test_phase7b_live_scoring import _MockEmitter, _MockReceiver, _MockRobot as _SupervisorTickRobot
from tests.test_phase7c_custom_robot import _MockLidar


class Phase83OptimizationTests(unittest.TestCase):
    def test_lidar_subgrid_halfwall_remote_trap_wall_and_false_x_clearing(self) -> None:
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((1, 0), TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (1, 0))
        maze.mark_trap((0, -1), from_tile=(0, 0))

        # False obstacle graze 'x' marked inside traversed (1, 0) along North corridor clears via LiDAR rays
        maze.mark_subtile_obstacle(0.11, -0.04)
        self.assertTrue(maze.tiles[(1, 0)].subtile_blocked[0][0])

        # Build synthetic 360-ray LiDAR scan taken from (0.12, 0.0) facing North (0 rad):
        # - Open corridor North through (1, 0) clears false subtile 'x'
        # - Remote North outer wall behind trap (0, -1) at (x=0.0, z=-0.180) gets hits from (0.12, 0.0)
        # - Interior half-wall in (1, 0) at (x=0.180, z=0.0) gets repeated hits
        n_rays = 360
        ranges = [0.60] * n_rays
        fov = 2.0 * math.pi
        for idx in range(n_rays):
            rel = (fov / 2.0) - (idx / (n_rays - 1)) * fov
            ux = -math.sin(rel)
            uz = -math.cos(rel)
            # Hit remote North wall behind trap (0, -1) at z = -0.180 (-0.180m from origin, ~0.216m range)
            if uz < -0.25:
                t_wall = (-0.180 - 0.0) / uz
                hx = 0.12 + ux * t_wall
                if -0.032 <= hx <= 0.032 and 0.04 <= t_wall <= 0.34:
                    ranges[idx] = t_wall
            # Hit East half-wall edge at (x=0.180, z=0.0) inside (1, 0)
            if ux > 0.85 and abs(uz) < 0.25:
                ranges[idx] = 0.060 / ux

        scan = LidarScan(ranges=ranges, fov_rad=fov, min_range_m=0.01, max_range_m=1.0, layer_used=2)
        for _ in range(5):
            maze.record_lidar_scan(0.12, 0.0, 0.0, scan)

        # False 'x' cleared by carved free rays; remote North wall behind trap confirmed as WALL
        self.assertFalse(maze.tiles[(1, 0)].subtile_blocked[0][0])
        trap_north = maze.edges.get(((0, -2), (0, -1)))
        self.assertIsNotNone(trap_north)
        self.assertEqual(trap_north.state, EdgeState.WALL)

        # Weak 0.69 cognitive artifact and aborted victim must NOT pollute official matrix
        pose = PoseEst = type("P", (), {})()
        det_weak = VisualDetection("camera_centre", "cognitive_target", "GKKBB", "F", 0.69, (20, 12, 24, 24), (0.0, 0.0), 576, 24, 1.0)
        est_w = TargetLocalizer("custom_lidar_imu").localize_detection(
            det_weak,
            CameraMetadata("camera_centre", 64, 64, 1.0, 57.3, 0.0055, 32, 0.0, 0.0, 16384),
            RobotLocalizer(RobotHAL(_MockStaticRobot({}), logger=RobotLogger(level="ERROR")), SensorSuite(RobotHAL(_MockStaticRobot({}), logger=RobotLogger(level="ERROR")))).update(),
        )
        from rescue_bot.target_registry import TargetRegistry
        reg = TargetRegistry()
        reg.update(det_weak, est_w, 0.0, 0.0)
        reg.update(det_weak, est_w, 0.0, 0.0)
        mat = maze.to_official_answer_matrix(target_entries=reg.entries())
        flat = {c for row in mat for c in row}
        self.assertNotIn("F", flat)

    def test_genuine_corroded_metal_checkpoint_survives_subsequent_normal_reads(self) -> None:
        devs = _make_custom_devices()
        sim = _MockStaticRobot(devs)
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        comms = SupervisorComms(hal)
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)
        exp = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            comms=comms, watchdog=wd, logger=RobotLogger(level="ERROR"), maze=maze,
        )

        # Uniform RGB=(152,152,152) stays strictly NORMAL
        self.assertEqual(classify_rgb(152, 152, 152)[0], TerrainType.NORMAL)
        # Warm/tarnished CorrodedMetal pixel classifies as CHECKPOINT
        self.assertEqual(classify_rgb(148, 145, 141)[0], TerrainType.CHECKPOINT)

        # Simulate crossing a real CorrodedMetal tile: 2 sparse CHECKPOINT hits mixed with 20 NORMAL reads
        cp_hit = TerrainReading(TerrainType.CHECKPOINT, "4", 0.76, 148, 145, 141, 34.0, 0.047, 0.58, 3.5, False, False, "", False, "cp")
        norm_hit = TerrainReading(TerrainType.NORMAL, "0", 0.90, 152, 152, 152, 0.0, 0.0, 0.60, 4.5, False, False, "", False, "norm")
        exp._on_motion_terrain_reading(0.0, -0.12, cp_hit)
        for _ in range(10):
            exp._on_motion_terrain_reading(0.0, -0.12, norm_hit)
        exp._on_motion_terrain_reading(0.0, -0.12, cp_hit)
        for _ in range(25):
            exp._on_motion_terrain_reading(0.0, -0.12, norm_hit)
        self.assertIn((0, -1), maze.checkpoints)
        self.assertTrue(maze.tiles[(0, -1)].is_checkpoint)

    def test_angled_custom_cameras_and_strict_retry_limit_without_endgame_bypass(self) -> None:
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.22] * lidar.res
        blank = np.full((64, 64, 3), (90, 110, 55), dtype=np.uint8)
        devs = {
            "left wheel motor": _SimMotor("left wheel motor"),
            "right wheel motor": _SimMotor("right wheel motor"),
            "left wheel sensor": _SimEncoder("left wheel sensor"),
            "right wheel sensor": _SimEncoder("right wheel sensor"),
            "gps": _SimGPS(),
            "inertial_unit": _SimIMU(),
            "lidar": lidar,
            "camera_left": _MockCamera("camera_left", blank, fov=1.0),
            "camera_right": _MockCamera("camera_right", blank, fov=1.0),
        }
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (0, -1))
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.24, "open", False, True, 0.9), force_confirm=True)

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False, max_attempts_per_target=3,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_left", 64, 64, 1.0, 57.3, 0.0055, 32, math.radians(25.0), 0.0, 16384)
        det = VisualDetection("camera_left", "cognitive_target", "BYYRY", "P", 0.96, (18, 8, 28, 28), (0.0, 0.0), 784, 28, 1.0)
        est = replace(
            TargetLocalizer("custom_lidar_imu").localize_detection(det, meta, pose),
            world_x_m=0.0, world_z_m=-0.195, distance_to_robot_m=0.195,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.91,
            position_uncertainty_m=0.008, uncertain=False,
        )
        # Strongly confirmed target (obs=5, recog=0.96) approaches 1 hop & succeeds cleanly even if blank close-range cam
        for _ in range(5):
            e = coord.registry.update(det, est, pose.x, pose.z)
        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "dry_run_ready")

        # Strict retry cap: a target at max_attempts_per_target=3 MUST NOT be retried in endgame_mode!
        det2 = VisualDetection("camera_left", "victim", "H", "H", 0.72, (20, 10, 20, 20), (0.0, 0.0), 400, 20, 2.0)
        est2 = replace(est, world_x_m=0.0, world_z_m=-0.092, distance_to_robot_m=0.092)
        coord.registry.update(det2, est2, pose.x, pose.z)
        e2 = coord.registry.update(det2, est2, pose.x, pose.z)
        e2.approach_attempts = 3
        coord.registry.mark_deferred(e2.target_id, failed_tile=(0, 0), current_visited_count=2, sim_time_s=5.0, reason="outside_9cm_radius")
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, 180.0, 15.0, endgame_mode=True))

    def test_finish_scoring_summary_telemetry_and_no_hardcoded_local_paths(self) -> None:
        rx = _MockReceiver()
        em = _MockEmitter(receiver=rx)
        devs = {
            "left wheel motor": _SimMotor("left wheel motor"),
            "right wheel motor": _SimMotor("right wheel motor"),
            "left wheel sensor": _SimEncoder("left wheel sensor"),
            "right wheel sensor": _SimEncoder("right wheel sensor"),
            "gps": _SimGPS(),
            "inertial_unit": _SimIMU(),
            "emitter": em,
            "receiver": rx,
            "ps0": _MockDist("ps0", 0.04) if False else None,
        }
        from tests.test_phase7b_live_scoring import _MockDist, _MockEncoder as _SE, _MockGPS as _SG, _MockIMU as _SI, _MockMotor as _SM
        devs = {
            "left wheel motor": _SM("left wheel motor"),
            "right wheel motor": _SM("right wheel motor"),
            "left wheel sensor": _SE("left wheel sensor"),
            "right wheel sensor": _SE("right wheel sensor"),
            "gps": _SG(),
            "inertial_unit": _SI(),
            "emitter": em,
            "receiver": rx,
            "ps0": _MockDist("ps0", 0.04),
            "ps7": _MockDist("ps7", 0.04),
            "ps2": _MockDist("ps2", 0.04),
            "ps5": _MockDist("ps5", 0.04),
        }
        hal = RobotHAL(_SupervisorTickRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)
        out_dir = REPO_ROOT / "debug" / "_test_phase8_3_summary"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            run_phase6_autonomous_rescue(
                hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
                comms=comms, watchdog=wd, logger=RobotLogger(level="ERROR"),
                dry_run=True, enable_live_scoring=False,
                out_dir=str(out_dir), max_explore_sim_s=1.0, print_ascii_map=False,
            )
            payload = json.loads((out_dir / "rescue_summary.json").read_text(encoding="utf-8"))
            self.assertIn("finish_scoring_summary", payload)
            fss = payload["finish_scoring_summary"]
            self.assertIn("official_protocol_note", fss)
            self.assertIsNone(fss["map_bonus_official"])
            self.assertIsNone(fss["exit_bonus_official"])
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

        # Audit portability: no hardcoded user home / workspace C:\ strings inside rescue_bot/ modules
        for py_file in (REPO_ROOT / "rescue_bot").glob("*.py"):
            text = py_file.read_text(encoding="utf-8")
            self.assertNotIn("C:\\Erebus", text, msg=f"Hardcoded path found in {py_file.name}")
            self.assertNotIn("C:\\Users", text, msg=f"Hardcoded user path found in {py_file.name}")


if __name__ == "__main__":
    unittest.main()
