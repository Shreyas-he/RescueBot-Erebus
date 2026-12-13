"""Phase 8.2 regression tests: penalty prevention, fine approach, victim revisit, endgame, checkpoints, and map/exit modes."""

from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.camera import CameraMetadata
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.exploration import AutonomousExplorer, NavigationState
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import ColourReading, SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus
from rescue_bot.terrain import TerrainClassifier, TerrainReading, classify_rgb
from rescue_bot.watchdog import AntiLopWatchdog
from rescue_bot.main import run_phase6_autonomous_rescue
from tests.test_batch2 import _MockRobot as _MockStaticRobot
from tests.test_batch3 import (
    _MockEncoder as _SimEncoder,
    _MockGPS as _SimGPS,
    _MockIMU as _SimIMU,
    _MockMotor as _SimMotor,
    _build_rig,
)
from tests.test_phase2 import _make_custom_devices
from tests.test_phase7b_live_scoring import (
    _MockDist,
    _MockEmitter,
    _MockEncoder,
    _MockGPS,
    _MockIMU,
    _MockMotor,
    _MockReceiver,
    _MockRobot as _SupervisorTickRobot,
)
from tests.test_phase7c_custom_robot import _MockLidar


class _PenaltyEmitter(_MockEmitter):
    """Mock emitter simulating a -5.0 penalty on victim/cognitive submissions."""

    def tick_supervisor(self) -> None:
        if not self.supervisor_queue:
            return
        pkt = self.supervisor_queue.pop(0)
        if len(pkt) == 1 and pkt == b"G" and self.respond_game_info and self.receiver is not None:
            self.receiver.queue.append(struct.pack("c f i i", b"G", float(self.supervisor_score), 450, 450))
        elif len(pkt) == 9:
            self.supervisor_score = float(self.supervisor_score) - 5.0


class Phase82RegressionTests(unittest.TestCase):
    def test_weak_cognitive_rejected_and_penalty_tracking_blacklists_target(self) -> None:
        rx = _MockReceiver()
        em = _PenaltyEmitter(receiver=rx)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": em,
            "receiver": rx,
            "ps0": _MockDist("ps0", 0.15),
            "ps7": _MockDist("ps7", 0.15),
        }
        hal = RobotHAL(_SupervisorTickRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        maze = MazeMap()
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=ObstacleObserver(hal, sensors), maze=maze, planner=PathPlanner(),
            comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=False, enable_live_emitter=True,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_centre", 64, 64, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 16384)

        # 1. Borderline 0.681 cognitive artifact (like T-0006) MUST be blocked from eligibility & transmission
        weak_cog = VisualDetection(
            "camera_centre", "cognitive_target", "GKKBB", "F", 0.681,
            (20, 12, 24, 24), (0.0, 0.0), 576, 24, 1.0,
        )
        est_w = TargetLocalizer().localize_detection(weak_cog, meta, pose, sensors=sensors)
        for _ in range(9):
            e_weak = coord.registry.update(weak_cog, est_w, pose.x, pose.z)
        self.assertFalse(e_weak.reporting_eligible)
        dec_w = coord.reporter.process_submission(e_weak, pose.x, pose.z, 1.3, 2.0)
        self.assertFalse(dec_w.eligible)
        self.assertFalse(dec_w.transmitted)

        # 2. If a live report receives -5.0 penalty, outcome records observed_penalty and suppresses duplicates
        strong_h = VisualDetection(
            "camera_centre", "victim", "H", "H", 0.85,
            (22, 12, 20, 20), (0.0, 0.0), 400, 20, 1.2,
        )
        est_h = TargetLocalizer().localize_detection(strong_h, meta, pose, sensors=sensors)
        coord.registry.update(strong_h, est_h, pose.x, pose.z)
        entry_h = coord.registry.update(strong_h, est_h, pose.x, pose.z)
        em.supervisor_score = 30.0
        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "penalized")
        self.assertEqual(out.supervisor_status, "observed_score_penalty")
        self.assertEqual(coord.penalized_reports, 1)
        self.assertEqual(coord.confirmed_score_gain_reports, 0)
        self.assertEqual(entry_h.report_outcome, "observed_penalty")
        self.assertEqual(entry_h.status, RegistryStatus.AMBIGUOUS_OR_REJECTED)
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, 180.0, 15.0))

    def test_intervening_lidar_obstacle_blocks_blind_reporting(self) -> None:
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.045] * lidar.res
        devs = {
            "left wheel motor": _SimMotor("left wheel motor"),
            "right wheel motor": _SimMotor("right wheel motor"),
            "left wheel sensor": _SimEncoder("left wheel sensor"),
            "right wheel sensor": _SimEncoder("right wheel sensor"),
            "gps": _SimGPS(),
            "inertial_unit": _SimIMU(),
            "lidar": lidar,
        }
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_centre", 64, 64, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 16384)
        det = VisualDetection("camera_centre", "cognitive_target", "BYYRY", "P", 0.94, (18, 8, 26, 26), (0.0, 0.0), 676, 26, 1.0)
        est = TargetLocalizer("custom_lidar_imu").localize_detection(det, meta, pose)
        # Force target position behind LiDAR ray (0.085m ahead of robot)
        est_behind = replace(
            est,
            world_x_m=0.0,
            world_z_m=-0.082,
            distance_to_robot_m=0.082,
            inferred_surface_normal_xz=(0.0, 1.0),
            localization_confidence=0.90,
            position_uncertainty_m=0.010,
            uncertain=False,
        )
        entry = coord.registry.update(det, est_behind, pose.x, pose.z)
        entry = coord.registry.update(det, est_behind, pose.x, pose.z)
        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "deferred")
        self.assertIn("lidar_intervening_obstacle", out.reason)

    def test_fine_positioning_brings_0_091m_target_comfortably_inside_9cm_radius(self) -> None:
        # Open corridor ahead so bounded fine-positioning safely steps from 0.091m into <= 0.082m
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.18] * lidar.res
        devs = {
            "left wheel motor": _SimMotor("left wheel motor"),
            "right wheel motor": _SimMotor("right wheel motor"),
            "left wheel sensor": _SimEncoder("left wheel sensor"),
            "right wheel sensor": _SimEncoder("right wheel sensor"),
            "gps": _SimGPS(),
            "inertial_unit": _SimIMU(),
            "lidar": lidar,
        }
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_centre", 64, 64, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 16384)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.68, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 1.0)
        est_091 = TargetLocalizer("custom_lidar_imu").localize_detection(det, meta, pose)
        est_091 = replace(
            est_091,
            world_x_m=0.0,
            world_z_m=-0.091,
            distance_to_robot_m=0.091,
            inferred_surface_normal_xz=(0.0, 1.0),
            localization_confidence=0.91,
            position_uncertainty_m=0.008,
            uncertain=False,
        )
        coord.registry.update(det, est_091, pose.x, pose.z)
        coord.registry.update(det, est_091, pose.x, pose.z)
        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "dry_run_ready")
        self.assertIsNotNone(out.robot_distance_m)
        self.assertLessEqual(float(out.robot_distance_m), 0.085)

    def test_unconfirmed_victim_viewpoint_revisit_and_endgame_retry_of_deferred_target(self) -> None:
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.24] * lidar.res
        devs = {
            "left wheel motor": _SimMotor("left wheel motor"),
            "right wheel motor": _SimMotor("right wheel motor"),
            "left wheel sensor": _SimEncoder("left wheel sensor"),
            "right wheel sensor": _SimEncoder("right wheel sensor"),
            "gps": _SimGPS(),
            "inertial_unit": _SimIMU(),
            "lidar": lidar,
        }
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (0, -1))
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.24, "open", False, True, 0.9), force_confirm=True)
        for d in CardinalDirection:
            if d != CardinalDirection.SOUTH:
                maze.record_edge_observation((0, -1), d, DirectionReading(0.04, "wall", True, False, 0.9), force_confirm=True)
            if d != CardinalDirection.NORTH:
                maze.record_edge_observation((0, 0), d, DirectionReading(0.04, "wall", True, False, 0.9), force_confirm=True)

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_centre", 64, 64, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 16384)

        # Single obs=1 victim scanned once at (0,0) -> never auto-promoted, eligible for new viewpoint at (0,-1)
        det_one = VisualDetection("camera_centre", "victim", "H", "H", 0.66, (25, 22, 12, 12), (0.0, 0.0), 144, 12, 1.0)
        est_one = TargetLocalizer("custom_lidar_imu").localize_detection(det_one, meta, pose)
        est_one = replace(
            est_one,
            world_x_m=0.0,
            world_z_m=-0.091,
            distance_to_robot_m=0.091,
            inferred_surface_normal_xz=(0.0, 1.0),
            localization_confidence=0.88,
            position_uncertainty_m=0.010,
            uncertain=False,
        )
        e_one = coord.registry.update(det_one, est_one, pose.x, pose.z)
        coord.registry.mark_reacquire_scanned(e_one.target_id, "still_unconfirmed(obs=1)", tile=(0, 0), sim_time_s=1.0)
        self.assertEqual(e_one.status, RegistryStatus.NEWLY_DETECTED)
        self.assertEqual(coord.registry.get_promising_unconfirmed_targets(10.0, allow_revisit_new_viewpoint=False), [])
        revisit = coord.registry.get_promising_unconfirmed_targets(10.0, current_tile=(0, -1), allow_revisit_new_viewpoint=True)
        self.assertEqual(len(revisit), 1)

        # Deferred target (1 approach failed at (0,0), no new tiles) -> still reconsidered in endgame_mode!
        det_def = VisualDetection("camera_centre", "victim", "S", "S", 0.72, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 2.0)
        est_def = replace(est_one, position_uncertainty_m=0.008, localization_confidence=0.91)
        coord.registry.update(det_def, est_def, pose.x, pose.z)
        e_def = coord.registry.update(det_def, est_def, pose.x, pose.z)
        e_def.approach_attempts = 1
        coord.registry.mark_deferred(e_def.target_id, failed_tile=(0, 0), current_visited_count=2, sim_time_s=5.0, reason="outside_9cm_radius", cooldown_s=20.0)
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, 120.0, 15.0, endgame_mode=False))
        endgame_pick = coord._pick_next_target((0, 0), CardinalDirection.NORTH, 120.0, 15.0, endgame_mode=True)
        self.assertIsNotNone(endgame_pick)
        self.assertEqual(endgame_pick[0].target_id, e_def.target_id)

        # Verify AutonomousExplorer runs ENDGAME_OPTIMIZATION -> RESCUE/FINISH cleanly when frontiers == 0
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)
        exp = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot, comms=comms, watchdog=wd,
            logger=RobotLogger(level="ERROR"), observer=obs, maze=maze, planner=planner,
            max_explore_sim_s=180.0, rescue_coordinator=coord, print_ascii_map=False,
        )
        exp.current_tile = (0, 0)
        exp.state = NavigationState.ENDGAME_OPTIMIZATION
        exp._handle_endgame_optimization()
        self.assertGreaterEqual(exp._endgame_cycles_attempted, 1)
        self.assertTrue(e_def.dry_run_completed)

    def test_sparse_corroded_metal_checkpoint_confirms_without_rgb152_false_positives(self) -> None:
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

        # Tile (1,0): uniform RGB=(152,152,152) normal flooring -> zero candidate hits, zero false checkpoints
        for _ in range(10):
            t_norm = ter.classify_colour(ColourReading(152, 152, 152, 0.0, 0.0, 0.596))
            self.assertEqual(t_norm.terrain, TerrainType.NORMAL)
            exp._on_motion_terrain_reading(0.12, 0.0, t_norm)
        self.assertNotIn((1, 0), maze.checkpoints)

        # Tile (2,0): mottled CorrodedMetal producing 6 sparse CHECKPOINT hits mixed with NORMAL frames
        sparse_cp = TerrainReading(TerrainType.CHECKPOINT, "4", 0.78, 138, 126, 114, 30.0, 0.17, 0.54, 4.5, False, False, "", False, "pending")
        normal_metal = TerrainReading(TerrainType.NORMAL, "0", 0.90, 152, 152, 152, 0.0, 0.0, 0.60, 4.5, False, False, "", False, "normal")
        exp._on_motion_terrain_reading(0.24, 0.0, sparse_cp)
        self.assertNotIn((2, 0), maze.checkpoints)  # Single hit does NOT mark immediately
        for _ in range(5):
            exp._on_motion_terrain_reading(0.24, 0.0, normal_metal)
        exp._on_motion_terrain_reading(0.24, 0.0, sparse_cp)
        self.assertIn((2, 0), maze.checkpoints)  # Cumulative multi-hit within tile core confirms!
        self.assertTrue(maze.tiles[(2, 0)].is_checkpoint)

    def test_map_target_snaps_to_adjacent_wall_and_dry_run_never_submits_map_or_exit(self) -> None:
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.04, "wall", True, False, 1.0), force_confirm=True)
        # Simulated target entry drifted slightly into floor inside (0,0) facing north wall
        pose = PoseEstimate(0.0, 0.0, -0.045, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.85, (24, 12, 16, 16), (0.0, 0.0), 256, 16, 1.0)
        est = type("Est", (), {
            "world_x_m": 0.0, "world_z_m": -0.040, "distance_to_robot_m": 0.04,
            "bearing_world_rad": 0.0, "inferred_surface_normal_xz": (0.0, 1.0),
            "localization_confidence": 0.90, "position_uncertainty_m": 0.008,
            "range_source": "test", "uncertain": False,
        })()
        from rescue_bot.target_registry import TargetRegistry
        reg = TargetRegistry()
        reg.update(det, est, pose.x, pose.z)
        reg.update(det, est, pose.x, pose.z)
        mat = maze.to_official_answer_matrix(target_entries=reg.entries())
        # North wall is row 0; 'H' must snap onto row 0 wall rather than floating inside '0' corridor!
        self.assertIn("H", mat[0])

        # Dry-run MUST NOT emit victim, map ('M'), or exit ('E') even if submit/exit flags passed inconsistently
        rx = _MockReceiver()
        em = _MockEmitter(receiver=rx)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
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
        out_dir = Path("debug") / "_test_phase8_2_dry"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            summary = run_phase6_autonomous_rescue(
                hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
                comms=comms, watchdog=wd, logger=RobotLogger(level="ERROR"),
                dry_run=True, enable_live_scoring=False,
                submit_map_on_finish=False, send_exit_on_finish=False,
                out_dir=str(out_dir), max_explore_sim_s=1.0, print_ascii_map=False,
            )
            self.assertFalse(summary.live_map_submitted)
            self.assertFalse(summary.live_exit_sent)
            self.assertEqual(summary.live_reports_sent, 0)
            payload = json.loads((out_dir / "rescue_summary.json").read_text(encoding="utf-8"))
            self.assertIn("penalties", payload["target_metrics"])
            self.assertIn("positive_score_gains", payload["target_metrics"])
            self.assertIn("endgame_cycles", payload)
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
