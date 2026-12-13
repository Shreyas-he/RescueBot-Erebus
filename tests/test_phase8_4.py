"""Phase 8.4 regression tests: pre-exit persistence, duplicate/phantom suppression, retry budget, swamp routing, and checkpoints."""

from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.camera import CameraMetadata
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import main as rescue_bot_main, run_phase6_autonomous_rescue
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import ColourReading, LidarScan, SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.terrain import TerrainClassifier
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


class _ExitKillRobot(_SupervisorTickRobot):
    """Simulates Webots terminating controller on step() right after 'E' exit packet."""

    def __init__(self, devs: dict[str, object], em: _MockEmitter) -> None:
        super().__init__(devs)
        self._em = em

    def step(self, dt_ms: int) -> int:
        if b"E" in self._em.sent:
            raise SystemExit(0)
        return super().step(dt_ms)


class Phase84RegressionTests(unittest.TestCase):
    def test_pre_exit_atomic_persistence_survives_immediate_supervisor_termination_on_e(self) -> None:
        rx = _MockReceiver()
        em = _MockEmitter(receiver=rx)
        em.supervisor_score = 108.75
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
        hal = RobotHAL(_ExitKillRobot(devs, em), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)

        out_dir = REPO_ROOT / "debug" / "_test_phase8_4_pre_exit"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            with self.assertRaises(SystemExit):
                run_phase6_autonomous_rescue(
                    hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
                    comms=comms, watchdog=wd, logger=RobotLogger(level="ERROR"),
                    dry_run=False, enable_live_scoring=True,
                    submit_map_on_finish=True, send_exit_on_finish=True,
                    out_dir=str(out_dir), max_explore_sim_s=1.0, print_ascii_map=False,
                )
            self.assertIn(b"M", em.sent)
            self.assertIn(b"E", em.sent)
            summary_path = out_dir / "rescue_summary.json"
            self.assertTrue(summary_path.exists())
            self.assertTrue((out_dir / "map_matrix.json").exists())
            self.assertTrue((out_dir / "map_preview.txt").exists())
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["live_map_submitted"])
            self.assertTrue(payload["live_exit_sent"])
            self.assertIsNone(payload["finish_scoring_summary"]["map_bonus_official"])
            self.assertIsNone(payload["finish_scoring_summary"]["exit_bonus_official"])
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)

    def test_cross_code_victim_fragmentation_duplicate_block_and_opposite_wall_preserved(self) -> None:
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
        meta = CameraMetadata("camera_centre", 64, 64, 1.0, 57.3, 0.0055, 32, 0.0, 0.0, 16384)
        det1 = VisualDetection("camera_centre", "victim", "U", "U", 0.84, (22, 12, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est1 = replace(
            TargetLocalizer().localize_detection(det1, meta, pose),
            world_x_m=0.0, world_z_m=-0.060, distance_to_robot_m=0.060,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.90, position_uncertainty_m=0.010, uncertain=False,
        )
        coord.registry.update(det1, est1, pose.x, pose.z)
        e1 = coord.registry.update(det1, est1, pose.x, pose.z)
        dec1 = coord.reporter.process_submission(e1, pose.x, pose.z, 1.3, 2.0)
        self.assertTrue(dec1.transmitted)

        # Fragmented shifted observation 6.5 cm away on SAME wall side with flipped code 'H' merges/blocks duplicate!
        det2 = VisualDetection("camera_centre", "victim", "H", "H", 0.70, (22, 12, 20, 20), (0.0, 0.0), 400, 20, 3.0)
        est2 = replace(est1, world_x_m=0.065, world_z_m=-0.060, distance_to_robot_m=0.088)
        e2 = coord.registry.update(det2, est2, pose.x, pose.z)
        self.assertEqual(e2.target_id, e1.target_id)

        # Even if a separate entry existed 7.5 cm away on same wall side, reporter blocks it cleanly
        from rescue_bot.target_registry import TargetRegistry
        reg_alt = TargetRegistry()
        e_sep = reg_alt.update(det2, replace(est1, world_x_m=0.075, world_z_m=-0.060), pose.x, pose.z)
        e_sep = reg_alt.update(det2, replace(est1, world_x_m=0.075, world_z_m=-0.060), pose.x, pose.z)
        dec_dup = coord.reporter.process_submission(e_sep, pose.x, pose.z, 1.3, 6.0)
        self.assertFalse(dec_dup.transmitted)
        self.assertEqual(dec_dup.reason, "spatial_duplicate_suppressed")

        # Victim on OPPOSITE wall face (-0.075m away across 1cm wall -> opposite normal) stays allowed!
        e_opp = reg_alt.update(det2, replace(est1, world_x_m=0.0, world_z_m=-0.075, inferred_surface_normal_xz=(0.0, -1.0)), 0.0, -0.14)
        e_opp = reg_alt.update(det2, replace(est1, world_x_m=0.0, world_z_m=-0.075, inferred_surface_normal_xz=(0.0, -1.0)), 0.0, -0.14)
        dec_opp = coord.reporter.process_submission(e_opp, 0.0, -0.14, 1.3, 9.0)
        self.assertTrue(dec_opp.transmitted)

    def test_weak_2obs_victim_rejected_with_0_hops_and_global_retry_budget_caps_cycles(self) -> None:
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.22] * lidar.res
        blank = np.full((64, 64, 3), (95, 110, 55), dtype=np.uint8)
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
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False, max_total_failed_cycles=2,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_left", 64, 64, 1.0, 57.3, 0.0055, 32, math.radians(25.0), 0.0, 16384)
        # Weak 2-obs victim at close distance (0 hops) MUST STILL verify close-range / fail cleanly
        det_w = VisualDetection("camera_left", "victim", "H", "H", 0.62, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 1.0)
        est_w = replace(
            TargetLocalizer("custom_lidar_imu").localize_detection(det_w, meta, pose),
            world_x_m=0.0, world_z_m=-0.095, distance_to_robot_m=0.095,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.90, position_uncertainty_m=0.009, uncertain=False,
        )
        coord.registry.update(det_w, est_w, pose.x, pose.z)
        coord.registry.update(det_w, est_w, pose.x, pose.z)
        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "deferred")
        self.assertIn(out.reason, ("close_range_reacquire_unconfirmed", "weak_2obs_victim_unconfirmed"))

        # Global retry cap blocks excessive retries once total_failed_cycles reaches cap
        coord.total_failed_cycles = 2
        e_other = coord.registry.update(
            replace(det_w, confidence=0.68),
            replace(est_w, world_x_m=0.0, world_z_m=-0.060, distance_to_robot_m=0.060),
            pose.x, pose.z,
        )
        e_other = coord.registry.update(
            replace(det_w, confidence=0.68),
            replace(est_w, world_x_m=0.0, world_z_m=-0.060, distance_to_robot_m=0.060),
            pose.x, pose.z,
        )
        e_other.approach_attempts = 1
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, 180.0, 15.0))
        self.assertEqual(e_other.schedule_status, "global_retry_budget_exhausted")

    def test_swamp_detour_preference_subgrid_3hits_and_12frame_corroded_metal_texture(self) -> None:
        # 1. PathPlanner prefers 4-tile dry bypass over 2-tile straight swamp path
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        for coord in ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)):
            maze.mark_visited(coord, TerrainType.SWAMP if coord == (1, 0) else TerrainType.NORMAL)
        for a, b in [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((0, 0), (0, 1)), ((0, 1), (1, 1)), ((1, 1), (2, 1)), ((2, 1), (2, 0))]:
            maze.mark_traversal_success(a, b)
        route = PathPlanner().plan_path(maze, (0, 0), (2, 0), start_dir=CardinalDirection.EAST)
        self.assertTrue(route.found)
        self.assertNotIn((1, 0), route.tiles)

        # 2. 3-hit LiDAR subgrid interior wall appears in official matrix
        n_rays = 360
        ranges = [0.60] * n_rays
        fov = 2.0 * math.pi
        for idx in range(n_rays):
            rel = (fov / 2.0) - (idx / (n_rays - 1)) * fov
            ux, uz = -math.sin(rel), -math.cos(rel)
            if ux > 0.90 and abs(uz) < 0.15:
                ranges[idx] = 0.056 / ux  # Hits East sub-wall line inside (1,0) -> (1, 0, sr=2, sc=4)
        scan = LidarScan(ranges=ranges, fov_rad=fov, min_range_m=0.01, max_range_m=1.0, layer_used=2)
        for _ in range(3):
            maze.record_lidar_scan(0.12, 0.0, 0.0, scan)
        self.assertGreaterEqual(maze.subgrid_wall_hits.get((1, 0, 2, 4), 0), 3)

        # 3. 12-frame texture detector catches CorrodedMetal fluctuations (154 -> 141 over 10 frames)
        # while smooth RGB=(152,152,152) and +/-2 jitter stay strictly NORMAL
        hal_c = RobotHAL(_MockStaticRobot(_make_custom_devices()), logger=RobotLogger(level="ERROR"))
        clf_jit = TerrainClassifier(SensorSuite(hal_c), 6.28)
        for v in (152, 150, 153, 151, 152, 154, 151, 152, 153, 152):
            r_n = clf_jit.classify_colour(ColourReading(v, v, v, 0.0, 0.0, v / 255.0))
            self.assertEqual(r_n.terrain, TerrainType.NORMAL)
            self.assertFalse(r_n.checkpoint_confirmed)

        clf_cp = TerrainClassifier(SensorSuite(hal_c), 6.28)
        for v in (154, 153, 141, 153, 154, 155, 153, 152, 151, 140):
            r_cp = clf_cp.classify_colour(ColourReading(v, v, v, 0.0, 0.0, v / 255.0))
        self.assertTrue(r_cp.checkpoint_confirmed)
        self.assertEqual(r_cp.terrain, TerrainType.CHECKPOINT)

    def test_competition_mode_cli_startup_initializes_timestamped_dir_cleanly(self) -> None:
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
        mock_sim = _SupervisorTickRobot(devs)
        base_comp_dir = REPO_ROOT / "debug" / "competition_dry_run"
        pre_existing = set(base_comp_dir.iterdir()) if base_comp_dir.exists() else set()

        with (
            patch("rescue_bot.main.ensure_webots_controller_importable"),
            patch(
                "rescue_bot.main.RobotHAL",
                side_effect=lambda *args, **kwargs: RobotHAL(
                    robot=mock_sim,
                    params=kwargs.get("params", RobotParameters()),
                    logger=kwargs.get("logger"),
                ),
            ),
            patch.object(
                sys,
                "argv",
                ["rescue_bot.main", "--phase", "6", "--competition-mode", "--max-time", "0.5", "--no-ascii"],
            ),
        ):
            rescue_bot_main()

        created = [p for p in base_comp_dir.iterdir() if p not in pre_existing and p.is_dir() and p.name.startswith("run_")]
        try:
            self.assertEqual(len(created), 1)
            run_dir = created[0]
            summary_path = run_dir / "rescue_summary.json"
            self.assertTrue(summary_path.exists())
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["run_id"], run_dir.name)
            self.assertTrue(payload["dry_run"])
            self.assertFalse(payload["live_scoring"])
            self.assertEqual(payload["live_reports_transmitted"], 0)
            self.assertNotIn(b"M", em.sent)
            self.assertNotIn(b"E", em.sent)
        finally:
            for p in created:
                shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
