"""Phase 8.6 regression tests: victim recognition, reporting margin safety, approach recovery, endgame, and mapping."""

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.camera import CameraMetadata, CapturedCameraFrame
from rescue_bot.config import TerrainType
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import DirectionReading
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_cognitive_scene, render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import LidarScan
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry
from rescue_bot.victim_recognition import VictimRecognizer
from tests.test_batch2 import _MockCamera
from tests.test_batch3 import (
    _MockEncoder as _SimEncoder,
    _MockGPS as _SimGPS,
    _MockIMU as _SimIMU,
    _MockMotor as _SimMotor,
    _build_rig,
)
from tests.test_phase7c_custom_robot import _MockLidar


class Phase86RegressionTests(unittest.TestCase):
    def test_victim_recognition_u_small_omega_and_o_distractor_rejection(self) -> None:
        vr = VictimRecognizer()
        # Small 10px Omega 'U' must be accepted as 'U', not falsely killed by circular 'O'
        img_u = render_synthetic_victim_scene("U", "official", card_px=10, angle_deg=0.0)
        acc_u, _ = vr.detect_frame(
            CapturedCameraFrame("camera_centre", 64, 40, 0.1, 1.0, 0.0, None, img_u, True, None)
        )
        self.assertTrue(acc_u)
        self.assertEqual(acc_u[0].report_code, "U")

        # Closed hollow 'O' distractor must be rejected (FP=0)
        img_o = render_synthetic_victim_scene("O", "latin", card_px=15, angle_deg=0.0)
        acc_o, _ = vr.detect_frame(
            CapturedCameraFrame("camera_centre", 64, 40, 0.2, 1.0, 0.0, None, img_o, True, None)
        )
        self.assertEqual(acc_o, [])

        # Cognitive 'F'/'P' baseline remains unaffected
        from rescue_bot.cognitive_recognition import CognitiveRecognizer

        cr = CognitiveRecognizer()
        img_f = render_synthetic_cognitive_scene("YKKBB", diameter_px=20)
        acc_f, _ = cr.detect_frame(
            CapturedCameraFrame("camera_centre", 64, 40, 0.3, 1.0, 0.0, None, img_f, True, None)
        )
        self.assertTrue(acc_f)
        self.assertEqual(acc_f[0].report_code, "F")

    def test_uncertainty_aware_reporting_margin_and_independent_viewpoints(self) -> None:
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
            dry_run=True, enable_live_emitter=False,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_left", 64, 64, 1.0, 57.3, 0.0055, 32, math.radians(25.0), 0.0, 16384)

        # Static identical viewpoints do NOT increment distinct_viewpoint_count
        reg = TargetRegistry()
        det = VisualDetection("camera_left", "victim", "U", "U", 0.78, (22, 12, 16, 16), (0.0, 0.0), 256, 16, 1.0)
        est_thin = replace(
            TargetLocalizer("custom_lidar_imu").localize_detection(det, meta, pose),
            world_x_m=0.0, world_z_m=-0.082, distance_to_robot_m=0.082,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.80, position_uncertainty_m=0.024, uncertain=False,
        )
        e = reg.update(det, est_thin, 0.0, 0.0)
        for idx in range(5):
            e = reg.update(replace(det, timestamp_s=1.1 + idx * 0.1), est_thin, 0.0, 0.0)
        self.assertEqual(e.distinct_viewpoint_count, 1)

        # Moving >=1.5cm to an independent pose increments distinct_viewpoint_count
        e = reg.update(replace(det, timestamp_s=2.0), est_thin, 0.0, -0.020)
        self.assertEqual(e.distinct_viewpoint_count, 2)

        # 0.082m report with 0.010m unc (0.082 + 1.15*0.010 = 0.0935 > 0.090) MUST be blocked!
        dec_thin = coord.reporter.evaluate_entry(e, 0.0, 0.0, 1.35, 3.0)
        self.assertFalse(dec_thin.eligible)
        self.assertTrue(dec_thin.reason.startswith("insufficient_loc_margin"))

        # Comfortable 0.062m report passes cleanly
        dec_safe = coord.reporter.evaluate_entry(e, 0.0, -0.020, 1.35, 3.0)
        self.assertTrue(dec_safe.eligible)

    def test_host_tile_preferred_over_boundary_and_obstructed_tile_not_repeated(self) -> None:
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
        # Model (5,5) & (5,6) around T-0006 (x=0.08, z=0.15 => host tile (1, 1) relative to origin)
        maze.set_origin(0.0, 0.0)
        for coord_t in ((0, 0), (1, 0), (1, 1), (1, 2)):
            maze.mark_visited(coord_t, TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (1, 0))
        maze.mark_traversal_success((1, 0), (1, 1))
        maze.mark_traversal_success((1, 1), (1, 2))
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        # Target inside (1, 1) at (0.08, 0.15) seen obliquely from South (1, 2) with normal=(0, +1)
        # Note host tile (1, 1) center is (0.12, 0.12) => dot_side is negative (-0.03), yet dist=0.050m!
        det = VisualDetection("camera_left", "victim", "U", "U", 0.78, (22, 12, 16, 16), (0.0, 0.0), 256, 16, 1.0)
        est = TargetLocalizer("custom_lidar_imu").localize_detection(
            det, CameraMetadata("camera_left", 64, 64, 1.0, 57.3, 0.0055, 32, math.radians(25.0), 0.0, 16384), loc.update()
        )
        est = replace(
            est, world_x_m=0.08, world_z_m=0.15, distance_to_robot_m=0.098,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.90, position_uncertainty_m=0.010, uncertain=False,
        )
        for idx in range(3):
            e_t = coord.registry.update(replace(det, timestamp_s=1.0 + idx), est, 0.12, 0.24)
        cands = coord._safe_approach_candidates_for_entry(e_t, (1, 2), CardinalDirection.NORTH)
        self.assertTrue(cands)
        self.assertEqual(cands[0][1], (1, 1))
        coord.registry.mark_dry_run_completed(e_t.target_id)

        # Obstructed approach tile in failed_approach_tiles is NEVER repeated even in endgame_mode=True
        e_obs = coord.registry.update(
            VisualDetection("camera_left", "cognitive_target", "GKKBB", "F", 0.75, (20, 12, 16, 16), (0.0, 0.0), 256, 16, 5.0),
            replace(est, category="cognitive_target", report_code="F", world_x_m=0.12, world_z_m=0.0, distance_to_robot_m=0.06),
            0.12, 0.0,
        )
        coord.registry.update(
            VisualDetection("camera_left", "cognitive_target", "GKKBB", "F", 0.75, (20, 12, 16, 16), (0.0, 0.0), 256, 16, 5.2),
            replace(est, category="cognitive_target", report_code="F", world_x_m=0.12, world_z_m=0.0, distance_to_robot_m=0.06),
            0.10, 0.0,
        )
        e_obs.failed_approach_tiles = [c[1] for c in coord._safe_approach_candidates_for_entry(e_obs, (0, 0), CardinalDirection.EAST)]
        e_obs.failed_reasons = ["lidar_intervening_obstacle(ray=0.109m<target=0.138m)"]
        e_obs.rescue_state_outcome = "deferred"
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.EAST, 180.0, 15.0, endgame_mode=True))

    def test_endgame_ambiguous_victim_tiebreak_and_aborted_target_map_placement(self) -> None:
        reg = TargetRegistry()
        meta = CameraMetadata("camera_left", 64, 64, 1.0, 57.3, 0.0055, 32, math.radians(25.0), 0.0, 16384)
        from rescue_bot.localization import PoseEstimate
        pose = PoseEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "imu", False, False, 1.0)
        det_h = VisualDetection("camera_left", "victim", "H", "H", 0.72, (22, 12, 16, 16), (0.0, 0.0), 256, 16, 1.0)
        det_s = VisualDetection("camera_left", "victim", "S", "S", 0.68, (22, 12, 16, 16), (0.0, 0.0), 256, 16, 1.1)
        est = replace(
            TargetLocalizer("custom_lidar_imu").localize_detection(det_h, meta, pose),
            world_x_m=0.0, world_z_m=-0.060, distance_to_robot_m=0.060,
            localization_confidence=0.88, position_uncertainty_m=0.011, uncertain=False,
        )
        for i in range(4):
            reg.update(replace(det_h, timestamp_s=1.0 + i * 0.2), est, 0.02 * i, 0.0)
        for i in range(4):
            e_amb = reg.update(replace(det_s, timestamp_s=2.0 + i * 0.2), est, 0.02 * i, 0.0)
        self.assertEqual(e_amb.status, RegistryStatus.AMBIGUOUS_OR_REJECTED)
        self.assertEqual(reg.get_promising_unconfirmed_targets(5.0, allow_revisit_new_viewpoint=True, include_ambiguous_victims=False), [])
        tie = reg.get_promising_unconfirmed_targets(5.0, allow_revisit_new_viewpoint=True, include_ambiguous_victims=True)
        self.assertEqual(len(tie), 1)
        self.assertEqual(tie[0].target_id, e_amb.target_id)

        # Confirmed 8-obs target aborted by obstacle STILL renders cleanly on official map matrix
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.06, "wall", True, False, 0.9), force_confirm=True)
        # Simulate dense single-sided LiDAR interior subgrid wall (wh=6, fh=3) cleanly emitted as '1'
        maze.subgrid_wall_hits[(0, 0, 2, 1)] = 6
        maze.subgrid_free_hits[(0, 0, 2, 1)] = 3
        e_ab = replace(
            e_amb,
            category="cognitive_target",
            report_code="F",
            status=RegistryStatus.CONFIRMED,
            approach_aborted=True,
            rescue_state_outcome="aborted",
            observation_count=8,
            recognition_confidence=0.69,
            localization_confidence=0.88,
            inferred_surface_normal_xz=(0.0, 1.0),
        )
        mat = maze.to_official_answer_matrix(target_entries=[e_ab])
        flat = [cell for row in mat for cell in row]
        self.assertIn("F", flat)
        self.assertEqual(mat[2][1], "1")


if __name__ == "__main__":
    unittest.main()
