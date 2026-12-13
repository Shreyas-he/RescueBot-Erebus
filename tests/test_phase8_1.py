"""Phase 8.1 regression tests: RGB=(152,152,152) normal floor, checkpoint voting/correction, and victim reacquisition."""

import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.camera import CapturedCameraFrame
from rescue_bot.cognitive_recognition import CognitiveRecognizer
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import TerrainType
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import DirectionReading
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_cognitive_scene, render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import ColourReading, SensorSuite
from rescue_bot.terrain import TerrainClassifier, TerrainReading, classify_rgb
from rescue_bot.target_registry import RegistryStatus
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_batch2 import _MockCamera, _MockRobot
from tests.test_batch3 import _build_rig
from tests.test_phase2 import _make_custom_devices


class Phase81RegressionTests(unittest.TestCase):
    def test_rgb_152_normal_floor_and_normal_speed_restored(self) -> None:
        # Custom robot shadowed matte grey floor RGB=(152,152,152) must be NORMAL (not CHECKPOINT)
        for rgb in ((152, 152, 152), (162, 162, 162), (249, 249, 249)):
            t_type, conf = classify_rgb(*rgb)
            self.assertEqual(t_type, TerrainType.NORMAL, msg=f"Unexpected terrain for {rgb}")
            self.assertGreaterEqual(conf, 0.85)

        devs = _make_custom_devices()
        devs["colour_sensor"].bgra = bytes([152, 152, 152, 255])
        sim = _MockRobot(devs)
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        clf = TerrainClassifier(sensors, max_wheel_speed_rad_s=6.28)
        for _ in range(6):
            rd = clf.classify_current()
            self.assertEqual(rd.terrain, TerrainType.NORMAL)
            self.assertFalse(rd.checkpoint_confirmed)
            self.assertGreaterEqual(rd.recommended_speed_rad_s, 4.5)
        self.assertEqual(clf.checkpoint_entries, 0)

    def test_legitimate_checkpoint_temporal_and_texture_confirmation(self) -> None:
        devs = _make_custom_devices()
        sim = _MockRobot(devs)
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        clf = TerrainClassifier(sensors, max_wheel_speed_rad_s=6.28)

        # Single transient frame must NOT immediately confirm CHECKPOINT
        r1 = clf.classify_colour(ColourReading(145, 134, 122, 30.0, 0.16, 0.57))
        self.assertEqual(r1.terrain, TerrainType.CHECKPOINT)
        self.assertFalse(r1.checkpoint_confirmed)
        self.assertEqual(clf.checkpoint_entries, 0)

        # Consecutive corroded-metal frames confirm CHECKPOINT legitimately
        r2 = clf.classify_colour(ColourReading(120, 118, 114, 40.0, 0.05, 0.47))
        self.assertEqual(r2.terrain, TerrainType.CHECKPOINT)
        self.assertTrue(r2.checkpoint_confirmed)
        self.assertEqual(clf.checkpoint_entries, 1)

        # Spatial brightness variation with dark neutral dips on CorrodedMetal confirms texture checkpoint
        clf_tex = TerrainClassifier(sensors, max_wheel_speed_rad_s=6.28)
        for v in (152, 134, 154, 130, 151):
            last_tex = clf_tex.classify_colour(ColourReading(v, v, v, 0.0, 0.0, v / 255.0))
        self.assertTrue(last_tex.checkpoint_confirmed)
        self.assertEqual(last_tex.terrain, TerrainType.CHECKPOINT)

    def test_false_checkpoint_rejection_map_correction_and_start_tile_preservation(self) -> None:
        devs = _make_custom_devices()
        sim = _MockRobot(devs)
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

        # Unconfirmed checkpoint sample must NEVER mark map tile as checkpoint
        unconf_cp = TerrainReading(TerrainType.CHECKPOINT, "4", 0.72, 145, 134, 122, 30.0, 0.16, 0.57, 4.5, False, False, "", False, "pending")
        exp._on_motion_terrain_reading(0.0, -0.12, unconf_cp)
        self.assertNotIn((0, -1), maze.checkpoints)

        # Weak 1-vote checkpoint gets corrected when 4+ contradictory NORMAL (152,152,152) center samples arrive
        maze.update_tile_terrain((0, -1), TerrainType.CHECKPOINT, confirmed=True)
        self.assertIn((0, -1), maze.checkpoints)
        norm_read = TerrainReading(TerrainType.NORMAL, "0", 0.90, 152, 152, 152, 0.0, 0.0, 0.60, 4.5, False, False, "", False, "normal")
        for _ in range(4):
            exp._on_motion_terrain_reading(0.0, -0.12, norm_read)
        self.assertNotIn((0, -1), maze.checkpoints)
        self.assertEqual(maze.tiles[(0, -1)].terrain, TerrainType.NORMAL)

        # Confirmed traps, swamps, passages, and start tile stay preserved cleanly
        maze.update_tile_terrain((0, 0), TerrainType.CHECKPOINT, confirmed=True)
        self.assertNotIn((0, 0), maze.checkpoints)
        maze.mark_trap((1, 0), from_tile=(0, 0))
        maze.update_tile_terrain((1, 0), TerrainType.NORMAL, confirmed=True)
        self.assertIn((1, 0), maze.confirmed_traps)
        maze.update_tile_terrain((0, -2), TerrainType.PASSAGE_BLUE, confirmed=True)
        self.assertEqual(maze.room_connections.get((0, -2)), "b")
        mat = maze.to_official_answer_matrix()
        flat = {ch for row in mat for ch in row}
        self.assertIn("5", flat)
        self.assertIn("2", flat)
        self.assertIn("b", flat)

    def test_bounded_victim_reacquisition_1hop_and_no_auto_promotion(self) -> None:
        # Build victim camera scene placed cleanly ahead when stepped 1 hop North into (0,-1)
        devs = _make_custom_devices()
        blank_wall = np.full((64, 64, 3), (94, 112, 55), dtype=np.uint8)
        v_h = cv2.resize(render_synthetic_victim_scene("H", "official", card_px=15), (64, 64), interpolation=cv2.INTER_NEAREST)
        cam_l = _MockCamera("camera_left", blank_wall, fov=1.0)
        devs["camera_left"] = cam_l
        devs["camera_right"] = _MockCamera("camera_right", blank_wall, fov=1.0)
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)

        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.24, "open", False, True, 0.9), force_confirm=True)
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )

        # Target H spotted once at 0.20 m ahead (obs=1, strongly localized like T-0003/T-0004)
        det = VisualDetection(
            camera_name="camera_left", category="victim", raw_label="H", report_code="H",
            confidence=0.66, bbox_xywh=(26, 24, 12, 12), center_norm_xy=(0.5, 0.5),
            pixel_area=144, apparent_height_px=12, timestamp_s=0.1,
        )
        est = type("E", (), {
            "world_x_m": 0.0, "world_z_m": -0.20, "position_uncertainty_m": 0.012,
            "localization_confidence": 0.88, "uncertain": False,
            "inferred_surface_normal_xz": (0.0, 1.0), "distance_to_robot_m": 0.20,
        })()
        cand = coord.registry.update(det, est, 0.0, 0.0)
        self.assertEqual(cand.observation_count, 1)
        self.assertEqual(cand.status, RegistryStatus.NEWLY_DETECTED)

        # Case A: When unseen everywhere, 1-hop reacquisition executes safely but NEVER auto-promotes obs=1
        coord.execute_active_reacquisition_scan(cand, allow_one_hop_step=True)
        self.assertTrue(cand.reacquire_scanned)
        self.assertEqual(cand.observation_count, 1)
        self.assertEqual(cand.status, RegistryStatus.NEWLY_DETECTED)
        self.assertFalse(cand.reporting_eligible)

        # Case B: When close-range reacquisition actually sees the victim again, obs>=2 promotes to CONFIRMED
        cam_l_2 = _MockCamera("camera_left", v_h, fov=1.0)
        cam_l.raw = cam_l_2.raw
        pose_now = loc.resync_from_gps()
        # Localize expected view ahead from camera_left at current robot pose
        cam_res = coord.camera_acq.capture_all(timestamp_s=1.0, copy_data=False)
        det_b = coord.pipeline.process_frames(cam_res, timestamp_s=1.0, robot_yaw_rad=pose_now.yaw_rad, force=True).detections[0]
        meta_b = coord.camera_acq.get_metadata(det_b.camera_name)
        assert meta_b is not None
        est_b = coord.target_localizer.localize_detection(det_b, meta_b, pose_now, sensors=sensors, maze_map=maze)
        cand_s = coord.registry.update(det_b, est_b, pose_now.x, pose_now.z)
        upd = coord.execute_active_reacquisition_scan(cand_s, allow_one_hop_step=False)
        self.assertIsNotNone(upd)
        assert upd is not None
        self.assertGreaterEqual(upd.observation_count, 2)
        self.assertIn(upd.status, (RegistryStatus.CONFIRMED, RegistryStatus.ELIGIBLE))

    def test_cognitive_f_and_p_preserved(self) -> None:
        crec = CognitiveRecognizer()
        for seq, expected in (("YKRBG", "F"), ("BYYRY", "P")):
            img = render_synthetic_cognitive_scene(seq, diameter_px=16)
            acc, _ = crec.detect_frame(
                CapturedCameraFrame("camera_left", img.shape[1], img.shape[0], 0.0, 1.0, 0.0, None, img, True)
            )
            self.assertEqual(len(acc), 1)
            self.assertEqual(acc[0].report_code, expected)


if __name__ == "__main__":
    unittest.main()
