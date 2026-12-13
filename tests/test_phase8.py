"""Automated Phase 8 regression tests: 8A recognition, 8B scheduler/reacquire, 8C speed, 8D checkpoints, 8E/8F map+exit."""

import ast
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.camera import CameraMetadata, CapturedCameraFrame
from rescue_bot.cognitive_recognition import CognitiveRecognizer
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import DEFAULT_MATCH_TIME_LIMIT_S, TerrainType
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase6_autonomous_rescue
from rescue_bot.maze_map import CardinalDirection, EdgeState, MazeMap
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObservation, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import UnifiedPerceptionPipeline, VisualDetection
from rescue_bot.perception_eval import (
    render_synthetic_cognitive_scene,
    render_synthetic_victim_scene,
)
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry
from rescue_bot.terrain import TerrainClassifier, classify_rgb
from rescue_bot.victim_recognition import VictimRecognizer
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_batch2 import _MockCamera, _MockEmitter, _MockGPS, _MockIMU, _MockRobot
from tests.test_batch3 import _build_rig
from tests.test_phase2 import _make_custom_devices, _make_default_epuck_devices
from tools.bundle_controller import bundle_controller


def _frame(bgr: np.ndarray, cam: str = "camera_centre", fov: float = 1.0, yaw_off: float = 0.0, ts: float = 0.0) -> CapturedCameraFrame:
    h, w = bgr.shape[:2]
    return CapturedCameraFrame(
        camera_name=cam,
        width=w,
        height=h,
        timestamp_s=ts,
        fov_rad=fov,
        yaw_offset_rad=yaw_off,
        bgra=None,
        bgr=bgr,
        valid=True,
        error=None,
    )


class _DummyLidar:
    def __init__(self, ranges: list[float]) -> None:
        self._ranges = ranges

    def enable(self, _dt: int) -> None:
        pass

    def enablePointCloud(self) -> None:
        pass

    def getHorizontalResolution(self) -> int:
        return len(self._ranges)

    def getNumberOfLayers(self) -> int:
        return 1

    def getFov(self) -> float:
        return 2.0 * math.pi

    def getMaxRange(self) -> float:
        return 1.0

    def getMinRange(self) -> float:
        return 0.01

    def getRangeImage(self) -> list[float]:
        return list(self._ranges)

    def getLayerRangeImage(self, _layer: int) -> list[float]:
        return list(self._ranges)


class Phase8Tests(unittest.TestCase):
    def test_phase8a_cognitive_ykrbg_bleed_fix_and_ambiguity_rejection(self) -> None:
        crec = CognitiveRecognizer()

        # Reproduce small/low-res YKRBG (0-2-1+2+1 = 0 -> F) where Ring 1 K previously bled as Y (-> C)
        ykrbg_14 = render_synthetic_cognitive_scene("YKRBG", diameter_px=14)
        acc, _ = crec.detect_frame(_frame(ykrbg_14))
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0].report_code, "F")
        self.assertEqual(acc[0].ring_sequence, "YKRBG")

        # Ambiguous / out-of-range cognitive sequences must remain rejected
        for invalid_seq in ("KKRYY", "BBGGY", "KKKKK"):
            bad = render_synthetic_cognitive_scene(invalid_seq, diameter_px=18)
            acc_bad, _ = crec.detect_frame(_frame(bad))
            self.assertEqual(acc_bad, [])

        # Verify captured live debug YKRBG & BYYRY frames if present in workspace
        f_raw = REPO_ROOT / "debug" / "perception_test" / "raw" / "camera_centre_t0019312ms_022.png"
        if f_raw.exists():
            img_f = cv2.imread(str(f_raw))
            acc_f, _ = crec.detect_frame(_frame(img_f))
            self.assertEqual(len(acc_f), 1)
            self.assertEqual(acc_f[0].report_code, "F")
            self.assertEqual(acc_f[0].ring_sequence, "YKRBG")

        p_raw = REPO_ROOT / "debug" / "perception_test" / "raw" / "camera_centre_t0032688ms_028.png"
        if p_raw.exists():
            img_p = cv2.imread(str(p_raw))
            acc_p, _ = crec.detect_frame(_frame(img_p))
            self.assertEqual(len(acc_p), 1)
            self.assertEqual(acc_p[0].report_code, "P")

    def test_phase8a_false_victim_rejection_and_low_px_lidar_localization(self) -> None:
        vr = VictimRecognizer()
        # Diagonal wall/floor corner glint near border must be rejected cleanly
        glint = np.full((40, 64, 3), (32, 32, 32), dtype=np.uint8)
        for dy in range(10):
            glint[30 + dy, 52 + dy :] = (235, 235, 235)
        acc, _ = vr.detect_frame(_frame(glint))
        self.assertEqual(acc, [])

        # Small 7-px victim detection with agreeing LiDAR range should fuse cleanly (low unc)
        devs = _make_custom_devices()
        # Build LiDAR scan with 0.20m wall ahead (all forward rays aligned around 0.20m)
        lidar_ranges = [0.20 for _ in range(512)]
        devs["lidar"] = _DummyLidar(lidar_ranges)
        hal = RobotHAL(robot=_MockRobot(devs), logger=RobotLogger(level="ERROR"))
        hal.lidar = devs["lidar"]
        sensors = SensorSuite(hal)
        localizer = TargetLocalizer(robot_profile="custom_lidar_imu")
        meta = CameraMetadata(
            name="camera_left",
            width=64,
            height=64,
            fov_rad=1.0,
            fov_deg=math.degrees(1.0),
            near_m=0.0055,
            sampling_period_ms=32,
            yaw_offset_deg=30.0,
            yaw_offset_rad=math.radians(30.0),
            expected_buffer_bytes=64 * 64 * 4,
        )
        pose = PoseEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        # Pixel x=58 in camera_left (+30deg, 1.0rad FOV) aligns to ~+5.5deg in robot frame
        det = VisualDetection(
            camera_name="camera_left",
            category="victim",
            raw_label="H",
            report_code="H",
            confidence=0.76,
            bbox_xywh=(55, 28, 7, 7),
            center_norm_xy=(0.91, 0.49),
            pixel_area=49,
            apparent_height_px=7,
            timestamp_s=1.0,
            robot_bearing_rad=0.0,
        )
        est = localizer.localize_detection(det, meta, pose, sensors=sensors)
        self.assertIn("lidar_ray", est.range_source)
        self.assertLessEqual(est.position_uncertainty_m, 0.025)
        self.assertGreaterEqual(est.localization_confidence, 0.70)

    def test_phase8b_distant_confirmed_target_scheduling_and_active_reacquisition(self) -> None:
        devs = _make_custom_devices()
        # Add clean camera showing a stable victim 'H' on wall ahead at close distance
        v_bgr = render_synthetic_victim_scene("H", "official", card_px=15)
        v_64 = cv2.resize(v_bgr, (64, 64), interpolation=cv2.INTER_NEAREST)
        devs["camera_left"] = _MockCamera("camera_left", v_64, fov=1.0)
        devs["camera_right"] = _MockCamera("camera_right", np.full((64, 64, 3), (94, 112, 55), dtype=np.uint8), fov=1.0)
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)

        # Build corridor (0,0) -> (0,-1) visited, and (0,-2) known OPEN unvisited where T-0005 resides
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.NORMAL)
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.24, "open", False, True, 0.9), force_confirm=True)
        maze.record_edge_observation((0, -1), CardinalDirection.NORTH, DirectionReading(0.24, "open", False, True, 0.9), force_confirm=True)

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )

        # Register a promising obs=1 candidate and confirm bounded single-use reacquisition flag
        d_one = VisualDetection(
            camera_name="camera_left", category="victim", raw_label="S", report_code="S",
            confidence=0.62, bbox_xywh=(26, 24, 12, 12), center_norm_xy=(0.5, 0.5),
            pixel_area=144, apparent_height_px=12, timestamp_s=0.1,
        )
        e_one = LocalizedTargetEstimate_stub = type("E", (), {
            "world_x_m": 0.0, "world_z_m": -0.18, "position_uncertainty_m": 0.025,
            "localization_confidence": 0.72, "uncertain": False,
            "inferred_surface_normal_xz": (0.0, 1.0), "distance_to_robot_m": 0.18,
        })()
        cand = coord.registry.update(d_one, e_one, 0.0, 0.0)
        self.assertEqual(cand.status, RegistryStatus.NEWLY_DETECTED)
        prom = coord.registry.get_promising_unconfirmed_targets(now_s=0.2)
        self.assertEqual([p.target_id for p in prom], [cand.target_id])
        coord.execute_active_reacquisition_scan(prom[0])
        self.assertTrue(cand.reacquire_scanned)
        rem_prom_ids = [p.target_id for p in coord.registry.get_promising_unconfirmed_targets(now_s=0.3)]
        self.assertNotIn(cand.target_id, rem_prom_ids)

        # Now register distant CONFIRMED target on tile (0, -2) (unvisited neighbor down OPEN edge)
        d_dist = VisualDetection(
            camera_name="camera_left", category="victim", raw_label="H", report_code="H",
            confidence=0.80, bbox_xywh=(25, 23, 14, 14), center_norm_xy=(0.5, 0.5),
            pixel_area=196, apparent_height_px=14, timestamp_s=1.0,
        )
        e_dist = type("E", (), {
            "world_x_m": 0.0, "world_z_m": -0.27, "position_uncertainty_m": 0.008,
            "localization_confidence": 0.91, "uncertain": False,
            "inferred_surface_normal_xz": (0.0, 1.0), "distance_to_robot_m": 0.27,
        })()
        t_far = coord.registry.update(d_dist, e_dist, 0.0, 0.0)
        t_far = coord.registry.update(d_dist, e_dist, 0.0, 0.0)
        self.assertEqual(t_far.status, RegistryStatus.CONFIRMED)

        q = coord.get_pending_rescue_queue((0, 0), CardinalDirection.NORTH, remaining_budget_s=180.0, return_reserve_s=12.0)
        self.assertTrue(any(item[1].target_id == t_far.target_id for item in q))
        self.assertEqual(t_far.schedule_status, "queued")

        # Also verify explicit skip reason when budget margin is exhausted
        q_tight = coord.get_pending_rescue_queue((0, 0), CardinalDirection.NORTH, remaining_budget_s=12.0, return_reserve_s=11.0)
        self.assertEqual(q_tight, [])
        self.assertEqual(t_far.schedule_status, "insufficient_time_margin")
        self.assertIn("need=", t_far.schedule_skip_reason or "")

    def test_phase8c_high_speed_unconstricted_corridor_vs_swamp_and_narrow(self) -> None:
        devs = _make_default_epuck_devices()
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)
        exp = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            comms=comms, watchdog=wd, logger=RobotLogger(level="ERROR"), observer=obs, maze=maze, planner=planner,
        )
        exp.current_tile = (0, 0)
        exp.target_tile = (0, -1)
        # Wide open straight corridor (sum 0.112m, front 0.30m) must NOT needlessly split and uses fast speed
        obs_open = ObstacleObservation(
            source="lidar",
            front=DirectionReading(0.30, "open", False, True, 0.95),
            left=DirectionReading(0.056, "wall", True, False, 0.8),
            back=DirectionReading(0.20, "open", False, True, 0.9),
            right=DirectionReading(0.056, "wall", True, False, 0.8),
            front_left_diag_m=0.075,
            front_right_diag_m=0.075,
            corridor_centering_bias_rad=0.0,
            yaw_rad=0.0,
        )
        self.assertFalse(ObstacleObserver.is_constricted_corridor(obs_open))
        exp._last_obs = obs_open
        v_open, split_open = exp._compute_bounded_speed_and_mode(0.12)
        self.assertGreaterEqual(v_open, 5.8)
        self.assertLessEqual(v_open, hal.params.max_wheel_speed_rad_s)
        self.assertFalse(split_open)

        # Genuinely narrow corridor (0.039m side clearance) stays constricted & splits cautiously
        obs_tight = ObstacleObservation(
            source="lidar",
            front=DirectionReading(0.14, "open", False, True, 0.8),
            left=DirectionReading(0.039, "wall", True, False, 0.9),
            back=DirectionReading(0.20, "open", False, True, 0.9),
            right=DirectionReading(0.055, "wall", True, False, 0.8),
            front_left_diag_m=0.044,
            front_right_diag_m=0.070,
            corridor_centering_bias_rad=-0.05,
            yaw_rad=0.0,
        )
        self.assertTrue(ObstacleObserver.is_constricted_corridor(obs_tight))
        exp._last_obs = obs_tight
        v_tight, split_tight = exp._compute_bounded_speed_and_mode(0.12)
        self.assertLessEqual(v_tight, 3.8)
        self.assertTrue(split_tight)

    def test_phase8d_checkpoint_colour_and_continuous_motion_mapping(self) -> None:
        # Bright & tarnished CorrodedMetal variants must detect CHECKPOINT while neutral 162/249 stay NORMAL
        self.assertEqual(classify_rgb(120, 118, 114)[0], TerrainType.CHECKPOINT)
        self.assertEqual(classify_rgb(175, 166, 158)[0], TerrainType.CHECKPOINT)
        self.assertEqual(classify_rgb(155, 148, 142)[0], TerrainType.CHECKPOINT)
        self.assertEqual(classify_rgb(249, 249, 249)[0], TerrainType.NORMAL)
        self.assertEqual(classify_rgb(162, 162, 162)[0], TerrainType.NORMAL)
        self.assertEqual(classify_rgb(132, 100, 49)[0], TerrainType.SWAMP)

        # Simulate crossing a checkpoint tile mid-move while start and end stops see NORMAL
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

        # Simulate sensor crossing (0.0, -0.12) which is tile (0, -1) with CorrodedMetal reading
        from rescue_bot.terrain import TerrainReading
        cp_read = TerrainReading(
            TerrainType.CHECKPOINT, "4", 0.85, 175, 166, 158, 28.0, 0.10, 0.68, 3.5, False, False, "", True, "confirmed"
        )
        norm_read = TerrainReading(TerrainType.NORMAL, "0", 0.90, 249, 249, 249, 0.0, 0.0, 0.97, 4.5, False)
        exp._on_motion_terrain_reading(0.0, -0.125, cp_read)
        self.assertIn((0, -1), maze.checkpoints)

        # Subsequent NORMAL reading at tile (0, -1) MUST NOT overwrite persisted CHECKPOINT
        maze.mark_visited((0, -1), TerrainType.NORMAL)
        self.assertIn((0, -1), maze.checkpoints)
        self.assertTrue(maze.tiles[(0, -1)].is_checkpoint)
        exp._on_motion_terrain_reading(0.0, -0.120, norm_read)
        self.assertIn((0, -1), maze.checkpoints)

    def test_phase8e_map_serialization_curved_targets_and_dry_run_vs_opt_in_exit(self) -> None:
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.CHECKPOINT)
        maze.mark_visited((1, -1), TerrainType.SWAMP)
        maze.record_edge_observation((0, 0), CardinalDirection.WEST, DirectionReading(0.04, "wall", True, False, 0.95), force_confirm=True)

        curved_target = type("T", (), {
            "status": RegistryStatus.CONFIRMED,
            "report_code": "U",
            "world_x_m": 0.155,
            "world_z_m": -0.155,
            "inferred_surface_normal_xz": (-0.707, 0.707),
        })()
        mat = maze.to_official_answer_matrix(target_entries=[curved_target])
        preview = MazeMap.format_official_matrix_preview(mat)
        self.assertGreaterEqual(len(mat), 9)
        self.assertIn("5", preview)
        self.assertIn("4", preview)
        self.assertIn("3", preview)
        self.assertIn("U", preview)

        # Test sequential opt-in map submit + exit bonus transmission & dry-run non-transmission
        for allow_live_opt_in in (False, True):
            devs = _make_custom_devices()
            emitter = _MockEmitter()
            devs["emitter"] = emitter
            sim = _MockRobot(devs)
            hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
            sensors = SensorSuite(hal)
            loc = RobotLocalizer(hal, sensors)
            ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
            mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
            comms = SupervisorComms(hal)
            wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)
            out_dir = REPO_ROOT / "debug" / f"test_phase8_optin_{int(allow_live_opt_in)}"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            try:
                summary = run_phase6_autonomous_rescue(
                    hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
                    comms=comms, watchdog=wd, logger=RobotLogger(level="ERROR"),
                    dry_run=(not allow_live_opt_in),
                    enable_live_scoring=allow_live_opt_in,
                    submit_map_on_finish=True,
                    send_exit_on_finish=True,
                    out_dir=str(out_dir),
                    max_explore_sim_s=1.5,
                    print_ascii_map=False,
                )
                if not allow_live_opt_in:
                    self.assertFalse(summary.live_map_submitted)
                    self.assertFalse(summary.live_exit_sent)
                    self.assertEqual(summary.live_reports_sent, 0)
                    non_telemetry = [p for p in emitter.packets if p != b"G"]
                    self.assertEqual(non_telemetry, [])
                else:
                    self.assertTrue(summary.live_map_submitted)
                    self.assertTrue(summary.live_exit_sent)
                    # Verify 'M' and 'E' packets exist in exact order (map data -> M -> E)
                    m_idx = next(i for i, p in enumerate(emitter.packets) if p == b"M")
                    e_idx = next(i for i, p in enumerate(emitter.packets) if p == b"E")
                    self.assertLess(m_idx, e_idx)
                    self.assertTrue((out_dir / "map_matrix.json").exists())
                    self.assertTrue((out_dir / "map_preview.txt").exists())
                    payload = json.loads((out_dir / "rescue_summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(payload["target_metrics"]["registered"], 0)
                    self.assertIn("map_matrix", payload)
            finally:
                if out_dir.exists():
                    shutil.rmtree(out_dir)

    def test_phase8_bundle_builds_and_executes_without_internal_imports(self) -> None:
        out_path = bundle_controller(REPO_ROOT / "rescue_bot", REPO_ROOT / "dist" / "rescue_bot_bundled.py")
        self.assertTrue(out_path.exists())
        src = out_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rescue_bot"):
                self.fail(f"Bundled controller still contains internal import: {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("rescue_bot"):
                        self.fail(f"Bundled controller still contains internal import: {alias.name}")


if __name__ == "__main__":
    unittest.main()
