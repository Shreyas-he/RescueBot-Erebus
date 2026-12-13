"""Automated regression tests for Phase 5B (Victims), 5C (Cognitive), and 5D (Localization/Registry/Reporting)."""

import math
from pathlib import Path
import shutil
import struct
import unittest

import numpy as np

from rescue_bot.camera import CameraMetadata, CapturedCameraFrame
from rescue_bot.cognitive_recognition import CognitiveRecognizer, decode_ring_sequence
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import CAMERA_DEFAULT_FOV_RAD, RobotParameters, VICTIM_REPORT_MAX_DIST_M
from rescue_bot.hal import RobotHAL
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase5_perception_test
from rescue_bot.perception import UnifiedPerceptionPipeline, VisualDetection, pixel_x_to_camera_bearing_rad
from rescue_bot.perception_eval import (
    render_synthetic_cognitive_scene,
    render_synthetic_victim_scene,
    run_phase5_perception_offline_test,
)
from rescue_bot.rescue_reporting import RescueReportingManager, StationaryTracker
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry
from rescue_bot.victim_recognition import VictimRecognizer


def _frame(
    bgr: np.ndarray,
    cam: str = "camera_centre",
    fov: float = 1.000,
    yaw_off: float = 0.0,
    ts: float = 0.0,
) -> CapturedCameraFrame:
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


class _MockDev:
    def __init__(self, name: str) -> None:
        self.name = name

    def getName(self) -> str:
        return self.name

    def enable(self, _dt: int) -> None:
        pass


class _MockMotor(_MockDev):
    def setPosition(self, _p: float) -> None:
        pass

    def setVelocity(self, _v: float) -> None:
        pass

    def getMaxVelocity(self) -> float:
        return 6.28


class _MockEncoder(_MockDev):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.val = 0.0

    def getValue(self) -> float:
        return self.val


class _MockGPS(_MockDev):
    def __init__(self) -> None:
        super().__init__("gps")
        self.pos = [0.0, 0.0, 0.0]

    def getValues(self):
        return list(self.pos)


class _MockIMU(_MockDev):
    def __init__(self) -> None:
        super().__init__("inertial_unit")
        self.rpy = [0.0, 0.0, 0.0]

    def getRollPitchYaw(self):
        return list(self.rpy)


class _MockDist(_MockDev):
    def __init__(self, name: str, val: float = 0.05) -> None:
        super().__init__(name)
        self.val = val

    def getValue(self) -> float:
        return self.val


class _MockCamera(_MockDev):
    def __init__(self, name: str, bgr: np.ndarray, fov: float = 1.000) -> None:
        super().__init__(name)
        h, w = bgr.shape[:2]
        self.w = w
        self.h = h
        self.fov = fov
        bgra = np.dstack([bgr, np.full((h, w), 255, dtype=np.uint8)])
        self.raw = bgra.tobytes()

    def getWidth(self) -> int:
        return self.w

    def getHeight(self) -> int:
        return self.h

    def getFov(self) -> float:
        return self.fov

    def getNear(self) -> float:
        return 0.0055

    def getSamplingPeriod(self) -> int:
        return 32

    def getImage(self) -> bytes:
        return self.raw


class _MockEmitter(_MockDev):
    def __init__(self) -> None:
        super().__init__("emitter")
        self.packets: list[bytes] = []

    def send(self, data: bytes) -> int:
        self.packets.append(bytes(data))
        return 1


class _MockRobot:
    def __init__(self, devs: dict[str, object], dt_ms: int = 32) -> None:
        self.devices = dict(devs)
        self.dt_ms = dt_ms
        self.sim_time = 0.0

    def getBasicTimeStep(self) -> int:
        return self.dt_ms

    def getTime(self) -> float:
        return self.sim_time

    def step(self, dt_ms: int) -> int:
        self.sim_time += dt_ms / 1000.0
        return 0


class Phase5BCDTests(unittest.TestCase):
    def test_victim_hsu_recognition_and_negative_rejection(self) -> None:
        vr = VictimRecognizer()
        for code in ("H", "S", "U"):
            img_off = render_synthetic_victim_scene(code, "official", card_px=15, angle_deg=0.0)
            acc, _ = vr.detect_frame(_frame(img_off))
            self.assertEqual([a.report_code for a in acc], [code], msg=f"official {code}")

            img_lat = render_synthetic_victim_scene(code, "latin", card_px=15, angle_deg=0.0)
            acc_l, _ = vr.detect_frame(_frame(img_lat))
            self.assertEqual([a.report_code for a in acc_l], [code], msg=f"latin {code}")

        # Negative wall/blank/clutter must produce zero detections
        for neg_img in (
            render_synthetic_victim_scene("X", "latin", card_px=15),
            render_synthetic_victim_scene("BLANK", "official", card_px=15),
            np.full((40, 64, 3), (94, 112, 32), dtype=np.uint8),
        ):
            acc_n, _ = vr.detect_frame(_frame(neg_img))
            self.assertEqual(acc_n, [])

    def test_cognitive_ring_decoding_valid_codes_repeated_adjacent_and_invalid_sums(self) -> None:
        self.assertEqual(decode_ring_sequence("YYYYY"), (0, "F"))
        self.assertEqual(decode_ring_sequence("BYYRY"), (1, "P"))
        self.assertEqual(decode_ring_sequence("GGYYY"), (2, "C"))
        self.assertEqual(decode_ring_sequence("GGGYY"), (3, "O"))
        self.assertEqual(decode_ring_sequence("KKRYY"), (-5, ""))
        self.assertEqual(decode_ring_sequence("BBGGY"), (6, ""))

        cr = CognitiveRecognizer()
        for seq, expected_code in (
            ("YYYYY", "F"),
            ("BYYRY", "P"),   # Repeated identical adjacent Y rings
            ("GGYYY", "C"),   # Repeated identical adjacent G & Y rings
            ("GGGYY", "O"),
            ("BYYYY", "C"),   # Perspective ellipse check at low-res 14px
        ):
            xs = 0.75 if seq == "BYYYY" else 1.0
            d = 14 if seq == "BYYYY" else 20
            img = render_synthetic_cognitive_scene(seq, diameter_px=d, perspective_x_scale=xs)
            acc, _ = cr.detect_frame(_frame(img))
            self.assertEqual(len(acc), 1, msg=f"expected 1 detection for {seq}")
            self.assertEqual(acc[0].report_code, expected_code)

        # Invalid sums (<0 and >3), clipped targets, and sky/wall clutter must be rejected
        for invalid_img in (
            render_synthetic_cognitive_scene("KKRYY", diameter_px=20),
            render_synthetic_cognitive_scene("BBGGY", diameter_px=20),
            render_synthetic_cognitive_scene("YKRBG", diameter_px=18, clip_left_px=28),
            np.full((40, 64, 3), (111, 100, 160), dtype=np.uint8),
        ):
            acc_bad, rej_bad = cr.detect_frame(_frame(invalid_img))
            self.assertEqual(acc_bad, [])
            if invalid_img[0, 0, 0] != 111:
                self.assertGreaterEqual(len(rej_bad), 1)

    def test_unified_perception_temporal_confirmation_and_multi_camera_suppression(self) -> None:
        pipe = UnifiedPerceptionPipeline(process_interval_s=0.0, temporal_confirm_count=2)
        img = render_synthetic_victim_scene("S", "official", card_px=15)

        # Frame 1: observed, not yet temporally confirmed
        r1 = pipe.process_frames(
            {
                "camera_left": _frame(img, cam="camera_left", yaw_off=math.radians(30.0), ts=0.1),
                "camera_centre": _frame(img, cam="camera_centre", yaw_off=0.0, ts=0.1),
            },
            timestamp_s=0.1,
            robot_yaw_rad=0.0,
        )
        self.assertEqual(len(r1.confirmed_detections), 0)
        self.assertGreaterEqual(len(r1.detections), 1)

        # Frame 2: confirmation reaches >=2
        r2 = pipe.process_frames(
            {"camera_centre": _frame(img, cam="camera_centre", yaw_off=0.0, ts=0.2)},
            timestamp_s=0.2,
            robot_yaw_rad=0.0,
        )
        self.assertEqual(len(r2.confirmed_detections), 1)
        self.assertEqual(r2.confirmed_detections[0].report_code, "S")
        self.assertTrue(r2.confirmed_detections[0].temporal_confirmed)

        # Frame 3 after long stale timeout expires old track cleanly
        r3 = pipe.process_frames({}, timestamp_s=10.0)
        self.assertEqual(r3.active_track_count, 0)

    def test_runtime_fov_precedence_bearing_transform_uncertainty_and_registry(self) -> None:
        localizer = TargetLocalizer(robot_profile="default_epuck")
        pose = PoseEstimate(
            x=0.20, y=0.0, z=-0.40, yaw_rad=math.pi * 0.5,  # Facing WEST (-X)
            start_x=0.0, start_y=0.0, start_z=0.0, start_yaw_rad=0.0,
            distance_from_start_m=0.0, odometry_total_m=0.0,
            heading_source="inertial_unit", teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.0,
        )
        det = VisualDetection(
            camera_name="camera_centre",
            category="victim",
            raw_label="H",
            report_code="H",
            confidence=0.85,
            bbox_xywh=(22, 10, 20, 20),  # Centered 20px tall
            center_norm_xy=(0.0, 0.0),
            pixel_area=400,
            apparent_height_px=20,
            timestamp_s=1.0,
        )
        meta_runtime_1_0 = CameraMetadata(
            name="camera_centre", width=64, height=40,
            fov_rad=1.000, fov_deg=math.degrees(1.000), near_m=0.0055,
            sampling_period_ms=32, yaw_offset_deg=0.0, yaw_offset_rad=0.0, expected_buffer_bytes=64 * 40 * 4,
        )
        meta_static_0_84 = CameraMetadata(
            name="camera_centre", width=64, height=40,
            fov_rad=CAMERA_DEFAULT_FOV_RAD, fov_deg=math.degrees(CAMERA_DEFAULT_FOV_RAD), near_m=0.0045,
            sampling_period_ms=32, yaw_offset_deg=0.0, yaw_offset_rad=0.0, expected_buffer_bytes=64 * 40 * 4,
        )

        # Bearing at center is 0; at x=0 is positive (left / CCW)
        self.assertAlmostEqual(pixel_x_to_camera_bearing_rad(31.5, 64, 1.000), 0.0, places=4)
        self.assertGreater(pixel_x_to_camera_bearing_rad(8.0, 64, 1.000), 0.25)

        est_1_0 = localizer.localize_detection(det, meta_runtime_1_0, pose)
        est_0_84 = localizer.localize_detection(det, meta_static_0_84, pose)
        self.assertAlmostEqual(est_1_0.fov_used_rad, 1.000)
        # Runtime FOV=1.000 predicts shorter distance than static FOV=0.84 for identical pixel height
        self.assertLess(est_1_0.distance_to_camera_m, est_0_84.distance_to_camera_m)
        self.assertLess(est_1_0.world_x_m, pose.x)  # Facing -X -> target x < pose.x
        self.assertAlmostEqual(est_1_0.world_z_m, pose.z, delta=0.003)
        self.assertEqual(est_1_0.x_cm, int(round(est_1_0.world_x_m * 100.0)))
        self.assertFalse(est_1_0.uncertain)

        # Clipped border detection without range corroboration must be flagged uncertain
        det_clipped = VisualDetection(
            camera_name="camera_centre", category="victim", raw_label="H", report_code="H",
            confidence=0.75, bbox_xywh=(0, 10, 8, 12), center_norm_xy=(-0.8, 0.0),
            pixel_area=96, apparent_height_px=12, timestamp_s=1.0,
        )
        est_clipped = localizer.localize_detection(det_clipped, meta_runtime_1_0, pose)
        self.assertTrue(est_clipped.uncertain)

        # Registry associates repeated detections across cameras into 1 entry & separates distant ones
        reg = TargetRegistry()
        e1 = reg.update(det, est_1_0, pose.x, pose.z)
        e2 = reg.update(det, est_1_0, pose.x, pose.z)
        self.assertEqual(e1.target_id, e2.target_id)
        self.assertEqual(e2.observation_count, 2)
        self.assertEqual(e2.status, RegistryStatus.ELIGIBLE)

        # Separate distinct victim nearby (shifted 10cm in Z) creates second target ID
        det_other = VisualDetection(
            camera_name="camera_centre", category="victim", raw_label="U", report_code="U",
            confidence=0.82, bbox_xywh=(22, 10, 20, 20), center_norm_xy=(0.0, 0.0),
            pixel_area=400, apparent_height_px=20, timestamp_s=1.1,
        )
        pose_shifted = PoseEstimate(
            x=pose.x, y=0.0, z=pose.z + 0.10, yaw_rad=pose.yaw_rad,
            start_x=0.0, start_y=0.0, start_z=0.0, start_yaw_rad=0.0,
            distance_from_start_m=0.0, odometry_total_m=0.0, heading_source="inertial_unit",
            teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.1,
        )
        est_other = localizer.localize_detection(det_other, meta_runtime_1_0, pose_shifted)
        e_other = reg.update(det_other, est_other, pose_shifted.x, pose_shifted.z)
        self.assertNotEqual(e_other.target_id, e1.target_id)
        self.assertEqual(len(reg.entries()), 2)

    def test_reporting_rules_packet_format_stationary_distance_dry_run_and_mock_emit(self) -> None:
        emitter = _MockEmitter()
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "emitter": emitter,
        }
        hal = RobotHAL(robot=_MockRobot(devs), logger=RobotLogger(level="ERROR"))
        comms = SupervisorComms(hal)
        reg = TargetRegistry(confirm_observations=2)
        localizer = TargetLocalizer()

        pose = PoseEstimate(
            x=0.0, y=0.0, z=0.0, yaw_rad=0.0,
            start_x=0.0, start_y=0.0, start_z=0.0, start_yaw_rad=0.0,
            distance_from_start_m=0.0, odometry_total_m=0.0, heading_source="inertial_unit",
            teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.0,
        )
        meta = CameraMetadata(
            name="camera_centre", width=64, height=40,
            fov_rad=1.000, fov_deg=math.degrees(1.000), near_m=0.0055,
            sampling_period_ms=32, yaw_offset_deg=0.0, yaw_offset_rad=0.0, expected_buffer_bytes=64 * 40 * 4,
        )
        det = VisualDetection(
            camera_name="camera_centre", category="cognitive_target", raw_label="BYYRY",
            report_code="P", confidence=0.90, bbox_xywh=(12, 0, 40, 52),
            center_norm_xy=(0.0, 0.0), pixel_area=2080, apparent_height_px=52, timestamp_s=1.0,
        )
        # Clean synthetic non-clipped estimate inside 9 cm
        det_clean = VisualDetection(
            camera_name="camera_centre", category="victim", raw_label="H",
            report_code="H", confidence=0.90, bbox_xywh=(22, 10, 21, 21),
            center_norm_xy=(0.0, 0.0), pixel_area=441, apparent_height_px=21, timestamp_s=1.0,
        )
        est = localizer.localize_detection(det_clean, meta, pose)
        self.assertLessEqual(est.distance_to_robot_m, VICTIM_REPORT_MAX_DIST_M)
        entry = reg.update(det_clean, est, pose.x, pose.z)
        entry = reg.update(det_clean, est, pose.x, pose.z)

        # StationaryTracker verifies >=1.0s dwell
        tracker = StationaryTracker()
        self.assertAlmostEqual(tracker.update(0.0, 0.0, 0.0, pose), 0.0)
        self.assertLess(tracker.update(0.5, 0.0, 0.0, pose), 1.0)
        self.assertGreaterEqual(tracker.update(1.15, 0.0, 0.0, pose), 1.0)
        self.assertEqual(tracker.update(1.25, 2.0, 2.0, pose), 0.0)

        # Dry-run manager NEVER emits to emitter even when eligible
        dry_mgr = RescueReportingManager(comms=comms, registry=reg, dry_run=True, enable_live_emitter=False)
        d_short = dry_mgr.process_submission(entry, pose.x, pose.z, stationary_s=0.4, sim_time_s=1.0)
        self.assertFalse(d_short.eligible)
        self.assertIn("stationary_unmet", d_short.reason)

        # Out-of-range (>0.09 m) denied strictly via evaluate_entry before dry-run submission
        d_far = dry_mgr.evaluate_entry(entry, pose.x, pose.z + 0.05, stationary_s=1.5, sim_time_s=1.5)
        self.assertFalse(d_far.eligible)
        self.assertIn("outside_9cm_radius", d_far.reason)

        d_ok = dry_mgr.process_submission(entry, pose.x, pose.z, stationary_s=1.1, sim_time_s=2.0)
        self.assertTrue(d_ok.eligible)
        self.assertTrue(d_ok.dry_run)
        self.assertFalse(d_ok.transmitted)
        self.assertIsNotNone(d_ok.packet_bytes)
        self.assertEqual(len(d_ok.packet_bytes), 9)
        ux, uz, uc = struct.unpack("i i c", d_ok.packet_bytes)
        self.assertEqual((ux, uz, uc), (entry.x_cm, entry.z_cm, b"H"))
        self.assertEqual(len(emitter.packets), 0)

        # Second dry-run attempt on same entry is suppressed as duplicate
        d_dup_dry = dry_mgr.process_submission(entry, pose.x, pose.z, stationary_s=1.5, sim_time_s=5.0)
        self.assertFalse(d_dup_dry.eligible)
        self.assertIn("duplicate", d_dup_dry.reason)

        # Mocked non-dry-run emitter sends exact 9B packet ONCE and prevents duplicate retries
        mock_mgr = RescueReportingManager(comms=comms, registry=reg, dry_run=False, enable_live_emitter=True)
        d_sent = mock_mgr.process_submission(entry, pose.x, pose.z, stationary_s=1.2, sim_time_s=3.0)
        self.assertTrue(d_sent.transmitted)
        self.assertEqual(len(emitter.packets), 1)
        self.assertEqual(entry.status, RegistryStatus.TRANSMITTED)

        # Retry attempt immediately suppressed (duplicate prevention)
        d_dup = mock_mgr.process_submission(entry, pose.x, pose.z, stationary_s=1.5, sim_time_s=10.0)
        self.assertFalse(d_dup.eligible)
        self.assertEqual(len(emitter.packets), 1)

    def test_offline_suite_and_passive_live_perception_runner_send_zero_reports(self) -> None:
        off_summary = run_phase5_perception_offline_test(RobotLogger(level="ERROR"))
        self.assertEqual(off_summary["live_reports_sent"], 0)
        self.assertTrue(off_summary["dry_run_packet_verified"])
        self.assertGreaterEqual(off_summary["victim_accuracy"], 0.85)
        self.assertEqual(off_summary["cognitive_fp"], 0)
        self.assertLess(off_summary["localization_error_m"], 0.015)

        emitter = _MockEmitter()
        cam_img = render_synthetic_victim_scene("H", "official", card_px=17)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": emitter,
            "camera_centre": _MockCamera("camera_centre", cam_img, fov=1.000),
            "ps0": _MockDist("ps0", 0.04),
            "ps7": _MockDist("ps7", 0.04),
            "ps2": _MockDist("ps2", 0.04),
            "ps5": _MockDist("ps5", 0.04),
        }
        hal = RobotHAL(robot=_MockRobot(devs), params=RobotParameters(), logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        localizer = RobotLocalizer(hal, sensors)
        from rescue_bot.terrain import TerrainClassifier
        from rescue_bot.kinematics import MotionController
        from rescue_bot.watchdog import AntiLopWatchdog

        terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

        out_dir = Path("debug") / "_test_phase5_bcd_out"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            res = run_phase5_perception_test(
                hal=hal,
                sensors=sensors,
                localizer=localizer,
                terrain=terrain,
                motion=motion,
                comms=comms,
                watchdog=watchdog,
                logger=RobotLogger(level="ERROR"),
                out_dir=str(out_dir),
                max_explore_sim_s=1.0,
                print_ascii_map=False,
            )
            self.assertEqual(res["live_reports_transmitted"], 0)
            self.assertFalse(res["exit_command_transmitted"])
            # Only optional GameInfo 'G' request is ever allowed on emitter during exploration; zero 9B victim/1B 'E'
            for pkt in emitter.packets:
                self.assertEqual(len(pkt), 1)
                self.assertEqual(pkt, b"G")
            self.assertTrue((out_dir / "perception_summary.json").is_file())
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir)


if __name__ == "__main__":
    unittest.main()
