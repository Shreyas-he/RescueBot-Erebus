"""Automated regression tests for Batch 2: boundary fixes, Phase 5E rescue, Phase 5F & Phase 6 map."""

import math
from pathlib import Path
import shutil
import struct
import unittest

import cv2
import numpy as np

from rescue_bot.camera import CameraMetadata, CapturedCameraFrame
from rescue_bot.cognitive_recognition import CognitiveRecognizer
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase6_autonomous_rescue
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_cognitive_scene, render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.victim_recognition import VictimRecognizer
from rescue_bot.watchdog import AntiLopWatchdog


def _frame(bgr: np.ndarray, cam: str = "camera_centre", fov: float = 1.0, yaw_off: float = 0.0, ts: float = 0.0) -> CapturedCameraFrame:
    h, w = bgr.shape[:2]
    return CapturedCameraFrame(
        camera_name=cam, width=w, height=h, timestamp_s=ts, fov_rad=fov,
        yaw_offset_rad=yaw_off, bgra=None, bgr=bgr, valid=True, error=None,
    )


class _MockDev:
    def __init__(self, name: str) -> None:
        self.name = name

    def getName(self) -> str:
        return self.name

    def enable(self, _dt: int) -> None:
        pass


class _MockMotor(_MockDev):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.vel = 0.0

    def setPosition(self, _p: float) -> None:
        pass

    def setVelocity(self, v: float) -> None:
        self.vel = float(v)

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
    def __init__(self, name: str, val: float = 0.25) -> None:
        super().__init__(name)
        self.val = val

    def getValue(self) -> float:
        return self.val


class _MockCamera(_MockDev):
    def __init__(self, name: str, bgr: np.ndarray, fov: float = 1.0) -> None:
        super().__init__(name)
        self.h, self.w = bgr.shape[:2]
        self.fov = fov
        bgra = np.dstack([bgr, np.full((self.h, self.w), 255, dtype=np.uint8)])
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
        # Integrate basic differential drive onto mock GPS & encoders when driven
        lm = self.devices.get("left wheel motor")
        rm = self.devices.get("right wheel motor")
        gps = self.devices.get("gps")
        imu = self.devices.get("inertial_unit")
        if isinstance(lm, _MockMotor) and isinstance(rm, _MockMotor) and isinstance(gps, _MockGPS) and isinstance(imu, _MockIMU):
            dt_s = dt_ms / 1000.0
            r = 0.020
            axle = 0.052
            vl = lm.vel * r
            vr = rm.vel * r
            v = 0.5 * (vl + vr)
            w = (vr - vl) / axle
            imu.rpy[2] = math.atan2(math.sin(imu.rpy[2] + w * dt_s), math.cos(imu.rpy[2] + w * dt_s))
            gps.pos[0] += (-math.sin(imu.rpy[2])) * v * dt_s
            gps.pos[2] += (-math.cos(imu.rpy[2])) * v * dt_s
            le = self.devices.get("left wheel sensor")
            re = self.devices.get("right wheel sensor")
            if isinstance(le, _MockEncoder):
                le.val += lm.vel * dt_s
            if isinstance(re, _MockEncoder):
                re.val += rm.vel * dt_s
        return 0


class Batch2RegressionTests(unittest.TestCase):
    def test_camera_boundary_safety_across_all_four_edges_and_resolutions(self) -> None:
        cr = CognitiveRecognizer()
        vr = VictimRecognizer()
        target_hi = np.zeros((100, 100, 3), dtype=np.uint8)
        cols = [(0, 0, 255), (0, 255, 255), (0, 255, 0), (0, 255, 255), (0, 255, 255)]
        for idx, c in enumerate(cols):
            cv2.circle(target_hi, (50, 50), 48 - idx * 9, c, -1)

        for res_w, res_h in ((64, 40), (64, 64)):
            patch = cv2.resize(target_hi, (18, 18), interpolation=cv2.INTER_AREA)
            # Place target overlapping Left (x<0), Right (x=res_w-1), Top (y<0), Bottom (y=res_h-1)
            placements = [
                (-6, (res_h - 18) // 2),          # Left edge clipped
                (res_w - 11, (res_h - 18) // 2),  # Right edge clipped (exact index 64 trigger)
                ((res_w - 18) // 2, -6),          # Top edge clipped
                ((res_w - 18) // 2, res_h - 11),  # Bottom edge clipped
            ]
            for ox, oy in placements:
                canvas = np.full((res_h, res_w, 3), (94, 112, 55), dtype=np.uint8)
                for py in range(18):
                    for px in range(18):
                        dx, dy = ox + px, oy + py
                        if 0 <= dx < res_w and 0 <= dy < res_h:
                            canvas[dy, dx] = patch[py, px]
                # Must never raise IndexError
                ca, crj = cr.detect_frame(_frame(canvas))
                va, vrj = vr.detect_frame(_frame(canvas))
                self.assertIsInstance(ca, list)
                self.assertIsInstance(crj, list)
                self.assertIsInstance(va, list)
                self.assertIsInstance(vrj, list)

    def test_floor_corner_false_positive_elimination_and_weighted_cognitive_stability(self) -> None:
        vr = VictimRecognizer()
        # Reproduce exact live T-0001 diagonal floor/trap corner artifact at bottom-right (56, 34, 8, 6)
        canvas = np.full((40, 64, 3), (30, 30, 30), dtype=np.uint8)
        canvas[34:, 56:] = (192, 192, 192)
        for dy in range(6):
            canvas[34 + dy, 56 : 56 + min(8, dy + 1)] = (30, 30, 30)
        va, _ = vr.detect_frame(_frame(canvas))
        self.assertEqual(va, [])

        # Weighted voting: 4 strong well-resolved 'C' observations outweigh 2 weak oblique 'O' outliers
        reg = TargetRegistry(confirm_observations=2)
        loc = TargetLocalizer()
        pose = PoseEstimate(
            x=0.0, y=0.0, z=0.0, yaw_rad=0.0, start_x=0.0, start_y=0.0, start_z=0.0,
            start_yaw_rad=0.0, distance_from_start_m=0.0, odometry_total_m=0.0,
            heading_source="inertial_unit", teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.0,
        )
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)

        for i in range(2):
            weak_o = VisualDetection(
                "camera_right", "cognitive_target", "YYRBB", "O", 0.62, (19, 15, 6, 9), (0.0, 0.0), 54, 9,
                timestamp_s=1.0 + i * 0.1, diagnostics={"ellipse_aspect": 0.50},
            )
            est_o = loc.localize_detection(weak_o, meta, pose)
            reg.update(weak_o, est_o, pose.x, pose.z)

        for i in range(4):
            strong_c = VisualDetection(
                "camera_centre", "cognitive_target", "YYRBG", "C", 0.92, (24, 12, 16, 16), (0.0, 0.0), 256, 16,
                timestamp_s=1.3 + i * 0.1, diagnostics={"ellipse_aspect": 0.95},
            )
            est_c = loc.localize_detection(strong_c, meta, pose)
            entry = reg.update(strong_c, est_c, pose.x, pose.z)

        self.assertEqual(entry.report_code, "C")
        self.assertEqual(entry.status, RegistryStatus.CONFIRMED)

    def test_victim_localization_maze_wall_raycast_and_sensor_corroboration(self) -> None:
        loc = TargetLocalizer("default_epuck")
        maze = MazeMap(origin_x=0.0, origin_z=0.0, tile_size_m=0.120)
        # Confirmed wall between tile (0,-1) and (0,-2) sits at z = -0.180 + 0.005 = -0.175m face
        # With robot at (0,0) and camera at z=-0.035m, distance to wall is 0.140m (pinhole 8px is ~0.117m -> corroborated)
        wall_obs = DirectionReading(0.055, "wall", True, False, 1.0)
        maze.record_edge_observation((0, -1), CardinalDirection.NORTH, wall_obs, force_confirm=True)

        pose = PoseEstimate(
            x=0.0, y=0.0, z=0.0, yaw_rad=0.0, start_x=0.0, start_y=0.0, start_z=0.0,
            start_yaw_rad=0.0, distance_from_start_m=0.0, odometry_total_m=0.0,
            heading_source="inertial_unit", teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.0,
        )
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.80, (28, 16, 8, 8), (0.0, 0.0), 64, 8, 1.0)
        est_wall = loc.localize_detection(det, meta, pose, sensors=None, maze_map=maze)
        self.assertIn("maze_wall", est_wall.range_source)
        self.assertLess(est_wall.position_uncertainty_m, 0.030)

    def test_safe_rescue_approach_unreachable_abort_and_dry_run_vs_live_opt_in(self) -> None:
        emitter = _MockEmitter()
        cam_bgr = render_synthetic_victim_scene("H", "official", card_px=20)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": emitter,
            "camera_centre": _MockCamera("camera_centre", cam_bgr, fov=1.0),
            "ps0": _MockDist("ps0", 0.045),
            "ps7": _MockDist("ps7", 0.045),
            "ps2": _MockDist("ps2", 0.20),
            "ps5": _MockDist("ps5", 0.20),
        }
        hal = RobotHAL(robot=_MockRobot(devs), params=RobotParameters(), logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        maze = MazeMap()
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        # Trap marked at (-2, 0) so unreachable targets there are rejected cleanly
        maze.mark_trap((-2, 0), from_tile=(0, 0))
        planner = PathPlanner()
        obs = ObstacleObserver(hal, sensors)

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )

        # Register confirmed reachable victim at (0.0, -0.075) directly ahead of robot at (0,0)
        pose = localizer.update()
        meta = coord.camera_acq.get_metadata("camera_centre")
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.90, (22, 10, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est = coord.target_localizer.localize_detection(det, meta, pose, sensors=sensors)
        coord.registry.update(det, est, pose.x, pose.z)
        coord.registry.update(det, est, pose.x, pose.z)

        # Unreachable trap-tile target must not be approached
        det_trap = VisualDetection("camera_centre", "victim", "S", "S", 0.90, (22, 10, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est_trap = TargetLocalizer().localize_detection(
            det_trap, meta,
            PoseEstimate(-0.24, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        )
        coord.registry.update(det_trap, est_trap, pose.x, pose.z)
        coord.registry.update(det_trap, est_trap, pose.x, pose.z)

        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 120.0, 20.0)
        self.assertEqual(out.outcome, "dry_run_ready")
        self.assertFalse(out.transmitted)
        self.assertEqual(len(emitter.packets), 0)

        # No unreachable trap target was selected
        out2 = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 120.0, 20.0)
        self.assertEqual(out2.outcome, "none")

        # Now test explicit live opt-in coordinator sending exact 9B packet once
        coord_live = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=False, enable_live_emitter=True,
        )
        coord_live.registry.update(det, est, pose.x, pose.z)
        coord_live.registry.update(det, est, pose.x, pose.z)
        out_live = coord_live.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 120.0, 20.0)
        self.assertEqual(out_live.outcome, "reported")
        self.assertTrue(out_live.transmitted)
        vict_pkts = [p for p in emitter.packets if len(p) == 9]
        self.assertEqual(len(vict_pkts), 1)
        ux, uz, uc = struct.unpack("i i c", vict_pkts[0])
        self.assertEqual(uc, b"H")

    def test_phase6_official_map_matrix_encoding_and_integrated_dry_run_mode(self) -> None:
        maze = MazeMap(origin_x=0.0, origin_z=0.0, tile_size_m=0.120)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.SWAMP)
        maze.mark_trap((1, 0), from_tile=(0, 0))
        maze.record_edge_observation((0, 0), CardinalDirection.SOUTH, DirectionReading(0.055, "wall", True, False, 1.0), force_confirm=True)
        maze.record_edge_observation((0, 0), CardinalDirection.WEST, DirectionReading(0.055, "wall", True, False, 1.0), force_confirm=True)

        reg = TargetRegistry(confirm_observations=2)
        pose = PoseEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.90, (22, 10, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est = TargetLocalizer().localize_detection(det, meta, pose)
        reg.update(det, est, pose.x, pose.z)
        reg.update(det, est, pose.x, pose.z)

        matrix = maze.to_official_answer_matrix(target_entries=reg.entries())
        # Matrix dimensions: 2 z-tiles * 4 + 1 = 9 rows, 2 x-tiles * 4 + 1 = 9 cols
        self.assertEqual(len(matrix), 9)
        self.assertEqual(len(matrix[0]), 9)
        flat = [cell for row in matrix for cell in row]
        self.assertIn("5", flat)  # Start tile
        self.assertIn("3", flat)  # Swamp
        self.assertIn("2", flat)  # Trap
        self.assertIn("1", flat)  # Confirmed wall
        self.assertIn("H", flat)  # Confirmed victim placed on matrix

        payload, shape = SupervisorComms.pack_map_matrix(matrix)
        self.assertEqual(shape, (9, 9))
        r_hdr, c_hdr = struct.unpack("2i", payload[:8])
        self.assertEqual((r_hdr, c_hdr), (9, 9))

        # Verify integrated Phase 6 dry-run runner transmits ZERO report/map/exit packets
        emitter = _MockEmitter()
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": emitter,
            "camera_centre": _MockCamera("camera_centre", render_synthetic_victim_scene("H", "official", 16), fov=1.0),
            "ps0": _MockDist("ps0", 0.04),
            "ps7": _MockDist("ps7", 0.04),
            "ps2": _MockDist("ps2", 0.04),
            "ps5": _MockDist("ps5", 0.04),
        }
        hal = RobotHAL(robot=_MockRobot(devs), params=RobotParameters(), logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

        out_dir = Path("debug") / "_test_batch2_rescue_dry"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            summary = run_phase6_autonomous_rescue(
                hal=hal, sensors=sensors, localizer=localizer, terrain=terrain,
                motion=motion, comms=comms, watchdog=watchdog,
                logger=RobotLogger(level="ERROR"),
                dry_run=True, enable_live_scoring=True,  # dry_run=True must dominate and block all live sends!
                out_dir=str(out_dir), max_explore_sim_s=1.0, print_ascii_map=False,
            )
            self.assertEqual(summary.live_reports_sent, 0)
            self.assertFalse(summary.live_map_submitted)
            self.assertFalse(summary.live_exit_sent)
            self.assertTrue((out_dir / "rescue_summary.json").is_file())
            for pkt in emitter.packets:
                self.assertEqual(pkt, b"G")
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir)


if __name__ == "__main__":
    unittest.main()
