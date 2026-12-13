"""Automated regression tests for Phase 7C: custom_robot_2950 LiDAR, IMU, kinematics & camera fusion."""

import math
from pathlib import Path
import unittest

import numpy as np

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.hal import RobotHAL, audit_hal_against_custom_config, validate_custom_robot_config
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_custom_diagnostics_test, run_custom_lidar_test
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_cognitive_scene, render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.terrain import TerrainClassifier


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
    def __init__(self, x: float = 0.0, z: float = 0.0) -> None:
        super().__init__("gps")
        self.pos = [x, 0.0, z]

    def getValues(self):
        return list(self.pos)


class _MockIMU(_MockDev):
    def __init__(self, yaw: float = 0.0) -> None:
        super().__init__("inertial_unit")
        self.rpy = [0.0, 0.0, yaw]
        self.fail_nan = False

    def getRollPitchYaw(self):
        if self.fail_nan:
            return [float("nan"), float("nan"), float("nan")]
        return list(self.rpy)


class _MockLidar(_MockDev):
    def __init__(self, resolution: int = 512, layers: int = 4) -> None:
        super().__init__("lidar")
        self.res = resolution
        self.layers = layers
        self.fov = 2.0 * math.pi
        self.min_r = 0.01
        self.max_r = 1.0
        self.layer_ranges = {i: [self.max_r] * self.res for i in range(layers)}

    def getNumberOfLayers(self) -> int:
        return self.layers

    def getMinRange(self) -> float:
        return self.min_r

    def getMaxRange(self) -> float:
        return self.max_r

    def getFov(self) -> float:
        return self.fov

    def set_ray(self, angle_deg: float, dist_m: float, layer: int = 2, half_span_deg: float = 4.0) -> None:
        target_rad = math.radians(angle_deg)
        for idx in range(self.res):
            rel = (self.fov / 2.0) - (idx / (self.res - 1)) * self.fov
            if abs(math.atan2(math.sin(rel - target_rad), math.cos(rel - target_rad))) <= math.radians(half_span_deg):
                self.layer_ranges[layer][idx] = dist_m

    def getLayerRangeImage(self, layer: int):
        return list(self.layer_ranges[layer])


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
        return 0.0045

    def getSamplingPeriod(self) -> int:
        return 32

    def getImage(self) -> bytes:
        return self.raw


class _MockEmitter(_MockDev):
    def __init__(self) -> None:
        super().__init__("emitter")
        self.sent: list[bytes] = []

    def send(self, data: bytes) -> int:
        self.sent.append(bytes(data))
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
        lm = self.devices.get("wheel1 motor")
        rm = self.devices.get("wheel2 motor")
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
            le = self.devices.get("wheel1 sensor")
            re = self.devices.get("wheel2 sensor")
            if isinstance(le, _MockEncoder):
                le.val += lm.vel * dt_s
            if isinstance(re, _MockEncoder):
                re.val += rm.vel * dt_s
        return 0


def _custom_2950_devs(lidar: _MockLidar | None = None):
    floor_bgr = np.full((1, 1, 3), 249, dtype=np.uint8)
    cam_bgr = render_synthetic_cognitive_scene("BYYRY", 32)
    # Pad to 64x64 matching custom_robot_2950.json cameras
    if cam_bgr.shape[:2] != (64, 64):
        cam64 = np.full((64, 64, 3), (40, 40, 40), dtype=np.uint8)
        cam64[12:52, :64] = cam_bgr
        cam_bgr = cam64
    devs = {
        "wheel1 motor": _MockMotor("wheel1 motor"),
        "wheel2 motor": _MockMotor("wheel2 motor"),
        "wheel1 sensor": _MockEncoder("wheel1 sensor"),
        "wheel2 sensor": _MockEncoder("wheel2 sensor"),
        "lidar": lidar or _MockLidar(),
        "gps": _MockGPS(),
        "inertial_unit": _MockIMU(),
        "colour_sensor": _MockCamera("colour_sensor", floor_bgr, fov=1.0),
        "camera_left": _MockCamera("camera_left", cam_bgr, fov=0.84),
        "camera_right": _MockCamera("camera_right", cam_bgr, fov=0.84),
        "emitter": _MockEmitter(),
    }
    return devs


class Phase7CCustomRobotTests(unittest.TestCase):
    def test_custom_config_legality_and_hal_audit(self) -> None:
        cfg_path = Path("robot_config") / "custom_robot_2950.json"
        self.assertTrue(cfg_path.is_file())
        val = validate_custom_robot_config(str(cfg_path))
        self.assertTrue(val.valid)
        self.assertEqual(val.total_cost, 2950)
        self.assertEqual(val.budget, 3000)

        devs = _custom_2950_devs()
        hal = RobotHAL(_MockRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        audit, missing = audit_hal_against_custom_config(hal, str(cfg_path))
        self.assertTrue(audit.valid)
        self.assertEqual(missing, [])
        self.assertEqual(hal.capabilities.profile, "custom_lidar_imu")
        self.assertEqual(hal.capabilities.camera_names, ["camera_left", "camera_right"])

    def test_lidar_geometry_nan_filtering_and_footprint_corridor(self) -> None:
        lidar = _MockLidar()
        # 1. Corridor walls at +-0.055m (90 deg left, -90 deg right) + far open front = 0.28m -> front corridor CLEAR
        lidar.set_ray(90.0, 0.055, half_span_deg=12.0)
        lidar.set_ray(-90.0, 0.055, half_span_deg=12.0)
        lidar.set_ray(0.0, 0.28, half_span_deg=10.0)
        # Inject +inf in back -> open (1.0m), inject NaN on front-left diagonal ray -> must NOT read 1.0m
        lidar.set_ray(180.0, float("inf"), half_span_deg=6.0)
        lidar.set_ray(38.0, float("nan"), half_span_deg=2.0)

        devs = _custom_2950_devs(lidar=lidar)
        hal = RobotHAL(_MockRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        obs_ctrl = ObstacleObserver(hal, sensors)
        obs = obs_ctrl.observe()

        self.assertEqual(obs.source, "lidar")
        self.assertAlmostEqual(obs.left.distance_m or 0.0, 0.055, places=3)
        self.assertAlmostEqual(obs.right.distance_m or 0.0, 0.055, places=3)
        self.assertAlmostEqual(obs.back.distance_m or 0.0, 1.0, places=3)
        self.assertGreater(obs.front.distance_m or 0.0, 0.20)
        self.assertFalse(obs.front.is_blocked)

        # 2. If entire front sector returns NaN/invalid, corridor_clearance MUST return None and block conservatively!
        lidar.set_ray(0.0, float("nan"), half_span_deg=60.0)
        scan = sensors.read_lidar()
        self.assertIsNotNone(scan)
        self.assertGreater(scan.invalid_ray_count(), 0)
        self.assertIsNone(scan.get_corridor_clearance(0.0, half_width_m=0.040, max_angle_deg=55.0))

        # MotionController blocks conservatively rather than driving blind into an invalid LiDAR front sector
        mot = MotionController(hal, sensors, RobotLocalizer(hal, sensors), TerrainClassifier(sensors))
        res = mot.move_distance(0.10, stop_on_obstacle=True)
        self.assertFalse(res.success)
        self.assertIn("invalid_lidar_sector", res.reason)

    def test_imu_localization_fallback_and_disagreement_detection(self) -> None:
        devs = _custom_2950_devs()
        hal = RobotHAL(_MockRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        loc = RobotLocalizer(hal, sensors)
        mot = MotionController(hal, sensors, loc, TerrainClassifier(sensors))

        # Turn +90 deg left on IMU, then verify clean heading + no jump if IMU suddenly drops to NaN
        hal.step()
        turn90 = mot.turn_left_deg(90.0)
        self.assertTrue(turn90.success)
        p_imu = loc.update()
        self.assertAlmostEqual(p_imu.yaw_deg, 90.0, delta=2.0)

        # Disconnect IMU mid-run (NaN) -> falls back to wheel encoders keeping ~90 deg without jump!
        devs["inertial_unit"].fail_nan = True  # type: ignore[attr-defined]
        hal.step()
        p_fb = loc.update()
        self.assertEqual(p_fb.heading_source, "encoders")
        self.assertAlmostEqual(p_fb.yaw_deg, p_imu.yaw_deg, delta=3.0)

        # Re-enable IMU and inject synthetic >30 deg step jump without wheel motion -> disagreement detected
        devs["inertial_unit"].fail_nan = False  # type: ignore[attr-defined]
        devs["inertial_unit"].rpy[2] = p_imu.yaw_rad  # type: ignore[attr-defined]
        hal.step()
        devs["inertial_unit"].rpy[2] = wrap = math.atan2(math.sin(p_imu.yaw_rad + math.radians(35.0)), math.cos(p_imu.yaw_rad + math.radians(35.0)))  # type: ignore[attr-defined]
        hal.step()
        self.assertGreaterEqual(loc.heading_disagreement_count, 1)
        self.assertAlmostEqual(loc.update().yaw_rad, wrap, places=2)

    def test_custom_2cam_lidar_localization_alignment_and_modes_zero_transmissions(self) -> None:
        lidar = _MockLidar()
        # Wall 0.085 m ahead along +25 deg (camera_left optical axis) and straight ahead (0 deg)
        lidar.set_ray(25.0, 0.085, half_span_deg=8.0)
        lidar.set_ray(0.0, 0.082, half_span_deg=8.0)
        devs = _custom_2950_devs(lidar=lidar)
        hal = RobotHAL(_MockRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors)
        mot = MotionController(hal, sensors, loc, ter)
        maze = MazeMap()
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        logger = RobotLogger(level="ERROR")

        # 1. SensorSuite.read_lidar_sector + TargetLocalizer 2-camera LiDAR fusion
        ray_range = sensors.read_lidar_sector(center_rad=math.radians(25.0), half_width_rad=math.radians(8.0))
        self.assertIsNotNone(ray_range)
        self.assertAlmostEqual(ray_range or 0.0, 0.085, places=3)

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=ObstacleObserver(hal, sensors), maze=maze, planner=PathPlanner(),
            comms=comms, logger=logger, dry_run=True, enable_live_emitter=False,
        )
        pose = loc.update()
        meta_l = coord.camera_acq.get_metadata("camera_left")
        self.assertIsNotNone(meta_l)
        self.assertEqual(meta_l.yaw_offset_deg, 25.0)
        self.assertEqual((meta_l.width, meta_l.height), (64, 64))

        det = VisualDetection("camera_left", "victim", "H", "H", 0.90, (22, 22, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est = coord.target_localizer.localize_detection(det, meta_l, pose, sensors=sensors, maze_map=maze)
        self.assertIn("lidar_ray", est.range_source)

        # 2. Controlled Mode A (--custom-diagnostics) & Mode C (--lidar-test): zero reports, zero LoP
        diag = run_custom_diagnostics_test(hal, sensors, comms, logger)
        self.assertEqual(diag["profile"], "custom_lidar_imu")
        self.assertTrue(diag["config_valid"])
        self.assertEqual(diag["reports_sent"], 0)
        self.assertEqual(diag["lop_count"], 0)

        ltest = run_custom_lidar_test(hal, sensors, loc, comms, logger, samples=3)
        self.assertTrue(ltest["has_lidar"])
        self.assertEqual(ltest["samples"], 3)
        self.assertEqual(ltest["reports_sent"], 0)
        self.assertEqual(ltest["lop_count"], 0)
        self.assertEqual(devs["emitter"].sent, [b"G"])  # Only GameInfo query, zero target/map/exit emissions!


if __name__ == "__main__":
    unittest.main()
