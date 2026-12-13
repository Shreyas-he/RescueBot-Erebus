"""Automated regression tests for Batch 3: geometry rescue, deferral/scheduling, Phase 7A, map audit."""

import math
from pathlib import Path
import struct
import unittest

import numpy as np

from rescue_bot.camera import CameraMetadata
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog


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


def _build_rig(devs: dict[str, object]):
    hal = RobotHAL(robot=_MockRobot(devs), params=RobotParameters(), logger=RobotLogger(level="ERROR"))
    sensors = SensorSuite(hal)
    comms = SupervisorComms(hal)
    localizer = RobotLocalizer(hal, sensors)
    terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
    motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
    obs = ObstacleObserver(hal, sensors)
    maze = MazeMap()
    planner = PathPlanner()
    return hal, sensors, comms, localizer, terrain, motion, obs, maze, planner


class Batch3RegressionTests(unittest.TestCase):
    def test_alternative_approach_and_deferral_reconsideration(self) -> None:
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": _MockEmitter(),
            "camera_centre": _MockCamera("camera_centre", render_synthetic_victim_scene("H", "official", 16), fov=1.0),
            "ps0": _MockDist("ps0", 0.20),
            "ps7": _MockDist("ps7", 0.20),
            "ps1": _MockDist("ps1", 0.20),
            "ps6": _MockDist("ps6", 0.20),
            "ps2": _MockDist("ps2", 0.20),
            "ps5": _MockDist("ps5", 0.20),
        }
        hal, sensors, comms, localizer, terrain, motion, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (0, -1))
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, DirectionReading(0.20, "open", False, True, 1.0), force_confirm=True)

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        # Register confirmed target at (-0.06, -0.18) reachable from (0,-1) and (-1,-1)
        reg = coord.registry
        pose_ref = PoseEstimate(-0.06, 0.0, -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.85, (22, 10, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est = TargetLocalizer().localize_detection(det, meta, pose_ref)
        entry = reg.update(det, est, 0.0, 0.0)
        entry = reg.update(det, est, 0.0, 0.0)

        # Simulate first failed attempt from (0, -1) -> deferred
        reg.mark_deferred(entry.target_id, failed_tile=(0, -1), current_visited_count=maze.visited_count(), sim_time_s=float(hal.get_time()), reason="outside_9cm_radius", cooldown_s=8.0)
        self.assertEqual(entry.rescue_state_outcome, "deferred")
        self.assertIn((0, -1), entry.failed_approach_tiles)

        # Immediately while cooldown active & no new tile explored, scheduler skips it cleanly
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, 120.0, 20.0))

        # After exploration visits new alternative tile (-1, -1) with open edge from (0, -1), target becomes eligible again!
        maze.mark_visited((-1, -1), TerrainType.NORMAL)
        maze.mark_traversal_success((0, -1), (-1, -1))
        maze.record_edge_observation((0, -1), CardinalDirection.WEST, DirectionReading(0.20, "open", False, True, 1.0), force_confirm=True)
        picked = coord._pick_next_target((0, 0), CardinalDirection.NORTH, 120.0, 20.0)
        self.assertIsNotNone(picked)
        _, chosen_tile, _ = picked
        # Must pick alternative untried (-1, -1) instead of repeating failed (0, -1)
        self.assertEqual(chosen_tile, (-1, -1))

    def test_confirmed_victim_scheduling_reward_and_time_budget_gating(self) -> None:
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
        }
        hal, sensors, comms, localizer, terrain, motion, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        pose = localizer.update()
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        # Confirmed victim ('H', 0.56 conf) at same spot -> allowed for close-range verification above 8s margin
        det_v = VisualDetection("camera_centre", "victim", "H", "H", 0.56, (22, 10, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est_v = TargetLocalizer().localize_detection(det_v, meta, pose)
        coord.registry.update(det_v, est_v, pose.x, pose.z)
        coord.registry.update(det_v, est_v, pose.x, pose.z)

        # With 12s margin above return reserve (< old 22s cliff!), scheduler STILL schedules nearby T-0004 style victim!
        self.assertIsNotNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, remaining_budget_s=32.0, return_reserve_s=20.0))
        # When margin < 8s, time budget protects safe return-to-start!
        self.assertIsNone(coord._pick_next_target((0, 0), CardinalDirection.NORTH, remaining_budget_s=25.0, return_reserve_s=20.0))

        # Cognitive (+20 bonus) prioritized over Victim (+10 bonus) when equidistant and similar confidence
        det_c = VisualDetection("camera_centre", "cognitive_target", "BYYRY", "P", 0.88, (18, 8, 28, 28), (0.0, 0.0), 784, 28, 1.1)
        est_c = TargetLocalizer().localize_detection(det_c, meta, pose)
        coord.registry.update(det_c, est_c, pose.x, pose.z)
        coord.registry.update(det_c, est_c, pose.x, pose.z)
        picked = coord._pick_next_target((0, 0), CardinalDirection.NORTH, 120.0, 20.0)
        self.assertIsNotNone(picked)
        self.assertEqual(picked[0].category, "cognitive_target")

    def test_rescue_close_creep_handles_0_047m_diag_safely_but_blocks_genuine_wall(self) -> None:
        # Case A: diag=0.047m, front=0.106m (exact T-0001 live condition) -> safely advances ~0.032m
        devs_open = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "ps0": _MockDist("ps0", 0.106),
            "ps7": _MockDist("ps7", 0.106),
            "ps1": _MockDist("ps1", 0.047),
            "ps6": _MockDist("ps6", 0.095),
        }
        hal_o, sensors_o, comms_o, loc_o, ter_o, mot_o, obs_o, maze_o, pln_o = _build_rig(devs_open)
        coord_o = RescueCoordinator(hal_o, sensors_o, loc_o, ter_o, mot_o, obs_o, maze_o, pln_o, comms_o, RobotLogger(level="ERROR"), dry_run=True)
        coord_o._safe_close_range_creep(0.0, 0.035)
        self.assertGreater(abs(loc_o.update().z), 0.015)

        # Case B: genuine front wall (0.045m) or extreme corner pinch (0.025m) -> stays stopped!
        devs_blocked = dict(devs_open)
        devs_blocked["gps"] = _MockGPS()
        devs_blocked["inertial_unit"] = _MockIMU()
        devs_blocked["left wheel motor"] = _MockMotor("left wheel motor")
        devs_blocked["right wheel motor"] = _MockMotor("right wheel motor")
        devs_blocked["left wheel sensor"] = _MockEncoder("left wheel sensor")
        devs_blocked["right wheel sensor"] = _MockEncoder("right wheel sensor")
        devs_blocked["ps1"] = _MockDist("ps1", 0.025)
        hal_b, sensors_b, comms_b, loc_b, ter_b, mot_b, obs_b, maze_b, pln_b = _build_rig(devs_blocked)
        coord_b = RescueCoordinator(hal_b, sensors_b, loc_b, ter_b, mot_b, obs_b, maze_b, pln_b, comms_b, RobotLogger(level="ERROR"), dry_run=True)
        coord_b._safe_close_range_creep(0.0, 0.035)
        self.assertAlmostEqual(loc_b.update().z, 0.0, places=4)

    def test_phase7a_corridor_and_map_matrix_audit_consistency(self) -> None:
        normal_floor_1x1 = np.full((1, 1, 3), 249, dtype=np.uint8)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "colour_sensor": _MockCamera("colour_sensor", normal_floor_1x1, fov=1.0),
            "ps0": _MockDist("ps0", 0.25),
            "ps7": _MockDist("ps7", 0.25),
            "ps1": _MockDist("ps1", 0.09),
            "ps6": _MockDist("ps6", 0.09),
            "ps2": _MockDist("ps2", 0.06),
            "ps5": _MockDist("ps5", 0.06),
        }
        hal, sensors, comms, loc, ter, mot, obs, maze, pln = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((0, -1), TerrainType.CHECKPOINT)
        maze.mark_visited((0, -2), TerrainType.PASSAGE_BLUE)
        maze.record_edge_observation((0, 0), CardinalDirection.SOUTH, DirectionReading(0.055, "wall", True, False, 1.0), force_confirm=True)
        maze.mark_subtile_obstacle(0.03, -0.27)  # Interior obstacle in tile (0, -2)

        # Register confirmed target sitting cleanly on (0, -2) North wall (z = -0.300m)
        reg = TargetRegistry(confirm_observations=2)
        pose = PoseEstimate(0.0, 0.0, -0.18, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        det = VisualDetection("camera_centre", "cognitive_target", "BYYRY", "P", 0.90, (18, 8, 28, 28), (0.0, 0.0), 784, 28, 1.0)
        est = TargetLocalizer().localize_detection(det, meta, pose)
        reg.update(det, est, pose.x, pose.z)
        reg.update(det, est, pose.x, pose.z)

        mat = maze.to_official_answer_matrix(target_entries=reg.entries())
        self.assertEqual(len(mat), 3 * 4 + 1)
        self.assertEqual(len(mat[0]), 1 * 4 + 1)
        flat = [c for row in mat for c in row]
        self.assertIn("5", flat)
        self.assertIn("4", flat)
        self.assertIn("b", flat)
        self.assertIn("x", flat)
        self.assertIn("P", flat)
        payload, shape = SupervisorComms.pack_map_matrix(mat)
        self.assertEqual(shape, (13, 5))
        r, c = struct.unpack("2i", payload[:8])
        self.assertEqual((r, c), (13, 5))

        # Verify Phase 7A open straight corridor speed calculation stays safely below max_wheel_speed
        exp = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            comms=comms, watchdog=AntiLopWatchdog(hal, sensors, loc, ter, mot, comms),
            logger=RobotLogger(level="ERROR"), observer=obs, maze=maze, planner=pln,
        )
        spd, inc = exp._compute_bounded_speed_and_mode(0.120)
        self.assertLessEqual(spd, hal.params.max_wheel_speed_rad_s)
        self.assertGreaterEqual(spd, 4.5)
        self.assertFalse(inc)


if __name__ == "__main__":
    unittest.main()
