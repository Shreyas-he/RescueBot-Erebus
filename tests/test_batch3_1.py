"""Automated regression tests for Batch 3.1: rescue-exploration sync, already_at_goal, weak targets."""

import math
import unittest

import numpy as np

from rescue_bot.camera import CameraMetadata, CapturedCameraFrame
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.exploration import AutonomousExplorer, NavigationState
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap, make_edge_key
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner, PlannedRoute
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.victim_recognition import VictimRecognizer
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
    def __init__(self, x: float = 0.0, z: float = 0.0) -> None:
        super().__init__("gps")
        self.pos = [x, 0.0, z]

    def getValues(self):
        return list(self.pos)


class _MockIMU(_MockDev):
    def __init__(self, yaw: float = 0.0) -> None:
        super().__init__("inertial_unit")
        self.rpy = [0.0, 0.0, yaw]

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

    def set_bgr(self, bgr: np.ndarray) -> None:
        self.h, self.w = bgr.shape[:2]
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


class _MockRobot:
    def __init__(self, devs: dict[str, object], dt_ms: int = 32, on_step=None) -> None:
        self.devices = dict(devs)
        self.dt_ms = dt_ms
        self.sim_time = 0.0
        self.on_step = on_step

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
        if (
            isinstance(lm, _MockMotor)
            and isinstance(rm, _MockMotor)
            and isinstance(gps, _MockGPS)
            and isinstance(imu, _MockIMU)
        ):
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
        if self.on_step is not None:
            self.on_step(self)
        return 0


def _build_rig(devs: dict[str, object], on_step=None):
    hal = RobotHAL(
        robot=_MockRobot(devs, on_step=on_step),
        params=RobotParameters(),
        logger=RobotLogger(level="ERROR"),
    )
    sensors = SensorSuite(hal)
    comms = SupervisorComms(hal)
    localizer = RobotLocalizer(hal, sensors)
    terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
    motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
    obs = ObstacleObserver(hal, sensors)
    maze = MazeMap()
    planner = PathPlanner()
    watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)
    return hal, sensors, comms, localizer, terrain, motion, obs, maze, planner, watchdog


def _base_devs(floor_bgr=None, cam_bgr=None, gps_x: float = 0.0, gps_z: float = 0.0) -> dict[str, object]:
    if floor_bgr is None:
        floor_bgr = np.full((1, 1, 3), 249, dtype=np.uint8)
    devs: dict[str, object] = {
        "left wheel motor": _MockMotor("left wheel motor"),
        "right wheel motor": _MockMotor("right wheel motor"),
        "left wheel sensor": _MockEncoder("left wheel sensor"),
        "right wheel sensor": _MockEncoder("right wheel sensor"),
        "gps": _MockGPS(gps_x, gps_z),
        "inertial_unit": _MockIMU(0.0),
        "colour_sensor": _MockCamera("colour_sensor", floor_bgr, fov=1.0),
        "ps0": _MockDist("ps0", 0.25),
        "ps7": _MockDist("ps7", 0.25),
        "ps1": _MockDist("ps1", 0.20),
        "ps6": _MockDist("ps6", 0.20),
        "ps2": _MockDist("ps2", 0.20),
        "ps5": _MockDist("ps5", 0.20),
        "ps3": _MockDist("ps3", 0.20),
        "ps4": _MockDist("ps4", 0.20),
    }
    if cam_bgr is not None:
        devs["camera_centre"] = _MockCamera("camera_centre", cam_bgr, fov=1.0)
    return devs


class Batch31RegressionTests(unittest.TestCase):
    def test_rescue_movement_into_unvisited_tile_syncs_maze_and_allows_continuation(self) -> None:
        """Reproduce (2,1)->(3,1) rescue move, deferral, shared MazeMap sync, return path & frontier continuation."""
        blank_wall = np.full((40, 64, 3), (40, 40, 40), dtype=np.uint8)
        devs = _base_devs(cam_bgr=blank_wall)
        hal, sensors, comms, localizer, terrain, motion, obs, maze, planner, watchdog = _build_rig(devs)

        # Build explored chain (0,0) -> (1,0) -> (2,0) -> (2,1) and open frontier (3,1) + other frontiers
        hal.step()
        maze.set_origin(0.0, 0.0)
        for a, b, d in (
            ((0, 0), (1, 0), CardinalDirection.EAST),
            ((1, 0), (2, 0), CardinalDirection.EAST),
            ((2, 0), (2, 1), CardinalDirection.SOUTH),
        ):
            maze.mark_visited(a, TerrainType.NORMAL)
            maze.mark_visited(b, TerrainType.NORMAL)
            maze.mark_traversal_success(a, b)
            maze.record_edge_observation(a, d, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)

        # Mark (3,1) as open unvisited frontier from (2,1), plus another open frontier (0,1)
        maze.record_edge_observation((2, 1), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        maze.record_edge_observation((0, 0), CardinalDirection.SOUTH, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        self.assertEqual(maze.visited_count(), 4)
        self.assertIn((3, 1), maze.get_frontiers())

        # Physically place robot at (2, 1) facing East toward (3, 1)
        wx, wz = maze.tile_to_world((2, 1))
        devs["gps"].pos = [wx, 0.0, wz]  # type: ignore[attr-defined]
        devs["inertial_unit"].rpy[2] = CardinalDirection.EAST.yaw_rad  # type: ignore[attr-defined]
        localizer.resync_from_gps()

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        # Register confirmed target beyond (3,1) with weak localization (unc=0.052m -> loc_conf=0.422 < 0.50)
        # so approach enters (3,1) then defers with low_loc_confidence when blank wall adds no visual boost.
        tx, tz = maze.tile_to_world((3, 1))
        pose_ref = PoseEstimate(tx, 0.0, tz, CardinalDirection.EAST.yaw_rad, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.72, (24, 12, 16, 16), (0.0, 0.0), 256, 16, 1.0)
        est = TargetLocalizer().localize_detection(det, meta, pose_ref)
        for _ in range(3):
            entry = coord.registry.update(det, est, wx, wz)
        entry.position_uncertainty_m = 0.052
        entry.localization_confidence = 0.422

        explorer = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            comms=comms, watchdog=watchdog, logger=RobotLogger(level="ERROR"),
            observer=obs, maze=maze, planner=planner, rescue_coordinator=coord,
            print_ascii_map=False,
        )
        explorer.current_tile = (2, 1)
        explorer.current_dir = CardinalDirection.EAST
        explorer.state = NavigationState.RESCUE_TARGET

        # Execute rescue step through AutonomousExplorer
        explorer._handle_rescue_target()

        # Verify: moved to (3,1), deferred cleanly, shared MazeMap synced (visited=5, edge traversed, return path intact)
        self.assertEqual(explorer.current_tile, (3, 1))
        self.assertEqual(maze.visited_count(), 5)
        self.assertTrue(maze.get_or_create_tile((3, 1)).visited)
        self.assertTrue(maze.was_edge_traversed((2, 1), (3, 1)))
        self.assertEqual(entry.rescue_state_outcome, "deferred")

        # Verify return-to-start connectivity from (3,1) -> (0,0) works without reconciliation hacks
        ret = planner.plan_path(maze, (3, 1), (0, 0), start_dir=explorer.current_dir, allow_goal_unvisited=False)
        self.assertTrue(ret.found)
        self.assertEqual(ret.tiles[-1], (0, 0))

        # Run OBSERVE -> SELECT_DIRECTION -> must NOT stop with already_at_goal; continues exploring!
        explorer._handle_observe()
        explorer._handle_select_direction()
        self.assertNotEqual(explorer.state, NavigationState.RETURN_TO_START)
        self.assertNotEqual(explorer.state, NavigationState.FINISHED)
        self.assertIn(explorer.state, (NavigationState.ALIGN, NavigationState.BACKTRACK))

    def test_already_at_goal_reconciliation_prevents_premature_termination(self) -> None:
        """If planner returns already_at_goal while valid frontiers remain, explorer reconciles & continues."""
        devs = _base_devs()
        hal, sensors, comms, localizer, terrain, motion, obs, maze, planner, watchdog = _build_rig(devs)
        hal.step()
        maze.set_origin(0.0, 0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((1, 0), TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (1, 0))
        maze.record_edge_observation((0, 0), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        maze.record_edge_observation((0, 0), CardinalDirection.SOUTH, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        # Robot stands at (2, 0), which was NOT marked visited yet, while (0, 1) and (2, 1) remain open
        maze.record_edge_observation((1, 0), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        maze.mark_traversal_success((1, 0), (2, 0))
        tx, tz = maze.tile_to_world((2, 0))
        devs["gps"].pos = [tx + 0.030, 0.0, tz]  # Within <=0.048m tolerance of (2,0)  # type: ignore[attr-defined]

        # Test direct find_best_frontier returning already_at_goal before explorer reconciles (2,0)
        r_before = planner.find_best_frontier(maze, (2, 0), CardinalDirection.EAST)
        self.assertTrue(r_before.found)
        self.assertEqual(r_before.reason, "already_at_goal")

        explorer = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            comms=comms, watchdog=watchdog, logger=RobotLogger(level="ERROR"),
            observer=obs, maze=maze, planner=planner, print_ascii_map=False,
        )
        explorer.current_tile = (2, 0)
        explorer.current_dir = CardinalDirection.EAST
        explorer.state = NavigationState.SELECT_DIRECTION
        explorer._handle_select_direction()

        # After reconciliation, (2,0) is visited, surroundings scanned, and valid exploration continues!
        self.assertTrue(maze.get_or_create_tile((2, 0)).visited)
        self.assertIn(explorer.state, (NavigationState.ALIGN, NavigationState.BACKTRACK))
        self.assertGreater(len(maze.get_frontiers()), 0)

    def test_weak_target_gating_floor_corner_rejection_and_deferral_retry_prevention(self) -> None:
        """Weakly localized targets (T-0001 style) and 1-tile exploration steps do NOT hijack early exploration."""
        devs = _base_devs()
        hal, sensors, comms, localizer, terrain, motion, obs, maze, planner, watchdog = _build_rig(devs)
        hal.step()
        maze.set_origin(0.0, 0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.mark_visited((1, 0), TerrainType.NORMAL)
        maze.mark_traversal_success((0, 0), (1, 0))
        maze.record_edge_observation((0, 0), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        maze.record_edge_observation((1, 0), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)

        # Verify larger corner-wedge floor artifact touching bottom+right border is rejected by VictimRecognizer
        vr = VictimRecognizer()
        wedge = np.full((40, 64, 3), (30, 30, 30), dtype=np.uint8)
        for dy in range(13):
            for dx in range(14):
                if dx + dy >= 13:
                    wedge[27 + dy, 50 + dx] = (230, 230, 230)
        va, _ = vr.detect_frame(CapturedCameraFrame("camera_centre", 64, 40, 0.0, 1.0, 0.0, None, wedge, True))
        self.assertEqual(va, [])

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        # Register T-0001-like weakly localized target (recog=0.63, loc=0.29, obs=3, unc=0.063m)
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        pose_far = PoseEstimate(0.0, 0.0, 0.0, -math.pi * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        weak_det = VisualDetection("camera_centre", "victim", "H", "H", 0.628, (54, 15, 6, 7), (0.0, 0.0), 42, 7, 1.0)
        weak_est = TargetLocalizer().localize_detection(weak_det, meta, pose_far)
        # Manually push border-clipped uncertain range ~0.063m -> loc_conf ~0.29
        for i in range(3):
            entry = coord.registry.update(weak_det, weak_est, 0.0, 0.0)
        entry.position_uncertainty_m = 0.0635
        entry.localization_confidence = 0.294

        # With open frontiers present, weak early target MUST NOT interrupt exploration
        self.assertFalse(coord.has_pending_target((1, 0), CardinalDirection.EAST, 150.0, 15.0))

        # Even if deferred once: visiting 1 unrelated tile MUST NOT wake it without new evidence/improved loc
        coord.registry.mark_deferred(entry.target_id, failed_tile=(1, 0), current_visited_count=2, sim_time_s=0.0, reason="low_loc_confidence(0.29)", cooldown_s=1.0, best_hops=1)
        maze.mark_visited((0, -1), TerrainType.NORMAL)  # visited went 2 -> 3 (1 tile!)
        hal.robot.sim_time = 20.0
        self.assertIsNone(coord._pick_next_target((1, 0), CardinalDirection.EAST, 150.0, 15.0))

        # When frontiers drop to 0 OR genuine close observations boost loc_conf >= 0.60, rescue recovers it cleanly!
        maze.record_edge_observation((1, 0), CardinalDirection.EAST, DirectionReading(0.055, "wall", True, False, 1.0), force_confirm=True)
        entry.localization_confidence = 0.72
        entry.position_uncertainty_m = 0.025
        entry.observation_count = 6
        picked = coord._pick_next_target((1, 0), CardinalDirection.EAST, 150.0, 15.0)
        self.assertIsNotNone(picked)

    def test_trap_during_rescue_and_partial_arrival_protection(self) -> None:
        """Trap encountered mid-rescue marks trap from prev_tile, backs off safely, and partial move stays unvisited."""
        devs = _base_devs()

        def _trap_on_step(robot: _MockRobot) -> None:
            # Flip colour sensor to black trap once robot enters tile (1, 0) past x >= 0.080m
            cs = robot.devices["colour_sensor"]
            if robot.devices["gps"].pos[0] >= 0.080:  # type: ignore[attr-defined]
                cs.set_bgr(np.full((1, 1, 3), 15, dtype=np.uint8))  # type: ignore[attr-defined]
            else:
                cs.set_bgr(np.full((1, 1, 3), 249, dtype=np.uint8))  # type: ignore[attr-defined]

        hal, sensors, comms, localizer, terrain, motion, obs, maze, planner, watchdog = _build_rig(
            devs, on_step=_trap_on_step
        )
        hal.step()
        maze.set_origin(0.0, 0.0)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.record_edge_observation((0, 0), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        devs["inertial_unit"].rpy[2] = CardinalDirection.EAST.yaw_rad  # type: ignore[attr-defined]
        localizer.resync_from_gps()

        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=True, enable_live_emitter=False,
        )
        # Register well-localized victim near (1,0)/(2,0) forcing 1-hop approach into trap tile (1,0)
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        pose_t = PoseEstimate(0.12, 0.0, 0.0, CardinalDirection.EAST.yaw_rad, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "inertial_unit", False, False, 1.0)
        det = VisualDetection("camera_centre", "victim", "H", "H", 0.90, (22, 10, 20, 20), (0.0, 0.0), 400, 20, 1.0)
        est = TargetLocalizer().localize_detection(det, meta, pose_t)
        for _ in range(3):
            coord.registry.update(det, est, 0.0, 0.0)

        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.EAST, 120.0, 20.0)
        self.assertEqual(out.reason, "trap_during_approach")
        self.assertIn((1, 0), maze.confirmed_traps)
        self.assertFalse(maze.get_or_create_tile((1, 0)).visited)
        self.assertEqual(out.final_tile, (0, 0))
        self.assertTrue(make_edge_key((0, 0), (1, 0)) not in maze.traversed_edges)

        # Partial arrival outside tile tolerance must NOT falsely mark destination tile visited
        devs2 = _base_devs()
        hal2, s2, c2, l2, t2, m2, o2, mz2, p2, w2 = _build_rig(devs2)
        hal2.step()
        mz2.set_origin(0.0, 0.0)
        mz2.mark_visited((0, 0), TerrainType.NORMAL)
        mz2.record_edge_observation((0, 0), CardinalDirection.EAST, DirectionReading(0.25, "open", False, True, 1.0), force_confirm=True)
        devs2["gps"].pos = [0.065, 0.0, 0.0]  # > 0.048m away from both (0,0) and (1,0)=0.120m center
        p_half = l2.resync_from_gps()
        rc2 = RescueCoordinator(hal2, s2, l2, t2, m2, o2, mz2, p2, c2, RobotLogger(level="ERROR"), dry_run=True)
        rc2._sync_maze_after_pose((0, 0), p_half)
        self.assertEqual(mz2.visited_count(), 1)
        self.assertFalse(mz2.get_or_create_tile((1, 0)).visited)


if __name__ == "__main__":
    unittest.main()
