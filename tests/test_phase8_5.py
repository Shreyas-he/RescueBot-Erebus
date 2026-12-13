"""Phase 8.5 regression tests: map packet tick isolation, cognitive recovery, victim penalty safety, and parity."""

from dataclasses import replace
import json
import math
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MAIN_SUP_DIR = REPO_ROOT / "game" / "controllers" / "MainSupervisor"
if str(MAIN_SUP_DIR) not in sys.path:
    sys.path.insert(0, str(MAIN_SUP_DIR))

from rescue_bot.camera import CameraMetadata
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import RobotParameters, TerrainType
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_batch2 import _MockCamera
from tests.test_batch3 import (
    _MockEncoder as _SimEncoder,
    _MockGPS as _SimGPS,
    _MockIMU as _SimIMU,
    _MockMotor as _SimMotor,
    _build_rig,
)
from tests.test_phase7b_live_scoring import (
    _MockDist,
    _MockEncoder,
    _MockGPS,
    _MockIMU,
    _MockMotor,
    _MockReceiver,
    _MockRobot as _SupervisorTickRobot,
)
from tests.test_phase7c_custom_robot import _MockLidar


class _StrictOnePacketPerTickSupervisorRobot(_SupervisorTickRobot):
    """Simulates MainSupervisor.py: processes AT MOST 1 queued emitter packet per step()."""

    def __init__(self, devs: dict[str, object], rx: _MockReceiver) -> None:
        super().__init__(devs)
        self.rx = rx
        self.tx_queue: list[bytes] = []
        self.tick_events: list[tuple[int, str]] = []
        self.tick = 0
        self.map_data: object = np.array([])
        self.map_evaluated = False
        self.map_score_pct = 0.0
        self.exited = False
        self.score = 52.5

    def queue_send(self, payload: bytes) -> None:
        self.tx_queue.append(payload)

    def step(self, dt_ms: int) -> int:
        res = super().step(dt_ms)
        self.tick += 1
        if self.tx_queue:
            pkt = self.tx_queue.pop(0)
            if len(pkt) == 1:
                tag = struct.unpack("c", pkt)[0].decode("utf-8", errors="ignore")
                self.tick_events.append((self.tick, tag))
                if tag == "M":
                    if getattr(self.map_data, "size", 0) > 0 and not self.map_evaluated:
                        self.map_evaluated = True
                        self.map_score_pct = 0.878
                elif tag == "G":
                    self.rx.queue.append(struct.pack("c f i i", b"G", float(self.score), 300, 300))
                elif tag == "E":
                    self.score = round(self.score + self.score * 0.1 + self.score * self.map_score_pct * 1.2, 2)
                    self.exited = True
            elif len(pkt) != 9:
                shape = struct.unpack("2i", pkt[:8])
                arr = np.array(pkt[8:].decode("utf-8").split(",")).reshape(shape)
                self.map_data = arr
                self.tick_events.append((self.tick, f"MAP{shape}"))
        return res


class _QueueEmitter:
    def __init__(self, sim_robot: _StrictOnePacketPerTickSupervisorRobot) -> None:
        self._sim = sim_robot
        self.packets: list[bytes] = []

    def send(self, payload: bytes) -> None:
        self.packets.append(payload)
        self._sim.queue_send(payload)


class Phase85RegressionTests(unittest.TestCase):
    def test_map_submission_isolates_map_data_and_m_across_ticks_for_supervisor(self) -> None:
        rx = _MockReceiver()
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "receiver": rx,
            "ps0": _MockDist("ps0", 0.04),
            "ps7": _MockDist("ps7", 0.04),
            "ps2": _MockDist("ps2", 0.04),
            "ps5": _MockDist("ps5", 0.04),
        }
        sim_bot = _StrictOnePacketPerTickSupervisorRobot(devs, rx)
        em = _QueueEmitter(sim_bot)
        devs["emitter"] = em
        sim_bot.devices["emitter"] = em
        # Attach emitter via mock robot dict directly since _StrictOnePacketPerTickSupervisorRobot already initialized
        hal = RobotHAL(sim_bot, RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        obs = ObstacleObserver(hal, sensors)
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, comms)
        maze = MazeMap()

        explorer = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=PathPlanner(), comms=comms,
            watchdog=wd, logger=RobotLogger(level="ERROR"),
            max_explore_sim_s=0.4, submit_map_on_finish=True,
            send_exit_on_finish=True, enable_live_scoring=True,
        )
        summary = explorer.run()
        self.assertTrue(summary.live_map_submitted)
        self.assertTrue(summary.live_exit_sent)
        self.assertTrue(sim_bot.map_evaluated)
        self.assertTrue(sim_bot.exited)
        self.assertGreater(sim_bot.map_score_pct, 0.0)

        # Verify MAP packet and 'M' packet arrived on strictly different ticks with gap >= 4
        map_ticks = [t for t, lbl in sim_bot.tick_events if lbl.startswith("MAP")]
        m_ticks = [t for t, lbl in sim_bot.tick_events if lbl == "M"]
        e_ticks = [t for t, lbl in sim_bot.tick_events if lbl == "E"]
        self.assertEqual(len(map_ticks), 1)
        self.assertEqual(len(m_ticks), 1)
        self.assertEqual(len(e_ticks), 1)
        self.assertGreaterEqual(m_ticks[0] - map_ticks[0], 4)
        self.assertGreater(e_ticks[0], m_ticks[0])

    def test_wait_for_fresh_game_info_distinguishes_stale_vs_fresh_and_mapscorer_validates_o4_matrix(self) -> None:
        rx = _MockReceiver()
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "receiver": rx,
        }
        sim_bot = _StrictOnePacketPerTickSupervisorRobot(devs, rx)
        em = _QueueEmitter(sim_bot)
        devs["emitter"] = em
        sim_bot.devices["emitter"] = em
        hal = RobotHAL(sim_bot, RobotParameters(), RobotLogger(level="ERROR"))
        comms = SupervisorComms(hal)
        info1, fresh1 = comms.wait_for_fresh_game_info(timeout_s=0.20)
        self.assertTrue(fresh1)
        self.assertIsNotNone(info1)

        # If emitter fails / silent, fresh flag MUST be False even when cached latest_game_info exists
        em.packets.clear()
        orig_queue = sim_bot.queue_send
        sim_bot.queue_send = lambda _p: None  # type: ignore[method-assign]
        info2, fresh2 = comms.wait_for_fresh_game_info(timeout_s=0.10)
        sim_bot.queue_send = orig_queue  # type: ignore[method-assign]
        self.assertFalse(fresh2)
        self.assertEqual(info2, info1)

        # Validate Test O.4 33x33 matrix encodes & passes official MapScorer without exception
        o4_path = REPO_ROOT / "debug" / "competition_live" / "run_20261213_151958" / "map_matrix.json"
        if o4_path.exists():
            import MapScorer  # type: ignore

            mat = json.loads(o4_path.read_text(encoding="utf-8"))["matrix"]
            arr = np.array(mat)
            self.assertEqual(arr.shape, (33, 33))
            self.assertAlmostEqual(MapScorer.calculateScore(arr, arr), 1.0, places=6)

    def test_distant_unanimous_cognitive_069_scheduled_for_reacq_and_close_lock_refines_pos(self) -> None:
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.22] * lidar.res
        blank = np.full((64, 64, 3), (95, 110, 55), dtype=np.uint8)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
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
        det_f = VisualDetection("camera_left", "cognitive_target", "GKKBB", "F", 0.692, (20, 12, 12, 12), (0.0, 0.0), 144, 12, 1.0)
        est_f = replace(
            TargetLocalizer("custom_lidar_imu").localize_detection(det_f, meta, pose),
            world_x_m=0.0, world_z_m=-0.060, distance_to_robot_m=0.060,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.88, position_uncertainty_m=0.011, uncertain=False,
        )
        for _ in range(6):
            e_f = coord.registry.update(det_f, est_f, pose.x, pose.z)
        # Confirmed cognitive target at 0.692 is NOT eligible to blindly report yet...
        self.assertFalse(e_f.reporting_eligible)
        # ...but WITH cameras attached it IS scheduled for close-range approach so it can reach >=0.72!
        pick = coord._pick_next_target((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertIsNotNone(pick)
        self.assertEqual(pick[0].target_id, e_f.target_id)

        # Adjacent active distinct targets 7.0cm apart stay separate in TargetRegistry
        reg = TargetRegistry()
        det_a = VisualDetection("camera_left", "victim", "S", "S", 0.78, (20, 12, 16, 16), (0.0, 0.0), 256, 16, 1.0)
        det_b = VisualDetection("camera_left", "victim", "H", "H", 0.80, (20, 12, 16, 16), (0.0, 0.0), 256, 16, 1.5)
        ea = reg.update(det_a, replace(est_f, category="victim", report_code="S", world_x_m=0.0, world_z_m=-0.06), 0.0, 0.0)
        eb = reg.update(det_b, replace(est_f, category="victim", report_code="H", world_x_m=0.070, world_z_m=-0.06), 0.0, 0.0)
        self.assertNotEqual(ea.target_id, eb.target_id)

        # Close-range accurate lock (2.5x inv_var) pulls noisy initial estimate toward true surface
        noisy_est = replace(est_f, category="victim", report_code="S", world_x_m=0.415, world_z_m=-0.39, distance_to_robot_m=0.35, position_uncertainty_m=0.035)
        close_est = replace(est_f, category="victim", report_code="S", world_x_m=0.398, world_z_m=-0.39, distance_to_robot_m=0.055, position_uncertainty_m=0.010, uncertain=False)
        ev = reg.update(det_a, noisy_est, 0.40, -0.04)
        ev = reg.update(det_a, close_est, 0.35, -0.39)
        self.assertLess(abs(ev.world_x_m - 0.398), 0.005)

    def test_previously_unstable_victim_and_high_uncertainty_margin_prevent_penalty(self) -> None:
        lidar = _MockLidar()
        lidar.layer_ranges[2] = [0.22] * lidar.res
        blank = np.full((64, 64, 3), (95, 110, 55), dtype=np.uint8)
        devs = {
            "left wheel motor": _SimMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _SimEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _SimGPS(),
            "inertial_unit": _MockIMU(),
            "lidar": lidar,
            "camera_left": _MockCamera("camera_left", blank, fov=1.0),
            "camera_right": _MockCamera("camera_right", blank, fov=1.0),
        }
        hal, sensors, comms, loc, ter, mot, obs, maze, planner = _build_rig(devs)
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=planner, comms=comms, logger=RobotLogger(level="ERROR"),
            dry_run=False, enable_live_emitter=True,
        )
        pose = loc.update()
        meta = CameraMetadata("camera_left", 64, 64, 1.0, 57.3, 0.0055, 32, math.radians(25.0), 0.0, 16384)
        det_s = VisualDetection("camera_left", "victim", "S", "S", 0.82, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 1.0)
        det_u = VisualDetection("camera_left", "victim", "U", "U", 0.56, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 1.1)
        est_s = replace(
            TargetLocalizer("custom_lidar_imu").localize_detection(det_s, meta, pose),
            world_x_m=0.0, world_z_m=-0.055, distance_to_robot_m=0.055,
            inferred_surface_normal_xz=(0.0, 1.0), localization_confidence=0.90, position_uncertainty_m=0.010, uncertain=False,
        )
        for _ in range(4):
            entry = coord.registry.update(det_s, est_s, pose.x, pose.z)
        for _ in range(2):
            entry = coord.registry.update(det_u, est_s, pose.x, pose.z)
        entry.failed_reasons.append("unstable_votes(purity=0.54)")
        # Unstable-history victim with blank camera at close range MUST defer cleanly instead of risking -5!
        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "deferred")
        self.assertTrue(
            out.reason == "close_range_reacquire_unconfirmed" or out.reason.startswith("unstable_victim_purity")
        )
        self.assertEqual(comms.latest_game_info, None)

        # Borderline 0.085m target with high fused uncertainty (>0.025m) blocked by insufficient_loc_margin
        det_hi = VisualDetection("camera_left", "victim", "H", "H", 0.85, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 2.0)
        est_hi = replace(
            est_s, world_x_m=0.0, world_z_m=-0.085, distance_to_robot_m=0.085,
            position_uncertainty_m=0.042, localization_confidence=0.53,
        )
        reg2 = TargetRegistry()
        e_hi = reg2.update(det_hi, est_hi, 0.0, 0.0)
        e_hi = reg2.update(det_hi, est_hi, 0.0, 0.0)
        dec_hi = coord.reporter.evaluate_entry(e_hi, 0.0, 0.0, 1.3, 5.0)
        self.assertFalse(dec_hi.eligible)
        self.assertTrue(dec_hi.reason.startswith("insufficient_loc_margin"))

    def test_exploration_reacquisition_keeps_one_hop_disabled_while_frontiers_remain(self) -> None:
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
        }
        hal = RobotHAL(_SupervisorTickRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        obs = ObstacleObserver(hal, sensors)
        maze = MazeMap()
        maze.mark_visited((0, 0), TerrainType.NORMAL)
        maze.record_edge_observation((0, 0), CardinalDirection.NORTH, obs.observe().front, force_confirm=True)
        # Ensure at least one open frontier exists
        from rescue_bot.obstacle_detection import DirectionReading
        maze.record_edge_observation(
            (0, 0), CardinalDirection.EAST, DirectionReading(0.50, "open", False, True, 0.9), force_confirm=True
        )
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=PathPlanner(), comms=comms,
            logger=RobotLogger(level="ERROR"), dry_run=True, enable_live_emitter=False,
        )
        calls: list[bool] = []
        coord.execute_active_reacquisition_scan = lambda cand, allow_one_hop_step=True: calls.append(bool(allow_one_hop_step))  # type: ignore[assignment]
        det = VisualDetection("camera_centre", "victim", "S", "S", 0.65, (22, 12, 18, 18), (0.0, 0.0), 324, 18, 0.0)
        est = TargetLocalizer().localize_detection(det, CameraMetadata("camera_centre", 64, 64, 1.0, 57.3, 0.0055, 32, 0.0, 0.0, 16384), loc.update())
        coord.registry.update(det, replace(est, localization_confidence=0.80, position_uncertainty_m=0.015), 0.0, 0.0)
        exp = AutonomousExplorer(
            hal=hal, sensors=sensors, localizer=loc, terrain=ter, motion=mot,
            observer=obs, maze=maze, planner=PathPlanner(), comms=comms,
            watchdog=AntiLopWatchdog(hal, sensors, loc, ter, mot, comms),
            logger=RobotLogger(level="ERROR"), rescue_coordinator=coord,
        )
        exp._run_bounded_reacquisition_if_promising()
        self.assertEqual(calls, [False])


if __name__ == "__main__":
    unittest.main()
