"""Phase 4.2 Part A focused regression tests: heading, wraparound, calibration & turn consistency."""

import io
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.comms import SupervisorComms
from rescue_bot.exploration import AutonomousExplorer, NavigationState
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, EdgeState, make_edge_key, nearest_cardinal_direction
from rescue_bot.sensors import SensorSuite, wrap_angle_rad
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_phase2 import _SimulatedDiffDriveRobot, _make_default_epuck_devices
from tests.test_phase4 import _GridMazeWorldSim, _build_walls_for_maze, _make_fast_custom_devices


class Phase42AHeadingTests(unittest.TestCase):
    def test_absolute_heading_trim_and_pi_wraparound_turns(self):
        # Reproduce exact live heading trims (-84.6 -> -90.0 EAST, and -174.3 -> +180.0 SOUTH across +-180 seam)
        for init_deg, target_card, expected_delta_deg in (
            (-84.6, CardinalDirection.EAST, -5.4),
            (-174.3, CardinalDirection.SOUTH, -5.7),
        ):
            sim = _SimulatedDiffDriveRobot(_make_fast_custom_devices(), max_steps=600)
            sim.yaw = math.radians(init_deg)
            sim.devices["inertial_unit"].rpy = [0.0, 0.0, sim.yaw]

            buf = io.StringIO()
            orig_out = sys.stdout
            try:
                sys.stdout = buf
                hal = RobotHAL(robot=sim, logger=RobotLogger(level="INFO"))
                sensors = SensorSuite(hal)
                motion = MotionController(hal, sensors)
                hal.step()
                res = motion.turn_to_yaw(target_card.yaw_rad)
            finally:
                sys.stdout = orig_out

            self.assertTrue(res.success, msg=res.reason)
            self.assertEqual(res.reason, "completed")
            # Shortest-arc trim (~ -4 to -6 deg CW), NOT a spurious 180 or 354 deg spin
            self.assertIsNotNone(res.yaw_delta_rad)
            assert res.yaw_delta_rad is not None
            self.assertAlmostEqual(math.degrees(res.yaw_delta_rad), expected_delta_deg, delta=1.6)
            self.assertLessEqual(abs(wrap_angle_rad(target_card.yaw_rad - sim.yaw)), math.radians(1.6))
            self.assertIn(f"Turn done (target={math.degrees(target_card.yaw_rad):.1f}deg)", buf.getvalue())

        # Full 180-deg turn from North (0 deg) to South (180 deg) and back via Gyro fallback
        sim_g = _SimulatedDiffDriveRobot(_make_default_epuck_devices(), max_steps=800)
        sim_g.yaw = 0.0
        hal_g = RobotHAL(robot=sim_g, logger=RobotLogger(level="ERROR"))
        sens_g = SensorSuite(hal_g)
        mot_g = MotionController(hal_g, sens_g)
        hal_g.step()

        r180 = mot_g.turn_by_angle(math.pi)
        self.assertTrue(r180.success, msg=r180.reason)
        self.assertLessEqual(abs(wrap_angle_rad(math.pi - sim_g.yaw)), math.radians(2.0))

        r_back = mot_g.turn_to_yaw(0.0)
        self.assertTrue(r_back.success, msg=r_back.reason)
        self.assertLessEqual(abs(wrap_angle_rad(sim_g.yaw)), math.radians(2.0))

    def test_gps_heading_calibration_across_all_four_spawn_orientations(self):
        # Verify default_epuck (Gyro starts at 0 regardless of world spawn) aligns to true NUE cardinal world yaw
        for true_card in CardinalDirection:
            tiles = {(0, 0), true_card.delta}
            open_edges = {make_edge_key((0, 0), true_card.delta)}
            walls = _build_walls_for_maze(open_edges, tiles)
            sim = _GridMazeWorldSim(
                devices=_make_default_epuck_devices(),
                open_tiles=tiles,
                walls=walls,
                init_yaw=true_card.yaw_rad,
                base_y=-0.031,
                gps_sigma=0.001,
                seed=10 + int(true_card),
                max_steps=1000,
            )
            logger = RobotLogger(level="ERROR")
            hal = RobotHAL(robot=sim, logger=logger)
            sensors = SensorSuite(hal)
            localizer = RobotLocalizer(hal, sensors)
            terrain = TerrainClassifier(sensors)
            motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
            comms = SupervisorComms(hal)
            watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)
            explorer = AutonomousExplorer(
                hal, sensors, localizer, terrain, motion, comms, watchdog, logger, print_ascii_map=False
            )

            explorer._handle_initialize()
            explorer._handle_calibrate()
            pose = localizer.current_pose()
            self.assertTrue(localizer.is_world_yaw_calibrated)
            self.assertEqual(explorer.current_dir, true_card)
            self.assertEqual(nearest_cardinal_direction(pose.yaw_rad), true_card)
            self.assertLessEqual(abs(wrap_angle_rad(pose.yaw_rad - true_card.yaw_rad)), math.radians(5.0))

    def test_snap_eliminates_15_to_18_deg_mapping_deadband_and_align_timeout_keeps_dir(self):
        # 1. At +16.5 deg tilt (previously > 15 deg map limit and <= 18 deg snap limit!),
        #    _record_current_surroundings MUST snap and populate all 4 cardinal edges.
        tiles = {(0, 0), (1, 0), (-1, 0)}
        open_edges = {make_edge_key((0, 0), (1, 0)), make_edge_key((0, 0), (-1, 0))}
        walls = _build_walls_for_maze(open_edges, tiles)
        sim = _GridMazeWorldSim(
            devices=_make_fast_custom_devices(),
            open_tiles=tiles,
            walls=walls,
            init_yaw=math.radians(16.5),  # tilted +16.5 deg from NORTH
            base_y=0.0,
            max_steps=1000,
        )
        logger = RobotLogger(level="ERROR")
        hal = RobotHAL(robot=sim, logger=logger)
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        comms = SupervisorComms(hal)
        watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)
        explorer = AutonomousExplorer(
            hal, sensors, localizer, terrain, motion, comms, watchdog, logger, print_ascii_map=False
        )
        hal.step()
        explorer.maze.set_origin(sim.origin_x, sim.origin_z)
        explorer.current_tile = (0, 0)
        explorer.current_dir = CardinalDirection.NORTH

        obs = explorer.observer.observe()
        explorer._record_current_surroundings(obs)
        # North wall & West/East open passages MUST be recorded (not skipped by 15..18 deg deadband!)
        self.assertEqual(explorer.maze.get_edge((0, 0), CardinalDirection.NORTH).state, EdgeState.WALL)
        self.assertEqual(explorer.maze.get_edge((0, 0), CardinalDirection.EAST).state, EdgeState.OPEN)
        self.assertEqual(explorer.maze.get_edge((0, 0), CardinalDirection.WEST).state, EdgeState.OPEN)

        # 2. If turn_to_yaw fails (timeout while physically wedged facing NORTH), _handle_align MUST NOT
        #    overwrite current_dir with target_dir (EAST) or corrupt EAST edge with NORTH wall readings!
        sim_jam = _SimulatedDiffDriveRobot(_make_fast_custom_devices(), max_steps=1500)
        sim_jam.yaw = 0.0
        sim_jam.devices["inertial_unit"].rpy = [0.0, 0.0, 0.0]

        orig_step = sim_jam.step

        def _freeze_yaw_step(ms: int) -> int:
            rc = orig_step(ms)
            sim_jam.yaw = 0.0
            sim_jam.devices["inertial_unit"].rpy = [0.0, 0.0, 0.0]
            return rc

        sim_jam.step = _freeze_yaw_step
        hal_j = RobotHAL(robot=sim_jam, logger=logger)
        sens_j = SensorSuite(hal_j)
        loc_j = RobotLocalizer(hal_j, sens_j)
        ter_j = TerrainClassifier(sens_j)
        mot_j = MotionController(hal_j, sens_j, localizer=loc_j, terrain=ter_j)
        com_j = SupervisorComms(hal_j)
        wd_j = AntiLopWatchdog(hal_j, sens_j, loc_j, ter_j, mot_j, com_j)
        exp_j = AutonomousExplorer(
            hal_j, sens_j, loc_j, ter_j, mot_j, com_j, wd_j, logger, print_ascii_map=False
        )
        hal_j.step()
        exp_j.current_tile = (0, 0)
        exp_j.current_dir = CardinalDirection.NORTH
        exp_j.target_dir = CardinalDirection.EAST
        exp_j.target_tile = (1, 0)
        exp_j._handle_align()

        self.assertEqual(exp_j.current_dir, CardinalDirection.NORTH)
        self.assertEqual(exp_j.state, NavigationState.RECOVER)
        self.assertEqual(exp_j.maze.get_edge((0, 0), CardinalDirection.EAST).state, EdgeState.UNKNOWN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
