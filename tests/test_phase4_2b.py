"""Phase 4.2 Part B tests: default e-puck IR geometry calibration & corner vs side-wall corroboration."""

import io
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.comms import SupervisorComms
from rescue_bot.exploration import AutonomousExplorer
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, EdgeState, make_edge_key
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.sensors import SensorSuite
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_phase2 import _SimulatedDiffDriveRobot, _make_default_epuck_devices
from tests.test_phase4 import _GridMazeWorldSim, _build_walls_for_maze


class Phase42BObstacleCalibrationTests(unittest.TestCase):
    @staticmethod
    def _set_ir(sim: _SimulatedDiffDriveRobot, **vals: float) -> None:
        for k, v in vals.items():
            if k in sim.devices:
                sim.devices[k].value = v

    def test_observed_0_034_and_0_036_diagonal_side_walls_do_not_false_block(self):
        # Reproduce both live Webots observations where ps0/ps7 straight corridor ahead was open
        # while ps1 (+44.2 deg right diagonal) grazed 0.034 m (along right wall) and 0.036 m (doorway entry)
        cases = (
            # Case 1: ps1=0.034m grazing right corridor wall (ps2=0.056m close, ps6=0.095m, ps0/ps7 open)
            dict(ps0=0.28, ps1=0.034, ps2=0.056, ps3=0.30, ps4=0.30, ps5=0.072, ps6=0.095, ps7=0.28),
            # Case 2: ps1=0.036m entering corridor past right wall edge at ~5 cm (ps2=0.14m open, ps0/ps7 open)
            dict(ps0=0.28, ps1=0.036, ps2=0.140, ps3=0.30, ps4=0.30, ps5=0.140, ps6=0.090, ps7=0.28),
            # Case 3: centered non-teal corridor where both symmetric diagonals read ~0.043m geometrically
            dict(ps0=0.35, ps1=0.043, ps2=0.055, ps3=0.35, ps4=0.35, ps5=0.055, ps6=0.042, ps7=0.35),
        )
        for idx, readings in enumerate(cases):
            sim = _SimulatedDiffDriveRobot(_make_default_epuck_devices(), max_steps=600)
            sim.yaw = -math.pi / 2.0
            self._set_ir(sim, **readings)

            hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
            sensors = SensorSuite(hal)
            obs = ObstacleObserver(hal, sensors)

            assess = sensors.assess_ir_front_hazard(front_stop_thresh_m=0.070)
            self.assertFalse(assess.blocked, msg=f"case {idx}: got {assess.reason}")
            res_obs = obs.observe()
            self.assertEqual(res_obs.front.status, "open", msg=f"case {idx}: front polluted by diag!")
            self.assertFalse(res_obs.front.is_blocked)

            if idx in (0, 1):
                self.assertEqual(assess.caution_side, "right")
                # Positive centering bias steers LEFT (+yaw) away from close right wall
                self.assertGreater(assess.centering_bias_rad, 0.02)
                self.assertGreater(res_obs.corridor_centering_bias_rad, 0.02)
                self.assertIsNotNone(assess.speed_cap_rad_s)

        # Verify move_distance drives smoothly past 0.036 m doorway side-wall graze instead of aborting at 0.051 m
        class _DoorwaySideGrazeSim(_SimulatedDiffDriveRobot):
            def step(self, ms: int) -> int:
                rc = super().step(ms)
                dx = self.x - (-0.48)
                diag = 0.036 if 0.035 <= dx <= 0.068 else 0.110
                self.devices["ps0"].value = 0.30
                self.devices["ps7"].value = 0.30
                self.devices["ps1"].value = diag
                self.devices["ps6"].value = 0.110
                self.devices["ps2"].value = 0.140 if dx < 0.055 else 0.056
                self.devices["ps5"].value = 0.060
                self.devices["ps3"].value = 0.30
                self.devices["ps4"].value = 0.30
                return rc

        sim_m = _DoorwaySideGrazeSim(_make_default_epuck_devices(), max_steps=800)
        sim_m.yaw = -math.pi / 2.0
        hal_m = RobotHAL(robot=sim_m, logger=RobotLogger(level="ERROR"))
        sens_m = SensorSuite(hal_m)
        loc_m = RobotLocalizer(hal_m, sens_m)
        hal_m.step()
        loc_m.set_world_yaw(-math.pi / 2.0, sync_start_yaw=True)
        mot_m = MotionController(hal_m, sens_m, localizer=loc_m)

        res_m = mot_m.move_distance(
            0.128, speed_rad_s=4.5, target_xz=(sim_m.x + 0.128, sim_m.z), target_tolerance_m=0.045
        )
        self.assertTrue(res_m.success, msg=res_m.reason)
        self.assertEqual(res_m.reason, "completed")
        self.assertGreater(res_m.gps_delta_m or 0.0, 0.115)

    def test_genuine_corner_and_front_obstructions_stop_and_log_individual_irs(self):
        blocking_cases = [
            ("front_direct", dict(ps0=0.065, ps1=0.090, ps2=0.140, ps5=0.140, ps6=0.090, ps7=0.250)),
            ("corroborated_corner", dict(ps0=0.105, ps1=0.040, ps2=0.060, ps5=0.140, ps6=0.120, ps7=0.250)),
            ("bilateral_pinch", dict(ps0=0.220, ps1=0.036, ps2=0.048, ps5=0.048, ps6=0.036, ps7=0.220)),
            ("isolated_open_corner", dict(ps0=0.220, ps1=0.028, ps2=0.180, ps5=0.180, ps6=0.200, ps7=0.220)),
            ("emergency_rim", dict(ps0=0.250, ps1=0.020, ps2=0.045, ps5=0.140, ps6=0.140, ps7=0.250)),
        ]
        for label, readings in blocking_cases:
            sim = _SimulatedDiffDriveRobot(_make_default_epuck_devices(), max_steps=600)
            sim.yaw = -math.pi / 2.0
            self._set_ir(sim, ps3=0.30, ps4=0.30, **readings)

            buf = io.StringIO()
            orig_out = sys.stdout
            try:
                sys.stdout = buf
                hal = RobotHAL(robot=sim, logger=RobotLogger(level="INFO"))
                sensors = SensorSuite(hal)
                motion = MotionController(hal, sensors)
                res = motion.move_distance(0.120, speed_rad_s=4.5, stop_on_obstacle=True, stop_on_trap=False)
            finally:
                sys.stdout = orig_out

            self.assertFalse(res.success, msg=f"{label}: expected obstacle stop!")
            self.assertTrue(res.reason.startswith("obstacle_front"), msg=f"{label}: got {res.reason}")
            out = buf.getvalue()
            self.assertIn("Obstacle IR stop:", out, msg=label)
            self.assertIn("IR=[", out, msg=label)
            self.assertIn("ps1=", out, msg=label)
            self.assertIn("ps6=", out, msg=label)

    def test_corridor_exploration_preserves_frontier_when_diagonal_grazes(self):
        # 4-tile L-corridor (0,0)->(1,0)->(2,0)->(2,1) on default_epuck where entering (2,0) triggers a
        # transient 0.035m ps1 wall graze while ps0/ps7 are open: frontier must NOT be sealed as WALL!
        tiles = {(0, 0), (1, 0), (2, 0), (2, 1)}
        open_edges = {
            make_edge_key((0, 0), (1, 0)),
            make_edge_key((1, 0), (2, 0)),
            make_edge_key((2, 0), (2, 1)),
        }
        walls = _build_walls_for_maze(open_edges, tiles)
        sim = _GridMazeWorldSim(
            devices=_make_default_epuck_devices(),
            open_tiles=tiles,
            walls=walls,
            init_yaw=-math.pi / 2.0,
            base_y=-0.031,
            max_steps=8000,
        )
        orig_update = sim._update_world_sensors

        def _with_doorway_graze():
            orig_update()
            # Near boundary between (1,0) and (2,0), simulate 0.035m ps1 corner graze while heading EAST into open (2,0)
            rel_x = sim.x - sim.origin_x
            if 0.145 <= rel_x <= 0.195 and abs(wrap_angle_rad_local(sim.yaw - (-math.pi / 2.0))) < 0.30:
                sim.devices["ps1"].value = 0.035

        def wrap_angle_rad_local(a):
            return math.atan2(math.sin(a), math.cos(a))

        sim._update_world_sensors = _with_doorway_graze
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

        summary = explorer.run()
        self.assertEqual(summary.visited_tiles, 4)
        self.assertTrue(summary.returned_to_start)
        self.assertEqual(explorer.maze.get_edge((1, 0), CardinalDirection.EAST).state, EdgeState.OPEN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
