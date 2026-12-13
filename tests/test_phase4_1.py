"""Phase 4.1 regression tests: GPS/encoder slip validation, map reliability, recovery & return fallback."""

import ast
import importlib.util
import io
import math
from pathlib import Path
import random
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.comms import GameInfo, SupervisorComms
from rescue_bot.config import EXPLORE_MAX_STATE_TRANSITIONS, SMOKE_EXPLORE_TIME_LIMIT_S, TerrainType
from rescue_bot.exploration import AutonomousExplorer, NavigationState
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import CardinalDirection, EdgeState, MazeMap, make_edge_key
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.sensors import SensorSuite
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog
from tools.bundle_controller import bundle_controller
from tests.test_phase2 import (
    _SimulatedDiffDriveRobot,
    _make_default_epuck_devices,
)
from tests.test_phase4 import (
    _GridMazeWorldSim,
    _build_walls_for_maze,
    _make_fast_custom_devices,
)


class _SlippingDiffDriveSim(_SimulatedDiffDriveRobot):
    """Diff-drive stub where physical traction scales by `traction_ratio` while encoders spin full."""

    def __init__(self, devices, traction_ratio: float = 1.0, stall_after_m: float = 10.0, gps_sigma: float = 0.0, seed: int = 11):
        super().__init__(devices, max_steps=3000)
        self.traction_ratio = traction_ratio
        self.stall_after_m = stall_after_m
        self.gps_sigma = gps_sigma
        self.rng = random.Random(seed)
        self.start_xz = (self.x, self.z)

    def step(self, ms: int) -> int:
        prev_x, prev_z = self.x, self.z
        rc = super().step(ms)
        dx = (self.x - prev_x) * self.traction_ratio
        dz = (self.z - prev_z) * self.traction_ratio
        cand_x = prev_x + dx
        cand_z = prev_z + dz
        if math.hypot(cand_x - self.start_xz[0], cand_z - self.start_xz[1]) <= self.stall_after_m:
            self.x, self.z = cand_x, cand_z
        else:
            # Physically stopped against wall corner while wheel encoders kept turning
            self.x, self.z = prev_x, prev_z
        if "gps" in self.devices:
            self.devices["gps"].values = [
                self.x + (self.rng.gauss(0.0, self.gps_sigma) if self.gps_sigma > 0 else 0.0),
                self.y,
                self.z + (self.rng.gauss(0.0, self.gps_sigma) if self.gps_sigma > 0 else 0.0),
            ]
        return rc


class Phase41Tests(unittest.TestCase):
    def test_encoder_without_sufficient_gps_detects_slip_and_target_not_reached(self):
        # 1. Reproduce live bug: requested 0.126 m, robot gets pinned after 0.0325 m GPS while encoders spin
        sim_pin = _SlippingDiffDriveSim(_make_fast_custom_devices(), traction_ratio=1.0, stall_after_m=0.0325)
        sim_pin.yaw = -math.pi / 2.0  # facing +X
        sim_pin.devices["inertial_unit"].rpy = [0.0, 0.0, sim_pin.yaw]
        buf = io.StringIO()
        orig_out = sys.stdout
        try:
            sys.stdout = buf
            hal = RobotHAL(robot=sim_pin, logger=RobotLogger(level="INFO"))
            sensors = SensorSuite(hal)
            localizer = RobotLocalizer(hal, sensors)
            motion = MotionController(hal, sensors, localizer=localizer)
            hal.step()
            tx = sim_pin.x + 0.126
            tz = sim_pin.z
            res = motion.move_distance(
                0.126, speed_rad_s=4.5, target_xz=(tx, tz), stop_on_obstacle=False, stop_on_trap=False
            )
        finally:
            sys.stdout = orig_out

        self.assertFalse(res.success)
        self.assertEqual(res.reason, "suspected_slip")
        self.assertTrue(res.slip_detected)
        self.assertLess(res.gps_delta_m or 0.0, 0.045)
        out = buf.getvalue()
        self.assertIn("enc_d=", out)
        self.assertIn("gps_d=", out)
        self.assertIn("dir_prog=", out)
        self.assertIn("slip=True", out)
        self.assertIn("target_err=", out)

        # 2. Lateral drift misses target_xz even when forward speed isn't stalling -> target_not_reached
        class _LateralDriftSim(_SimulatedDiffDriveRobot):
            def step(self, ms: int) -> int:
                prev_z = self.z
                rc = super().step(ms)
                # Inject strong lateral drift orthogonal to +X travel
                self.z = prev_z + 0.0025
                if "gps" in self.devices:
                    self.devices["gps"].values = [self.x, self.y, self.z]
                return rc

        sim_drift = _LateralDriftSim(_make_fast_custom_devices(), max_steps=1000)
        sim_drift.yaw = -math.pi / 2.0
        sim_drift.devices["inertial_unit"].rpy = [0.0, 0.0, sim_drift.yaw]
        hal_d = RobotHAL(robot=sim_drift, logger=RobotLogger(level="ERROR"))
        sensors_d = SensorSuite(hal_d)
        loc_d = RobotLocalizer(hal_d, sensors_d)
        mot_d = MotionController(hal_d, sensors_d, localizer=loc_d)
        hal_d.step()
        res_drift = mot_d.move_distance(
            0.120,
            speed_rad_s=4.5,
            target_xz=(sim_drift.x + 0.120, sim_drift.z),
            target_tolerance_m=0.036,
            stop_on_obstacle=False,
            stop_on_trap=False,
        )
        self.assertFalse(res_drift.success)
        self.assertEqual(res_drift.reason, "target_not_reached")
        self.assertGreater(res_drift.target_error_m or 0.0, 0.036)

    def test_normal_terrain_success_and_gps_noise_tolerance(self):
        # Normal floor with realistic sigma=2.5mm Gaussian GPS jitter completes cleanly without false slip
        sim = _SlippingDiffDriveSim(_make_default_epuck_devices(), traction_ratio=1.0, gps_sigma=0.0025, seed=77)
        sim.yaw = -math.pi / 2.0
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        hal.step()
        localizer.set_world_yaw(-math.pi / 2.0, sync_start_yaw=True)
        motion = MotionController(hal, sensors, localizer=localizer)

        tx = sim.x + 0.120
        tz = sim.z
        res = motion.move_distance(
            0.120,
            speed_rad_s=4.5,
            target_xz=(tx, tz),
            target_tolerance_m=0.036,
            stop_on_obstacle=False,
            stop_on_trap=False,
        )
        self.assertTrue(res.success, msg=res.reason)
        self.assertEqual(res.reason, "completed")
        self.assertFalse(res.slip_detected)
        self.assertGreater(res.directional_progress_m or 0.0, 0.105)
        self.assertLessEqual(res.target_error_m or 99.0, 0.020)

    def test_traversed_edge_preservation_and_reciprocal_edge_consistency(self):
        maze = MazeMap()
        maze.mark_visited((0, 0))
        maze.mark_visited((1, 0))
        maze.mark_traversal_success((0, 0), (1, 0))
        self.assertTrue(maze.was_edge_traversed((0, 0), (1, 0)))
        self.assertTrue(maze.verify_edge_consistency())

        # Reciprocal reference check between (0,0)->EAST and (1,0)->WEST
        e_fwd = maze.get_edge((0, 0), CardinalDirection.EAST)
        e_rev = maze.get_edge((1, 0), CardinalDirection.WEST)
        self.assertIs(e_fwd, e_rev)

        # Repeated force_confirm spurious wall observations must NEVER seal a traversed edge into WALL
        wall_r = DirectionReading(0.055, "wall", True, False, 0.9)
        for _ in range(5):
            maze.record_edge_observation((0, 0), CardinalDirection.EAST, wall_r, force_confirm=True)
            maze.record_edge_observation((1, 0), CardinalDirection.WEST, wall_r, force_confirm=True)
        self.assertEqual(e_fwd.state, EdgeState.OPEN)
        self.assertTrue(maze.is_edge_traversable((0, 0), CardinalDirection.EAST))
        self.assertTrue(maze.is_edge_traversable((1, 0), CardinalDirection.WEST))

        # Even if mark_edge_blocked(permanent_wall=True) is called after a collision, never turn into WALL
        maze.mark_edge_blocked((0, 0), (1, 0), permanent_wall=True)
        self.assertEqual(e_fwd.state, EdgeState.OBSTACLE)
        self.assertTrue(e_fwd.temporarily_blocked)
        self.assertTrue(e_fwd.traversed)
        self.assertIn(make_edge_key((0, 0), (1, 0)), maze.invalidated_traversed_edges)

        # Map reconciliation safely reopens the traversed edge & drains audit events
        reopened = maze.reconcile_traversed_edges()
        self.assertIn(make_edge_key((0, 0), (1, 0)), reopened)
        self.assertEqual(e_fwd.state, EdgeState.OPEN)
        self.assertFalse(e_fwd.temporarily_blocked)
        events = maze.consume_edge_events()
        self.assertTrue(any("Reopened edge" in ev for ev in events))
        self.assertTrue(maze.verify_edge_consistency())

    def test_sensor_settling_after_rotation_and_temporary_obstacle_handling(self):
        # Transient 2-frame spike on ps0/ps7 right after turning settles cleanly to open reading
        devs = _make_default_epuck_devices()
        sim = _SimulatedDiffDriveRobot(devs)
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        observer = ObstacleObserver(hal, sensors)

        orig_step = sim.step
        step_counter = {"n": 0}

        def _settling_step(ms: int) -> int:
            rc = orig_step(ms)
            step_counter["n"] += 1
            # First 2 frames return noisy low spike (0.045m wall hallucination), frames >= 3 return open 0.35m
            val = 0.045 if step_counter["n"] <= 2 else 0.350
            sim.devices["ps0"].value = val
            sim.devices["ps7"].value = val
            sim.devices["ps2"].value = 0.055
            sim.devices["ps5"].value = 0.055
            sim.devices["ps3"].value = 0.35
            sim.devices["ps4"].value = 0.35
            return rc

        sim.step = _settling_step
        obs = observer.observe_settled(settle_steps=3, sample_steps=2)
        self.assertEqual(obs.front.status, "open")
        self.assertFalse(obs.front.is_blocked)
        self.assertGreater(obs.front.distance_m or 0.0, 0.25)

        # Temporary obstacle deeper inside target tile marks subtile + OBSTACLE without permanent wall
        maze = MazeMap(origin_x=0.0, origin_z=0.0)
        maze.mark_visited((0, 0))
        rec = maze.mark_edge_blocked((0, 0), (0, -1), permanent_wall=False)
        self.assertEqual(rec.state, EdgeState.OBSTACLE)
        self.assertTrue(rec.temporarily_blocked)
        maze.mark_subtile_obstacle(0.020, -0.090)
        self.assertTrue(maze.get_or_create_tile((0, -1)).subtile_blocked[1][1])

    def test_swamp_movement_failure_recovery_and_map_reconciliation_return(self):
        # Reproduce corridor with branch & swamp + a slipping/untraversable dead-end edge at (2, 0)->(3, 0),
        # plus temporary invalidation of traversed return edge (1, 0)<->(2, 0) + remaining frontier at (0, 1)
        tiles = {(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1)}
        open_edges = {
            make_edge_key((0, 0), (1, 0)),
            make_edge_key((1, 0), (2, 0)),
            make_edge_key((2, 0), (3, 0)),
            make_edge_key((0, 0), (0, 1)),
            make_edge_key((0, 1), (1, 1)),
        }
        walls = _build_walls_for_maze(open_edges, tiles)
        sim = _GridMazeWorldSim(
            devices=_make_default_epuck_devices(),
            open_tiles=tiles,
            walls=walls,
            swamps={(1, 0)},  # robot crosses swamp to reach (2, 0)
            init_yaw=-math.pi / 2.0,
            base_y=-0.031,
            gps_sigma=0.0020,
            seed=99,
            max_steps=14000,
        )
        # Edge (2,0)<->(3,0) causes high encoder spin with tiny GPS gain (~3cm) mimicking corner slip
        slip_edge = make_edge_key((2, 0), (3, 0))
        corrupt_edge = make_edge_key((1, 0), (2, 0))
        sim.block_edge_physically = ((2, 0), (3, 0))
        sim.expose_block_to_range = False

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

        # Sabotage return edge (1,0)<->(2,0) as OBSTACLE right after (2,0) is first traversed to force reconciliation
        orig_mark_ok = explorer.maze.mark_traversal_success
        sabotaged = {"done": False}

        def _sabotage_return_once(a, b):
            res = orig_mark_ok(a, b)
            if not sabotaged["done"] and make_edge_key(a, b) == slip_edge:
                pass
            if not sabotaged["done"] and (2, 0) in (a, b) and (1, 0) in (a, b):
                # Corrupt return edge once robot hits (2,0)
                sabotaged["done"] = True
                explorer.maze.mark_edge_blocked((1, 0), (2, 0), permanent_wall=True)
            return res

        explorer.maze.mark_traversal_success = _sabotage_return_once
        # Wait: ensure sabotage triggers BEFORE leaving (2,0) if needed; actually _sabotage_return_once triggers
        # as soon as (1,0)->(2,0) succeeds! Wait until (2,0) is visited, then (1,0)<->(2,0) becomes OBSTACLE (traversed=True).
        summary = explorer.run()

        # Must recover from blocked (2,0)->(3,0), reconcile (1,0)<->(2,0), finish (0,1)->(1,1), AND return to (0,0)!
        self.assertTrue(summary.returned_to_start, msg=f"finish_reason={summary.finish_reason}")
        self.assertEqual(summary.finish_reason, "returned_to_start")
        self.assertGreaterEqual(explorer._reconcile_attempts, 1)
        self.assertTrue(explorer.maze.get_or_create_tile((0, 1)).visited)
        self.assertTrue(explorer.maze.get_or_create_tile((1, 1)).visited)
        self.assertFalse(explorer.maze.get_or_create_tile((3, 0)).visited)
        self.assertGreaterEqual(summary.swamps_seen, 1)
        self.assertGreaterEqual(summary.recovery_count, 1)

    def test_return_to_start_fallback_planning_and_disconnected_stop(self):
        maze = MazeMap()
        for t in [(0, 0), (1, 0), (2, 0), (2, 1)]:
            maze.mark_visited(t)
        maze.mark_traversal_success((0, 0), (1, 0))
        maze.mark_traversal_success((1, 0), (2, 0))
        maze.mark_traversal_success((2, 0), (2, 1))
        # Temporarily block traversed edge (1,0)-(2,0) while preserving traversed=True
        maze.mark_edge_blocked((1, 0), (2, 0), permanent_wall=False)
        # Put confirmed trap & confirmed untraversed wall elsewhere -> planner must NEVER enter those
        maze.mark_trap((1, 1), from_tile=(1, 0))

        planner = PathPlanner()
        primary = planner.plan_path(maze, (2, 1), (0, 0))
        self.assertFalse(primary.found)
        self.assertEqual(primary.reason, "unreachable")

        fallback = planner.plan_fallback_return(maze, (2, 1), (0, 0))
        self.assertTrue(fallback.found)
        self.assertEqual(fallback.tiles, [(2, 1), (2, 0), (1, 0), (0, 0)])
        self.assertEqual(fallback.reason, "fallback_traversed_reconcile")
        self.assertNotIn((1, 1), fallback.tiles)

        # If edge was truly an untraversed confirmed WALL partitioning graph, fallback still refuses to breach WALL!
        isolated = MazeMap()
        isolated.mark_visited((0, 0))
        isolated.mark_visited((1, 0))
        isolated.mark_edge_blocked((0, 0), (1, 0), permanent_wall=True)
        fb_iso = planner.plan_fallback_return(isolated, (1, 0), (0, 0))
        self.assertFalse(fb_iso.found)
        self.assertEqual(fb_iso.reason, "unreachable")

    def test_bounded_recovery_loop_prevention_and_full_vs_smoke_time_budget(self):
        # 1. Truly pinned robot must stop cleanly under bounded loop guard (never infinite loop)
        sim_pinned = _GridMazeWorldSim(
            devices=_make_fast_custom_devices(),
            open_tiles={(0, 0), (1, 0)},
            walls=_build_walls_for_maze({make_edge_key((0, 0), (1, 0))}, {(0, 0), (1, 0)}),
            init_yaw=-math.pi / 2.0,
            base_y=0.0,
            max_steps=4000,
        )
        sim_pinned.block_edge_physically = ((0, 0), (1, 0))
        sim_pinned.expose_block_to_range = False
        logger = RobotLogger(level="ERROR")
        hal = RobotHAL(robot=sim_pinned, logger=logger)
        sensors = SensorSuite(hal)
        loc = RobotLocalizer(hal, sensors)
        ter = TerrainClassifier(sensors)
        mot = MotionController(hal, sensors, localizer=loc, terrain=ter)
        com = SupervisorComms(hal)
        wd = AntiLopWatchdog(hal, sensors, loc, ter, mot, com, max_consecutive_recoveries=2, recovery_cooldown_s=0.05)
        exp = AutonomousExplorer(hal, sensors, loc, ter, mot, com, wd, logger, print_ascii_map=False)
        summary = exp.run()
        self.assertLess(summary.state_transitions, EXPLORE_MAX_STATE_TRANSITIONS)
        self.assertTrue(summary.returned_to_start)

        # 2. Full 480s match budgeting (~335s remaining, no needless early return; swamp burn accounted)
        sim_t = _GridMazeWorldSim(
            devices=_make_fast_custom_devices(),
            open_tiles={(0, 0), (1, 0), (2, 0)},
            walls=_build_walls_for_maze(
                {make_edge_key((0, 0), (1, 0)), make_edge_key((1, 0), (2, 0))},
                {(0, 0), (1, 0), (2, 0)},
            ),
            swamps={(1, 0)},
            init_yaw=-math.pi / 2.0,
            base_y=0.0,
        )
        hal_t = RobotHAL(robot=sim_t, logger=logger)
        sens_t = SensorSuite(hal_t)
        loc_t = RobotLocalizer(hal_t, sens_t)
        ter_t = TerrainClassifier(sens_t)
        mot_t = MotionController(hal_t, sens_t, localizer=loc_t, terrain=ter_t)
        com_t = SupervisorComms(hal_t)
        wd_t = AntiLopWatchdog(hal_t, sens_t, loc_t, ter_t, mot_t, com_t)
        exp_t = AutonomousExplorer(hal_t, sens_t, loc_t, ter_t, mot_t, com_t, wd_t, logger, print_ascii_map=False)
        exp_t.maze.mark_visited((0, 0))
        exp_t.maze.mark_visited((1, 0), terrain=TerrainType.SWAMP)
        exp_t.maze.mark_visited((2, 0))
        exp_t.maze.mark_traversal_success((0, 0), (1, 0))
        exp_t.maze.mark_traversal_success((1, 0), (2, 0))
        exp_t.current_tile = (2, 0)
        com_t.latest_game_info = GameInfo(
            score=10.0,
            remaining_game_time_s=335,
            remaining_real_time_s=450,
            received_at_sim_time_s=sim_t.time,
        )
        self.assertFalse(exp_t._should_return_to_start())
        real_res, game_res, avail = exp_t._estimate_return_reserves()
        self.assertTrue(avail)
        # Swamp return increases game_time reserve vs real_time reserve
        self.assertGreater(game_res, real_res)
        # When remaining game time drops tightly toward swamp-adjusted game reserve, return DOES trigger
        com_t.latest_game_info = GameInfo(
            score=10.0,
            remaining_game_time_s=int(game_res) - 1,
            remaining_real_time_s=200,
            received_at_sim_time_s=sim_t.time,
        )
        self.assertTrue(exp_t._should_return_to_start())

        # Verify 60s smoke constant preserved
        self.assertEqual(SMOKE_EXPLORE_TIME_LIMIT_S, 60.0)

    def test_insufficient_progress_bounded_swamp_speed_wall_beyond_dest_and_bundle(self):
        # 1. Partial progress (~0.048m for 0.120m move with 0.095m enc timeout / low net advance) -> insufficient_progress
        sim_short = _SlippingDiffDriveSim(_make_fast_custom_devices(), traction_ratio=0.52, stall_after_m=0.050)
        sim_short.yaw = -math.pi / 2.0
        sim_short.devices["inertial_unit"].rpy = [0.0, 0.0, sim_short.yaw]
        hal_s = RobotHAL(robot=sim_short, logger=RobotLogger(level="ERROR"))
        sens_s = SensorSuite(hal_s)
        loc_s = RobotLocalizer(hal_s, sens_s)
        mot_s = MotionController(hal_s, sens_s, localizer=loc_s)
        hal_s.step()
        # Tight timeout after ~0.05m progress with 0.52 traction ratio triggers insufficient_progress (ratio ~0.52 >= 0.48 slip)
        res_s = mot_s.move_distance(
            0.120,
            speed_rad_s=4.5,
            timeout_s=1.2,
            stop_on_obstacle=False,
            stop_on_trap=False,
        )
        self.assertFalse(res_s.success)
        self.assertIn(res_s.reason, ("insufficient_progress", "suspected_slip"))

        # 2. Terrain-bounded speed cap & incremental stepping on SWAMP (respects 6.28 max_wheel_speed)
        sim_b = _GridMazeWorldSim(
            devices=_make_default_epuck_devices(),
            open_tiles={(0, 0), (1, 0)},
            walls=_build_walls_for_maze({make_edge_key((0, 0), (1, 0))}, {(0, 0), (1, 0)}),
            swamps={(0, 0)},
            init_yaw=-math.pi / 2.0,
            base_y=-0.031,
        )
        logger = RobotLogger(level="ERROR")
        hal_b = RobotHAL(robot=sim_b, logger=logger)
        sens_b = SensorSuite(hal_b)
        loc_b = RobotLocalizer(hal_b, sens_b)
        ter_b = TerrainClassifier(sens_b)
        mot_b = MotionController(hal_b, sens_b, localizer=loc_b, terrain=ter_b)
        com_b = SupervisorComms(hal_b)
        wd_b = AntiLopWatchdog(hal_b, sens_b, loc_b, ter_b, mot_b, com_b)
        exp_b = AutonomousExplorer(hal_b, sens_b, loc_b, ter_b, mot_b, com_b, wd_b, logger, print_ascii_map=False)
        exp_b.maze.set_origin(sim_b.origin_x, sim_b.origin_z)
        exp_b.target_tile = (1, 0)
        exp_b.target_dir = CardinalDirection.EAST
        spd, incr = exp_b._compute_bounded_speed_and_mode(0.120)
        self.assertLessEqual(spd, 4.8)
        self.assertLessEqual(spd, hal_b.params.max_wheel_speed_rad_s)
        self.assertTrue(incr)

        # 3. Wall beyond destination tile inside _handle_obstacle: when robot already reached target_tile,
        #    entry edge is marked OPEN/traversed and target_tile becomes visited rather than sealing doorway!
        sim_b.x = sim_b.origin_x + 0.100  # inside (1, 0)
        sim_b._update_world_sensors()
        loc_b.resync_from_gps()
        exp_b.current_tile = (0, 0)
        exp_b.target_tile = (1, 0)
        exp_b.target_dir = CardinalDirection.EAST
        exp_b._handle_obstacle()
        self.assertEqual(exp_b.state, NavigationState.UPDATE_MAP)
        exp_b._handle_update_map()
        edge_0_1 = exp_b.maze.get_edge((0, 0), CardinalDirection.EAST)
        self.assertEqual(edge_0_1.state, EdgeState.OPEN)
        self.assertTrue(edge_0_1.traversed)

        # 4. Rebuilt single-file bundle exports Phase 4.1 reconciliation & return fallback cleanly
        out_path = REPO_ROOT / "dist" / "rescue_bot_bundled.py"
        written = bundle_controller(REPO_ROOT / "rescue_bot", out_path)
        src = written.read_text(encoding="utf-8")
        ast.parse(src, filename=str(written))
        spec = importlib.util.spec_from_file_location("rescue_bot_phase41_bundle", str(written))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        m_b = mod.MazeMap()
        m_b.mark_visited((0, 0))
        m_b.mark_visited((1, 0))
        m_b.mark_traversal_success((0, 0), (1, 0))
        m_b.mark_edge_blocked((0, 0), (1, 0), permanent_wall=True)
        reopened = m_b.reconcile_traversed_edges()
        self.assertEqual(len(reopened), 1)
        self.assertEqual(m_b.get_edge((0, 0), mod.CardinalDirection.EAST).state, mod.EdgeState.OPEN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
