"""Comprehensive Phase 4 tests: maze map, obstacle observer, path planner, exploration & edge cases."""

import ast
import importlib.util
import math
from pathlib import Path
import random
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import TILE_SIZE_M, TerrainType
from rescue_bot.exploration import AutonomousExplorer, NavigationState
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import (
    CardinalDirection,
    EdgeState,
    MazeMap,
    direction_from_delta,
    make_edge_key,
    nearest_cardinal_direction,
)
from rescue_bot.obstacle_detection import DirectionReading, ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.sensors import ColourReading, SensorSuite
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_phase2 import (
    _MockLidar,
    _SimulatedDiffDriveRobot,
    _make_custom_devices,
    _make_default_epuck_devices,
)
from tools.bundle_controller import bundle_controller


def _make_fast_custom_devices():
    devs = _make_custom_devices()
    # 96-ray Lidar (3.75 deg spacing) keeps full +-20 deg sector accuracy while running 5x faster in tests
    fast_lidar = _MockLidar("lidar", res=96, layers=4)
    fast_lidar.layer_data[2] = [0.80] * 96
    devs["lidar"] = fast_lidar
    return devs


class _GridMazeWorldSim(_SimulatedDiffDriveRobot):
    """Fast analytical DDA raycast + collision + terrain Webots stub over arbitrary grid mazes."""

    def __init__(
        self,
        devices: dict,
        open_tiles: set,
        walls: set,
        traps: set = None,
        swamps: set = None,
        checkpoints: set = None,
        passages: dict = None,
        origin_xz=(-0.48, -0.48),
        init_yaw: float = -math.pi / 2.0,
        base_y: float = -0.031,
        gps_sigma: float = 0.0025,
        seed: int = 123,
        max_steps: int = 12000,
    ) -> None:
        super().__init__(devices, max_steps=max_steps)
        self.origin_x, self.origin_z = origin_xz
        self.x, self.y, self.z = self.origin_x, base_y, self.origin_z
        self.base_y = base_y
        self.yaw = init_yaw
        self.open_tiles = set(open_tiles)
        self.walls = {make_edge_key(a, b) for a, b in walls}
        self.traps = set(traps or ())
        self.swamps = set(swamps or ())
        self.checkpoints = set(checkpoints or ())
        self.passages = dict(passages or {})
        self.gps_sigma = gps_sigma
        self.rng = random.Random(seed)
        self.game_time_left = 480
        self.real_time_left = 600
        self.score = 0.0
        self.block_edge_physically = None  # Optional hidden unmapped stall edge
        self.expose_block_to_range = False
        self._update_world_sensors()

    def _tile_center(self, tile):
        return (self.origin_x + tile[0] * TILE_SIZE_M, self.origin_z + tile[1] * TILE_SIZE_M)

    def _ray_dist(self, world_angle_rad: float) -> float:
        """Exact analytical 2D tile-edge DDA raycast against wall boundaries (fast & O(tiles))."""
        dx = -math.sin(world_angle_rad)
        dz = -math.cos(world_angle_rad)
        gx = int(round((self.x - self.origin_x) / TILE_SIZE_M))
        gz = int(round((self.z - self.origin_z) / TILE_SIZE_M))
        half_w = TILE_SIZE_M / 2.0 - 0.005  # inner wall face distance from tile center (0.055 m)
        max_r = 0.80

        cur_gx, cur_gz = gx, gz
        t_cur = 0.0
        for _ in range(9):
            cx, cz = self._tile_center((cur_gx, cur_gz))
            best_t = max_r
            hit_dir = None

            if dx > 1e-7:
                t_e = (cx + half_w - self.x) / dx
                if t_e >= t_cur and t_e < best_t:
                    best_t, hit_dir = t_e, (1, 0)
            elif dx < -1e-7:
                t_w = (cx - half_w - self.x) / dx
                if t_w >= t_cur and t_w < best_t:
                    best_t, hit_dir = t_w, (-1, 0)

            if dz > 1e-7:
                t_s = (cz + half_w - self.z) / dz
                if t_s >= t_cur and t_s < best_t:
                    best_t, hit_dir = t_s, (0, 1)
            elif dz < -1e-7:
                t_n = (cz - half_w - self.z) / dz
                if t_n >= t_cur and t_n < best_t:
                    best_t, hit_dir = t_n, (0, -1)

            if hit_dir is None or best_t >= max_r:
                return max_r

            nb = (cur_gx + hit_dir[0], cur_gz + hit_dir[1])
            ek = make_edge_key((cur_gx, cur_gz), nb)
            if ek in self.walls or (self.expose_block_to_range and self.block_edge_physically == ek):
                return max(0.005, best_t)

            # Advance slightly across the center boundary into neighbor tile
            cur_gx, cur_gz = nb
            t_cur = max(best_t + 0.011, t_cur + 0.001)
            if t_cur >= max_r:
                return max_r
        return max_r

    def _update_world_sensors(self) -> None:
        # Downward colour sensor sits +0.030 m ahead of robot center
        sx = self.x + (-math.sin(self.yaw) * 0.030)
        sz = self.z + (-math.cos(self.yaw) * 0.030)
        st = (
            int(round((sx - self.origin_x) / TILE_SIZE_M)),
            int(round((sz - self.origin_z) / TILE_SIZE_M)),
        )
        if st in self.traps:
            bgra = bytes([40, 40, 40, 255])  # dark trap
        elif st in self.swamps:
            bgra = bytes([143, 199, 225, 255])  # lit swamp ochre BGR
        elif st in self.checkpoints:
            bgra = bytes([114, 118, 120, 255])  # CorrodedMetal grey BGR
        elif st in self.passages:
            bgra = self.passages[st]
        else:
            bgra = bytes([249, 249, 249, 255])  # normal floor
        if "colour_sensor" in self.devices:
            self.devices["colour_sensor"].bgra = bgra

        if "gps" in self.devices:
            self.devices["gps"].values = [
                self.x + self.rng.gauss(0.0, self.gps_sigma),
                self.y + self.rng.gauss(0.0, self.gps_sigma),
                self.z + self.rng.gauss(0.0, self.gps_sigma),
            ]
        if "inertial_unit" in self.devices:
            self.devices["inertial_unit"].rpy = [0.0, 0.0, self.yaw]

        if "lidar" in self.devices:
            lidar = self.devices["lidar"]
            n = lidar.res
            for idx in range(n):
                rel = (lidar.fov / 2.0) - (idx / (n - 1)) * lidar.fov
                lidar.layer_data[2][idx] = self._ray_dist(self.yaw + rel)

        if "ps0" in self.devices:
            angles_deg = {
                "ps0": -14.2,
                "ps1": -44.2,
                "ps2": -89.2,
                "ps3": -149.2,
                "ps4": 150.8,
                "ps5": 90.8,
                "ps6": 45.8,
                "ps7": 15.8,
            }
            for name, deg in angles_deg.items():
                d_center = self._ray_dist(self.yaw + math.radians(deg))
                self.devices[name].value = min(0.80, max(0.002, d_center - 0.036) * 2.78)

    def step(self, ms: int) -> int:
        prev_x, prev_z = self.x, self.z
        rc = super().step(ms)

        # Simulate blocked movement if pushing into an unmapped hidden obstacle edge
        if self.block_edge_physically is not None:
            ea, eb = self.block_edge_physically
            mx = 0.5 * (self._tile_center(ea)[0] + self._tile_center(eb)[0])
            mz = 0.5 * (self._tile_center(ea)[1] + self._tile_center(eb)[1])
            if math.hypot(self.x - mx, self.z - mz) < 0.045:
                self.x, self.z = prev_x, prev_z

        # Assert zero wall boundary penetration across walls of current tile
        gx = int(round((self.x - self.origin_x) / TILE_SIZE_M))
        gz = int(round((self.z - self.origin_z) / TILE_SIZE_M))
        cx, cz = self._tile_center((gx, gz))
        lx, lz = self.x - cx, self.z - cz
        clearance = TILE_SIZE_M / 2.0 - 0.005 - 0.036  # 0.019 m max offset from tile center toward wall
        if lx > clearance + 0.004 and make_edge_key((gx, gz), (gx + 1, gz)) in self.walls:
            raise AssertionError(f"Collided with EAST wall in tile {(gx, gz)} at ({self.x:.3f}, {self.z:.3f})")
        if lx < -clearance - 0.004 and make_edge_key((gx, gz), (gx - 1, gz)) in self.walls:
            raise AssertionError(f"Collided with WEST wall in tile {(gx, gz)} at ({self.x:.3f}, {self.z:.3f})")
        if lz > clearance + 0.004 and make_edge_key((gx, gz), (gx, gz + 1)) in self.walls:
            raise AssertionError(f"Collided with SOUTH wall in tile {(gx, gz)} at ({self.x:.3f}, {self.z:.3f})")
        if lz < -clearance - 0.004 and make_edge_key((gx, gz), (gx, gz - 1)) in self.walls:
            raise AssertionError(f"Collided with NORTH wall in tile {(gx, gz)} at ({self.x:.3f}, {self.z:.3f})")

        self._update_world_sensors()

        # Override 'G' response with dynamic timers if desired
        rc_dev = self.devices.get("receiver")
        if rc_dev is not None and rc_dev.queue:
            last = rc_dev.queue[-1]
            if len(last) == 16 and last[:1] == b"G":
                rc_dev.queue[-1] = struct.pack(
                    "c f i i", b"G", self.score, max(0, self.game_time_left - int(self.time)), max(0, self.real_time_left - int(self.time))
                )
        return rc


def _build_walls_for_maze(open_edges: set, tiles: set) -> set:
    """Complement helper generating solid perimeter/internal walls for a set of open edges."""
    walls = set()
    for t in tiles:
        for d in CardinalDirection:
            nb = (t[0] + d.delta[0], t[1] + d.delta[1])
            ek = make_edge_key(t, nb)
            if ek not in open_edges:
                walls.add(ek)
    return walls


class Phase4Tests(unittest.TestCase):
    def test_maze_coordinate_and_heading_conversions(self):
        m = MazeMap(origin_x=-0.48, origin_z=-0.48, tile_size_m=0.120)
        self.assertEqual(m.world_to_tile(-0.48, -0.48), (0, 0))
        self.assertEqual(m.world_to_tile(-0.36, -0.48), (1, 0))
        self.assertEqual(m.world_to_tile(-0.48, -0.36), (0, 1))
        self.assertEqual(m.world_to_tile(-0.45, -0.50), (0, 0))  # within tolerance stays tile (0,0)

        tx, tz = m.tile_to_world((2, -1))
        self.assertAlmostEqual(tx, -0.24, places=5)
        self.assertAlmostEqual(tz, -0.60, places=5)

        # Half-tile 0.060 m quadrant mapping
        tile, sub = m.world_to_subtile_index(-0.49, -0.49)
        self.assertEqual((tile, sub), ((0, 0), (0, 0)))
        _, sub_br = m.world_to_subtile_index(-0.45, -0.45)
        self.assertEqual(sub_br, (1, 1))

        # Heading conversions in Webots NUE (+CCW around +Y, 0 = -Z North)
        self.assertEqual(nearest_cardinal_direction(0.0), CardinalDirection.NORTH)
        self.assertEqual(nearest_cardinal_direction(math.pi / 2.0), CardinalDirection.WEST)
        self.assertEqual(nearest_cardinal_direction(math.pi), CardinalDirection.SOUTH)
        self.assertEqual(nearest_cardinal_direction(-math.pi), CardinalDirection.SOUTH)
        self.assertEqual(nearest_cardinal_direction(-math.pi / 2.0), CardinalDirection.EAST)
        self.assertEqual(direction_from_delta(0, -1), CardinalDirection.NORTH)
        self.assertEqual(direction_from_delta(1, 0), CardinalDirection.EAST)
        self.assertIsNone(direction_from_delta(1, 1))

    def test_obstacle_observer_and_corridor_centering(self):
        # LiDAR profile
        sim_l = _SimulatedDiffDriveRobot(_make_custom_devices())
        sim_l.yaw = -math.pi / 2.0  # facing EAST
        hal_l = RobotHAL(robot=sim_l, logger=RobotLogger(level="ERROR"))
        obs_l = ObstacleObserver(hal_l, SensorSuite(hal_l))
        # Set narrow corridor: closer to left wall (0.04m) than right wall (0.07m)
        lidar = sim_l.devices["lidar"]
        lidar.layer_data[2] = [0.50] * lidar.res
        for i in range(lidar.res):
            ang_deg = 180.0 - (i / (lidar.res - 1)) * 360.0
            if 75.0 <= ang_deg <= 105.0:  # left
                lidar.layer_data[2][i] = 0.040
            elif -105.0 <= ang_deg <= -75.0:  # right
                lidar.layer_data[2][i] = 0.070
            elif abs(ang_deg) <= 15.0:  # front open
                lidar.layer_data[2][i] = 0.400
            elif abs(abs(ang_deg) - 180.0) <= 15.0:  # back wall
                lidar.layer_data[2][i] = 0.055

        res_l = obs_l.observe()
        self.assertEqual(res_l.front.status, "open")
        self.assertEqual(res_l.left.status, "wall")
        self.assertEqual(res_l.right.status, "wall")
        self.assertEqual(res_l.back.status, "wall")
        # Too close to left -> negative centering bias steers RIGHT
        self.assertLess(res_l.corridor_centering_bias_rad, -0.02)

        # World cardinal mapping when facing EAST (-pi/2):
        # front->EAST(3), left->NORTH(0), back->WEST(1), right->SOUTH(2)
        world_map = obs_l.map_to_world_cardinals(res_l, heading_yaw_rad=-math.pi / 2.0)
        self.assertEqual(world_map[CardinalDirection.EAST].status, "open")
        self.assertEqual(world_map[CardinalDirection.NORTH].status, "wall")
        self.assertEqual(world_map[CardinalDirection.WEST].status, "wall")
        self.assertEqual(world_map[CardinalDirection.SOUTH].status, "wall")
        # Reject diagonal heading
        self.assertEqual(obs_l.map_to_world_cardinals(res_l, heading_yaw_rad=math.radians(45.0)), {})

        # IR profile with ps0..ps7
        sim_ir = _SimulatedDiffDriveRobot(_make_default_epuck_devices())
        sim_ir.devices["ps0"].value = 0.052
        sim_ir.devices["ps7"].value = 0.054
        sim_ir.devices["ps2"].value = 0.400
        sim_ir.devices["ps5"].value = 0.112  # uncertain zone
        hal_ir = RobotHAL(robot=sim_ir, logger=RobotLogger(level="ERROR"))
        res_ir = ObstacleObserver(hal_ir, SensorSuite(hal_ir)).observe()
        self.assertEqual(res_ir.front.status, "wall")
        self.assertEqual(res_ir.right.status, "open")
        self.assertEqual(res_ir.left.status, "uncertain")

    def test_maze_map_consistency_frontiers_and_ascii(self):
        m = MazeMap(origin_x=0.0, origin_z=0.0)
        m.mark_visited((0, 0), TerrainType.NORMAL)
        open_r = DirectionReading(0.35, "open", False, True, 0.9)
        wall_r = DirectionReading(0.055, "wall", True, False, 0.9)
        unk_r = DirectionReading(0.11, "uncertain", False, False, 0.4)

        m.record_edge_observation((0, 0), CardinalDirection.EAST, open_r)
        m.record_edge_observation((0, 0), CardinalDirection.NORTH, wall_r)
        m.record_edge_observation((0, 0), CardinalDirection.WEST, unk_r)

        # Undirected edge consistency from opposite side
        self.assertEqual(m.get_edge((1, 0), CardinalDirection.WEST).state, EdgeState.OPEN)
        # Uncertain does NOT become open/free space
        self.assertFalse(m.is_edge_traversable((0, 0), CardinalDirection.WEST))
        self.assertEqual(m.get_frontiers(), [(1, 0)])

        # Trap marking blocks access cleanly
        m.mark_visited((1, 0), TerrainType.NORMAL)
        m.mark_trap((2, 0), from_tile=(1, 0))
        self.assertFalse(m.is_edge_traversable((1, 0), CardinalDirection.EAST))
        self.assertNotIn((2, 0), m.get_frontiers())

        ascii_str = m.render_ascii(robot_tile=(1, 0), robot_dir=CardinalDirection.EAST)
        self.assertIn(">", ascii_str)
        self.assertIn("T", ascii_str)
        self.assertIn("S", ascii_str)

    def test_path_planner_shortest_safe_route_swamp_avoidance_and_unreachable(self):
        m = MazeMap()
        planner = PathPlanner()
        # Grid with 2 paths from (0,0) to (2,1):
        # Upper dry route via (1,0)->(2,0)->(2,1) (cost ~ 3 + 0.35 turn = 3.35)
        # Shorter direct hop via swamp (0,1)->(1,1)->(2,1) where (1,1) is swamp (+4 penalty)
        for coord in ((0, 0), (1, 0), (2, 0), (2, 1), (0, 1), (1, 1)):
            m.mark_visited(coord, TerrainType.SWAMP if coord == (1, 1) else TerrainType.NORMAL)
        for a, b in (
            ((0, 0), (1, 0)),
            ((1, 0), (2, 0)),
            ((2, 0), (2, 1)),
            ((0, 0), (0, 1)),
            ((0, 1), (1, 1)),
            ((1, 1), (2, 1)),
        ):
            m.mark_traversal_success(a, b)

        route = planner.plan_path(m, (0, 0), (2, 1), start_dir=CardinalDirection.EAST)
        self.assertTrue(route.found)
        self.assertNotIn((1, 1), route.tiles)  # Avoided swamp detour!
        self.assertEqual(route.tiles, [(0, 0), (1, 0), (2, 0), (2, 1)])

        # Unknown & unreachable destination handling
        m.get_or_create_tile((5, 5))
        m.mark_visited((5, 5))
        unreach = planner.plan_path(m, (0, 0), (5, 5))
        self.assertFalse(unreach.found)
        self.assertEqual(unreach.reason, "unreachable")

        # Trap endpoint blocked cleanly
        m.mark_trap((3, 0), from_tile=(2, 0))
        trap_route = planner.plan_path(m, (0, 0), (3, 0), allow_goal_unvisited=True)
        self.assertFalse(trap_route.found)

    def test_autonomous_exploration_loops_junctions_traps_swamps_on_both_profiles(self):
        # Construct an unfamiliar 4x3 maze with:
        # - A loop: (0,0)-(1,0)-(2,0)-(2,1)-(1,1)-(0,1)-(0,0)
        # - A dead-end junction branch: (1,0)->(1,-1) [CHECKPOINT]
        # - A dangerous trap dead-end: (2,0)->(3,0) [TRAP]
        # - A swamp + coloured room passage: (2,1)->(2,2) [SWAMP], (0,1)->(0,2) [PASSAGE_BLUE]
        tiles = {(0, 0), (1, 0), (2, 0), (3, 0), (1, -1), (0, 1), (1, 1), (2, 1), (0, 2), (2, 2)}
        open_edges = {
            make_edge_key((0, 0), (1, 0)),
            make_edge_key((1, 0), (2, 0)),
            make_edge_key((2, 0), (3, 0)),  # leads onto trap
            make_edge_key((1, 0), (1, -1)),  # checkpoint branch
            make_edge_key((0, 0), (0, 1)),
            make_edge_key((2, 0), (2, 1)),
            make_edge_key((0, 1), (1, 1)),
            make_edge_key((1, 1), (2, 1)),
            make_edge_key((0, 1), (0, 2)),  # blue passage
            make_edge_key((2, 1), (2, 2)),  # swamp
        }
        walls = _build_walls_for_maze(open_edges, tiles)

        for dev_factory, base_y, seed in (
            (_make_fast_custom_devices, 0.0, 101),
            (_make_default_epuck_devices, -0.031, 202),
        ):
            sim = _GridMazeWorldSim(
                devices=dev_factory(),
                open_tiles=tiles,
                walls=walls,
                traps={(3, 0)},
                swamps={(2, 2)},
                checkpoints={(1, -1)},
                passages={(0, 2): bytes([243, 90, 90, 255])},  # blue BGR
                init_yaw=-math.pi / 2.0,
                base_y=base_y,
                gps_sigma=0.0025,
                seed=seed,
                max_steps=12000,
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

            summary = explorer.run()
            self.assertEqual(summary.finish_reason, "returned_to_start")
            self.assertTrue(summary.returned_to_start)
            self.assertEqual(summary.final_tile, (0, 0))
            # All 9 safe tiles explored; trap (3,0) avoided and marked confirmed
            self.assertEqual(summary.visited_tiles, 9)
            self.assertEqual(summary.confirmed_traps, 1)
            self.assertIn((3, 0), explorer.maze.confirmed_traps)
            self.assertFalse(explorer.maze.get_or_create_tile((3, 0)).visited)
            self.assertGreaterEqual(summary.checkpoints_found, 1)
            self.assertGreaterEqual(summary.swamps_seen, 1)
            self.assertGreaterEqual(summary.room_connections_found, 1)
            self.assertGreaterEqual(summary.backtrack_count, 1)
            self.assertEqual(summary.lop_count, 0)

    def test_failed_movement_edge_lockout_and_supervisor_lop_relocation(self):
        # Corridor (0,0)-(1,0)-(2,0) plus alternate branch (0,0)-(0,1)
        tiles = {(0, 0), (1, 0), (2, 0), (0, 1)}
        open_edges = {
            make_edge_key((0, 0), (1, 0)),
            make_edge_key((1, 0), (2, 0)),
            make_edge_key((0, 0), (0, 1)),
        }
        walls = _build_walls_for_maze(open_edges, tiles)
        sim = _GridMazeWorldSim(
            devices=_make_fast_custom_devices(),
            open_tiles=tiles,
            walls=walls,
            init_yaw=-math.pi / 2.0,
            base_y=0.0,
            max_steps=8000,
        )
        # Hidden obstacle between (0,0) and (1,0) stalls motion without sensor range blocking
        sim.block_edge_physically = ((0, 0), (1, 0))
        sim.expose_block_to_range = False

        logger = RobotLogger(level="ERROR")
        hal = RobotHAL(robot=sim, logger=logger)
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        comms = SupervisorComms(hal)
        watchdog = AntiLopWatchdog(
            hal, sensors, localizer, terrain, motion, comms,
            translation_stall_s=1.0,
            max_consecutive_recoveries=4,
            recovery_cooldown_s=0.1,
        )
        explorer = AutonomousExplorer(
            hal, sensors, localizer, terrain, motion, comms, watchdog, logger, print_ascii_map=False
        )
        summary = explorer.run()

        # Must NOT have marked unreachable (1,0) or (2,0) as visited; must have visited (0,0) & (0,1)!
        self.assertFalse(explorer.maze.get_or_create_tile((1, 0)).visited)
        self.assertTrue(explorer.maze.get_or_create_tile((0, 1)).visited)
        self.assertGreaterEqual(summary.recovery_count, 1)

        # Verify supervisor 'L' Lack of Progress relocation mid-run recovers cleanly
        sim2 = _GridMazeWorldSim(
            devices=_make_default_epuck_devices(),
            open_tiles={(0, 0), (1, 0), (2, 0)},
            walls=_build_walls_for_maze(
                {make_edge_key((0, 0), (1, 0)), make_edge_key((1, 0), (2, 0))},
                {(0, 0), (1, 0), (2, 0)},
            ),
            init_yaw=-math.pi / 2.0,
            base_y=-0.031,
            max_steps=6000,
        )
        # Teleport to start facing NORTH into wall + inject 'L' on step 90
        orig_step = sim2.step
        injected = {"done": False}

        def _inject_lop_step(ms: int) -> int:
            rc = orig_step(ms)
            if not injected["done"] and sim2.steps >= 95:
                injected["done"] = True
                sim2.x, sim2.z, sim2.yaw = sim2.origin_x, sim2.origin_z, 0.0
                sim2.devices["receiver"].queue.append(struct.pack("c", b"L"))
                sim2._update_world_sensors()
            return rc

        sim2.step = _inject_lop_step
        hal2 = RobotHAL(robot=sim2, logger=logger)
        sensors2 = SensorSuite(hal2)
        loc2 = RobotLocalizer(hal2, sensors2)
        ter2 = TerrainClassifier(sensors2)
        mot2 = MotionController(hal2, sensors2, localizer=loc2, terrain=ter2)
        com2 = SupervisorComms(hal2)
        wd2 = AntiLopWatchdog(hal2, sensors2, loc2, ter2, mot2, com2)
        exp2 = AutonomousExplorer(hal2, sensors2, loc2, ter2, mot2, com2, wd2, logger, print_ascii_map=False)
        sum2 = exp2.run()
        self.assertEqual(sum2.lop_count, 1)
        self.assertEqual(sum2.visited_tiles, 3)
        self.assertTrue(sum2.returned_to_start)

    def test_time_limit_return_to_start_and_60s_smoke_bundle_mode(self):
        # Long corridor (0,0)..(8,0) where 15s cap stops partway and safely returns home!
        tiles = {(i, 0) for i in range(9)}
        open_edges = {make_edge_key((i, 0), (i + 1, 0)) for i in range(8)}
        walls = _build_walls_for_maze(open_edges, tiles)

        sim = _GridMazeWorldSim(
            devices=_make_default_epuck_devices(),
            open_tiles=tiles,
            walls=walls,
            init_yaw=-math.pi / 2.0,
            base_y=-0.031,
            max_steps=8000,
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
            hal,
            sensors,
            localizer,
            terrain,
            motion,
            comms,
            watchdog,
            logger,
            max_explore_sim_s=18.0,
            print_ascii_map=False,
        )
        summary = explorer.run()
        # Explored more than Phase 3's 2 segments (>2 tiles), stopped early via time budget, and returned to (0,0)
        self.assertGreaterEqual(summary.visited_tiles, 3)
        self.assertLess(summary.visited_tiles, 9)
        self.assertTrue(summary.returned_to_start)
        self.assertEqual(summary.finish_reason, "returned_to_start")
        self.assertEqual(summary.confirmed_traps, 0)  # Phase 3 false-trap regression preserved!

        # Verify standalone bundle runs Phase 4 exploration cleanly
        out_path = REPO_ROOT / "dist" / "rescue_bot_bundled.py"
        written = bundle_controller(REPO_ROOT / "rescue_bot", out_path)
        src = written.read_text(encoding="utf-8")
        ast.parse(src, filename=str(written))
        spec = importlib.util.spec_from_file_location("rescue_bot_phase4_bundle_test", str(written))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sim_b = _GridMazeWorldSim(
            devices=_make_fast_custom_devices(),
            open_tiles={(0, 0), (1, 0), (2, 0)},
            walls=_build_walls_for_maze(
                {make_edge_key((0, 0), (1, 0)), make_edge_key((1, 0), (2, 0))},
                {(0, 0), (1, 0), (2, 0)},
            ),
            init_yaw=-math.pi / 2.0,
            base_y=0.0,
            max_steps=4000,
        )
        b_logger = mod.RobotLogger(level="ERROR")
        b_hal = mod.RobotHAL(robot=sim_b, logger=b_logger)
        b_sens = mod.SensorSuite(b_hal)
        b_loc = mod.RobotLocalizer(b_hal, b_sens)
        b_ter = mod.TerrainClassifier(b_sens)
        b_mot = mod.MotionController(b_hal, b_sens, localizer=b_loc, terrain=b_ter)
        b_com = mod.SupervisorComms(b_hal)
        b_wd = mod.AntiLopWatchdog(b_hal, b_sens, b_loc, b_ter, b_mot, b_com)
        b_sum = mod.run_phase4_exploration(
            b_hal, b_sens, b_loc, b_ter, b_mot, b_com, b_wd, b_logger,
            max_explore_sim_s=60.0,
            print_ascii_map=True,
        )
        self.assertEqual(b_sum.visited_tiles, 3)
        self.assertTrue(b_sum.returned_to_start)
        self.assertRegex(b_sum.ascii_map, r"[<>^v]")
        self.assertIn(".", b_sum.ascii_map)


if __name__ == "__main__":
    unittest.main(verbosity=2)
