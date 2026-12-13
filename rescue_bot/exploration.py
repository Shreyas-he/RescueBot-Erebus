"""Phase 4 autonomous maze exploration state machine (DFS + Frontier + Safe Return)."""

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import (
    DEFAULT_MATCH_TIME_LIMIT_S,
    EDGE_RECONCILE_MAX_ATTEMPTS,
    EXPLORE_MAX_STATE_TRANSITIONS,
    MAP_HEADING_ALIGN_TOL_DEG,
    RETURN_TO_START_PER_STEP_S,
    RETURN_TO_START_RESERVE_BASE_S,
    TILE_ARRIVAL_TOLERANCE_M,
    TILE_SIZE_M,
    WALL_CONFIRM_OBSERVATIONS,
    TerrainType,
)
from rescue_bot.hal import RobotHAL, audit_hal_against_custom_config
from rescue_bot.kinematics import MotionController, MotionResult
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.maze_map import (
    CardinalDirection,
    EdgeKey,
    EdgeState,
    MazeMap,
    direction_from_delta,
    make_edge_key,
    nearest_cardinal_direction,
)
from rescue_bot.obstacle_detection import ObstacleObservation, ObstacleObserver
from rescue_bot.path_planner import PathPlanner, PlannedRoute
from rescue_bot.sensors import SensorSuite, wrap_angle_rad
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog


class NavigationState(str, Enum):
    """Explicit bounded state machine states for Phase 4 autonomous exploration."""

    INITIALIZE = "INITIALIZE"
    CALIBRATE = "CALIBRATE"
    OBSERVE = "OBSERVE"
    SELECT_DIRECTION = "SELECT_DIRECTION"
    ALIGN = "ALIGN"
    MOVE_FORWARD = "MOVE_FORWARD"
    UPDATE_MAP = "UPDATE_MAP"
    HANDLE_OBSTACLE = "HANDLE_OBSTACLE"
    HANDLE_TRAP = "HANDLE_TRAP"
    RECOVER = "RECOVER"
    BACKTRACK = "BACKTRACK"
    RETURN_TO_START = "RETURN_TO_START"
    RESCUE_TARGET = "RESCUE_TARGET"
    ENDGAME_OPTIMIZATION = "ENDGAME_OPTIMIZATION"
    FINISHED = "FINISHED"


@dataclass(frozen=True)
class ExplorationSummary:
    """Structured final outcome and metrics of a Phase 4 autonomous run."""

    finish_reason: str
    profile: str
    visited_tiles: int
    frontier_count: int
    confirmed_walls: int
    confirmed_traps: int
    checkpoints_found: int
    swamps_seen: int
    room_connections_found: int
    backtrack_count: int
    recovery_count: int
    obstacle_events: int
    trap_events: int
    lop_count: int
    state_transitions: int
    elapsed_sim_s: float
    returned_to_start: bool
    final_tile: Tuple[int, int]
    final_distance_from_start_m: float
    ascii_map: str
    map_matrix_shape: Tuple[int, int] = (0, 0)
    rescue_cycles: int = 0
    rescue_eligible_or_reported: int = 0
    live_reports_sent: int = 0
    live_map_submitted: bool = False
    live_exit_sent: bool = False
    score_before_finish: Optional[float] = None
    score_after_finish: Optional[float] = None
    real_elapsed_s: float = 0.0
    map_matrix_preview: str = ""
    official_map_matrix: Tuple[Tuple[str, ...], ...] = ()
    endgame_cycles: int = 0
    map_score_before: Optional[float] = None
    map_score_after: Optional[float] = None
    exit_score_before: Optional[float] = None
    exit_score_after: Optional[float] = None


class AutonomousExplorer:
    """Orchestrates sensor observation, mapping, hybrid DFS/frontier planning, and recovery."""

    def __init__(
        self,
        hal: RobotHAL,
        sensors: SensorSuite,
        localizer: RobotLocalizer,
        terrain: TerrainClassifier,
        motion: MotionController,
        comms: SupervisorComms,
        watchdog: AntiLopWatchdog,
        logger: RobotLogger,
        observer: Optional[ObstacleObserver] = None,
        maze: Optional[MazeMap] = None,
        planner: Optional[PathPlanner] = None,
        max_explore_sim_s: Optional[float] = None,
        custom_config_path: Optional[str] = None,
        print_ascii_map: bool = True,
        telemetry_interval_s: float = 2.0,
        rescue_coordinator: Optional[object] = None,
        enable_live_scoring: bool = False,
        submit_map_on_finish: bool = False,
        send_exit_on_finish: bool = False,
        allow_map_scoring_only: bool = False,
        diagnostic_callback: Optional[Callable[[str, ExplorationSummary], None]] = None,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.terrain = terrain
        self.motion = motion
        self.comms = comms
        self.watchdog = watchdog
        self.logger = logger
        self.observer = observer or ObstacleObserver(hal, sensors)
        self.maze = maze or MazeMap()
        self.planner = planner or PathPlanner()
        self.max_explore_sim_s = max_explore_sim_s
        self.custom_config_path = custom_config_path
        self.print_ascii_map = print_ascii_map
        self.telemetry_interval_s = telemetry_interval_s
        self.rescue_coordinator: Optional[Any] = rescue_coordinator
        self.enable_live_scoring = bool(enable_live_scoring)
        self.allow_map_scoring_only = bool(allow_map_scoring_only)
        self.submit_map_on_finish = bool(submit_map_on_finish) and (
            self.enable_live_scoring or self.allow_map_scoring_only
        )
        self.send_exit_on_finish = bool(send_exit_on_finish) and self.enable_live_scoring
        self.diagnostic_callback = diagnostic_callback

        self.state: NavigationState = NavigationState.INITIALIZE
        self.current_tile: Tuple[int, int] = (0, 0)
        self.current_dir: CardinalDirection = CardinalDirection.NORTH
        self.target_tile: Optional[Tuple[int, int]] = None
        self.target_dir: Optional[CardinalDirection] = None

        self._active_route: Optional[PlannedRoute] = None
        self._route_cursor: int = 0
        self._returning_to_start: bool = False
        self._decision_reason: str = "startup"
        self._finish_reason: str = "running"

        self._last_obs: Optional[ObstacleObservation] = None
        self._last_move_result: Optional[MotionResult] = None
        self._last_lop_seen: int = comms.lop_count

        self._start_sim_t: float = 0.0
        self._start_wall_t: float = time.perf_counter()
        self._last_telemetry_t: float = -10.0
        self._last_game_info_req_t: float = -10.0
        self._state_transitions: int = 0
        self._backtrack_count: int = 0
        self._obstacle_events: int = 0
        self._trap_events: int = 0
        self._reconcile_attempts: int = 0
        self._already_at_goal_retries: int = 0
        self._consecutive_recoveries_no_tile: int = 0
        self._last_return_available: bool = True
        self._edge_failures: Dict[EdgeKey, int] = {}
        self._return_edge_blacklist: Set[EdgeKey] = set()
        self._live_map_submitted: bool = False
        self._live_exit_sent: bool = False
        self._endgame_cycles_attempted: int = 0
        self._endgame_reacquire_scans: int = 0
        self._endgame_done: bool = False

        if hasattr(self.motion, "set_terrain_observation_callback"):
            self.motion.set_terrain_observation_callback(self._on_motion_terrain_reading)

    def _on_motion_terrain_reading(self, sx_m: float, sz_m: float, reading: Any) -> None:
        """Continuously map special floor terrains and validate/correct tile terrain from sensor pose."""
        t_type = getattr(reading, "terrain", TerrainType.UNKNOWN)
        tile = self.maze.world_to_tile(sx_m, sz_m)
        cx, cz = self.maze.tile_to_world(tile)
        if abs(sx_m - cx) > 0.050 or abs(sz_m - cz) > 0.050:
            return

        if t_type == TerrainType.NORMAL:
            # Feed clear normal readings near tile center to contradict any transient checkpoint vote
            if abs(sx_m - cx) <= 0.042 and abs(sz_m - cz) <= 0.042:
                node_pre = self.maze.tiles.get(tile)
                was_cp = bool(node_pre is not None and node_pre.is_checkpoint)
                self.maze.update_tile_terrain(tile, TerrainType.NORMAL, confirmed=True)
                if was_cp and node_pre is not None and not node_pre.is_checkpoint:
                    self.logger.info(
                        f"TerrainCorrected | tile={tile} false_checkpoint -> normal | "
                        f"RGB=({reading.r},{reading.g},{reading.b}) conf={reading.confidence:.2f}"
                    )
            return

        if t_type not in (
            TerrainType.CHECKPOINT,
            TerrainType.SWAMP,
            TerrainType.PASSAGE_BLUE,
            TerrainType.PASSAGE_YELLOW,
            TerrainType.PASSAGE_GREEN,
            TerrainType.PASSAGE_PURPLE,
            TerrainType.PASSAGE_ORANGE,
            TerrainType.PASSAGE_RED,
        ):
            return

        cp_ok = t_type != TerrainType.CHECKPOINT or bool(getattr(reading, "checkpoint_confirmed", False))
        if t_type == TerrainType.CHECKPOINT and (abs(sx_m - cx) > 0.056 or abs(sz_m - cz) > 0.056):
            return

        node = self.maze.tiles.get(tile)
        was_cp = bool(node is not None and node.is_checkpoint)
        already_recorded = (
            node is not None
            and (
                (t_type == TerrainType.CHECKPOINT and node.is_checkpoint)
                or (t_type == TerrainType.SWAMP and node.is_swamp)
                or (node.room_connection is not None and t_type not in (TerrainType.CHECKPOINT, TerrainType.SWAMP))
            )
        )
        updated_node = self.maze.update_tile_terrain(tile, t_type, confirmed=cp_ok)
        if t_type == TerrainType.CHECKPOINT and not updated_node.is_start:
            self.logger.info(
                f"CheckpointSample | tile={tile} sensor=({sx_m:.3f},{sz_m:.3f}) | "
                f"RGB=({reading.r},{reading.g},{reading.b}) conf={reading.confidence:.2f} | "
                f"confirmed_flag={cp_ok} hits={updated_node.checkpoint_candidate_hits} "
                f"votes={updated_node.checkpoint_votes} tile_is_cp={updated_node.is_checkpoint}"
            )
        became_cp = t_type == TerrainType.CHECKPOINT and (not was_cp) and updated_node.is_checkpoint
        if (t_type != TerrainType.CHECKPOINT and not already_recorded) or became_cp:
            if t_type != TerrainType.CHECKPOINT or not updated_node.is_start:
                reason = getattr(reading, "terrain_reason", "") or t_type.value
                if became_cp and not cp_ok:
                    reason = f"spatial_multi_hit(hits={updated_node.checkpoint_candidate_hits})"
                self.logger.info(
                    f"Continuous terrain mapped | tile={tile} terrain={t_type.value} | "
                    f"sensor=({sx_m:.3f},{sz_m:.3f}) | RGB=({reading.r},{reading.g},{reading.b}) | "
                    f"conf={reading.confidence:.2f} | reason={reason}"
                )

    def _run_bounded_reacquisition_if_promising(self) -> None:
        """Scan promising obs=1 targets safely when margin permits; keeps tile/heading synced."""
        if self.rescue_coordinator is None or self._returning_to_start:
            return
        if (self._remaining_time_budget_s() - self._return_reserve_s()) < 10.0:
            return
        now_s = float(self.hal.get_time())
        promising = self.rescue_coordinator.registry.get_promising_unconfirmed_targets(now_s)
        if not promising:
            return
        cand = promising[0]
        pre_tile = self.current_tile
        # Allow stationary multi-angle reacquisition during active exploration without hijacking DFS routes
        allow_hop = len(self.maze.get_frontiers()) == 0
        self.rescue_coordinator.execute_active_reacquisition_scan(cand, allow_one_hop_step=allow_hop)
        pose_r = self.localizer.resync_from_gps()
        new_tile = self.maze.world_to_tile(pose_r.x, pose_r.z)
        self.current_dir = nearest_cardinal_direction(pose_r.yaw_rad)
        if new_tile != pre_tile:
            self.current_tile = new_tile
            self._active_route = None
            self._route_cursor = 0

    def _transition(self, new_state: NavigationState, reason: str = "") -> None:
        if new_state != self.state:
            self.logger.debug(
                f"State {self.state.value} -> {new_state.value}"
                + (f" ({reason})" if reason else "")
            )
            self.state = new_state
        self._state_transitions += 1

    def _refresh_game_info_if_due(self) -> None:
        now = self.hal.get_time()
        self.comms.poll_packets()
        if (now - self._last_game_info_req_t) >= 1.5:
            self.comms.request_game_info()
            self._last_game_info_req_t = now

    def _remaining_time_budgets(self) -> Tuple[Optional[float], float]:
        """Return `(official_game_time_left_s_or_None, real_sim_budget_left_s)`."""
        self._refresh_game_info_if_due()
        now = self.hal.get_time()
        elapsed_run = max(0.0, now - self._start_sim_t)

        info = self.comms.latest_game_info
        game_left: Optional[float] = float(info.remaining_game_time_s) if info is not None else None
        real_limits: List[float] = []
        wall_elapsed = max(0.0, time.perf_counter() - self._start_wall_t)
        real_limits.append(max(0.0, 560.0 - wall_elapsed))
        if info is not None:
            real_limits.append(float(info.remaining_real_time_s))
        else:
            real_limits.append(max(0.0, DEFAULT_MATCH_TIME_LIMIT_S - elapsed_run))
        if self.max_explore_sim_s is not None:
            real_limits.append(max(0.0, self.max_explore_sim_s - elapsed_run))
        return game_left, min(real_limits)

    def _remaining_time_budget_s(self) -> float:
        """Compute minimum effective remaining exploration time budget."""
        game_left, real_left = self._remaining_time_budgets()
        if game_left is None:
            return real_left
        return min(game_left, real_left)

    def _estimate_return_reserves(self) -> Tuple[float, float, bool]:
        """Return `(real_reserve_s, game_reserve_s, return_path_available)`."""
        if self.current_tile == (0, 0):
            return 4.0, 4.0, True

        ret = self.planner.plan_path(
            self.maze, self.current_tile, (0, 0), self.current_dir, allow_goal_unvisited=False
        )
        avail = ret.found
        if not ret.found:
            fb = self.planner.plan_fallback_return(
                self.maze, self.current_tile, (0, 0), self.current_dir
            )
            if fb.found:
                ret = fb
                avail = True

        if ret.found:
            hops = max(0, len(ret.tiles) - 1)
            est_real = ret.estimated_time_s * 1.40 + hops * 0.35
            est_game = max(est_real, ret.estimated_game_time_s * 1.35 + hops * 0.35)
            if self.max_explore_sim_s is not None and self.max_explore_sim_s <= 90.0:
                base = min(self.max_explore_sim_s * 0.25, 14.0)
            else:
                base = min(RETURN_TO_START_RESERVE_BASE_S + 4.0, 10.0 + hops * 0.45 + 3.0)
            return base + est_real, base + est_game, avail

        manhattan = abs(self.current_tile[0]) + abs(self.current_tile[1])
        est = manhattan * RETURN_TO_START_PER_STEP_S
        if self.max_explore_sim_s is not None and self.max_explore_sim_s <= 90.0:
            base = min(self.max_explore_sim_s * 0.25, 14.0)
        else:
            base = RETURN_TO_START_RESERVE_BASE_S
        return base + est, base + est, False

    def _return_reserve_s(self) -> float:
        """Reserve conservative real time to traverse known shortest path safely back to start."""
        real_res, _, _ = self._estimate_return_reserves()
        return real_res

    def _should_return_to_start(self) -> bool:
        game_left, real_left = self._remaining_time_budgets()
        real_res, game_res, avail = self._estimate_return_reserves()
        self._last_return_available = avail
        if real_left <= real_res:
            return True
        if game_left is not None and game_left <= game_res:
            return True
        return False

    def _flush_edge_events(self) -> None:
        for ev in self.maze.consume_edge_events():
            if "traversed" in ev or "Reopened" in ev:
                self.logger.warn(f"MapEdge | {ev}")
            else:
                self.logger.debug(f"MapEdge | {ev}")

    def _log_status(self, force: bool = False) -> None:
        self._flush_edge_events()
        now = self.hal.get_time()
        if not force and (now - self._last_telemetry_t) < self.telemetry_interval_s:
            return
        self._last_telemetry_t = now
        self._refresh_game_info_if_due()
        obs = self._last_obs
        f_s = f"{obs.front.distance_m:.3f}m" if (obs and obs.front.distance_m is not None) else "N/A"
        l_s = f"{obs.left.distance_m:.3f}m" if (obs and obs.left.distance_m is not None) else "N/A"
        r_s = f"{obs.right.distance_m:.3f}m" if (obs and obs.right.distance_m is not None) else "N/A"
        info = self.comms.latest_game_info
        t_left = f"{info.remaining_game_time_s}s" if info else f"~{self._remaining_time_budget_s():.0f}s"
        frontiers = self.maze.get_frontiers()
        pose = self.localizer.current_pose()
        sel = self.target_dir.short_name if self.target_dir is not None else "-"
        t_read = self.terrain.last_reading
        t_name = t_read.terrain.value if t_read is not None else "unknown"
        _, _, ret_avail = self._estimate_return_reserves()
        self._last_return_available = ret_avail
        self.logger.info(
            f"Nav | state={self.state.value} | tile={self.current_tile} pos=({pose.x:.3f},{pose.z:.3f}) "
            f"hdg={self.current_dir.short_name}({pose.yaw_deg:.1f}deg) terrain={t_name} | "
            f"CLR(F={f_s},L={l_s},R={r_s}) | next={sel} ({self._decision_reason}) | "
            f"visited={self.maze.visited_count()} frontiers={len(frontiers)} "
            f"walls={self.maze.confirmed_wall_count()} traversed_edges={len(self.maze.traversed_edges)} "
            f"traps={len(self.maze.confirmed_traps)} return_ok={ret_avail} | "
            f"backtracks={self._backtrack_count} recoveries={self.watchdog.total_recoveries} "
            f"LoP={self.comms.lop_count} | t_rem={t_left}"
        )

    def _snap_to_nearest_cardinal(self) -> bool:
        pose = self.localizer.update()
        target_d = nearest_cardinal_direction(pose.yaw_rad)
        diff = abs(wrap_angle_rad(target_d.yaw_rad - pose.yaw_rad))
        # Stay strictly tighter than MAP_HEADING_ALIGN_TOL_DEG so map_to_world_cardinals() never returns {}
        snap_thresh_rad = math.radians(max(2.0, MAP_HEADING_ALIGN_TOL_DEG - 2.0))
        if diff > snap_thresh_rad:
            res = self.motion.turn_to_yaw(target_d.yaw_rad)
            if not res.success and res.reason == "sim_ended":
                return False
            self.hal.step()
        self.current_dir = nearest_cardinal_direction(self.localizer.update().yaw_rad)
        return True

    def _record_current_surroundings(self, obs: ObstacleObservation) -> None:
        pose = self.localizer.update()
        mapped = self.observer.map_to_world_cardinals(obs, pose.yaw_rad)
        if not mapped:
            if not self._snap_to_nearest_cardinal():
                return
            obs = self.observer.observe()
            self._last_obs = obs
            pose = self.localizer.update()
            mapped = self.observer.map_to_world_cardinals(obs, pose.yaw_rad)

        for d_idx, reading in mapped.items():
            d = CardinalDirection(d_idx)
            # Weight current-front observations higher since IR ps0/ps7 & LiDAR front cone are widest/cleanest
            confirm_front = d == self.current_dir and obs.source == "lidar"
            self.maze.record_edge_observation(self.current_tile, d, reading, force_confirm=confirm_front)
        if obs.source == "lidar":
            scan_l = self.sensors.read_lidar()
            if scan_l is not None:
                self.maze.record_lidar_scan(pose.x, pose.z, pose.yaw_rad, scan_l)

    def _select_adjacent_unvisited(self) -> Optional[CardinalDirection]:
        """Choose best immediately reachable unvisited non-trap neighbor deterministically."""
        best_dir: Optional[CardinalDirection] = None
        best_score: float = 1e9

        # Deterministic cardinal order: prefer straight ahead, then right/left 90, then back
        for d in CardinalDirection:
            if not self.maze.is_edge_traversable(self.current_tile, d):
                continue
            nb = self.maze.neighbor_tile(self.current_tile, d)
            nb_node = self.maze.get_or_create_tile(nb)
            if nb_node.visited or nb_node.is_trap:
                continue

            turns = min(abs(int(self.current_dir) - int(d)) % 4, 4 - (abs(int(self.current_dir) - int(d)) % 4))
            score = 0.0 if turns == 0 else (0.35 if turns == 1 else 0.80)
            if nb_node.is_swamp:
                score += 4.0
            edge = self.maze.get_edge(self.current_tile, d)
            if edge.open_votes < WALL_CONFIRM_OBSERVATIONS:
                score += 0.15
            # Deterministic directional rank favors N -> E -> S -> W on exact ties
            tie_rank = (0, 3, 2, 1)[int(d)] * 1e-4
            total = score + tie_rank
            if total < best_score:
                best_score = total
                best_dir = d
        return best_dir

    def _handle_initialize(self) -> None:
        if not self.hal.step():
            self._finish_reason = "sim_ended"
            self._transition(NavigationState.FINISHED, "sim_ended")
            return
        self.comms.poll_packets()
        self.comms.wait_for_game_info(timeout_s=0.5)
        self._start_sim_t = self.hal.get_time()

        if self.custom_config_path:
            audit, missing = audit_hal_against_custom_config(self.hal, self.custom_config_path)
            self.logger.info(
                f"Custom config check: valid={audit.valid} ({audit.total_cost}/{audit.budget} pts), "
                f"active_profile={self.hal.capabilities.profile}, missing={missing if missing else 'none'}"
            )
        self._transition(NavigationState.CALIBRATE, "hardware_ready")

    def _calibrate_initial_world_heading_via_gps(self) -> None:
        """Calibrate world NUE heading on IMU-less robots (e.g. default_epuck) via short 5 cm probe."""
        if self.hal.imu is not None or self.hal.gps is None:
            return
        obs = self.observer.observe()
        # Ensure ~5.5 cm safe forward space inside current tile / opening before probing
        if obs.front.is_blocked:
            if obs.right.is_open:
                self.motion.turn_right_deg(90.0)
            elif obs.left.is_open:
                self.motion.turn_left_deg(90.0)
            elif obs.back.is_open:
                self.motion.turn_by_angle(math.pi)
            else:
                self.logger.warn("GPS heading probe skipped: all directions blocked at start tile.")
                return
            self.hal.step()

        g0 = self.sensors.read_gps()
        o0 = self.sensors.read_orientation()
        if g0 is None or o0 is None:
            return
        res = self.motion.move_distance(
            0.055,
            speed_rad_s=3.8,
            hold_heading=True,
            stop_on_obstacle=True,
            stop_on_trap=True,
        )
        self.hal.step()
        g1 = self.sensors.read_gps()
        o1 = self.sensors.read_orientation()
        if g1 is not None and o1 is not None:
            dx = g1.x - g0.x
            dz = g1.z - g0.z
            moved = math.hypot(dx, dz)
            if moved >= 0.025:
                measured_yaw = wrap_angle_rad(math.atan2(-dx, -dz))
                calibrated_yaw = wrap_angle_rad(measured_yaw + wrap_angle_rad(o1.yaw - o0.yaw))
                self.localizer.set_world_yaw(calibrated_yaw, sync_start_yaw=True)
                self.logger.info(
                    f"GPS heading calibrated ({moved:.3f}m probe): world_yaw={math.degrees(calibrated_yaw):.1f}deg"
                )
        # Return smoothly back to start position
        if abs(res.traveled_m) >= 0.010:
            self.motion.move_distance(
                -abs(res.traveled_m),
                speed_rad_s=3.8,
                hold_heading=True,
                stop_on_obstacle=True,
                stop_on_trap=False,
            )
        # Snap cleanly onto exact cardinal orientation if slightly tilted
        pose_now = self.localizer.update()
        card_now = nearest_cardinal_direction(pose_now.yaw_rad)
        if abs(wrap_angle_rad(card_now.yaw_rad - pose_now.yaw_rad)) > math.radians(3.0):
            self.motion.turn_to_yaw(card_now.yaw_rad)

    def _handle_calibrate(self) -> None:
        for _ in range(4):
            if not self.hal.step():
                self._finish_reason = "sim_ended"
                self._transition(NavigationState.FINISHED, "sim_ended")
                return
        self._calibrate_initial_world_heading_via_gps()
        pose = self.localizer.update()
        self.maze.set_origin(pose.start_x, pose.start_z)
        self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
        self.current_dir = nearest_cardinal_direction(pose.yaw_rad)
        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
        self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)
        self.watchdog.reset_stall_window()
        self.logger.info(
            f"Calibrated start pose=({pose.start_x:.3f}, {pose.start_y:.3f}, {pose.start_z:.3f}), "
            f"yaw={pose.yaw_deg:.1f}deg [{pose.heading_source}], origin_tile={self.current_tile}"
        )
        self._transition(NavigationState.OBSERVE, "calibrated")

    def _handle_observe(self) -> None:
        if self.watchdog.poll_and_handle_official_lop(align_if_blocked=False):
            self._transition(NavigationState.RECOVER, "official_lop")
            return

        pose = self.localizer.resync_from_gps()
        self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
        self.current_dir = nearest_cardinal_direction(pose.yaw_rad)

        if (self._returning_to_start or (self._active_route is not None and self._route_cursor < len(self._active_route.directions))) and (
            self.maze.get_or_create_tile(self.current_tile).visited
        ):
            obs = self.observer.observe()
        else:
            obs = self.observer.observe_settled(settle_steps=1, sample_steps=1)
        self._last_obs = obs
        self._record_current_surroundings(obs)

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
        self.maze.update_tile_terrain(self.current_tile, t_read.terrain, confirmed=cp_ok)

        self._log_status(force=False)

        if self._returning_to_start:
            self._transition(NavigationState.RETURN_TO_START, "returning_start")
            return

        # Scan promising obs=1 candidates before backtracking/leaving the corridor
        self._run_bounded_reacquisition_if_promising()

        if self._active_route is not None and self._route_cursor < len(self._active_route.directions):
            self._transition(NavigationState.BACKTRACK, "continue_backtrack")
            return

        self._transition(NavigationState.SELECT_DIRECTION, "observed")

    def _reconcile_current_frontier_tile(self) -> bool:
        """Observe, center if safely needed, and validate arrival before marking `current_tile` visited."""
        pose = self.localizer.resync_from_gps()
        cx, cz = self.maze.tile_to_world(self.current_tile)
        err = math.hypot(pose.x - cx, pose.z - cz)
        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_read.is_hazard or self.current_tile in self.maze.confirmed_traps:
            return False

        if self.hal.gps is not None and 0.048 < err <= 0.095:
            self._recenter_on_tile(self.current_tile)
            pose = self.localizer.resync_from_gps()
            err = math.hypot(pose.x - cx, pose.z - cz)

        if self.hal.gps is None or err <= max(TILE_ARRIVAL_TOLERANCE_M, 0.048):
            cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
            self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)
            obs = self.observer.observe_settled(settle_steps=1, sample_steps=1)
            self._last_obs = obs
            self._record_current_surroundings(obs)
            return True
        return False

    def _handle_select_direction(self) -> None:
        if not self.maze.get_or_create_tile(self.current_tile).visited:
            self._reconcile_current_frontier_tile()

        if self._should_return_to_start():
            self._active_route = None
            if self.current_tile == (0, 0):
                self._finish_reason = "time_limit_at_start"
                self._transition(NavigationState.FINISHED, self._finish_reason)
            else:
                self._returning_to_start = True
                self._decision_reason = "time_budget_return"
                self._log_status(force=True)
                self._transition(NavigationState.RETURN_TO_START, "time_budget")
            return

        # Active reacquisition + rescue opportunity prioritization within safe return reserve
        if self.rescue_coordinator is not None and not self._returning_to_start:
            self._run_bounded_reacquisition_if_promising()

            if self.rescue_coordinator.has_pending_target(
                self.current_tile,
                self.current_dir,
                self._remaining_time_budget_s(),
                self._return_reserve_s(),
            ):
                self._decision_reason = "rescue_confirmed_target"
                self._transition(NavigationState.RESCUE_TARGET, self._decision_reason)
                return

        adj_dir = self._select_adjacent_unvisited()
        if adj_dir is not None:
            self._already_at_goal_retries = 0
            self.target_dir = adj_dir
            self.target_tile = self.maze.neighbor_tile(self.current_tile, adj_dir)
            self._decision_reason = f"dfs_adjacent_{adj_dir.short_name}"
            self._transition(NavigationState.ALIGN, self._decision_reason)
            return

        # Junction exhausted or dead end: plan shortest safe path to nearest open frontier
        route = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir)
        while (
            route.found
            and (route.reason == "already_at_goal" or not route.directions)
            and self._already_at_goal_retries < 3
        ):
            self._already_at_goal_retries += 1
            self.logger.warn(
                f"Frontier planner returned {route.reason} at {self.current_tile}; "
                f"reconciling tile & recomputing frontiers ({self._already_at_goal_retries}/3)."
            )
            self._reconcile_current_frontier_tile()
            adj_dir = self._select_adjacent_unvisited()
            if adj_dir is not None:
                self._already_at_goal_retries = 0
                self.target_dir = adj_dir
                self.target_tile = self.maze.neighbor_tile(self.current_tile, adj_dir)
                self._decision_reason = f"reconcile_adjacent_{adj_dir.short_name}"
                self._transition(NavigationState.ALIGN, self._decision_reason)
                return
            rem_frontiers = [f for f in self.maze.get_frontiers() if f != self.current_tile]
            if not rem_frontiers:
                route = PlannedRoute(False, [], [], 0.0, 0.0, "no_frontiers")
                break
            route = self.planner.find_best_frontier(
                self.maze, self.current_tile, self.current_dir, frontiers=rem_frontiers
            )

        if route.found and route.directions:
            self._already_at_goal_retries = 0
            self._active_route = route
            self._route_cursor = 0
            self._backtrack_count += 1
            self._decision_reason = f"frontier_backtrack->{route.tiles[-1]}"
            self._log_status(force=True)
            self._transition(NavigationState.BACKTRACK, self._decision_reason)
            return

        # Reconcile previously traversed edges before giving up if frontiers remain & time allows
        remaining_frontiers = self.maze.get_frontiers()
        if (
            remaining_frontiers
            and not self._should_return_to_start()
            and self._reconcile_attempts < EDGE_RECONCILE_MAX_ATTEMPTS
        ):
            self._reconcile_attempts += 1
            reopened = self.maze.reconcile_traversed_edges(excluded_edges=self._return_edge_blacklist)
            self.logger.warn(
                f"Frontier route failed (reason={route.reason}, remaining_frontiers={len(remaining_frontiers)}); "
                f"reconciled traversed edges={reopened if reopened else 'none'}."
            )
            if reopened:
                route = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir)
                if route.found and route.directions:
                    self._active_route = route
                    self._route_cursor = 0
                    self._backtrack_count += 1
                    self._decision_reason = f"frontier_reconcile->{route.tiles[-1]}"
                    self._log_status(force=True)
                    self._transition(NavigationState.BACKTRACK, self._decision_reason)
                    return

        if remaining_frontiers:
            self.logger.warn(
                f"Ending exploration with {len(remaining_frontiers)} unreachable frontier(s) (route_reason={route.reason})."
            )

        # Final rescue & endgame optimization sweep before committing to RETURN_TO_START
        if self.rescue_coordinator is not None and not self._should_return_to_start():
            if self.rescue_coordinator.has_pending_target(
                self.current_tile,
                self.current_dir,
                self._remaining_time_budget_s(),
                self._return_reserve_s(),
            ):
                self._decision_reason = "rescue_before_return"
                self._transition(NavigationState.RESCUE_TARGET, self._decision_reason)
                return

            margin_s = self._remaining_time_budget_s() - self._return_reserve_s()
            if (not self._endgame_done) and margin_s >= 8.0 and (not remaining_frontiers):
                self._decision_reason = "endgame_optimization"
                self._transition(NavigationState.ENDGAME_OPTIMIZATION, self._decision_reason)
                return

        # No reachable frontiers left anywhere in discovered graph
        self._decision_reason = "exploration_complete"
        if self.current_tile == (0, 0):
            self._finish_reason = "maze_explored"
            self._transition(NavigationState.FINISHED, self._finish_reason)
        else:
            self._returning_to_start = True
            self._transition(NavigationState.RETURN_TO_START, "maze_explored_return")

    def _handle_backtrack(self) -> None:
        if self._should_return_to_start():
            self._active_route = None
            self._returning_to_start = True
            self._decision_reason = "time_budget_return"
            self._transition(NavigationState.RETURN_TO_START, "time_budget")
            return

        route = self._active_route
        if route is None or self._route_cursor >= len(route.directions):
            self._active_route = None
            self._transition(NavigationState.SELECT_DIRECTION, "backtrack_done")
            return

        next_dir = route.directions[self._route_cursor]
        next_tile = self.maze.neighbor_tile(self.current_tile, next_dir)
        if not self.maze.is_edge_traversable(self.current_tile, next_dir):
            self._active_route = None
            self._transition(NavigationState.SELECT_DIRECTION, "route_invalidated")
            return

        self.target_dir = next_dir
        self.target_tile = next_tile
        self._decision_reason = f"backtrack->{route.tiles[-1]}"
        self._transition(NavigationState.ALIGN, "backtrack_step")

    def _recenter_on_tile(self, tile: Tuple[int, int]) -> None:
        """Safely nudge robot back toward `tile` center using GPS feedback."""
        pose = self.localizer.resync_from_gps()
        cx, cz = self.maze.tile_to_world(tile)
        dx = cx - pose.x
        dz = cz - pose.z
        dist = math.hypot(dx, dz)
        if dist <= 0.008 or dist > 0.095:
            return
        home_yaw = wrap_angle_rad(math.atan2(-dx, -dz))
        yaw_err = wrap_angle_rad(home_yaw - pose.yaw_rad)
        self.logger.debug(f"Recentering on tile {tile}: offset={dist:.3f}m")
        if abs(yaw_err) <= math.radians(32.0):
            self.motion.move_distance(
                min(dist, 0.065),
                speed_rad_s=3.0,
                hold_heading=True,
                hold_yaw_rad=home_yaw,
                stop_on_obstacle=True,
                stop_on_trap=False,
                validate_gps_progress=False,
            )
        elif abs(yaw_err) >= math.radians(148.0):
            self.motion.move_distance(
                -min(dist, 0.065),
                speed_rad_s=3.0,
                hold_heading=True,
                hold_yaw_rad=wrap_angle_rad(home_yaw + math.pi),
                stop_on_obstacle=True,
                stop_on_trap=False,
                validate_gps_progress=False,
            )
        else:
            self.motion.turn_to_yaw(home_yaw)
            self.motion.move_distance(
                min(dist, 0.065),
                speed_rad_s=3.0,
                hold_heading=True,
                hold_yaw_rad=home_yaw,
                stop_on_obstacle=True,
                stop_on_trap=False,
                validate_gps_progress=False,
            )
        self.localizer.resync_from_gps()

    def _handle_return_to_start(self) -> None:
        if self.current_tile == (0, 0):
            dist = self.localizer.distance_from_start()
            if dist > TILE_ARRIVAL_TOLERANCE_M:
                pose = self.localizer.resync_from_gps()
                heading_home = self.localizer.heading_to(pose.start_x, pose.start_z)
                self.motion.turn_to_yaw(heading_home)
                self.motion.move_distance(
                    min(dist, 0.080),
                    speed_rad_s=3.5,
                    stop_on_obstacle=True,
                    stop_on_trap=True,
                    hold_yaw_rad=heading_home,
                    validate_gps_progress=False,
                )
            self._finish_reason = "returned_to_start"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        # Respect hard controller runtime ceiling if return takes too long
        if self.max_explore_sim_s is not None and (self.hal.get_time() - self._start_sim_t) >= (self.max_explore_sim_s + 8.0):
            self._finish_reason = "time_limit_reached"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        info = self.comms.latest_game_info
        if info is not None and info.remaining_game_time_s <= 3:
            self._finish_reason = "match_time_low_stop"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        # Opportunistic nearby rescue during return-to-start ONLY when generous margin remains
        if self.rescue_coordinator is not None:
            margin_s = self._remaining_time_budget_s() - self._return_reserve_s()
            if margin_s >= 14.0 and self.rescue_coordinator.has_pending_target(
                self.current_tile,
                self.current_dir,
                self._remaining_time_budget_s(),
                self._return_reserve_s(),
                max_hops=2,
            ):
                self._decision_reason = "opportunistic_return_rescue"
                self._transition(NavigationState.RESCUE_TARGET, self._decision_reason)
                return

        # Tier 1: Primary planner over confirmed OPEN non-trap edges
        route = self.planner.plan_path(
            self.maze,
            self.current_tile,
            (0, 0),
            start_dir=self.current_dir,
            allow_goal_unvisited=False,
        )

        # Tier 2: Reconcile any previously traversed edges temporarily invalidated during recovery
        if (not route.found or not route.directions) and self._reconcile_attempts < EDGE_RECONCILE_MAX_ATTEMPTS:
            self._reconcile_attempts += 1
            reopened = self.maze.reconcile_traversed_edges(excluded_edges=self._return_edge_blacklist)
            self.logger.warn(
                f"Return planner failed from {self.current_tile} (reason={route.reason}); "
                f"map reconciliation attempt {self._reconcile_attempts}/{EDGE_RECONCILE_MAX_ATTEMPTS} "
                f"reopened={reopened if reopened else 'none'}."
            )
            if reopened:
                route = self.planner.plan_path(
                    self.maze,
                    self.current_tile,
                    (0, 0),
                    start_dir=self.current_dir,
                    allow_goal_unvisited=False,
                )

        # Tier 3: Bounded fallback return allowing uncertain or blocked traversed edges (never confirmed WALL/TRAP)
        if not route.found or not route.directions:
            fb_route = self.planner.plan_fallback_return(
                self.maze,
                self.current_tile,
                (0, 0),
                start_dir=self.current_dir,
                allow_traversed_blocked=True,
                allow_uncertain_between_visited=True,
            )
            if fb_route.found and fb_route.directions:
                self.logger.warn(
                    f"Using bounded fallback return route ({fb_route.reason}, {len(fb_route.directions)} hops) "
                    f"from {self.current_tile}."
                )
                first_dir = fb_route.directions[0]
                first_nb = self.maze.neighbor_tile(self.current_tile, first_dir)
                ek = make_edge_key(self.current_tile, first_nb)
                if ek not in self._return_edge_blacklist:
                    self.maze.mark_edge_reopened_for_revalidation(
                        self.current_tile, first_nb, reason=fb_route.reason
                    )
                    route = fb_route

        if not route.found or not route.directions:
            blocked_trav = sorted(
                ek for ek in self.maze.traversed_edges
                if (self.maze.edges.get(ek) is not None and self.maze.edges[ek].is_blocked)
            )
            self.logger.error(
                f"Return-to-start unreachable from {self.current_tile} (primary_reason={route.reason}, "
                f"visited={self.maze.visited_count()}, traversed_edges={len(self.maze.traversed_edges)}, "
                f"blocked_traversed={blocked_trav}, reconcile_attempts={self._reconcile_attempts}, "
                f"frontiers={len(self.maze.get_frontiers())})."
            )
            self._finish_reason = "start_unreachable"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        self._active_route = route
        self._route_cursor = 0
        self.target_dir = route.directions[0]
        self.target_tile = self.maze.neighbor_tile(self.current_tile, self.target_dir)
        self._decision_reason = f"return_to_start({len(route.directions)}hops,{route.reason})"
        self._transition(NavigationState.ALIGN, "return_step")

    def _handle_align(self) -> None:
        if self.target_dir is None or self.target_tile is None:
            self._transition(NavigationState.OBSERVE, "missing_target")
            return

        target_yaw = self.target_dir.yaw_rad
        pose = self.localizer.update()
        did_turn = abs(wrap_angle_rad(target_yaw - pose.yaw_rad)) > math.radians(5.5)
        if did_turn:
            turn_res = self.motion.turn_to_yaw(target_yaw)
            if self.watchdog.poll_and_handle_official_lop(align_if_blocked=False):
                self._transition(NavigationState.RECOVER, "lop_during_align")
                return
            if not turn_res.success:
                if turn_res.reason == "sim_ended":
                    self._finish_reason = "sim_ended"
                    self._transition(NavigationState.FINISHED, "sim_ended")
                    return
                actual_pose = self.localizer.update()
                self.current_dir = nearest_cardinal_direction(actual_pose.yaw_rad)
                self.logger.warn(
                    f"Align turn incomplete toward {self.target_dir.short_name} "
                    f"(reason={turn_res.reason}, target={math.degrees(target_yaw):.1f}deg, "
                    f"actual={actual_pose.yaw_deg:.1f}deg); keeping dir={self.current_dir.short_name}."
                )
                self._transition(NavigationState.RECOVER, f"align_{turn_res.reason}")
                return

        self.current_dir = self.target_dir
        # Only dwell for chassis/sensor settling when an actual turn occurred
        obs = self.observer.observe_settled() if did_turn else self.observer.observe()
        self._last_obs = obs
        self.maze.record_edge_observation(self.current_tile, self.current_dir, obs.front, force_confirm=True)
        if did_turn and obs.source == "lidar":
            scan_a = self.sensors.read_lidar()
            if scan_a is not None:
                pose_a = self.localizer.update()
                self.maze.record_lidar_scan(pose_a.x, pose_a.z, pose_a.yaw_rad, scan_a)

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_read.is_hazard:
            self._trap_events += 1
            self._transition(NavigationState.HANDLE_TRAP, "trap_after_align")
            return

        # Revalidate suspicious front block on traversed/return edges OR when laterally offset after slip/recovery
        cur_cx, cur_cz = self.maze.tile_to_world(self.current_tile)
        off_center = self.hal.gps is not None and math.hypot(pose.x - cur_cx, pose.z - cur_cz) > 0.012
        if obs.front.is_blocked and (
            self.maze.was_edge_traversed(self.current_tile, self.target_tile)
            or self._returning_to_start
            or off_center
        ):
            self.logger.warn(
                f"Suspicious post-turn front block ({obs.front.distance_m}) toward {self.target_tile} "
                f"(off_center={off_center}); recentering & revalidating."
            )
            self._recenter_on_tile(self.current_tile)
            self.motion.turn_to_yaw(target_yaw)
            obs = self.observer.observe_settled()
            self._last_obs = obs

        if obs.front.is_blocked:
            self._obstacle_events += 1
            self._transition(NavigationState.HANDLE_OBSTACLE, "blocked_after_align")
            return

        self._transition(NavigationState.MOVE_FORWARD, "aligned_clear")

    def _compute_bounded_speed_and_mode(self, proj_dist: float) -> Tuple[float, bool]:
        """Select terrain-and-geometry-bounded wheel speed and incremental stepping mode."""
        t_cur = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        obs = self._last_obs or self.observer.observe()
        constricted = self.observer.is_constricted_corridor(obs)
        ek = make_edge_key(self.current_tile, self.target_tile) if self.target_tile is not None else None
        fails = self._edge_failures.get(ek, 0) if ek is not None else 0

        raw_v = min(t_cur.recommended_speed_rad_s, self.hal.params.max_wheel_speed_rad_s)
        if t_cur.terrain == TerrainType.SWAMP:
            # Keep full steering authority headroom inside max_wheel_speed while capping tight turns
            if constricted or fails > 0:
                raw_v = min(raw_v, 3.4)
            else:
                raw_v = min(raw_v, 4.8)
        elif t_cur.terrain in (
            TerrainType.CHECKPOINT,
            TerrainType.PASSAGE_BLUE,
            TerrainType.PASSAGE_YELLOW,
            TerrainType.PASSAGE_GREEN,
            TerrainType.PASSAGE_PURPLE,
            TerrainType.PASSAGE_ORANGE,
            TerrainType.PASSAGE_RED,
        ):
            raw_v = min(raw_v, 3.8 if constricted or fails > 0 else 4.5)
        elif constricted or fails > 0:
            raw_v = min(raw_v, 3.6)
        elif t_cur.terrain == TerrainType.NORMAL:
            # High-speed safe corridor traversal scaled by LiDAR/IR stopping clearance
            diag_open = (obs.front_left_diag_m is None or obs.front_left_diag_m >= 0.058) and (
                obs.front_right_diag_m is None or obs.front_right_diag_m >= 0.058
            )
            diag_ok = (obs.front_left_diag_m is None or obs.front_left_diag_m >= 0.052) and (
                obs.front_right_diag_m is None or obs.front_right_diag_m >= 0.052
            )
            front_d = obs.front.distance_m
            if diag_open and (front_d is None or front_d >= 0.240):
                raw_v = min(6.0, self.hal.params.max_wheel_speed_rad_s)
            elif diag_ok and (front_d is None or front_d >= 0.145):
                raw_v = min(5.5, self.hal.params.max_wheel_speed_rad_s)

        incremental = (proj_dist > 0.080) and (
            fails > 0 or constricted or t_cur.terrain == TerrainType.SWAMP
        )
        return raw_v, incremental

    def _handle_move_forward(self) -> None:
        if self.target_dir is None or self.target_tile is None:
            self._transition(NavigationState.OBSERVE, "missing_target")
            return

        pose = self.localizer.resync_from_gps()
        tx, tz = self.maze.tile_to_world(self.target_tile)
        cardinal_yaw = self.target_dir.yaw_rad
        # Aim gently back onto tile centerline if laterally offset after turns or recovery
        direct_yaw = wrap_angle_rad(math.atan2(-(tx - pose.x), -(tz - pose.z)))
        yaw_correction = max(-math.radians(22.0), min(math.radians(22.0), wrap_angle_rad(direct_yaw - cardinal_yaw)))
        target_yaw = wrap_angle_rad(cardinal_yaw + yaw_correction)
        # Project vector to target center along cardinal direction axis
        fx = -math.sin(cardinal_yaw)
        fz = -math.cos(cardinal_yaw)
        proj_dist = (tx - pose.x) * fx + (tz - pose.z) * fz
        move_dist = max(0.030, min(0.165, math.hypot(tx - pose.x, tz - pose.z) if proj_dist > 0.0 else 0.030))

        t_cur = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_cur.recommended_speed_rad_s <= 0.0:
            self._trap_events += 1
            self._transition(NavigationState.HANDLE_TRAP, "trap_on_move_start")
            return
        cruise_v, use_incremental = self._compute_bounded_speed_and_mode(proj_dist)

        lop_flag = {"triggered": False}
        stall_flag = {"triggered": False}

        def _on_move_step() -> bool:
            if self.watchdog.poll_and_handle_official_lop(align_if_blocked=False):
                lop_flag["triggered"] = True
                return False
            st = self.watchdog.check_progress()
            if st.stuck:
                stall_flag["triggered"] = True
                self.logger.warn(
                    f"Nav stall trigger during move -> {st.stall_type} "
                    f"(disp={st.progress_m:.3f}m, dyaw={math.degrees(st.yaw_progress_rad):.1f}deg)"
                )
                return False
            return True

        def _centering_trim() -> float:
            return self.observer.observe().corridor_centering_bias_rad

        self.watchdog.reset_stall_window()
        if use_incremental:
            half_step = max(0.048, min(0.065, move_dist * 0.5))
            self.logger.debug(
                f"Incremental move toward {self.target_tile}: leg1={half_step:.3f}m at {cruise_v:.2f}rad/s "
                f"(terrain={t_cur.terrain.value})"
            )
            res1 = self.motion.move_distance(
                half_step,
                speed_rad_s=cruise_v,
                hold_heading=True,
                stop_on_obstacle=True,
                stop_on_trap=True,
                adapt_speed_to_terrain=True,
                step_callback=_on_move_step,
                heading_trim_fn=_centering_trim,
                hold_yaw_rad=target_yaw,
                validate_gps_progress=True,
            )
            if not res1.success:
                res = res1
            else:
                pose_mid = self.localizer.resync_from_gps()
                rem_dx = tx - pose_mid.x
                rem_dz = tz - pose_mid.z
                rem_dist = math.hypot(rem_dx, rem_dz)
                if rem_dist <= TILE_ARRIVAL_TOLERANCE_M:
                    res = res1
                else:
                    mid_direct = wrap_angle_rad(math.atan2(-rem_dx, -rem_dz))
                    mid_trim = max(-math.radians(22.0), min(math.radians(22.0), wrap_angle_rad(mid_direct - cardinal_yaw)))
                    mid_yaw = wrap_angle_rad(cardinal_yaw + mid_trim)
                    if abs(wrap_angle_rad(mid_yaw - pose_mid.yaw_rad)) > math.radians(5.0):
                        self.motion.turn_to_yaw(mid_yaw)
                    res = self.motion.move_distance(
                        max(0.030, min(0.110, rem_dist)),
                        speed_rad_s=cruise_v,
                        hold_heading=True,
                        stop_on_obstacle=True,
                        stop_on_trap=True,
                        adapt_speed_to_terrain=True,
                        step_callback=_on_move_step,
                        heading_trim_fn=_centering_trim,
                        hold_yaw_rad=mid_yaw,
                        target_xz=(tx, tz),
                        target_tolerance_m=0.046,
                        validate_gps_progress=True,
                    )
        else:
            res = self.motion.move_distance(
                move_dist,
                speed_rad_s=cruise_v,
                hold_heading=True,
                stop_on_obstacle=True,
                stop_on_trap=True,
                adapt_speed_to_terrain=True,
                step_callback=_on_move_step,
                heading_trim_fn=_centering_trim,
                hold_yaw_rad=target_yaw,
                target_xz=(tx, tz),
                target_tolerance_m=0.046,
                validate_gps_progress=True,
            )
        self._last_move_result = res

        if res.reason == "sim_ended":
            self._finish_reason = "sim_ended"
            self._transition(NavigationState.FINISHED, "sim_ended")
            return

        if res.reason == "trap_detected":
            self._trap_events += 1
            self._transition(NavigationState.HANDLE_TRAP, "trap_mid_move")
            return

        if lop_flag["triggered"]:
            self._transition(NavigationState.RECOVER, "official_lop_mid_move")
            return

        if stall_flag["triggered"]:
            self._transition(NavigationState.RECOVER, "watchdog_stall")
            return

        # Re-anchor localization to settled GPS so wheel slip cannot fake entry into target_tile!
        end_pose = self.localizer.resync_from_gps()
        err_to_target = math.hypot(end_pose.x - tx, end_pose.z - tz)
        closest_tile = self.maze.world_to_tile(end_pose.x, end_pose.z)

        if res.reason in ("suspected_slip", "insufficient_progress"):
            self.logger.warn(
                f"Validated move failure toward {self.target_tile}: reason={res.reason}, "
                f"enc={res.traveled_m:.4f}m, gps={res.gps_delta_m or 0.0:.4f}m, "
                f"dir_prog={res.directional_progress_m or 0.0:.4f}m, err={err_to_target:.3f}m, "
                f"terrain={t_cur.terrain.value}"
            )
            self.current_tile = closest_tile
            self._transition(NavigationState.RECOVER, res.reason)
            return

        if err_to_target <= TILE_ARRIVAL_TOLERANCE_M or (closest_tile == self.target_tile and err_to_target <= 0.048):
            self._transition(NavigationState.UPDATE_MAP, "arrived_at_tile")
            return

        if res.reason.startswith("obstacle_front"):
            self._obstacle_events += 1
            self._transition(NavigationState.HANDLE_OBSTACLE, res.reason)
            return

        # Incomplete move / target_not_reached: do NOT mark target visited
        self.logger.warn(
            f"Incomplete move toward {self.target_tile}: reason={res.reason}, err={err_to_target:.3f}m, "
            f"enc={res.traveled_m:.4f}m, gps={res.gps_delta_m or 0.0:.4f}m, closest={closest_tile}"
        )
        self.current_tile = closest_tile
        self._transition(NavigationState.RECOVER, res.reason or "incomplete_step")

    def _handle_update_map(self) -> None:
        if self.target_tile is not None:
            prev_tile = self.current_tile
            self.maze.mark_traversal_success(prev_tile, self.target_tile)
            self._edge_failures.pop(make_edge_key(prev_tile, self.target_tile), None)
            self.current_tile = self.target_tile
            self._consecutive_recoveries_no_tile = 0
            self._already_at_goal_retries = 0
            self.watchdog.reset_loop_guard()
            if self._active_route is not None and self._route_cursor < len(self._active_route.directions):
                self._route_cursor += 1
                if self._route_cursor >= len(self._active_route.directions):
                    self._active_route = None

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
        self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)

        if self._returning_to_start and self.current_tile == (0, 0):
            self._log_status(force=True)
            self._finish_reason = "returned_to_start"
            self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        self._transition(NavigationState.OBSERVE, "map_updated")

    def _handle_obstacle(self) -> None:
        obs = self.observer.observe_settled(settle_steps=2, sample_steps=2)
        self._last_obs = obs
        pose = self.localizer.resync_from_gps()
        if obs.source.startswith("ir"):
            ir_snap = self.sensors.format_ir_snapshot(self.sensors.read_distance_sensors())
            self.logger.info(
                f"HandleObstacle diagnostics | target={self.target_tile} | front={obs.front.distance_m} "
                f"(status={obs.front.status}) | {ir_snap}"
            )

        if self.target_tile is not None and self.target_dir is not None:
            closest_tile = self.maze.world_to_tile(pose.x, pose.z)
            tx, tz = self.maze.tile_to_world(self.target_tile)
            err_target = math.hypot(pose.x - tx, pose.z - tz)
            # Do not confuse a far wall inside target_tile with an obstacle blocking entry into target_tile!
            if closest_tile == self.target_tile and err_target <= 0.048:
                self.logger.info(
                    f"Stopped inside target {self.target_tile} (err={err_target:.3f}m); treating far reading as interior/far wall."
                )
                self._transition(NavigationState.UPDATE_MAP, "arrived_before_far_wall")
                return

            front_d = obs.front.distance_m
            cx, cz = self.maze.tile_to_world(self.current_tile)
            fx = -math.sin(self.target_dir.yaw_rad)
            fz = -math.cos(self.target_dir.yaw_rad)
            overshoot = (pose.x - cx) * fx + (pose.z - cz) * fz
            hit_proj = overshoot + (front_d if front_d is not None else 0.0)

            # A hit deeper inside target_tile (> 0.095 m from current center) or on a traversed edge is obstacle, not border wall
            deeper_inside_target = front_d is not None and hit_proj > (TILE_SIZE_M - 0.025)
            traversed = self.maze.was_edge_traversed(self.current_tile, self.target_tile)
            is_boundary_wall = (
                front_d is not None
                and front_d <= 0.095
                and not deeper_inside_target
                and not traversed
            )
            self.maze.mark_edge_blocked(
                self.current_tile, self.target_tile, permanent_wall=is_boundary_wall
            )
            if not is_boundary_wall and front_d is not None:
                hx = pose.x + fx * front_d
                hz = pose.z + fz * front_d
                ht = self.maze.world_to_tile(hx, hz)
                hcx, hcz = self.maze.tile_to_world(ht)
                near_wall_line = (
                    min(abs(hx - hcx), abs(abs(hx - hcx) - 0.060)) <= 0.012
                    or min(abs(hz - hcz), abs(abs(hz - hcz) - 0.060)) <= 0.012
                )
                if not near_wall_line:
                    self.maze.mark_subtile_obstacle(hx, hz)

            if self._returning_to_start and traversed:
                ek = make_edge_key(self.current_tile, self.target_tile)
                fails = self._edge_failures.get(ek, 0) + 1
                self._edge_failures[ek] = fails
                if fails >= 2:
                    self._return_edge_blacklist.add(ek)

            # Safely back/recenter to current tile center so next turn has clean wall clearance
            if overshoot > 0.020:
                self.motion.move_distance(
                    -min(overshoot, 0.075),
                    speed_rad_s=3.2,
                    stop_on_obstacle=True,
                    stop_on_trap=False,
                    hold_yaw_rad=self.target_dir.yaw_rad,
                    validate_gps_progress=False,
                )

        self._active_route = None
        self.current_tile = self.maze.world_to_tile(self.localizer.resync_from_gps().x, self.localizer.resync_from_gps().z)
        self.watchdog.reset_stall_window()
        self._log_status(force=True)
        self._transition(NavigationState.OBSERVE, "obstacle_handled")

    def _handle_trap(self) -> None:
        pose = self.localizer.resync_from_gps()
        if self.target_tile is not None:
            self.maze.mark_trap(self.target_tile, from_tile=self.current_tile)
        else:
            ahead_tile = self.maze.neighbor_tile(self.current_tile, self.current_dir)
            self.maze.mark_trap(ahead_tile, from_tile=self.current_tile)

        cx, cz = self.maze.tile_to_world(self.current_tile)
        fx = -math.sin(self.current_dir.yaw_rad)
        fz = -math.cos(self.current_dir.yaw_rad)
        fwd_offset = max(0.035, min(0.080, (pose.x - cx) * fx + (pose.z - cz) * fz + 0.030))
        self.watchdog.recover_from_trap(back_up_m=fwd_offset)

        post = self.localizer.resync_from_gps()
        self.current_tile = self.maze.world_to_tile(post.x, post.z)
        self.current_dir = nearest_cardinal_direction(post.yaw_rad)
        self._active_route = None
        self._log_status(force=True)
        self._transition(NavigationState.OBSERVE, "trap_recovered")

    def _handle_recover(self) -> None:
        self._active_route = None
        lop_happened = self.comms.lop_count > self._last_lop_seen
        if lop_happened:
            self._last_lop_seen = self.comms.lop_count
            pose = self.localizer.resync_from_gps()
            self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
            self.current_dir = nearest_cardinal_direction(pose.yaw_rad)
            self._consecutive_recoveries_no_tile = 0
            self._return_edge_blacklist.clear()
            obs = self.observer.observe_settled()
            if obs.front.is_blocked:
                if obs.right.is_open:
                    self.motion.turn_right_deg(90.0)
                elif obs.left.is_open:
                    self.motion.turn_left_deg(90.0)
                elif obs.back.is_open:
                    self.motion.turn_by_angle(math.pi)
            post = self.localizer.update()
            self.current_dir = nearest_cardinal_direction(post.yaw_rad)
            self.watchdog.reset_stall_window()
            self._transition(NavigationState.OBSERVE, "post_lop_resynced")
            return

        # Step 1: Determine actual settled position & safely anchor onto visited safe tile
        pose = self.localizer.resync_from_gps()
        gps_tile = self.maze.world_to_tile(pose.x, pose.z)
        if self.maze.get_or_create_tile(gps_tile).visited:
            safe_anchor_tile = gps_tile
        else:
            safe_anchor_tile = self.current_tile

        fails = 0
        if self.target_tile is not None:
            ek = make_edge_key(self.current_tile, self.target_tile)
            fails = self._edge_failures.get(ek, 0) + 1
            self._edge_failures[ek] = fails
            was_traversed = self.maze.was_edge_traversed(ek[0], ek[1])
            if fails >= 2:
                self.maze.mark_edge_blocked(self.current_tile, self.target_tile, permanent_wall=False)
                self.logger.warn(
                    f"Edge {ek} failed {fails} times (traversed={was_traversed}); "
                    "marked OBSTACLE to replan around difficulty."
                )
                if self._returning_to_start:
                    self._return_edge_blacklist.add(ek)

        self._consecutive_recoveries_no_tile += 1
        allow_recovery = self.watchdog.record_external_recovery(
            label=f"tile={safe_anchor_tile},fails={fails}"
        )

        # Step 2: Recenter cleanly onto safe anchor tile & settle sensors before replanning
        self.current_tile = safe_anchor_tile
        if allow_recovery:
            self._recenter_on_tile(safe_anchor_tile)
            post_rec = self.localizer.resync_from_gps()
            self.current_tile = self.maze.world_to_tile(post_rec.x, post_rec.z)
            self.current_dir = nearest_cardinal_direction(post_rec.yaw_rad)
            # Only perform stuck wiggle turn if STILL not blocked vs trying an alternate direction cleanly
            obs_after = self.observer.observe_settled()
            self._last_obs = obs_after
            self._record_current_surroundings(obs_after)
            if fails >= 2 and obs_after.front.is_blocked:
                if obs_after.right.is_open:
                    self.motion.turn_right_deg(90.0)
                elif obs_after.left.is_open:
                    self.motion.turn_left_deg(90.0)
                elif obs_after.back.is_open:
                    self.motion.turn_by_angle(math.pi)
                self.current_dir = nearest_cardinal_direction(self.localizer.update().yaw_rad)

        self._log_status(force=True)

        # Step 3: Bounded loop guard - only force return/stop when genuinely stuck or all frontiers unreachable
        if self.watchdog.loop_prevented or self._consecutive_recoveries_no_tile >= 5:
            alt_frontier = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir)
            if (
                not self._returning_to_start
                and alt_frontier.found
                and self._consecutive_recoveries_no_tile < 5
                and not self._should_return_to_start()
            ):
                self.logger.warn(
                    f"Watchdog recovery window tight near {self.current_tile}; "
                    f"replanning cleanly toward alternate frontier {alt_frontier.tiles[-1]}."
                )
                self.watchdog.reset_loop_guard()
                self._transition(NavigationState.OBSERVE, "replan_alternate_frontier")
                return

            self.logger.warn(
                f"Watchdog loop guard active (recoveries_without_tile={self._consecutive_recoveries_no_tile}); "
                "transitioning safely."
            )
            if self.current_tile != (0, 0) and not self._returning_to_start:
                self._returning_to_start = True
                self._transition(NavigationState.RETURN_TO_START, "loop_guard_return")
            else:
                self._finish_reason = "loop_prevented_safe_stop"
                self._transition(NavigationState.FINISHED, self._finish_reason)
            return

        self.watchdog.reset_stall_window()
        self._transition(NavigationState.OBSERVE, "recovered")

    def _sync_tile_after_rescue(self, pre_tile: Tuple[int, int], fallback_tile: Tuple[int, int], fallback_dir: CardinalDirection) -> None:
        pose = self.localizer.resync_from_gps()
        if self.hal.gps is not None:
            self.current_tile = self.maze.world_to_tile(pose.x, pose.z)
            self.current_dir = nearest_cardinal_direction(pose.yaw_rad)
        else:
            self.current_tile = fallback_tile
            self.current_dir = fallback_dir

        if self.current_tile != pre_tile:
            cx, cz = self.maze.tile_to_world(self.current_tile)
            err = math.hypot(pose.x - cx, pose.z - cz) if self.hal.gps is not None else 0.0
            t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
            if (err <= max(TILE_ARRIVAL_TOLERANCE_M, 0.048)) and not t_read.is_hazard and (
                self.current_tile not in self.maze.confirmed_traps
            ):
                if abs(self.current_tile[0] - pre_tile[0]) + abs(self.current_tile[1] - pre_tile[1]) == 1:
                    self.maze.mark_traversal_success(pre_tile, self.current_tile)
                cp_ok = t_read.terrain != TerrainType.CHECKPOINT or t_read.checkpoint_confirmed
                self.maze.mark_visited(self.current_tile, terrain=t_read.terrain, confirmed=cp_ok)
            self._consecutive_recoveries_no_tile = 0

        self.target_tile = None
        self.target_dir = None
        self._active_route = None
        self._route_cursor = 0
        self._already_at_goal_retries = 0
        self.watchdog.reset_stall_window()
        scan_r = self.sensors.read_lidar()
        if scan_r is not None:
            self.maze.record_lidar_scan(pose.x, pose.z, pose.yaw_rad, scan_r)

    def _build_current_summary(
        self,
        pose: Any,
        score_before_finish: Optional[float] = None,
        score_after_finish: Optional[float] = None,
        map_score_before: Optional[float] = None,
        map_score_after: Optional[float] = None,
        exit_score_before: Optional[float] = None,
        exit_score_after: Optional[float] = None,
    ) -> ExplorationSummary:
        elapsed = max(0.0, self.hal.get_time() - self._start_sim_t)
        real_elapsed = max(0.0, time.perf_counter() - self._start_wall_t)
        ascii_map = self.maze.render_ascii(robot_tile=self.current_tile, robot_dir=self.current_dir)
        frontiers = self.maze.get_frontiers()
        reg_entries = self.rescue_coordinator.registry.entries() if self.rescue_coordinator else []
        official_matrix = self.maze.to_official_answer_matrix(target_entries=reg_entries)
        _, map_shape = self.comms.pack_map_matrix(official_matrix)
        map_preview = MazeMap.format_official_matrix_preview(official_matrix)
        cycles = len(self.rescue_coordinator.cycle_history) if self.rescue_coordinator else 0
        elig_or_rep = (
            sum(1 for c in self.rescue_coordinator.cycle_history if c.reported_or_dry_run)
            if self.rescue_coordinator
            else 0
        )
        live_rep_sent = self.rescue_coordinator.reporter.transmitted_count if self.rescue_coordinator else 0
        return ExplorationSummary(
            finish_reason=self._finish_reason,
            profile=self.hal.capabilities.profile,
            visited_tiles=self.maze.visited_count(),
            frontier_count=len(frontiers),
            confirmed_walls=self.maze.confirmed_wall_count(),
            confirmed_traps=len(self.maze.confirmed_traps),
            checkpoints_found=len(self.maze.checkpoints),
            swamps_seen=len(self.maze.swamps),
            room_connections_found=len(self.maze.room_connections),
            backtrack_count=self._backtrack_count,
            recovery_count=self.watchdog.total_recoveries,
            obstacle_events=self._obstacle_events,
            trap_events=self._trap_events,
            lop_count=self.comms.lop_count,
            state_transitions=self._state_transitions,
            elapsed_sim_s=elapsed,
            returned_to_start=(self.current_tile == (0, 0)),
            final_tile=self.current_tile,
            final_distance_from_start_m=pose.distance_from_start_m,
            ascii_map=ascii_map,
            map_matrix_shape=map_shape,
            rescue_cycles=cycles,
            rescue_eligible_or_reported=elig_or_rep,
            live_reports_sent=live_rep_sent,
            live_map_submitted=self._live_map_submitted,
            live_exit_sent=self._live_exit_sent,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            real_elapsed_s=real_elapsed,
            map_matrix_preview=map_preview,
            official_map_matrix=tuple(tuple(str(c) for c in row) for row in official_matrix),
            endgame_cycles=self._endgame_cycles_attempted,
            map_score_before=map_score_before if self._live_map_submitted else None,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before if self._live_exit_sent else None,
            exit_score_after=exit_score_after,
        )

    def _emit_diagnostic_snapshot(
        self,
        stage: str,
        pose: Optional[Any] = None,
        score_before_finish: Optional[float] = None,
        score_after_finish: Optional[float] = None,
        map_score_before: Optional[float] = None,
        map_score_after: Optional[float] = None,
        exit_score_before: Optional[float] = None,
        exit_score_after: Optional[float] = None,
    ) -> Optional[ExplorationSummary]:
        if self.diagnostic_callback is None:
            return None
        cur_pose = pose if pose is not None else self.localizer.current_pose()
        snap = self._build_current_summary(
            cur_pose,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            map_score_before=map_score_before,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before,
            exit_score_after=exit_score_after,
        )
        try:
            self.diagnostic_callback(stage, snap)
        except Exception as exc:
            self.logger.warn(f"Diagnostic snapshot warning ({stage}): {exc}")
        return snap

    def _handle_rescue_target(self) -> None:
        if self.rescue_coordinator is None:
            self._transition(NavigationState.SELECT_DIRECTION, "no_rescue_coordinator")
            return
        pre_tile = self.current_tile
        res = self.rescue_coordinator.execute_rescue_cycle(
            current_tile=self.current_tile,
            current_dir=self.current_dir,
            remaining_budget_s=self._remaining_time_budget_s(),
            return_reserve_s=self._return_reserve_s(),
        )
        self._sync_tile_after_rescue(pre_tile, res.final_tile, res.final_dir)
        self.logger.info(
            f"RescueSync | outcome={res.outcome} ({res.reason}) | tile={pre_tile}->{self.current_tile} | "
            f"visited={self.maze.visited_count()} | frontiers={len(self.maze.get_frontiers())}"
        )
        self._emit_diagnostic_snapshot("rescue_cycle")
        self._transition(NavigationState.OBSERVE, f"rescue_{res.outcome}")

    def _handle_endgame_optimization(self) -> None:
        """Reconsider deferred targets & promising unconfirmed victims from new viewpoints before return."""
        if self.rescue_coordinator is None or self._should_return_to_start() or self._endgame_cycles_attempted >= 8:
            self._endgame_done = True
            if self.current_tile == (0, 0):
                self._finish_reason = "maze_explored"
                self._transition(NavigationState.FINISHED, self._finish_reason)
            else:
                self._returning_to_start = True
                self._transition(NavigationState.RETURN_TO_START, "endgame_budget_return")
            return

        margin_s = self._remaining_time_budget_s() - self._return_reserve_s()
        if margin_s < 8.0:
            self._endgame_done = True
            self._returning_to_start = self.current_tile != (0, 0)
            target_state = NavigationState.FINISHED if self.current_tile == (0, 0) else NavigationState.RETURN_TO_START
            if target_state == NavigationState.FINISHED:
                self._finish_reason = "maze_explored"
            self._transition(target_state, "endgame_margin_low")
            return

        # 1. Reconsider deferred/pending confirmed targets (e.g. near-threshold fine positioning)
        if self.rescue_coordinator.has_pending_target(
            self.current_tile,
            self.current_dir,
            self._remaining_time_budget_s(),
            self._return_reserve_s(),
            endgame_mode=True,
        ):
            self._endgame_cycles_attempted += 1
            pre_tile = self.current_tile
            res = self.rescue_coordinator.execute_rescue_cycle(
                current_tile=self.current_tile,
                current_dir=self.current_dir,
                remaining_budget_s=self._remaining_time_budget_s(),
                return_reserve_s=self._return_reserve_s(),
                endgame_mode=True,
            )
            self._sync_tile_after_rescue(pre_tile, res.final_tile, res.final_dir)
            self.logger.info(
                f"EndgameRescue | target={res.target_id} outcome={res.outcome} ({res.reason}) | "
                f"tile={pre_tile}->{self.current_tile} | margin={self._remaining_time_budget_s() - self._return_reserve_s():.1f}s"
            )
            self._emit_diagnostic_snapshot("endgame_rescue_cycle")
            self._transition(NavigationState.ENDGAME_OPTIMIZATION, f"endgame_rescue_{res.outcome}")
            return

        # 2. Revisit promising obs=1 unconfirmed victims & endgame tiebreaker ambiguous victims from new viewpoints
        max_endgame_scans = 5 if margin_s >= 22.0 else 3
        if self._endgame_reacquire_scans < max_endgame_scans and margin_s >= 10.0:
            now_s = float(self.hal.get_time())
            unconf = self.rescue_coordinator.registry.get_promising_unconfirmed_targets(
                now_s,
                current_tile=self.current_tile,
                allow_revisit_new_viewpoint=True,
                include_ambiguous_victims=(margin_s >= 18.0),
            )
            for cand in unconf:
                tx, tz = self.maze.world_to_tile(cand.world_x_m, cand.world_z_m)
                view_tiles: List[Tuple[int, int]] = [
                    (tx + dx, tz + dz)
                    for dx in (-1, 0, 1)
                    for dz in (-1, 0, 1)
                    if (dx != 0 or dz != 0) or (tx, tz) != self.current_tile
                ]
                chosen_route: Optional[PlannedRoute] = None
                for vt in view_tiles:
                    if vt in cand.reacquire_positions or vt in self.maze.confirmed_traps:
                        continue
                    vnode = self.maze.tiles.get(vt)
                    if vnode is None or not vnode.visited or vnode.is_trap:
                        continue
                    wx, wz = self.maze.tile_to_world(vt)
                    d_v = math.hypot(wx - cand.world_x_m, wz - cand.world_z_m)
                    if d_v > 0.28:
                        continue
                    if vt == self.current_tile:
                        chosen_route = PlannedRoute(True, [vt], [], 0.0, 0.0, "endgame_here")
                        break
                    r = self.planner.plan_path(self.maze, self.current_tile, vt, start_dir=self.current_dir, allow_goal_unvisited=False)
                    if r.found and (r.estimated_time_s + 5.0) <= margin_s:
                        chosen_route = r
                        break
                if chosen_route is None:
                    continue

                self._endgame_reacquire_scans += 1
                self._endgame_cycles_attempted += 1
                moved_ok = True
                for step_dir in chosen_route.directions:
                    if not self.maze.is_edge_traversable(self.current_tile, step_dir):
                        moved_ok = False
                        break
                    self.motion.turn_to_yaw(step_dir.yaw_rad)
                    obs_pre = self.observer.observe_settled()
                    if obs_pre.front.is_blocked:
                        self.maze.mark_edge_blocked(self.current_tile, self.maze.neighbor_tile(self.current_tile, step_dir), False)
                        moved_ok = False
                        break
                    prev_t = self.current_tile
                    nxt_t = self.maze.neighbor_tile(prev_t, step_dir)
                    nx_w, nz_w = self.maze.tile_to_world(nxt_t)
                    p_pre = self.localizer.resync_from_gps()
                    step_m = max(0.03, min(0.15, math.hypot(nx_w - p_pre.x, nz_w - p_pre.z)))
                    mv = self.motion.move_distance(
                        step_m,
                        speed_rad_s=3.8,
                        hold_heading=True,
                        hold_yaw_rad=step_dir.yaw_rad,
                        stop_on_obstacle=True,
                        stop_on_trap=True,
                        adapt_speed_to_terrain=True,
                        validate_gps_progress=True,
                    )
                    p_post = self.localizer.resync_from_gps()
                    if mv.reason == "trap_detected":
                        self.maze.mark_trap(nxt_t, from_tile=prev_t)
                        self.motion.move_distance(-0.045, speed_rad_s=2.8, stop_on_obstacle=True, stop_on_trap=False)
                        moved_ok = False
                        break
                    self._sync_tile_after_rescue(prev_t, nxt_t, step_dir)
                    if not mv.success:
                        moved_ok = False
                        break

                if moved_ok and not self._should_return_to_start():
                    self.logger.info(
                        f"EndgameViewpoint | scanning {cand.target_id} ({cand.report_code}) from {self.current_tile} "
                        f"(prior={cand.reacquire_positions})"
                    )
                    pre_scan_t = self.current_tile
                    self.rescue_coordinator.execute_active_reacquisition_scan(cand, allow_one_hop_step=True)
                    self._sync_tile_after_rescue(pre_scan_t, self.current_tile, self.current_dir)
                self._transition(NavigationState.ENDGAME_OPTIMIZATION, "endgame_viewpoint_done")
                return

        # 3. Resume exploration only if a reachable frontier re-opened
        rem_f = self.maze.get_frontiers()
        if rem_f and not self._should_return_to_start():
            f_route = self.planner.find_best_frontier(self.maze, self.current_tile, self.current_dir, frontiers=rem_f)
            if f_route.found and f_route.directions:
                self._active_route = f_route
                self._route_cursor = 0
                self._transition(NavigationState.BACKTRACK, f"endgame_frontier->{f_route.tiles[-1]}")
                return

        self._endgame_done = True
        self._decision_reason = "endgame_complete"
        if self.current_tile == (0, 0):
            self._finish_reason = "maze_explored"
            self._transition(NavigationState.FINISHED, self._finish_reason)
        else:
            self._returning_to_start = True
            self._transition(NavigationState.RETURN_TO_START, "endgame_complete_return")

    def run(self, max_transitions: int = EXPLORE_MAX_STATE_TRANSITIONS) -> ExplorationSummary:
        """Execute bounded autonomous maze exploration loop until FINISHED or simulation end."""
        handlers = {
            NavigationState.INITIALIZE: self._handle_initialize,
            NavigationState.CALIBRATE: self._handle_calibrate,
            NavigationState.OBSERVE: self._handle_observe,
            NavigationState.SELECT_DIRECTION: self._handle_select_direction,
            NavigationState.ALIGN: self._handle_align,
            NavigationState.MOVE_FORWARD: self._handle_move_forward,
            NavigationState.UPDATE_MAP: self._handle_update_map,
            NavigationState.HANDLE_OBSTACLE: self._handle_obstacle,
            NavigationState.HANDLE_TRAP: self._handle_trap,
            NavigationState.RECOVER: self._handle_recover,
            NavigationState.BACKTRACK: self._handle_backtrack,
            NavigationState.RETURN_TO_START: self._handle_return_to_start,
            NavigationState.RESCUE_TARGET: self._handle_rescue_target,
            NavigationState.ENDGAME_OPTIMIZATION: self._handle_endgame_optimization,
        }

        while self.state != NavigationState.FINISHED and self._state_transitions < max_transitions:
            handler = handlers.get(self.state)
            if handler is None:
                self._finish_reason = "invalid_state"
                self._transition(NavigationState.FINISHED, self._finish_reason)
                break
            handler()

        if self.state != NavigationState.FINISHED:
            self._finish_reason = "max_transitions_reached"
            self._transition(NavigationState.FINISHED, self._finish_reason)

        self.hal.stop_motors()
        for _ in range(2):
            if not self.hal.step():
                break
            self.comms.poll_packets()
        self._flush_edge_events()
        pose = self.localizer.resync_from_gps()

        # Verify robot is safely centered inside official start exit box before exit/map submit
        if self.current_tile == (0, 0) and pose.distance_from_start_m > 0.036 and self.hal.gps is not None:
            home_yaw = self.localizer.heading_to(pose.start_x, pose.start_z)
            self.motion.turn_to_yaw(home_yaw)
            self.motion.move_distance(
                min(pose.distance_from_start_m, 0.060),
                speed_rad_s=2.8,
                hold_heading=True,
                hold_yaw_rad=home_yaw,
                stop_on_obstacle=True,
                stop_on_trap=True,
                validate_gps_progress=False,
            )
            self.hal.stop_motors()
            for _ in range(2):
                if not self.hal.step():
                    break
                self.comms.poll_packets()
            pose = self.localizer.resync_from_gps()

        elapsed = max(0.0, self.hal.get_time() - self._start_sim_t)
        real_elapsed = max(0.0, time.perf_counter() - self._start_wall_t)
        ascii_map = self.maze.render_ascii(robot_tile=self.current_tile, robot_dir=self.current_dir)
        frontiers = self.maze.get_frontiers()

        reg_entries = self.rescue_coordinator.registry.entries() if self.rescue_coordinator else []
        official_matrix = self.maze.to_official_answer_matrix(target_entries=reg_entries)
        _, map_shape = self.comms.pack_map_matrix(official_matrix)
        map_preview = MazeMap.format_official_matrix_preview(official_matrix)

        score_before_finish: Optional[float] = (
            float(self.comms.latest_game_info.score) if self.comms.latest_game_info is not None else None
        )
        score_after_finish: Optional[float] = score_before_finish
        if self.submit_map_on_finish or self.send_exit_on_finish:
            for _ in range(2):
                self.hal.stop_motors()
                if not self.hal.step():
                    break
                self.comms.poll_packets()
            pre_finish_info, _ = self.comms.wait_for_fresh_game_info(timeout_s=0.35)
            if pre_finish_info is not None:
                score_before_finish = float(pre_finish_info.score)
                score_after_finish = score_before_finish

        # Phase 8.5 sequential completion: MainSupervisor processes 1 packet per tick.
        # Isolate map_data, 'M', 'G', and 'E' on distinct simulation ticks so map_data never races 'M'.
        map_score_before: Optional[float] = score_before_finish
        map_score_after: Optional[float] = None
        if self.submit_map_on_finish and (not self._live_map_submitted):
            if self.comms.submit_map(official_matrix, evaluate=False):
                for _ in range(4):
                    self.hal.stop_motors()
                    if not self.hal.step():
                        break
                    self.comms.poll_packets()
                if self.comms.evaluate_map():
                    self._live_map_submitted = True
                    self.logger.info(
                        f"MapSubmit | Official map transmitted ({map_shape[0]}x{map_shape[1]}) & 'M' evaluation requested."
                    )
                    for _ in range(5):
                        self.hal.stop_motors()
                        if not self.hal.step():
                            break
                        self.comms.poll_packets()
                    map_post_info, map_g_fresh = self.comms.wait_for_fresh_game_info(timeout_s=0.45)
                    if map_post_info is not None:
                        map_score_after = float(map_post_info.score)
                    self.logger.info(
                        f"MapSubmitResult | fresh_g={map_g_fresh} score_before={map_score_before} -> score_after={map_score_after}"
                    )
                    self._emit_diagnostic_snapshot(
                        "after_map_submit",
                        pose=pose,
                        score_before_finish=score_before_finish,
                        score_after_finish=map_score_after if map_score_after is not None else score_after_finish,
                        map_score_before=map_score_before,
                        map_score_after=map_score_after,
                    )

        exit_score_before: Optional[float] = map_score_after if map_score_after is not None else score_before_finish
        exit_score_after: Optional[float] = None
        in_exit_box = (self.current_tile == (0, 0)) and (
            pose.distance_from_start_m <= 0.045 or self.hal.gps is None
        )
        if (
            self.send_exit_on_finish
            and self.enable_live_scoring
            and (not self._live_exit_sent)
            and in_exit_box
        ):
            # Flush complete diagnostics to disk BEFORE sending 'E' since MainSupervisor calls
            # _robot_quit(False) -> remove_node() immediately on 'E' and can terminate controller.
            self._emit_diagnostic_snapshot(
                "pre_exit",
                pose=pose,
                score_before_finish=score_before_finish,
                score_after_finish=score_after_finish,
                map_score_before=map_score_before,
                map_score_after=map_score_after,
                exit_score_before=exit_score_before,
            )
            if self.comms.send_exit():
                self._live_exit_sent = True
                self.logger.info(
                    f"ExitBonus | Official 'E' exit packet transmitted at start tile (d_start={pose.distance_from_start_m:.3f}m)."
                )
                self._emit_diagnostic_snapshot(
                    "after_exit_send",
                    pose=pose,
                    score_before_finish=score_before_finish,
                    score_after_finish=score_after_finish,
                    map_score_before=map_score_before,
                    map_score_after=map_score_after,
                    exit_score_before=exit_score_before,
                )
                for _ in range(3):
                    self.hal.stop_motors()
                    if not self.hal.step():
                        break
                    self.comms.poll_packets()
                exit_post_info = self.comms.wait_for_game_info(timeout_s=0.35)
                if exit_post_info is not None:
                    exit_score_after = float(exit_post_info.score)
                self.logger.info(
                    f"ExitBonusResult | score_before={exit_score_before} -> score_after={exit_score_after}"
                )
        elif self.send_exit_on_finish and not in_exit_box:
            self.logger.warn(
                f"ExitBonus skipped | robot not inside start tile (tile={self.current_tile}, d_start={pose.distance_from_start_m:.3f}m)."
            )

        if exit_score_after is not None:
            score_after_finish = exit_score_after
        elif map_score_after is not None:
            score_after_finish = map_score_after
        elif self._live_map_submitted or self._live_exit_sent:
            post_finish_info = self.comms.wait_for_game_info(timeout_s=0.35)
            if post_finish_info is not None:
                score_after_finish = float(post_finish_info.score)

        summary = self._build_current_summary(
            pose,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            map_score_before=map_score_before,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before,
            exit_score_after=exit_score_after,
        )
        self._emit_diagnostic_snapshot(
            "final",
            pose=pose,
            score_before_finish=score_before_finish,
            score_after_finish=score_after_finish,
            map_score_before=map_score_before,
            map_score_after=map_score_after,
            exit_score_before=exit_score_before,
            exit_score_after=exit_score_after,
        )
        ascii_map = summary.ascii_map
        map_shape = summary.map_matrix_shape
        cycles = summary.rescue_cycles
        elig_or_rep = summary.rescue_eligible_or_reported
        live_rep_sent = summary.live_reports_sent
        live_map_sent = summary.live_map_submitted
        live_exit_sent = summary.live_exit_sent

        self.logger.info(
            "=== Phase 4/6 Autonomous Exploration & Mapping Summary ===\n"
            f"  reason={summary.finish_reason} | profile={summary.profile} | elapsed={summary.elapsed_sim_s:.1f}s\n"
            f"  visited_tiles={summary.visited_tiles} | frontiers_remaining={summary.frontier_count} | "
            f"walls={summary.confirmed_walls} | traversed_edges={len(self.maze.traversed_edges)} | "
            f"reconciles={self._reconcile_attempts} | traps={summary.confirmed_traps}\n"
            f"  checkpoints={summary.checkpoints_found} | swamps={summary.swamps_seen} | "
            f"passages={summary.room_connections_found} | map_matrix={map_shape[0]}x{map_shape[1]}\n"
            f"  backtracks={summary.backtrack_count} | obstacle_events={summary.obstacle_events} | "
            f"trap_events={summary.trap_events} | recoveries={summary.recovery_count} | LoP_count={summary.lop_count}\n"
            f"  rescue_cycles={cycles} (eligible_or_reported={elig_or_rep}, live_reports_sent={live_rep_sent}, "
            f"map_submitted={live_map_sent}, exit_sent={live_exit_sent})\n"
            f"  final_tile={summary.final_tile} | returned_to_start={summary.returned_to_start} | "
            f"d_start={summary.final_distance_from_start_m:.3f}m | transitions={summary.state_transitions}"
        )
        if self.print_ascii_map:
            self.logger.info("Discovered Maze (ASCII):\n" + ascii_map)

        return summary
