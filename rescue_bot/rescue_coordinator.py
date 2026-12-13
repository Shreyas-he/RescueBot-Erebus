"""Phase 5E/5F bounded autonomous rescue state machine, geometry-aware approach, and scheduler."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, List, Optional, Tuple

from rescue_bot.camera import CameraAcquisition
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import (
    COGNITIVE_MIN_CONFIDENCE,
    COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE,
    DEFAULT_MATCH_TIME_LIMIT_S,
    MIN_ISOLATED_CORNER_DIAG_IR_M,
    MIN_SAFE_FRONT_IR_M,
    MIN_SAFE_FRONT_LIDAR_M,
    REPORT_MAX_POSITION_UNCERTAINTY_M,
    REPORT_MIN_LOC_CONFIDENCE,
    REPORT_MIN_RECOG_CONFIDENCE,
    TILE_ARRIVAL_TOLERANCE_M,
    TerrainType,
    VICTIM_REPORT_MAX_DIST_M,
    VICTIM_STATIONARY_MIN_S,
    WALL_CONFIRM_OBSERVATIONS,
)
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
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.path_planner import PathPlanner, PlannedRoute
from rescue_bot.perception import UnifiedPerceptionPipeline
from rescue_bot.rescue_reporting import RescueReportingManager, StationaryTracker
from rescue_bot.sensors import SensorSuite, wrap_angle_rad
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import RegistryStatus, TargetRegistry, TargetRegistryEntry
from rescue_bot.terrain import TerrainClassifier


class RescuePhaseState(str, Enum):
    """Explicit bounded sub-states executed safely during autonomous target rescue."""

    IDLE = "IDLE"
    TARGET_SELECTION = "TARGET_SELECTION"
    SAFE_APPROACH_PLANNING = "SAFE_APPROACH_PLANNING"
    TARGET_ALIGNMENT = "TARGET_ALIGNMENT"
    CLOSE_RANGE_REACQUISITION = "CLOSE_RANGE_REACQUISITION"
    POSITION_REFINEMENT = "POSITION_REFINEMENT"
    STATIONARY_VERIFICATION = "STATIONARY_VERIFICATION"
    REPORT_ELIGIBILITY_VALIDATION = "REPORT_ELIGIBILITY_VALIDATION"
    REPORTING = "REPORTING"
    RESUME_EXPLORATION = "RESUME_EXPLORATION"
    SAFE_ABORT = "SAFE_ABORT"


@dataclass(frozen=True)
class RescueCycleOutcome:
    """Structured result of one bounded rescue sequence."""

    outcome: str
    target_id: Optional[str]
    report_code: str
    reported_or_dry_run: bool
    transmitted: bool
    final_tile: Tuple[int, int]
    final_dir: CardinalDirection
    reason: str
    approach_tile: Optional[Tuple[int, int]] = None
    x_cm: int = 0
    z_cm: int = 0
    robot_distance_m: Optional[float] = None
    stationary_s: float = 0.0
    score_before: Optional[float] = None
    score_after: Optional[float] = None
    score_delta: Optional[float] = 0.0
    supervisor_status: str = "not_transmitted"


class RescueCoordinator:
    """Safely integrates passive perception with geometry-aware rescue approach and scheduling."""

    def __init__(
        self,
        hal: Any,
        sensors: SensorSuite,
        localizer: RobotLocalizer,
        terrain: TerrainClassifier,
        motion: MotionController,
        observer: ObstacleObserver,
        maze: MazeMap,
        planner: PathPlanner,
        comms: SupervisorComms,
        logger: RobotLogger,
        camera_acq: Optional[CameraAcquisition] = None,
        pipeline: Optional[UnifiedPerceptionPipeline] = None,
        target_localizer: Optional[TargetLocalizer] = None,
        registry: Optional[TargetRegistry] = None,
        reporter: Optional[RescueReportingManager] = None,
        dry_run: bool = True,
        enable_live_emitter: bool = False,
        max_attempts_per_target: int = 3,
        max_total_failed_cycles: int = 8,
        process_interval_s: float = 0.064,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.terrain = terrain
        self.motion = motion
        self.observer = observer
        self.maze = maze
        self.planner = planner
        self.comms = comms
        self.logger = logger

        self.camera_acq = camera_acq or CameraAcquisition(hal)
        self.pipeline = pipeline or UnifiedPerceptionPipeline(process_interval_s=process_interval_s)
        self.target_localizer = target_localizer or TargetLocalizer(
            robot_profile=hal.capabilities.profile
        )
        self.registry = registry or TargetRegistry()
        self.stationary = StationaryTracker()
        self.dry_run = bool(dry_run)
        self.enable_live_emitter = bool(enable_live_emitter) and (not self.dry_run)
        self.reporter = reporter or RescueReportingManager(
            comms=comms if self.enable_live_emitter else None,
            registry=self.registry,
            dry_run=self.dry_run,
            enable_live_emitter=self.enable_live_emitter,
        )
        self.max_attempts_per_target = max(1, int(max_attempts_per_target))
        self.max_total_failed_cycles = max(1, int(max_total_failed_cycles))

        self.state: RescuePhaseState = RescuePhaseState.IDLE
        self.cycle_history: List[RescueCycleOutcome] = []
        self._in_rescue_cycle: bool = False
        self.total_failed_cycles: int = 0
        self.attempted_live_reports: int = 0
        self.confirmed_score_gain_reports: int = 0
        self.penalized_reports: int = 0
        self.unverified_reports: int = 0

    def observe_step(self) -> None:
        """Non-blocking HAL post-step hook: acquires frames and updates target registry only."""
        pose = self.localizer.current_pose()
        now = float(self.hal.get_time())
        l_vel = float(getattr(self.hal, "_last_left_vel", 0.0))
        r_vel = float(getattr(self.hal, "_last_right_vel", 0.0))
        self.stationary.update(now, l_vel, r_vel, pose=pose)

        if self._in_rescue_cycle or not self.camera_acq.has_cameras:
            return
        frames = self.camera_acq.capture_all(timestamp_s=now, copy_data=False)
        if not frames:
            return
        res = self.pipeline.process_frames(frames, timestamp_s=now, robot_yaw_rad=pose.yaw_rad)
        if res.skipped_by_interval:
            return

        self.registry.refresh_distances(pose.x, pose.z)
        for det in res.detections:
            meta = self.camera_acq.get_metadata(det.camera_name)
            if meta is None:
                continue
            est = self.target_localizer.localize_detection(
                det, meta, pose, sensors=self.sensors, maze_map=self.maze
            )
            self.registry.update(det, est, pose.x, pose.z)

    def _safe_approach_candidates_for_entry(
        self,
        entry: TargetRegistryEntry,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
    ) -> List[Tuple[float, Tuple[int, int], PlannedRoute]]:
        """Enumerate safe non-trap candidate approach tiles ordered by geometric + route score."""
        tx, tz = self.maze.world_to_tile(entry.world_x_m, entry.world_z_m)
        nx, nz = entry.inferred_surface_normal_xz
        nx_sign = 1 if nx >= 0.0 else -1
        nz_sign = 1 if nz >= 0.0 else -1

        raw_tiles: List[Tuple[int, int]] = [
            (tx, tz),
            (tx + nx_sign, tz),
            (tx, tz + nz_sign),
            (tx + nx_sign, tz + nz_sign),
            (tx - 1, tz),
            (tx + 1, tz),
            (tx, tz - 1),
            (tx, tz + 1),
            (tx - 1, tz - 1),
            (tx - 1, tz + 1),
            (tx + 1, tz - 1),
            (tx + 1, tz + 1),
        ]

        candidates: List[Tuple[float, Tuple[int, int], PlannedRoute]] = []
        seen: set[Tuple[int, int]] = set()
        failed_set = set(entry.failed_approach_tiles)

        for ctile in raw_tiles:
            if ctile in seen:
                continue
            seen.add(ctile)
            if ctile in self.maze.confirmed_traps:
                continue
            node = self.maze.tiles.get(ctile)
            if node is not None and node.is_trap:
                continue
            wx, wz = self.maze.tile_to_world(ctile)
            tile_dist = math.hypot(wx - entry.world_x_m, wz - entry.world_z_m)
            if tile_dist > 0.175:
                continue

            # Reject if a confirmed WALL lies directly between approach tile and target tile
            dx_t = tx - ctile[0]
            dz_t = tz - ctile[1]
            if abs(dx_t) + abs(dz_t) == 1:
                step_to_t = direction_from_delta(dx_t, dz_t)
                if step_to_t is not None:
                    edge_rec = self.maze.edges.get(make_edge_key(ctile, (tx, tz)))
                    # Note: if target is inside a wall face on ctile's border, that wall is visible side!
                    # Only penalize crossing a DIFFERENT wall if dist to center > 0.075m away on opposite side.
                    if (
                        edge_rec is not None
                        and edge_rec.state == EdgeState.WALL
                        and tile_dist > 0.085
                    ):
                        continue

            if ctile == current_tile:
                route = PlannedRoute(
                    found=True,
                    tiles=[current_tile],
                    directions=[],
                    total_cost=0.0,
                    estimated_time_s=0.0,
                    reason="already_on_approach_tile",
                    estimated_game_time_s=0.0,
                )
            else:
                route = self.planner.plan_path(
                    self.maze,
                    current_tile,
                    ctile,
                    start_dir=current_dir,
                    allow_goal_unvisited=False,
                )
                # Phase 8B: allow safe traversal via known OPEN/reachable neighbor tiles when no visited
                # approach tile exists yet (e.g., distant confirmed target observed down an open corridor)
                if not route.found and abs(dx_t) + abs(dz_t) <= 1 and tile_dist <= 0.165:
                    has_open_entry = (node is not None) or any(
                        self.maze.is_edge_traversable(nb, d.opposite)
                        for d in CardinalDirection
                        for nb in (self.maze.neighbor_tile(ctile, d),)
                        if nb in self.maze.tiles
                    )
                    if has_open_entry:
                        if ctile not in self.maze.tiles:
                            # Ensure unvisited neighbor node attached to a known OPEN edge can be planned safely
                            self.maze.get_or_create_tile(ctile)
                        route = self.planner.plan_path(
                            self.maze,
                            current_tile,
                            ctile,
                            start_dir=current_dir,
                            allow_goal_unvisited=True,
                        )
            if not route.found:
                continue

            # Filter out external approach tiles strictly behind the target surface plane (wrong_side_geometry),
            # while retaining the target's own host tile (tx, tz) with a mild side tiebreak instead of dropping it.
            dot_side = nx * (wx - entry.world_x_m) + nz * (wz - entry.world_z_m)
            nlen = math.hypot(nx, nz)
            side_pen = 0.0
            if nlen > 1e-6 and tile_dist > 0.020:
                cos_side = dot_side / (nlen * tile_dist)
                if ctile == (tx, tz) and cos_side > -0.75:
                    if cos_side < 0.0:
                        side_pen = 0.4
                elif cos_side < 0.05:
                    continue
            boundary_pen = 2.2 if (ctile != (tx, tz) and tile_dist > 0.095) else 0.0
            unvisited_pen = 1.6 if (node is None or not node.visited) else 0.0
            repeat_pen = 100.0 if ctile in failed_set else 0.0
            geom_score = route.total_cost + tile_dist * 4.0 + side_pen + boundary_pen + unvisited_pen + repeat_pen
            candidates.append((geom_score, ctile, route))

        candidates.sort(key=lambda item: item[0])
        return candidates

    def _sync_maze_after_pose(
        self,
        prev_tile: Tuple[int, int],
        pose: Any,
        obs: Optional[Any] = None,
    ) -> Tuple[Tuple[int, int], CardinalDirection]:
        """Synchronize MazeMap visited tiles, traversed edges, terrain, and cardinals with validated GPS arrival."""
        dest_tile = self.maze.world_to_tile(pose.x, pose.z)
        dest_dir = nearest_cardinal_direction(pose.yaw_rad)
        tx, tz = self.maze.tile_to_world(dest_tile)
        err_m = math.hypot(pose.x - tx, pose.z - tz)
        arrived = (err_m <= max(TILE_ARRIVAL_TOLERANCE_M, 0.048)) or (self.hal.gps is None)
        if not arrived:
            return dest_tile, dest_dir

        t_read = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_read.is_hazard or dest_tile in self.maze.confirmed_traps:
            return prev_tile, dest_dir

        if dest_tile != prev_tile and (abs(dest_tile[0] - prev_tile[0]) + abs(dest_tile[1] - prev_tile[1]) == 1):
            self.maze.mark_traversal_success(prev_tile, dest_tile)
        cp_ok = t_read.terrain != TerrainType.CHECKPOINT or bool(getattr(t_read, "checkpoint_confirmed", False))
        self.maze.mark_visited(dest_tile, terrain=t_read.terrain, confirmed=cp_ok)

        obs_now = obs if obs is not None else self.observer.observe()
        mapped = self.observer.map_to_world_cardinals(obs_now, pose.yaw_rad)
        for d_idx, reading in mapped.items():
            d = CardinalDirection(d_idx)
            confirm_front = (d == dest_dir) and (obs_now.source == "lidar")
            self.maze.record_edge_observation(dest_tile, d, reading, force_confirm=confirm_front)
        return dest_tile, dest_dir

    def has_pending_target(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        max_hops: Optional[int] = None,
        endgame_mode: bool = False,
    ) -> bool:
        """Return True if a reachable confirmed target merits rescue within safe time reserve."""
        return (
            self._pick_next_target(
                current_tile,
                current_dir,
                remaining_budget_s,
                return_reserve_s,
                max_hops=max_hops,
                endgame_mode=endgame_mode,
            )
            is not None
        )

    def get_pending_rescue_queue(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        endgame_mode: bool = False,
    ) -> List[Tuple[float, TargetRegistryEntry, Tuple[int, int], PlannedRoute]]:
        """Return priority-ordered pending rescue queue without suppressing skip diagnostics."""
        now_s = float(self.hal.get_time())
        available_margin = remaining_budget_s - return_reserve_s
        frontiers_left = len(self.maze.get_frontiers())
        queued: List[Tuple[float, TargetRegistryEntry, Tuple[int, int], PlannedRoute]] = []
        max_attempts_eff = self.max_attempts_per_target

        for entry in self.registry.entries():
            if entry.status == RegistryStatus.TRANSMITTED or entry.transmitted_count > 0:
                self.registry.record_scheduler_status(entry.target_id, "reported", None)
                continue
            if getattr(entry, "report_outcome", "not_transmitted") == "observed_penalty" or entry.rescue_state_outcome == "penalized":
                self.registry.record_scheduler_status(entry.target_id, "penalized", "observed_score_penalty")
                continue
            if entry.dry_run_completed:
                self.registry.record_scheduler_status(entry.target_id, "dry_run_success", None)
                continue
            if entry.status in (RegistryStatus.NEWLY_DETECTED, RegistryStatus.OBSERVED):
                self.registry.record_scheduler_status(
                    entry.target_id, "unconfirmed", f"obs={entry.observation_count}"
                )
                continue
            if entry.status == RegistryStatus.AMBIGUOUS_OR_REJECTED:
                self.registry.record_scheduler_status(
                    entry.target_id, "rejected", entry.last_rejection_reason or "ambiguous"
                )
                continue
            if entry.approach_aborted:
                self.registry.record_scheduler_status(
                    entry.target_id, "aborted", entry.last_rejection_reason or "approach_aborted"
                )
                continue
            if entry.approach_attempts >= max_attempts_eff:
                self.registry.record_scheduler_status(
                    entry.target_id, "aborted", f"max_attempts({entry.approach_attempts})"
                )
                continue
            if self.total_failed_cycles >= self.max_total_failed_cycles and entry.approach_attempts > 0:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "global_retry_budget_exhausted",
                    f"failed_cycles={self.total_failed_cycles}/{self.max_total_failed_cycles}",
                )
                continue
            if not endgame_mode and self._is_entry_currently_deferred(entry, now_s):
                self.registry.record_scheduler_status(
                    entry.target_id, "deferred", entry.last_rejection_reason or "deferred_cooldown"
                )
                continue

            if entry.category == "cognitive_target":
                total_v = sum(entry.code_votes.values()) if entry.code_votes else entry.observation_count
                top_v = entry.code_votes.get(entry.report_code, total_v) if entry.code_votes else total_v
                purity = top_v / float(max(1, total_v))
                if (
                    self.camera_acq.has_cameras
                    and entry.observation_count >= 4
                    and purity >= 0.85
                    and entry.position_uncertainty_m <= 0.030
                ):
                    # Allow approaching distant unanimous cognitive targets when cameras can reacquire >=0.72 closely
                    min_approach_conf = max(COGNITIVE_MIN_CONFIDENCE + 0.03, 0.65)
                else:
                    min_approach_conf = (
                        COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE - 0.01
                        if entry.observation_count >= 5
                        else (COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE - 0.04)
                    )
            else:
                min_approach_conf = max(0.46, REPORT_MIN_RECOG_CONFIDENCE - 0.12)
            if entry.recognition_confidence < min_approach_conf:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "skipped_low_recog_conf",
                    f"recog_conf={entry.recognition_confidence:.2f}<{min_approach_conf:.2f}",
                )
                continue
            if entry.position_uncertainty_m > REPORT_MAX_POSITION_UNCERTAINTY_M + 0.020:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "skipped_weak_localization",
                    f"unc={entry.position_uncertainty_m:.3f}m",
                )
                continue

            candidates = self._safe_approach_candidates_for_entry(entry, current_tile, current_dir)
            if not candidates:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "no_safe_approach_route",
                    f"no_open_approach_near_tile{self.maze.world_to_tile(entry.world_x_m, entry.world_z_m)}",
                )
                continue

            untried = [c for c in candidates if c[1] not in entry.failed_approach_tiles]
            untried_visited = [
                c
                for c in untried
                if (self.maze.tiles.get(c[1]) is not None and self.maze.tiles[c[1]].visited)
            ]
            best_untried_hops = len(untried[0][2].directions) if untried else 999

            hard_obs_blocks = any(
                k in str(r)
                for r in entry.failed_reasons
                for k in ("lidar_intervening_obstacle", "obstacle_during_approach", "wrong_side_geometry")
            )
            if not untried:
                if hard_obs_blocks:
                    self.registry.record_scheduler_status(
                        entry.target_id,
                        "deferred",
                        "all_approaches_obstructed",
                    )
                    continue

            if entry.rescue_state_outcome == "deferred":
                if endgame_mode:
                    is_radius_retry = any(
                        tok in (entry.last_rejection_reason or "")
                        for tok in ("outside_9cm_radius", "margin_too_thin", "close_range_reacquire_unconfirmed")
                    )
                    if not untried and not is_radius_retry:
                        self.registry.record_scheduler_status(
                            entry.target_id,
                            "deferred",
                            "no_new_approach_or_fine_pos_gain",
                        )
                        continue
                elif not self._has_retry_justification(
                    entry=entry,
                    now_s=now_s,
                    has_untried_visited_approach=bool(untried_visited),
                    best_untried_hops=best_untried_hops,
                    frontiers_left=frontiers_left,
                ):
                    self.registry.record_scheduler_status(
                        entry.target_id,
                        "deferred",
                        entry.last_rejection_reason or "awaiting_better_route_or_evidence",
                    )
                    continue

            chosen = untried[0] if untried else candidates[0]
            _, approach_tile, route = chosen
            hops = len(route.directions)

            if self._is_weakly_localized(entry) and frontiers_left > 0:
                adj_visited = (
                    hops <= 1
                    and self.maze.tiles.get(approach_tile) is not None
                    and self.maze.tiles[approach_tile].visited
                )
                strong_visual = entry.observation_count >= 5 and entry.recognition_confidence >= 0.68
                if not (adj_visited and strong_visual):
                    self.registry.record_scheduler_status(
                        entry.target_id,
                        "skipped_weak_localization",
                        f"deferred_during_exploration(loc={entry.localization_confidence:.2f},hops={hops})",
                    )
                    continue

            # Account for return path delta from approach_tile rather than penalizing targets closer to start
            min_cycle_margin = 5.5 if hops <= 2 else 7.5
            est_needed = route.estimated_time_s + 5.2
            # Reward being closer to (0,0) when estimating extra reserve from approach_tile
            cur_home_manhattan = abs(current_tile[0]) + abs(current_tile[1])
            app_home_manhattan = abs(approach_tile[0]) + abs(approach_tile[1])
            home_savings_s = max(0.0, (cur_home_manhattan - app_home_manhattan) * 0.6)
            eff_margin = available_margin + home_savings_s
            if eff_margin < min_cycle_margin or est_needed > eff_margin:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "insufficient_time_margin",
                    f"need={est_needed:.1f}s>avail_margin={eff_margin:.1f}s(hops={hops})",
                )
                continue
            if hops >= 6 and entry.recognition_confidence < 0.72 and eff_margin < 24.0:
                self.registry.record_scheduler_status(
                    entry.target_id,
                    "low_value_margin_reserve",
                    f"speculative(hops={hops},recog={entry.recognition_confidence:.2f},margin={eff_margin:.1f}s)",
                )
                continue

            expected_reward = 2.0 if entry.category == "cognitive_target" else 1.25
            reacq_pen = (
                3.0
                if (
                    entry.category == "cognitive_target"
                    and entry.recognition_confidence < COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE
                )
                else 0.0
            )
            utility = (
                expected_reward * entry.recognition_confidence * (1.0 - min(0.5, entry.position_uncertainty_m * 4.0))
                - route.estimated_time_s * 0.22
                - entry.approach_attempts * 0.65
                - reacq_pen
            )
            self.registry.record_scheduler_status(entry.target_id, "queued", None)
            queued.append((utility, entry, approach_tile, route))

        queued.sort(key=lambda item: item[0], reverse=True)
        return queued

    def execute_active_reacquisition_scan(
        self,
        entry: TargetRegistryEntry,
        max_turn_rad: float = math.radians(155.0),
        allow_one_hop_step: bool = True,
    ) -> Optional[TargetRegistryEntry]:
        """Perform bounded multi-angle glance + optional 1-hop safe approach for promising obs=1 targets.

        Guarantees at most one reacquisition sequence per entry (`reacquire_scanned=True`), never
        auto-promotes single-frame detections, and preserves full collision & trap guards.
        """
        pose0 = self.localizer.resync_from_gps()
        tile0 = self.maze.world_to_tile(pose0.x, pose0.z)
        dir0 = nearest_cardinal_direction(pose0.yaw_rad)
        now0 = float(self.hal.get_time())
        self.registry.mark_reacquire_scanned(entry.target_id, reason="scan_started", tile=tile0, sim_time_s=now0)
        if not self.camera_acq.has_cameras:
            self.registry.mark_reacquire_scanned(entry.target_id, reason="no_cameras", tile=tile0, sim_time_s=now0)
            self.logger.info(f"ActiveReacquire [{entry.target_id}] skipped: no_cameras")
            return self.registry.get(entry.target_id)
        aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose0.x), -(entry.world_z_m - pose0.z)))
        cam_names = set(self.camera_acq.camera_names)
        best_cam_yaw = min(
            (
                wrap_angle_rad(aim_yaw - m.yaw_offset_rad)
                for m in (self.camera_acq.get_metadata(cn) for cn in sorted(cam_names))
                if m is not None
            ),
            key=lambda cy: abs(wrap_angle_rad(cy - pose0.yaw_rad)),
            default=aim_yaw,
        )
        turn_delta = abs(wrap_angle_rad(best_cam_yaw - pose0.yaw_rad))
        if turn_delta > max_turn_rad:
            self.registry.mark_reacquire_scanned(
                entry.target_id, reason=f"turn_too_large({math.degrees(turn_delta):.1f}deg)"
            )
            self.logger.info(
                f"ActiveReacquire [{entry.target_id}] skipped: turn={math.degrees(turn_delta):.1f}deg "
                f"> limit={math.degrees(max_turn_rad):.0f}deg"
            )
            return self.registry.get(entry.target_id)

        self.logger.info(
            f"ActiveReacquire [{entry.target_id}] scanning ({entry.report_code}, "
            f"recog={entry.recognition_confidence:.2f}, loc={entry.localization_confidence:.2f}, "
            f"dist={entry.last_robot_distance_m:.2f}m, turn={math.degrees(turn_delta):.1f}deg)"
        )

        # Phase 1: Stationary multi-angle sweep capturing fresh frames (wider when no centre cam)
        has_centre_cam = ("camera_centre" in cam_names) or ("camera_center" in cam_names)
        sweep_offsets = (0.0, 6.0, -6.0, 12.0, -12.0) if has_centre_cam else (0.0, 8.0, -8.0, 20.0, -20.0)
        for sweep_off_deg in sweep_offsets:
            sweep_yaw = wrap_angle_rad(best_cam_yaw + math.radians(sweep_off_deg))
            cur_pose = self.localizer.resync_from_gps()
            if abs(wrap_angle_rad(sweep_yaw - cur_pose.yaw_rad)) > math.radians(3.0):
                self.motion.turn_to_yaw(sweep_yaw)
            self.hal.stop_motors()
            updated = self._settle_and_reacquire(entry.target_id)
            if updated is not None and updated.observation_count >= 2:
                self.registry.mark_reacquire_scanned(
                    entry.target_id,
                    reason=f"confirmed_stationary(obs={updated.observation_count},sweep={sweep_off_deg:+.0f}deg)",
                    tile=tile0,
                    sim_time_s=float(self.hal.get_time()),
                )
                self.logger.info(
                    f"ActiveReacquire [{entry.target_id}] CONFIRMED via stationary sweep "
                    f"({sweep_off_deg:+.0f}deg, obs={updated.observation_count}, status={updated.status.value})"
                )
                self.motion.turn_to_yaw(pose0.yaw_rad)
                self.hal.stop_motors()
                return updated

        # Phase 2: Bounded 1-hop safe approach only for strongly localized promising candidates (e.g. T-0003/T-0004)
        cur_entry = self.registry.get(entry.target_id)
        if (
            allow_one_hop_step
            and cur_entry is not None
            and cur_entry.observation_count == 1
            and cur_entry.recognition_confidence >= 0.55
            and cur_entry.localization_confidence >= 0.52
            and cur_entry.last_robot_distance_m <= 0.42
        ):
            candidates = self._safe_approach_candidates_for_entry(cur_entry, tile0, dir0)
            one_hop = [c for c in candidates if len(c[2].directions) == 1]
            if one_hop:
                _, app_tile, route = one_hop[0]
                step_dir = route.directions[0]
                if self.maze.is_edge_traversable(tile0, step_dir):
                    self.motion.turn_to_yaw(step_dir.yaw_rad)
                    obs_pre = self.observer.observe_settled()
                    if not obs_pre.front.is_blocked:
                        nx, nz = self.maze.tile_to_world(app_tile)
                        p_pre = self.localizer.resync_from_gps()
                        step_m = max(0.03, min(0.14, math.hypot(nx - p_pre.x, nz - p_pre.z)))
                        mv = self.motion.move_distance(
                            step_m,
                            speed_rad_s=3.6,
                            hold_heading=True,
                            hold_yaw_rad=step_dir.yaw_rad,
                            stop_on_obstacle=True,
                            stop_on_trap=True,
                            adapt_speed_to_terrain=True,
                            validate_gps_progress=True,
                        )
                        pose_post = self.localizer.resync_from_gps()
                        if mv.reason == "trap_detected":
                            self.maze.mark_trap(app_tile, from_tile=tile0)
                            self.motion.move_distance(-0.040, speed_rad_s=2.8, stop_on_obstacle=True, stop_on_trap=False)
                        else:
                            self._sync_maze_after_pose(tile0, pose_post)
                            aim2 = wrap_angle_rad(
                                math.atan2(-(cur_entry.world_x_m - pose_post.x), -(cur_entry.world_z_m - pose_post.z))
                            )
                            cam2_yaw = min(
                                (
                                    wrap_angle_rad(aim2 - m.yaw_offset_rad)
                                    for m in (self.camera_acq.get_metadata(cn) for cn in sorted(cam_names))
                                    if m is not None
                                ),
                                key=lambda cy: abs(wrap_angle_rad(cy - pose_post.yaw_rad)),
                                default=aim2,
                            )
                            if abs(wrap_angle_rad(cam2_yaw - pose_post.yaw_rad)) > math.radians(4.0):
                                self.motion.turn_to_yaw(cam2_yaw)
                            for off2_deg in (0.0, 5.0, -5.0):
                                if off2_deg != 0.0:
                                    self.motion.turn_to_yaw(wrap_angle_rad(cam2_yaw + math.radians(off2_deg)))
                                upd2 = self._settle_and_reacquire(entry.target_id)
                                if upd2 is not None and upd2.observation_count >= 2:
                                    self.registry.mark_reacquire_scanned(
                                        entry.target_id,
                                        reason=f"confirmed_1hop(obs={upd2.observation_count},tile={app_tile})",
                                    )
                                    self.logger.info(
                                        f"ActiveReacquire [{entry.target_id}] CONFIRMED after safe 1-hop -> {app_tile} "
                                        f"(obs={upd2.observation_count}, status={upd2.status.value})"
                                    )
                                    self.hal.stop_motors()
                                    return upd2

        # Restore original yaw only when still on original tile
        pose_end = self.localizer.resync_from_gps()
        if self.maze.world_to_tile(pose_end.x, pose_end.z) == tile0:
            self.motion.turn_to_yaw(pose0.yaw_rad)
        self.hal.stop_motors()
        final_entry = self.registry.get(entry.target_id)
        final_obs = final_entry.observation_count if final_entry is not None else 1
        fail_reason = f"still_unconfirmed(obs={final_obs})"
        self.registry.mark_reacquire_scanned(
            entry.target_id, reason=fail_reason, tile=tile0, sim_time_s=float(self.hal.get_time())
        )
        self.logger.info(f"ActiveReacquire [{entry.target_id}] finished without confirmation ({fail_reason})")
        return final_entry

    def _is_weakly_localized(self, entry: TargetRegistryEntry) -> bool:
        return (
            entry.localization_confidence < max(0.42, REPORT_MIN_LOC_CONFIDENCE - 0.08)
            or entry.position_uncertainty_m > (REPORT_MAX_POSITION_UNCERTAINTY_M + 0.008)
        )

    def _has_retry_justification(
        self,
        entry: TargetRegistryEntry,
        now_s: float,
        has_untried_visited_approach: bool,
        best_untried_hops: int,
        frontiers_left: int,
    ) -> bool:
        """Return True when a deferred target earned meaningful new evidence or a materially better safe route."""
        if entry.rescue_state_outcome != "deferred":
            return True

        cur_visited = self.maze.visited_count()
        loc_improved = (
            entry.localization_confidence >= (entry.deferred_loc_conf + 0.12)
            or (
                entry.deferred_loc_conf < REPORT_MIN_LOC_CONFIDENCE
                and entry.localization_confidence >= REPORT_MIN_LOC_CONFIDENCE
            )
        )
        recog_improved = (
            entry.observation_count >= (entry.deferred_obs_count + 2)
            and entry.recognition_confidence >= (entry.deferred_recog_conf + 0.03)
        ) or (entry.observation_count >= (entry.deferred_obs_count + 4))
        if loc_improved or recog_improved:
            return True

        weak_loc = self._is_weakly_localized(entry)
        # Newly discovered untried visited tile can unlock well-localized targets once new tiles were explored
        if not weak_loc and has_untried_visited_approach and cur_visited > entry.deferred_until_visited_count:
            return True

        # Visiting 1 unrelated tile alone must NOT trigger re-chasing weak or identical deferred routes
        if now_s < entry.deferred_until_sim_s:
            return False
        if weak_loc:
            # Weak targets retry only after substantial exploration OR when frontiers are exhausted with new approach
            if frontiers_left == 0 and has_untried_visited_approach:
                return True
            if (cur_visited >= entry.deferred_until_visited_count + 4) and (
                has_untried_visited_approach or best_untried_hops < entry.deferred_best_hops
            ):
                return True
            return False

        # Well-localized target after cooldown: require either new untried route, shorter route, or progress
        if has_untried_visited_approach and (cur_visited >= entry.deferred_until_visited_count + 2 or frontiers_left == 0):
            return True
        if best_untried_hops < entry.deferred_best_hops:
            return True
        return False

    def _is_entry_currently_deferred(self, entry: TargetRegistryEntry, now_s: float) -> bool:
        if entry.rescue_state_outcome != "deferred":
            return False
        cur_visited = self.maze.visited_count()
        if cur_visited <= entry.deferred_until_visited_count and now_s < entry.deferred_until_sim_s:
            return True
        return False

    def _pick_next_target(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        max_hops: Optional[int] = None,
        endgame_mode: bool = False,
    ) -> Optional[Tuple[TargetRegistryEntry, Tuple[int, int], PlannedRoute]]:
        queue = self.get_pending_rescue_queue(
            current_tile=current_tile,
            current_dir=current_dir,
            remaining_budget_s=remaining_budget_s,
            return_reserve_s=return_reserve_s,
            endgame_mode=endgame_mode,
        )
        for _utility, entry, approach_tile, route in queue:
            if max_hops is not None and len(route.directions) > max_hops:
                continue
            return entry, approach_tile, route
        return None

    def _settle_and_reacquire(self, target_id: str) -> Optional[TargetRegistryEntry]:
        """Pause briefly on approach tile and capture fresh frontal camera + IR/LiDAR observations."""
        self.hal.stop_motors()
        for _ in range(2):
            if not self.hal.step():
                return None
            self.comms.poll_packets()

        pose = self.localizer.resync_from_gps()
        now = float(self.hal.get_time())
        frames = self.camera_acq.capture_all(timestamp_s=now, copy_data=False)
        if frames:
            res = self.pipeline.process_frames(
                frames, timestamp_s=now, robot_yaw_rad=pose.yaw_rad, force=True
            )
            self.registry.refresh_distances(pose.x, pose.z)
            for det in res.detections:
                meta = self.camera_acq.get_metadata(det.camera_name)
                if meta is None:
                    continue
                est = self.target_localizer.localize_detection(
                    det, meta, pose, sensors=self.sensors, maze_map=self.maze
                )
                self.registry.update(det, est, pose.x, pose.z)
        else:
            self.registry.refresh_distances(pose.x, pose.z)
        return self.registry.get(target_id)

    def _safe_close_range_creep(
        self,
        aim_yaw: float,
        desired_crawl_m: float,
    ) -> None:
        """Perform a slow, strictly collision/trap-guarded micro-step to enter 9 cm reporting radius.

        When straight-ahead IR (`ps0/ps7`) is open (`> MIN_SAFE_FRONT_IR_M`), a corner/angled
        diagonal IR reading (e.g. `0.047 m` wall beside the target) will steer gently away from
        the closer side and only emergency-stop if front <= 0.048 m or diagonal <= 0.030 m.
        """
        t_now = self.terrain.classify_current(drop_confirmed=self.localizer.has_fallen_into_trap())
        if t_now.is_hazard:
            return
        dist_m = max(0.0, min(0.055, float(desired_crawl_m)))
        if dist_m < 0.010:
            return

        start_pose = self.localizer.resync_from_gps()
        sx0, sz0 = start_pose.x, start_pose.z

        def _gps_creep_reached(target_d: float) -> bool:
            if self.hal.gps is None:
                return False
            p_cur = self.localizer.current_pose()
            return math.hypot(p_cur.x - sx0, p_cur.z - sz0) >= max(0.004, target_d - 0.002)

        if self.hal.lidar is not None:
            scan0 = self.sensors.read_lidar()
            if scan0 is not None:
                clr0 = scan0.get_corridor_clearance(0.0, half_width_m=0.036, max_angle_deg=45.0)
                if clr0 is not None and clr0 <= 0.050:
                    return
                if clr0 is not None:
                    dist_m = min(dist_m, max(0.0, clr0 - 0.048))
                    if dist_m < 0.010:
                        return

            def _lidar_creep_guard() -> bool:
                if _gps_creep_reached(dist_m):
                    return False
                sc = self.sensors.read_lidar()
                if sc is None:
                    return True
                f_clr = sc.get_corridor_clearance(0.0, half_width_m=0.036, max_angle_deg=45.0)
                if f_clr is not None and f_clr <= 0.048:
                    return False
                return True

            self.motion.move_distance(
                dist_m,
                speed_rad_s=1.9,
                hold_heading=True,
                hold_yaw_rad=aim_yaw,
                stop_on_obstacle=False,  # Guarded continuously at 48mm physical margin via _lidar_creep_guard
                stop_on_trap=True,
                step_callback=_lidar_creep_guard,
                validate_gps_progress=False,
            )
            return

        # Pre-check IR clearances before starting slow micro-step
        ir = self.sensors.read_distance_sensors()
        front_min = min((ir[k] for k in ("ps0", "ps7") if k in ir), default=1.0)
        fl = ir.get("ps6")
        fr = ir.get("ps1")
        if front_min <= MIN_SAFE_FRONT_IR_M + 0.005:
            return
        if min((v for v in (fl, fr) if v is not None), default=1.0) <= MIN_ISOLATED_CORNER_DIAG_IR_M:
            return

        # Compute bounded lateral stand-off aim bias away from closer side wall
        bias_rad = 0.0
        if fl is not None and fl < 0.055 and (fr is None or fl < fr - 0.005):
            bias_rad = -math.radians(8.0)  # Turn gently right away from left wall
        elif fr is not None and fr < 0.055 and (fl is None or fr < fl - 0.005):
            bias_rad = math.radians(8.0)   # Turn gently left away from right wall

        safe_yaw = wrap_angle_rad(aim_yaw + bias_rad)
        safe_dist = min(dist_m, max(0.0, front_min - (MIN_SAFE_FRONT_IR_M + 0.006)))
        if safe_dist < 0.010:
            return

        def _rescue_creep_guard() -> bool:
            if _gps_creep_reached(safe_dist):
                return False
            cur_ir = self.sensors.read_distance_sensors()
            f_now = min((cur_ir[k] for k in ("ps0", "ps7") if k in cur_ir), default=1.0)
            d_now = min((cur_ir[k] for k in ("ps1", "ps6") if k in cur_ir), default=1.0)
            if f_now <= MIN_SAFE_FRONT_IR_M:
                return False
            if d_now <= MIN_ISOLATED_CORNER_DIAG_IR_M:
                return False
            return True

        self.motion.move_distance(
            safe_dist,
            speed_rad_s=1.9,
            hold_heading=True,
            hold_yaw_rad=safe_yaw,
            stop_on_obstacle=False,  # Enforced explicitly via _rescue_creep_guard with full front+30mm corner guard
            stop_on_trap=True,
            step_callback=_rescue_creep_guard,
            validate_gps_progress=False,
        )

    def _has_intervening_obstacle_to_target(
        self,
        pose: Any,
        entry: TargetRegistryEntry,
    ) -> Tuple[bool, str]:
        """Verify no mapped wall or physical LiDAR obstacle lies between robot and target pose."""
        dx = entry.world_x_m - pose.x
        dz = entry.world_z_m - pose.z
        dist = math.hypot(dx, dz)
        if dist <= 0.025:
            return True, "ok_close"

        pose_tile = self.maze.world_to_tile(pose.x, pose.z)
        target_tile = self.maze.world_to_tile(entry.world_x_m, entry.world_z_m)
        if pose_tile != target_tile and (abs(target_tile[0] - pose_tile[0]) + abs(target_tile[1] - pose_tile[1])) == 1:
            edge_rec = self.maze.edges.get(make_edge_key(pose_tile, target_tile))
            if edge_rec is not None and edge_rec.state == EdgeState.WALL:
                # Targets mounted on a shared wall face sit near the tile boundary (~6cm from pose_tile center).
                # Flag if target penetrates deeply (>2.5cm) behind that wall plane into target_tile.
                pcx, pcz = self.maze.tile_to_world(pose_tile)
                half_tile = self.maze.tile_size_m * 0.5
                penetration_x = max(0.0, abs(entry.world_x_m - pcx) - half_tile) if target_tile[0] != pose_tile[0] else 0.0
                penetration_z = max(0.0, abs(entry.world_z_m - pcz) - half_tile) if target_tile[1] != pose_tile[1] else 0.0
                if max(penetration_x, penetration_z) > 0.025:
                    return False, f"intervening_mapped_wall({pose_tile}->{target_tile})"

        if self.hal.lidar is not None:
            scan = self.sensors.read_lidar()
            if scan is not None:
                bearing_rad = wrap_angle_rad(math.atan2(-dx, -dz) - pose.yaw_rad)
                ray_r = scan.get_sector_min(math.degrees(bearing_rad), 7.5)
                if ray_r is not None and 0.015 < ray_r < (dist - 0.024):
                    return False, f"lidar_intervening_obstacle(ray={ray_r:.3f}m<target={dist:.3f}m)"

        return True, "clear"

    def execute_rescue_cycle(
        self,
        current_tile: Tuple[int, int],
        current_dir: CardinalDirection,
        remaining_budget_s: float,
        return_reserve_s: float,
        max_hops: Optional[int] = None,
        endgame_mode: bool = False,
    ) -> RescueCycleOutcome:
        """Execute one complete bounded Phase 5E/5F rescue cycle safely."""
        self.state = RescuePhaseState.TARGET_SELECTION
        choice = self._pick_next_target(
            current_tile,
            current_dir,
            remaining_budget_s,
            return_reserve_s,
            max_hops=max_hops,
            endgame_mode=endgame_mode,
        )
        if choice is None:
            self.state = RescuePhaseState.IDLE
            return RescueCycleOutcome(
                outcome="none",
                target_id=None,
                report_code="",
                reported_or_dry_run=False,
                transmitted=False,
                final_tile=current_tile,
                final_dir=current_dir,
                reason="no_reachable_target",
            )

        entry, approach_tile, route = choice
        planned_hops = len(route.directions)
        entry.approach_attempts += 1
        entry.last_approach_s = float(self.hal.get_time())
        self._in_rescue_cycle = True

        tile_cur = current_tile
        dir_cur = current_dir

        try:
            # 1. SAFE_APPROACH_PLANNING: traverse safe known open path to `approach_tile`
            self.state = RescuePhaseState.SAFE_APPROACH_PLANNING
            self.logger.info(
                f"Rescue [{entry.target_id}] selected ({entry.report_code}) at "
                f"({entry.world_x_m:.3f},{entry.world_z_m:.3f}); planning {planned_hops} hop(s) -> {approach_tile}."
            )
            for step_dir in route.directions:
                if not self.maze.is_edge_traversable(tile_cur, step_dir):
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, "route_edge_blocked", best_hops=planned_hops
                    )
                self.motion.turn_to_yaw(step_dir.yaw_rad)
                obs_pre = self.observer.observe_settled()
                next_tile_pre = self.maze.neighbor_tile(tile_cur, step_dir)
                if obs_pre.front.is_blocked and self.maze.was_edge_traversed(tile_cur, next_tile_pre):
                    # Gently recenter on current tile if previous turn left robot clipped near a corridor edge
                    p_off = self.localizer.resync_from_gps()
                    c_x, c_z = self.maze.tile_to_world(tile_cur)
                    dx_c, dz_c = c_x - p_off.x, c_z - p_off.z
                    d_off = math.hypot(dx_c, dz_c)
                    if 0.010 < d_off <= 0.075 and self.hal.gps is not None:
                        c_yaw = wrap_angle_rad(math.atan2(-dx_c, -dz_c))
                        self.motion.turn_to_yaw(c_yaw)
                        self.motion.move_distance(min(d_off, 0.055), speed_rad_s=2.6, hold_heading=True, hold_yaw_rad=c_yaw, stop_on_obstacle=True, stop_on_trap=False, validate_gps_progress=False)
                        self.motion.turn_to_yaw(step_dir.yaw_rad)
                        obs_pre = self.observer.observe_settled()
                if obs_pre.front.is_blocked:
                    self.maze.mark_edge_blocked(tile_cur, next_tile_pre, False)
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, "obstacle_during_approach", best_hops=planned_hops
                    )
                prev_tile = tile_cur
                next_tile = self.maze.neighbor_tile(prev_tile, step_dir)
                nx, nz = self.maze.tile_to_world(next_tile)
                pose_pre = self.localizer.resync_from_gps()
                dist_step = max(0.03, min(0.15, math.hypot(nx - pose_pre.x, nz - pose_pre.z)))
                mv = self.motion.move_distance(
                    dist_step,
                    speed_rad_s=3.8,
                    hold_heading=True,
                    hold_yaw_rad=step_dir.yaw_rad,
                    stop_on_obstacle=True,
                    stop_on_trap=True,
                    adapt_speed_to_terrain=True,
                    validate_gps_progress=True,
                )
                pose_post = self.localizer.resync_from_gps()
                if mv.reason == "trap_detected":
                    self.maze.mark_trap(next_tile, from_tile=prev_tile)
                    self.motion.move_distance(-0.045, speed_rad_s=2.8, stop_on_obstacle=True, stop_on_trap=False)
                    pose_safe = self.localizer.resync_from_gps()
                    tile_cur = self.maze.world_to_tile(pose_safe.x, pose_safe.z)
                    dir_cur = nearest_cardinal_direction(pose_safe.yaw_rad)
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, "trap_during_approach", best_hops=planned_hops
                    )

                closest_tile = self.maze.world_to_tile(pose_post.x, pose_post.z)
                err_to_next = math.hypot(pose_post.x - nx, pose_post.z - nz)
                arrived_next = mv.success and (
                    err_to_next <= TILE_ARRIVAL_TOLERANCE_M
                    or (closest_tile == next_tile and err_to_next <= 0.048)
                    or (self.hal.gps is None)
                )
                if not arrived_next:
                    if mv.reason.startswith("obstacle_front"):
                        self.maze.mark_edge_blocked(prev_tile, next_tile, False)
                    if closest_tile != next_tile and self.maze.get_or_create_tile(closest_tile).visited:
                        tile_cur = closest_tile
                    else:
                        tile_cur = prev_tile
                    dir_cur = nearest_cardinal_direction(pose_post.yaw_rad)
                    fail_reason = f"approach_move_{mv.reason}" if not mv.success else "approach_incomplete_arrival"
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, approach_tile, fail_reason, best_hops=planned_hops
                    )

                # Physical arrival into next_tile confirmed: synchronize shared MazeMap immediately
                tile_cur, dir_cur = self._sync_maze_after_pose(prev_tile, pose_post)

            # 2. TARGET_ALIGNMENT: center target in frontal camera (or closest +/-25 deg camera if no centre cam)
            self.state = RescuePhaseState.TARGET_ALIGNMENT
            pose = self.localizer.resync_from_gps()
            aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
            cam_names = set(self.camera_acq.camera_names)
            has_centre = ("camera_centre" in cam_names) or ("camera_center" in cam_names)

            def _aim_best_camera_yaw(target_aim_yaw: float, ref_yaw: float) -> float:
                if has_centre or not cam_names:
                    return target_aim_yaw
                return min(
                    (
                        wrap_angle_rad(target_aim_yaw - m.yaw_offset_rad)
                        for m in (self.camera_acq.get_metadata(cn) for cn in sorted(cam_names))
                        if m is not None
                    ),
                    key=lambda cy: abs(wrap_angle_rad(cy - ref_yaw)),
                    default=target_aim_yaw,
                )

            self.motion.turn_to_yaw(_aim_best_camera_yaw(aim_yaw, pose.yaw_rad))

            # 3. CLOSE_RANGE_REACQUISITION: capture & refine target pose with closest camera optical axis
            self.state = RescuePhaseState.CLOSE_RANGE_REACQUISITION
            obs_before_reacq = entry.observation_count
            recog_before_reacq = entry.recognition_confidence
            updated_entry = self._settle_and_reacquire(entry.target_id)
            if updated_entry is None:
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, "reacquire_lost", best_hops=planned_hops
                )
            entry = updated_entry
            if self.camera_acq.has_cameras and entry.observation_count == obs_before_reacq and planned_hops >= 1:
                pose_peek = self.localizer.resync_from_gps()
                aim_peek = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose_peek.x), -(entry.world_z_m - pose_peek.z)))
                base_cam_yaw = _aim_best_camera_yaw(aim_peek, pose_peek.yaw_rad)
                for off_deg in (0.0, 6.0, -6.0, 12.0, -12.0):
                    if off_deg == 0.0 and abs(wrap_angle_rad(base_cam_yaw - pose_peek.yaw_rad)) <= math.radians(3.5):
                        continue
                    self.motion.turn_to_yaw(wrap_angle_rad(base_cam_yaw + math.radians(off_deg)))
                    chk_entry = self._settle_and_reacquire(entry.target_id)
                    if chk_entry is not None:
                        entry = chk_entry
                        if entry.observation_count > obs_before_reacq:
                            break
            if not has_centre:
                pose = self.localizer.resync_from_gps()
                aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
                self.motion.turn_to_yaw(aim_yaw)

            # 4. POSITION_REFINEMENT: bounded iterative fine-positioning comfortably inside 9 cm limit
            self.state = RescuePhaseState.POSITION_REFINEMENT
            pose = self.localizer.resync_from_gps()
            dist_to_target = math.hypot(entry.world_x_m - pose.x, entry.world_z_m - pose.z)
            fine_target_dist = VICTIM_REPORT_MAX_DIST_M - 0.028  # 0.062 m safety margin inside 9 cm rule
            creep_performed = False
            for _step_idx in range(3):
                if dist_to_target <= fine_target_dist or dist_to_target > 0.22:
                    break
                aim_yaw = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
                self.motion.turn_to_yaw(aim_yaw)
                prev_creep_tile = tile_cur
                prev_pose = pose
                desired_creep = max(0.012, min(0.050, dist_to_target - 0.056))
                self._safe_close_range_creep(aim_yaw, desired_creep)
                pose_creep = self.localizer.resync_from_gps()
                moved_creep = math.hypot(pose_creep.x - prev_pose.x, pose_creep.z - prev_pose.z)
                tile_cur, dir_cur = self._sync_maze_after_pose(prev_creep_tile, pose_creep)
                pose = pose_creep
                creep_performed = True
                if not has_centre and entry.observation_count == obs_before_reacq:
                    aim_post = wrap_angle_rad(math.atan2(-(entry.world_x_m - pose.x), -(entry.world_z_m - pose.z)))
                    self.motion.turn_to_yaw(_aim_best_camera_yaw(aim_post, pose.yaw_rad))
                refreshed = self._settle_and_reacquire(entry.target_id)
                if refreshed is not None:
                    entry = refreshed
                dist_to_target = math.hypot(entry.world_x_m - pose.x, entry.world_z_m - pose.z)
                if moved_creep < 0.004:
                    break
            if creep_performed:
                self.logger.info(
                    f"RescueFinePos [{entry.target_id}] final_dist={dist_to_target:.3f}m "
                    f"(target<={fine_target_dist:.3f}m, limit={VICTIM_REPORT_MAX_DIST_M:.3f}m)"
                )

            had_unstable_history = any("unstable_votes" in str(r) for r in entry.failed_reasons)
            # Enforce close-range reacquisition for unproven/low-confidence or previously unstable candidates
            needs_close_reacq = obs_before_reacq < 4 or recog_before_reacq < 0.78 or had_unstable_history
            if (
                self.camera_acq.has_cameras
                and needs_close_reacq
                and entry.observation_count == obs_before_reacq
                and (entry.last_robot_distance_m > 0.085 or had_unstable_history)
            ):
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, "close_range_reacquire_unconfirmed", best_hops=planned_hops
                )
            if (
                entry.category == "victim"
                and entry.observation_count <= 2
                and entry.recognition_confidence < 0.64
            ):
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, "weak_2obs_victim_unconfirmed", best_hops=planned_hops
                )
            if entry.category == "victim" and had_unstable_history:
                total_w = sum(entry.code_weighted_votes.values()) if entry.code_weighted_votes else 0.0
                top_w = entry.code_weighted_votes.get(entry.report_code, 0.0) if entry.code_weighted_votes else 0.0
                cur_purity = (top_w / max(1e-6, total_w)) if total_w > 0.0 else 0.0
                if cur_purity < 0.72:
                    self.state = RescuePhaseState.SAFE_ABORT
                    return self._finish_failed_or_defer(
                        entry,
                        tile_cur,
                        dir_cur,
                        approach_tile,
                        f"unstable_victim_purity({cur_purity:.2f}<0.72)",
                        best_hops=planned_hops,
                    )

            clear_los, los_reason = self._has_intervening_obstacle_to_target(pose, entry)
            if not clear_los:
                self.state = RescuePhaseState.SAFE_ABORT
                return self._finish_failed_or_defer(
                    entry, tile_cur, dir_cur, approach_tile, los_reason, best_hops=planned_hops
                )
            self.registry.mark_close_range_confirmed(entry.target_id, float(self.hal.get_time()))

            # 5. STATIONARY_VERIFICATION: hold zero velocity >= 1.35s so Webots physics vel < 0.001 for >= 1.0s (< 20.0s LoP)
            self.state = RescuePhaseState.STATIONARY_VERIFICATION
            self.hal.stop_motors()
            pose = self.localizer.resync_from_gps()
            self.stationary.update(float(self.hal.get_time()), 0.0, 0.0, pose=pose)
            dwell_start = float(self.hal.get_time())
            target_dwell = VICTIM_STATIONARY_MIN_S + 0.35
            while (float(self.hal.get_time()) - dwell_start) < target_dwell:
                self.hal.stop_motors()
                if not self.hal.step():
                    break
                self.comms.poll_packets()
                pose_d = self.localizer.current_pose()
                self.stationary.update(float(self.hal.get_time()), 0.0, 0.0, pose=pose_d)
                if self.stationary.near_auto_lop:
                    break

            pose = self.localizer.resync_from_gps()
            now_t = float(self.hal.get_time())
            self.registry.refresh_distances(pose.x, pose.z)

            # Defer BEFORE reporting if margin is dangerously close to 9cm limit (>0.074m) and a closer approach tile exists
            est_margin_dist = math.hypot(entry.world_x_m - pose.x, entry.world_z_m - pose.z)
            if est_margin_dist > 0.074:
                alt_cands = self._safe_approach_candidates_for_entry(entry, tile_cur, dir_cur)
                closer_untried = [
                    c for c in alt_cands
                    if c[1] != tile_cur
                    and c[1] not in entry.failed_approach_tiles
                    and math.hypot(
                        self.maze.tile_to_world(c[1])[0] - entry.world_x_m,
                        self.maze.tile_to_world(c[1])[1] - entry.world_z_m,
                    ) < 0.072
                ]
                if closer_untried:
                    self.logger.warn(
                        f"Rescue [{entry.target_id}] deferring thin margin at {tile_cur} "
                        f"(dist={est_margin_dist:.3f}m > 0.074m); closer approach {closer_untried[0][1]} available."
                    )
                    return self._finish_failed_or_defer(
                        entry, tile_cur, dir_cur, tile_cur, "margin_too_thin_for_safe_report", best_hops=planned_hops
                    )

            # 6. REPORT_ELIGIBILITY_VALIDATION & REPORTING
            self.state = RescuePhaseState.REPORT_ELIGIBILITY_VALIDATION
            stat_s = max(self.stationary.stationary_s, now_t - dwell_start)
            self.state = RescuePhaseState.REPORTING

            score_before: Optional[float] = None
            if self.enable_live_emitter:
                # Refresh exact score immediately before emitting (keeps motors stopped)
                self.hal.stop_motors()
                pre_info = self.comms.wait_for_game_info(timeout_s=0.18)
                if pre_info is not None:
                    score_before = float(pre_info.score)
                elif self.comms.latest_game_info is not None:
                    score_before = float(self.comms.latest_game_info.score)
            elif self.comms.latest_game_info is not None:
                score_before = float(self.comms.latest_game_info.score)

            dec = self.reporter.process_submission(
                entry=entry,
                robot_x_m=pose.x,
                robot_z_m=pose.z,
                stationary_s=stat_s,
                sim_time_s=now_t,
            )

            score_after: Optional[float] = None
            score_delta: Optional[float] = 0.0
            supervisor_status = "not_transmitted"
            if dec.transmitted:
                self.attempted_live_reports += 1
                entry.rescue_state_outcome = "reported"
                # MainSupervisor handles at most 1 queued packet per tick: step twice before requesting 'G'
                for _ in range(2):
                    self.hal.stop_motors()
                    if not self.hal.step():
                        break
                    self.comms.poll_packets()
                post_info = self.comms.wait_for_game_info(timeout_s=0.22)
                if post_info is not None:
                    score_after = float(post_info.score)
                if score_before is not None and score_after is not None:
                    score_delta = round(score_after - score_before, 2)
                    if score_delta > 0.0:
                        self.confirmed_score_gain_reports += 1
                        supervisor_status = "observed_score_gain"
                        self.registry.mark_report_outcome(entry.target_id, "positive_score_gain", score_delta)
                    elif score_delta < 0.0:
                        self.penalized_reports += 1
                        supervisor_status = "observed_score_penalty"
                        self.registry.mark_report_outcome(entry.target_id, "observed_penalty", score_delta)
                    else:
                        self.unverified_reports += 1
                        supervisor_status = "unverified_zero_score_delta"
                        self.registry.mark_report_outcome(entry.target_id, "unverified", score_delta)
                else:
                    score_delta = None
                    self.unverified_reports += 1
                    supervisor_status = "unverified_no_game_info"
                    self.registry.mark_report_outcome(entry.target_id, "unverified", None)
                sb_str = f"{score_before:.2f}" if score_before is not None else "N/A"
                sa_str = f"{score_after:.2f}" if score_after is not None else "N/A"
                sd_str = f"{score_delta:+.2f}" if score_delta is not None else "N/A"
                self.logger.info(
                    f"LiveScore | target={entry.target_id} code={entry.report_code} "
                    f"coords_cm=({dec.x_cm},{dec.z_cm}) dist={dec.robot_distance_m:.3f}m dwell={stat_s:.2f}s | "
                    f"transmitted=True | score_before={sb_str} -> score_after={sa_str} (delta={sd_str}) | "
                    f"status={supervisor_status} (verify itemization in Erebus game panel)"
                )
            elif dec.eligible and dec.dry_run:
                self.registry.mark_dry_run_completed(entry.target_id)
                supervisor_status = "dry_run_only"
            else:
                # Failed eligibility check: log detailed diagnostics (uncertainty, side cos, margin, reason) & defer cleanly
                self.logger.info(
                    f"RescueReject [{entry.target_id}] code={entry.report_code} | reason={dec.reason} | "
                    f"dist={dec.robot_distance_m:.3f}m cm_dist={dec.reported_distance_from_robot_m:.3f}m "
                    f"unc={entry.position_uncertainty_m:.3f}m same_side_cos={dec.same_side_cos:.2f} "
                    f"views={getattr(entry, 'distinct_viewpoint_count', entry.observation_count)} dwell={stat_s:.2f}s"
                )
                pose_fail = self.localizer.resync_from_gps()
                cur_t = self.maze.world_to_tile(pose_fail.x, pose_fail.z)
                cur_d = nearest_cardinal_direction(pose_fail.yaw_rad)
                return self._finish_failed_or_defer(
                    entry,
                    cur_t,
                    cur_d,
                    approach_tile,
                    dec.reason,
                    best_hops=planned_hops,
                )

            self.state = RescuePhaseState.RESUME_EXPLORATION
            tile_cur, dir_cur = self._sync_maze_after_pose(tile_cur, pose)
            res_outcome = RescueCycleOutcome(
                outcome=(
                    "penalized"
                    if supervisor_status == "observed_score_penalty"
                    else ("reported" if dec.transmitted else "dry_run_ready")
                ),
                target_id=entry.target_id,
                report_code=entry.report_code,
                reported_or_dry_run=dec.eligible,
                transmitted=dec.transmitted,
                final_tile=tile_cur,
                final_dir=dir_cur,
                reason=dec.reason,
                approach_tile=approach_tile,
                x_cm=dec.x_cm,
                z_cm=dec.z_cm,
                robot_distance_m=round(dec.robot_distance_m, 4),
                stationary_s=round(stat_s, 3),
                score_before=score_before,
                score_after=score_after,
                score_delta=score_delta,
                supervisor_status=supervisor_status,
            )
            self.cycle_history.append(res_outcome)
            sd_log = f"{score_delta:+.2f}" if score_delta is not None else "N/A"
            self.logger.info(
                f"Rescue [{entry.target_id}] finished | outcome={res_outcome.outcome} | "
                f"reason={dec.reason} | dist={dec.robot_distance_m:.3f}m | dwell={stat_s:.2f}s | "
                f"transmitted={dec.transmitted} | score_delta={sd_log} | status={supervisor_status}"
            )
            self.state = RescuePhaseState.IDLE
            return res_outcome
        finally:
            self._in_rescue_cycle = False

    def _finish_failed_or_defer(
        self,
        entry: TargetRegistryEntry,
        tile: Tuple[int, int],
        cur_dir: CardinalDirection,
        approach_tile: Optional[Tuple[int, int]],
        reason: str,
        best_hops: int = 999,
    ) -> RescueCycleOutcome:
        now_s = float(self.hal.get_time())
        if reason != "close_range_reacquire_unconfirmed":
            self.total_failed_cycles += 1
        if entry.approach_attempts >= self.max_attempts_per_target:
            self.registry.mark_aborted(entry.target_id, reason)
            outcome_lbl = "aborted"
        else:
            self.registry.mark_deferred(
                entry.target_id,
                failed_tile=approach_tile,
                current_visited_count=self.maze.visited_count(),
                sim_time_s=now_s,
                reason=reason,
                cooldown_s=12.0,
                best_hops=best_hops,
            )
            outcome_lbl = "deferred"
        out = RescueCycleOutcome(
            outcome=outcome_lbl,
            target_id=entry.target_id,
            report_code=entry.report_code,
            reported_or_dry_run=False,
            transmitted=False,
            final_tile=tile,
            final_dir=cur_dir,
            reason=reason,
            approach_tile=approach_tile,
        )
        self.cycle_history.append(out)
        self.logger.warn(
            f"Rescue [{entry.target_id}] {outcome_lbl} ({reason}) at {tile} "
            f"(attempt {entry.approach_attempts}/{self.max_attempts_per_target}, approach={approach_tile})."
        )
        self.state = RescuePhaseState.IDLE
        return out
