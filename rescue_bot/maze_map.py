"""Internal hybrid tile+edge maze representation derived purely from robot sensor observations."""

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import math
from typing import Any, Dict, List, Optional, Set, Tuple

from rescue_bot.config import (
    COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE,
    TILE_SIZE_M,
    TerrainType,
    WALL_CONFIRM_OBSERVATIONS,
)
from rescue_bot.obstacle_detection import DirectionReading
from rescue_bot.sensors import wrap_angle_rad
from rescue_bot.terrain import TERRAIN_TO_MAP_SYMBOL


class CardinalDirection(IntEnum):
    """World cardinal headings matching Webots NUE (+Y up, 0 rad = -Z North, +CCW)."""

    NORTH = 0  # (dx=0, dz=-1), yaw = 0 rad
    WEST = 1   # (dx=-1, dz=0), yaw = +pi/2 rad
    SOUTH = 2  # (dx=0, dz=+1), yaw = +-pi rad
    EAST = 3   # (dx=+1, dz=0), yaw = -pi/2 rad

    @property
    def delta(self) -> Tuple[int, int]:
        """Return `(dx, dz)` tile grid offset for moving one full tile in this direction."""
        return _DIR_DELTAS[int(self)]

    @property
    def yaw_rad(self) -> float:
        """Canonical Webots NUE yaw in radians for this cardinal direction."""
        return wrap_angle_rad(int(self) * (math.pi / 2.0))

    @property
    def short_name(self) -> str:
        return ("N", "W", "S", "E")[int(self)]

    @property
    def opposite(self) -> "CardinalDirection":
        return CardinalDirection((int(self) + 2) % 4)


_DIR_DELTAS: Tuple[Tuple[int, int], ...] = (
    (0, -1),   # NORTH (-Z)
    (-1, 0),   # WEST (-X)
    (0, 1),    # SOUTH (+Z)
    (1, 0),    # EAST (+X)
)


class EdgeState(str, Enum):
    """Connectivity state along the shared border between two adjacent tiles."""

    UNKNOWN = "unknown"
    OPEN = "open"
    WALL = "wall"
    OBSTACLE = "obstacle"


@dataclass
class EdgeRecord:
    """Evidence-backed boundary state between two neighboring tile coordinates."""

    state: EdgeState = EdgeState.UNKNOWN
    wall_votes: int = 0
    open_votes: int = 0
    obstacle_votes: int = 0
    fail_count: int = 0
    traversed: bool = False
    traversal_count: int = 0
    last_observed_step: int = 0
    confidence: float = 0.0
    temporarily_blocked: bool = False
    history: List[str] = field(default_factory=list)

    @property
    def confirmed_wall(self) -> bool:
        return self.state == EdgeState.WALL and self.wall_votes >= WALL_CONFIRM_OBSERVATIONS

    @property
    def is_blocked(self) -> bool:
        return self.state in (EdgeState.WALL, EdgeState.OBSTACLE)

    def record_event(self, event: str) -> None:
        self.history.append(event)
        if len(self.history) > 12:
            self.history.pop(0)

    def recompute_confidence(self) -> float:
        total = self.wall_votes + self.open_votes + self.obstacle_votes
        if total <= 0:
            self.confidence = 1.0 if self.traversed else 0.0
        elif self.state == EdgeState.OPEN:
            self.confidence = max(1.0 if self.traversed else 0.0, self.open_votes / float(total))
        elif self.state == EdgeState.WALL:
            self.confidence = self.wall_votes / float(total)
        elif self.state == EdgeState.OBSTACLE:
            self.confidence = (self.obstacle_votes + self.fail_count) / float(total + self.fail_count)
        else:
            self.confidence = 0.25
        self.confidence = max(0.0, min(1.0, self.confidence))
        return self.confidence


@dataclass
class TileNode:
    """State accumulated from robot observations for one 0.120 m Erebus tile."""

    gx: int
    gz: int
    visited: bool = False
    visit_count: int = 0
    terrain: TerrainType = TerrainType.UNKNOWN
    is_start: bool = False
    is_checkpoint: bool = False
    is_trap: bool = False
    is_swamp: bool = False
    room_connection: Optional[str] = None
    first_visited_step: Optional[int] = None
    last_visited_step: Optional[int] = None
    checkpoint_votes: int = 0
    checkpoint_candidate_hits: int = 0
    normal_votes: int = 0
    subtile_blocked: List[List[bool]] = field(default_factory=lambda: [[False, False], [False, False]])


EdgeKey = Tuple[Tuple[int, int], Tuple[int, int]]


def make_edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> EdgeKey:
    """Return canonical undirected edge key sorted lexicographically."""
    return (a, b) if a <= b else (b, a)


def direction_from_delta(dx: int, dz: int) -> Optional[CardinalDirection]:
    """Convert unit step `(dx, dz)` to CardinalDirection, or None if non-cardinal."""
    for d in CardinalDirection:
        if d.delta == (dx, dz):
            return d
    return None


def nearest_cardinal_direction(yaw_rad: float) -> CardinalDirection:
    """Snap continuous Webots NUE yaw in radians to the closest CardinalDirection."""
    idx = int(round(wrap_angle_rad(yaw_rad) / (math.pi / 2.0))) % 4
    return CardinalDirection(idx)


class MazeMap:
    """Dynamic world-anchored tile+edge graph built strictly from sensor observations.

    Supports both full-tile navigation (`0.120 m`) and `2x2` half-tile sub-cell obstacle marks
    (`0.060 m`) so it directly supports Phase 5 official `4x4`-per-tile `MapAnswer` matrix export.
    """

    def __init__(
        self,
        origin_x: float = 0.0,
        origin_z: float = 0.0,
        tile_size_m: float = TILE_SIZE_M,
    ) -> None:
        self.origin_x = float(origin_x)
        self.origin_z = float(origin_z)
        self.tile_size_m = float(tile_size_m)

        self.tiles: Dict[Tuple[int, int], TileNode] = {}
        self.edges: Dict[EdgeKey, EdgeRecord] = {}
        self.history: List[Tuple[int, int]] = []
        self.traversed_edges: Set[EdgeKey] = set()
        self.traversed_history: List[EdgeKey] = []
        self.invalidated_traversed_edges: Set[EdgeKey] = set()
        self.edge_events: List[str] = []
        self.confirmed_traps: Set[Tuple[int, int]] = set()
        self.checkpoints: Set[Tuple[int, int]] = set()
        self.swamps: Set[Tuple[int, int]] = set()
        self.room_connections: Dict[Tuple[int, int], str] = {}
        self.subgrid_wall_hits: Dict[Tuple[int, int, int, int], int] = {}
        self.subgrid_free_hits: Dict[Tuple[int, int, int, int], int] = {}
        self._subtile_free_hits: Dict[Tuple[int, int, int, int], int] = {}
        self._remote_wall_hits: Dict[Tuple[EdgeKey, int], int] = {}
        self._step_counter: int = 0
        self._obs_counter: int = 0

        # Ensure start node exists at (0, 0) anchored to origin
        self.get_or_create_tile((0, 0), is_start=True)

    def set_origin(self, origin_x: float, origin_z: float) -> None:
        """Anchor coordinate transform to the runtime starting world coordinates."""
        self.origin_x = float(origin_x)
        self.origin_z = float(origin_z)

    def world_to_tile(self, x_m: float, z_m: float) -> Tuple[int, int]:
        """Convert Webots world `(x, z)` meters to integer tile coordinates `(gx, gz)`."""
        gx = int(round((x_m - self.origin_x) / self.tile_size_m))
        gz = int(round((z_m - self.origin_z) / self.tile_size_m))
        return gx, gz

    def tile_to_world(self, tile: Tuple[int, int]) -> Tuple[float, float]:
        """Convert integer tile `(gx, gz)` to world center coordinates `(x_m, z_m)`."""
        return (
            self.origin_x + tile[0] * self.tile_size_m,
            self.origin_z + tile[1] * self.tile_size_m,
        )

    def world_to_subtile_index(self, x_m: float, z_m: float) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Map world `(x, z)` to `((gx, gz), (sub_row, sub_col))` for 0.060 m half-tile resolution."""
        tile = self.world_to_tile(x_m, z_m)
        cx, cz = self.tile_to_world(tile)
        sub_col = 1 if x_m >= cx else 0
        sub_row = 1 if z_m >= cz else 0
        return tile, (sub_row, sub_col)

    def neighbor_tile(self, tile: Tuple[int, int], direction: CardinalDirection) -> Tuple[int, int]:
        """Return adjacent tile coordinates in `direction`."""
        dx, dz = direction.delta
        return (tile[0] + dx, tile[1] + dz)

    def get_or_create_tile(self, tile: Tuple[int, int], is_start: bool = False) -> TileNode:
        node = self.tiles.get(tile)
        if node is None:
            node = TileNode(gx=tile[0], gz=tile[1], is_start=is_start)
            self.tiles[tile] = node
        elif is_start:
            node.is_start = True
        return node

    def get_edge(self, tile: Tuple[int, int], direction: CardinalDirection) -> EdgeRecord:
        nb = self.neighbor_tile(tile, direction)
        key = make_edge_key(tile, nb)
        rec = self.edges.get(key)
        if rec is None:
            rec = EdgeRecord()
            self.edges[key] = rec
        return rec

    def mark_visited(
        self,
        tile: Tuple[int, int],
        terrain: TerrainType = TerrainType.NORMAL,
        confirmed: bool = True,
    ) -> TileNode:
        """Record that the robot physically reached `tile` and update terrain metadata."""
        self._step_counter += 1
        node = self.get_or_create_tile(tile)
        if not node.visited:
            node.visited = True
            node.first_visited_step = self._step_counter
        node.visit_count += 1
        node.last_visited_step = self._step_counter
        if terrain != TerrainType.UNKNOWN:
            self.update_tile_terrain(tile, terrain, confirmed=confirmed)
        if not self.history or self.history[-1] != tile:
            self.history.append(tile)
        return node

    def update_tile_terrain(
        self,
        tile: Tuple[int, int],
        terrain: TerrainType,
        confirmed: bool = True,
    ) -> TileNode:
        """Update persistent terrain attributes with voting & contradictory normal correction."""
        node = self.get_or_create_tile(tile)
        if terrain == TerrainType.TRAP:
            node.terrain = TerrainType.TRAP
            node.is_trap = True
            self.confirmed_traps.add(tile)
        elif terrain == TerrainType.CHECKPOINT:
            if node.is_start or node.is_trap:
                return node
            if not confirmed:
                node.checkpoint_candidate_hits += 1
                if node.checkpoint_candidate_hits < 2:
                    return node
                node.checkpoint_votes = max(node.checkpoint_votes + 1, 2)
            else:
                node.checkpoint_votes += 1
                node.checkpoint_candidate_hits = max(node.checkpoint_candidate_hits, node.checkpoint_votes)
            node.terrain = TerrainType.CHECKPOINT
            node.is_checkpoint = True
            self.checkpoints.add(tile)
        elif terrain == TerrainType.SWAMP:
            if not node.is_trap:
                node.terrain = TerrainType.SWAMP
            node.is_swamp = True
            self.swamps.add(tile)
        elif terrain in (
            TerrainType.PASSAGE_BLUE,
            TerrainType.PASSAGE_YELLOW,
            TerrainType.PASSAGE_GREEN,
            TerrainType.PASSAGE_PURPLE,
            TerrainType.PASSAGE_ORANGE,
            TerrainType.PASSAGE_RED,
        ):
            sym = TERRAIN_TO_MAP_SYMBOL[terrain]
            if not (node.is_trap or node.is_checkpoint or node.is_swamp):
                node.terrain = terrain
            node.room_connection = sym
            self.room_connections[tile] = sym
        elif terrain == TerrainType.NORMAL:
            node.normal_votes += 1
            # Correct previously weak 1-hit false checkpoint when contradictory NORMAL frames dominate;
            # once >=2 genuine CHECKPOINT hits accumulate on the tile, preserve it across subsequent grey reads.
            if (
                node.is_checkpoint
                and (not node.is_start)
                and node.checkpoint_votes < 2
                and node.checkpoint_candidate_hits < 2
                and node.normal_votes >= 4
            ):
                node.is_checkpoint = False
                node.checkpoint_votes = 0
                node.checkpoint_candidate_hits = 0
                self.checkpoints.discard(tile)
                node.terrain = TerrainType.NORMAL
                self._log_map_event(
                    f"Tile {tile} false checkpoint corrected -> normal (normal_votes={node.normal_votes})"
                )
            elif not (
                node.is_trap
                or node.is_checkpoint
                or node.is_swamp
                or node.room_connection is not None
            ):
                node.terrain = TerrainType.NORMAL
        return node

    def mark_trap(self, tile: Tuple[int, int], from_tile: Optional[Tuple[int, int]] = None) -> None:
        """Mark `tile` as a confirmed impassable trap hazard."""
        self.update_tile_terrain(tile, TerrainType.TRAP)
        if from_tile is not None:
            key = make_edge_key(from_tile, tile)
            rec = self.edges.setdefault(key, EdgeRecord())
            # Keep edge blocked as obstacle so path planner never enters trap
            rec.state = EdgeState.OBSTACLE
            rec.obstacle_votes += 2

    def mark_subtile_obstacle(self, x_m: float, z_m: float) -> None:
        """Mark the 0.060 m sub-quadrant corresponding to `(x_m, z_m)` as blocked."""
        tile, (sr, sc) = self.world_to_subtile_index(x_m, z_m)
        node = self.get_or_create_tile(tile)
        node.subtile_blocked[sr][sc] = True

    def record_lidar_scan(
        self,
        robot_x_m: float,
        robot_z_m: float,
        yaw_rad: float,
        scan: Any,
    ) -> None:
        """Fuse settled LiDAR rays into 4x4 sub-grid free/wall evidence and remote trap/boundary walls."""
        if scan is None or not getattr(scan, "ranges", None):
            return
        max_r = float(getattr(scan, "max_range_m", 1.0))
        min_r = max(0.022, float(getattr(scan, "min_range_m", 0.01)))
        cell_step = self.tile_size_m / 4.0  # 0.030 m MapAnswer lattice

        for idx, dist in enumerate(scan.ranges):
            if not math.isfinite(dist) or dist < min_r or dist > 0.44:
                continue
            rel = scan.ray_angle_rad(idx)
            wyaw = wrap_angle_rad(yaw_rad + rel)
            ux = -math.sin(wyaw)
            uz = -math.cos(wyaw)

            # 1. Free-space ray carving along [0.030 .. min(dist - 0.028, 0.30)]
            clear_end = min(dist - 0.028, 0.30)
            s = cell_step
            while s <= clear_end:
                px = robot_x_m + ux * s
                pz = robot_z_m + uz * s
                ftile, (q_r, q_c) = self.world_to_subtile_index(px, pz)
                fcx, fcz = self.tile_to_world(ftile)
                flx = (px - fcx) / cell_step + 2.0
                flz = (pz - fcz) / cell_step + 2.0
                fsc = max(0, min(4, int(round(flx))))
                fsr = max(0, min(4, int(round(flz))))
                # Count subgrid free hits on lattice lines only when sample passes close to center of that cell
                if abs(flx - fsc) <= 0.30 and abs(flz - fsr) <= 0.30:
                    self.subgrid_free_hits[(ftile[0], ftile[1], fsr, fsc)] = (
                        self.subgrid_free_hits.get((ftile[0], ftile[1], fsr, fsc), 0) + 1
                    )
                fnode = self.tiles.get(ftile)
                if fnode is not None and fnode.visited and fnode.subtile_blocked[q_r][q_c]:
                    fk = (ftile[0], ftile[1], q_r, q_c)
                    self._subtile_free_hits[fk] = self._subtile_free_hits.get(fk, 0) + 1
                    if self._subtile_free_hits[fk] >= 3:
                        fnode.subtile_blocked[q_r][q_c] = False
                s += cell_step

            # 2. Endpoint wall hit projection (ignore near-max-range non-hits)
            if dist > min(max_r - 0.03, 0.42):
                continue
            hx = robot_x_m + ux * dist
            hz = robot_z_m + uz * dist
            htile = self.world_to_tile(hx, hz)
            hcx, hcz = self.tile_to_world(htile)
            lx = (hx - hcx) / cell_step + 2.0
            lz = (hz - hcz) / cell_step + 2.0
            sc_h = max(0, min(4, int(round(lx))))
            sr_h = max(0, min(4, int(round(lz))))

            # Record on MapAnswer sub-wall lattice (0, 2, 4 lines) for close/mid hits
            if (
                dist <= 0.34
                and (sr_h in (0, 2, 4) or sc_h in (0, 2, 4))
                and abs(lx - sc_h) <= 0.36
                and abs(lz - sr_h) <= 0.36
            ):
                sk = (htile[0], htile[1], sr_h, sc_h)
                self.subgrid_wall_hits[sk] = self.subgrid_wall_hits.get(sk, 0) + 1

            # Project onto unvisited/trap outer boundary walls (only if NOT traversed/OPEN)
            wall_dir: Optional[CardinalDirection] = None
            if sr_h == 0 and abs(lz - 0.0) <= 0.40 and abs(hx - hcx) <= 0.038:
                wall_dir = CardinalDirection.NORTH
            elif sr_h == 4 and abs(lz - 4.0) <= 0.40 and abs(hx - hcx) <= 0.038:
                wall_dir = CardinalDirection.SOUTH
            elif sc_h == 0 and abs(lx - 0.0) <= 0.40 and abs(hz - hcz) <= 0.038:
                wall_dir = CardinalDirection.WEST
            elif sc_h == 4 and abs(lx - 4.0) <= 0.40 and abs(hz - hcz) <= 0.038:
                wall_dir = CardinalDirection.EAST

            if wall_dir is not None:
                nb = self.neighbor_tile(htile, wall_dir)
                if htile in self.tiles or nb in self.tiles:
                    ek = make_edge_key(htile, nb)
                    rec = self.edges.get(ek)
                    if rec is None or (rec.state == EdgeState.UNKNOWN and not rec.traversed):
                        rk = (ek, int(wall_dir))
                        self._remote_wall_hits[rk] = self._remote_wall_hits.get(rk, 0) + 1
                        if self._remote_wall_hits[rk] >= 4:
                            self.record_edge_observation(
                                htile,
                                wall_dir,
                                DirectionReading(dist, "wall", True, False, 0.85),
                                force_confirm=True,
                            )

    def record_edge_observation(
        self,
        tile: Tuple[int, int],
        direction: CardinalDirection,
        reading: DirectionReading,
        force_confirm: bool = False,
    ) -> EdgeRecord:
        """Fuse a range observation into the canonical reciprocal EdgeRecord between `tile` and neighbor."""
        nb = self.neighbor_tile(tile, direction)
        self.get_or_create_tile(nb)
        key = make_edge_key(tile, nb)
        rec = self.edges.setdefault(key, EdgeRecord())
        self._obs_counter += 1
        rec.last_observed_step = self._obs_counter
        prev_state = rec.state
        prev_conf = rec.confidence

        if reading.status == "wall":
            # Critical safeguard: a previously physically traversed edge must NEVER become WALL on noisy range checks
            if rec.traversed:
                rec.record_event("wall_reading_ignored_on_traversed")
                self._log_map_event(
                    f"Edge {key} previously traversed (count={rec.traversal_count}); ignored spurious wall reading."
                )
                rec.recompute_confidence()
                return rec
            if rec.state == EdgeState.OBSTACLE:
                rec.recompute_confidence()
                return rec
            rec.wall_votes += 2 if force_confirm else 1
            # Require stronger wall majority if the edge was already strongly voted OPEN
            required_votes = WALL_CONFIRM_OBSERVATIONS
            if rec.state == EdgeState.OPEN and rec.open_votes >= WALL_CONFIRM_OBSERVATIONS:
                required_votes = max(WALL_CONFIRM_OBSERVATIONS + 2, rec.open_votes + 2)
            if rec.wall_votes >= required_votes or rec.open_votes == 0:
                rec.state = EdgeState.WALL
        elif reading.status == "open":
            # Never overwrite an edge that physically blocked/failed traversal with passive range votes
            if rec.state == EdgeState.OBSTACLE or rec.fail_count > 0:
                rec.recompute_confidence()
                return rec
            rec.open_votes += 2 if force_confirm else 1
            if rec.state == EdgeState.WALL and rec.confirmed_wall and rec.open_votes <= rec.wall_votes:
                rec.recompute_confidence()
                return rec
            if rec.open_votes >= rec.wall_votes:
                rec.state = EdgeState.OPEN
        # "uncertain" or "unknown" leaves existing confirmed state intact (does not assume free!)
        new_conf = rec.recompute_confidence()
        if rec.state != prev_state or abs(new_conf - prev_conf) >= 0.25:
            msg = f"{prev_state.value}->{rec.state.value} (conf={prev_conf:.2f}->{new_conf:.2f})"
            rec.record_event(msg)
            if rec.state != prev_state:
                self._log_map_event(f"Edge {key} observation: {msg}")
        return rec

    def _log_map_event(self, msg: str) -> None:
        self.edge_events.append(msg)
        if len(self.edge_events) > 100:
            self.edge_events.pop(0)

    def consume_edge_events(self) -> List[str]:
        """Return and clear pending edge confidence and traversed-edge diagnostic messages."""
        events = list(self.edge_events)
        self.edge_events.clear()
        return events

    def get_edge_between(self, tile_a: Tuple[int, int], tile_b: Tuple[int, int]) -> Optional[EdgeRecord]:
        """Fetch canonical reciprocal EdgeRecord between two tiles, if present."""
        return self.edges.get(make_edge_key(tile_a, tile_b))

    def was_edge_traversed(self, tile_a: Tuple[int, int], tile_b: Tuple[int, int]) -> bool:
        """Return True when the robot has previously physically crossed `tile_a <-> tile_b`."""
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.get(key)
        return bool(key in self.traversed_edges or (rec is not None and rec.traversed))

    def mark_edge_blocked(
        self,
        tile_a: Tuple[int, int],
        tile_b: Tuple[int, int],
        permanent_wall: bool = False,
    ) -> EdgeRecord:
        """Mark traversal edge between `tile_a` and `tile_b` as blocked, protecting traversed history."""
        self.get_or_create_tile(tile_a)
        self.get_or_create_tile(tile_b)
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.setdefault(key, EdgeRecord())
        prev_state = rec.state
        rec.fail_count += 1

        if rec.traversed or key in self.traversed_edges:
            # Never seal a verified traversed edge into a permanent WALL; mark temporary obstacle & record event
            rec.state = EdgeState.OBSTACLE
            rec.obstacle_votes += 1
            rec.temporarily_blocked = True
            self.invalidated_traversed_edges.add(key)
            rec.record_event(f"traversed_blocked(fails={rec.fail_count})")
            self._log_map_event(
                f"Previously traversed edge {key} temporarily invalidated ({prev_state.value}->obstacle, fails={rec.fail_count})."
            )
        elif permanent_wall:
            rec.state = EdgeState.WALL
            rec.wall_votes = max(rec.wall_votes, WALL_CONFIRM_OBSERVATIONS)
            rec.temporarily_blocked = False
            rec.record_event(f"blocked_wall(fails={rec.fail_count})")
            self._log_map_event(f"Edge {key} blocked as confirmed WALL ({prev_state.value}->wall).")
        else:
            rec.state = EdgeState.OBSTACLE
            rec.obstacle_votes += 1
            rec.temporarily_blocked = True
            rec.record_event(f"blocked_obstacle(fails={rec.fail_count})")
            self._log_map_event(f"Edge {key} blocked as OBSTACLE ({prev_state.value}->obstacle, fails={rec.fail_count}).")
        rec.recompute_confidence()
        return rec

    def mark_traversal_success(self, tile_a: Tuple[int, int], tile_b: Tuple[int, int]) -> EdgeRecord:
        """Confirm `tile_a <-> tile_b` edge is genuinely traversable after actual robot arrival."""
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.setdefault(key, EdgeRecord())
        rec.open_votes = max(rec.open_votes + 1, WALL_CONFIRM_OBSERVATIONS)
        rec.state = EdgeState.OPEN
        rec.fail_count = 0
        rec.traversed = True
        rec.traversal_count += 1
        rec.temporarily_blocked = False
        self.traversed_edges.add(key)
        self.invalidated_traversed_edges.discard(key)
        if not self.traversed_history or self.traversed_history[-1] != key:
            self.traversed_history.append(key)
        rec.record_event(f"traversed_ok(count={rec.traversal_count})")
        rec.recompute_confidence()
        return rec

    def mark_edge_reopened_for_revalidation(
        self,
        tile_a: Tuple[int, int],
        tile_b: Tuple[int, int],
        reason: str = "reconciled",
    ) -> Optional[EdgeRecord]:
        """Reopen a previously traversed or uncertain non-trap edge for revalidation."""
        key = make_edge_key(tile_a, tile_b)
        rec = self.edges.get(key)
        if rec is None:
            return None
        node_a = self.tiles.get(key[0])
        node_b = self.tiles.get(key[1])
        if (node_a is not None and node_a.is_trap) or (node_b is not None and node_b.is_trap):
            return None
        if rec.state == EdgeState.WALL and not rec.traversed and rec.wall_votes >= WALL_CONFIRM_OBSERVATIONS:
            return None
        prev = rec.state
        rec.state = EdgeState.OPEN
        rec.temporarily_blocked = False
        rec.fail_count = 0
        rec.open_votes = max(rec.open_votes, WALL_CONFIRM_OBSERVATIONS)
        rec.record_event(f"reopened:{reason}({prev.value}->open)")
        rec.recompute_confidence()
        self.invalidated_traversed_edges.discard(key)
        self._log_map_event(f"Reopened edge {key} ({prev.value}->open, reason={reason}).")
        return rec

    def reconcile_traversed_edges(
        self,
        excluded_edges: Optional[Set[EdgeKey]] = None,
    ) -> List[EdgeKey]:
        """Restore any non-trap previously traversed edges that became temporarily blocked/unknown."""
        blocked_set = excluded_edges or set()
        reopened: List[EdgeKey] = []
        for key in sorted(self.traversed_edges):
            if key in blocked_set:
                continue
            rec = self.edges.get(key)
            if rec is None or rec.state == EdgeState.OPEN:
                continue
            node_a = self.tiles.get(key[0])
            node_b = self.tiles.get(key[1])
            if (node_a is not None and node_a.is_trap) or (node_b is not None and node_b.is_trap):
                continue
            if self.mark_edge_reopened_for_revalidation(key[0], key[1], reason="traversed_history") is not None:
                reopened.append(key)
        return reopened

    def verify_edge_consistency(self) -> bool:
        """Verify canonical reciprocal edge keys between all neighboring tile pairs."""
        for key, rec in self.edges.items():
            a, b = key
            canon = make_edge_key(a, b)
            if key != canon:
                return False
            d = direction_from_delta(b[0] - a[0], b[1] - a[1])
            if d is None:
                return False
            if self.get_edge(a, d) is not rec or self.get_edge(b, d.opposite) is not rec:
                return False
        return True

    def is_edge_traversable(self, tile: Tuple[int, int], direction: CardinalDirection) -> bool:
        """Return True ONLY when boundary is confirmed OPEN and neighbor is not a trap."""
        nb = self.neighbor_tile(tile, direction)
        rec = self.edges.get(make_edge_key(tile, nb))
        if rec is None or rec.state != EdgeState.OPEN:
            return False
        nb_node = self.tiles.get(nb)
        if nb_node is not None and nb_node.is_trap:
            return False
        return True

    def get_frontiers(self) -> List[Tuple[int, int]]:
        """Return deterministically sorted list of reachable, unvisited non-trap frontier tiles."""
        frontiers: Set[Tuple[int, int]] = set()
        for coord, node in self.tiles.items():
            if not node.visited or node.is_trap:
                continue
            for d in CardinalDirection:
                if self.is_edge_traversable(coord, d):
                    nb = self.neighbor_tile(coord, d)
                    nb_node = self.tiles.get(nb)
                    if nb_node is not None and not nb_node.visited and not nb_node.is_trap:
                        frontiers.add(nb)
        return sorted(frontiers)

    def visited_count(self) -> int:
        return sum(1 for t in self.tiles.values() if t.visited)

    def confirmed_wall_count(self) -> int:
        return sum(1 for e in self.edges.values() if e.state == EdgeState.WALL)

    def render_ascii(
        self,
        robot_tile: Tuple[int, int] = (0, 0),
        robot_dir: Optional[CardinalDirection] = None,
    ) -> str:
        """Render an ASCII map built exclusively from observed tiles and walls."""
        relevant = [
            coord
            for coord, node in self.tiles.items()
            if node.visited or node.is_trap or coord in self.get_frontiers()
        ]
        if not relevant:
            relevant = [(0, 0)]
        min_x = min(c[0] for c in relevant)
        max_x = max(c[0] for c in relevant)
        min_z = min(c[1] for c in relevant)
        max_z = max(c[1] for c in relevant)

        frontiers = set(self.get_frontiers())
        robot_glyph = "^"
        if robot_dir == CardinalDirection.WEST:
            robot_glyph = "<"
        elif robot_dir == CardinalDirection.SOUTH:
            robot_glyph = "v"
        elif robot_dir == CardinalDirection.EAST:
            robot_glyph = ">"

        lines: List[str] = []
        for gz in range(min_z, max_z + 1):
            # Top boundary row for this tile row
            top_chars: List[str] = []
            for gx in range(min_x, max_x + 1):
                top_chars.append("+")
                rec = self.edges.get(make_edge_key((gx, gz), (gx, gz - 1)))
                if rec is not None and rec.state == EdgeState.WALL:
                    top_chars.append("---")
                elif rec is not None and rec.state == EdgeState.OBSTACLE:
                    top_chars.append("-x-")
                elif rec is not None and rec.state == EdgeState.OPEN:
                    top_chars.append("   ")
                else:
                    top_chars.append(" ? ")
            top_chars.append("+")
            lines.append("".join(top_chars))

            # Center tile row
            mid_chars: List[str] = []
            for gx in range(min_x, max_x + 1):
                rec_w = self.edges.get(make_edge_key((gx, gz), (gx - 1, gz)))
                if rec_w is not None and rec_w.state == EdgeState.WALL:
                    mid_chars.append("|")
                elif rec_w is not None and rec_w.state == EdgeState.OBSTACLE:
                    mid_chars.append("x")
                elif rec_w is not None and rec_w.state == EdgeState.OPEN:
                    mid_chars.append(" ")
                else:
                    mid_chars.append(":")

                coord = (gx, gz)
                node = self.tiles.get(coord)
                cell = " "
                if coord == robot_tile:
                    cell = robot_glyph
                elif node is not None:
                    if node.is_trap:
                        cell = "T"
                    elif node.is_start:
                        cell = "S"
                    elif node.is_checkpoint:
                        cell = "C"
                    elif node.is_swamp:
                        cell = "~"
                    elif node.room_connection:
                        cell = node.room_connection
                    elif coord in frontiers:
                        cell = "?"
                    elif node.visited:
                        cell = "."
                mid_chars.append(f" {cell} ")

            rec_e = self.edges.get(make_edge_key((max_x, gz), (max_x + 1, gz)))
            if rec_e is not None and rec_e.state == EdgeState.WALL:
                mid_chars.append("|")
            elif rec_e is not None and rec_e.state == EdgeState.OBSTACLE:
                mid_chars.append("x")
            elif rec_e is not None and rec_e.state == EdgeState.OPEN:
                mid_chars.append(" ")
            else:
                mid_chars.append(":")
            lines.append("".join(mid_chars))

        # Bottom perimeter boundary
        bot_chars: List[str] = []
        for gx in range(min_x, max_x + 1):
            bot_chars.append("+")
            rec_s = self.edges.get(make_edge_key((gx, max_z), (gx, max_z + 1)))
            if rec_s is not None and rec_s.state == EdgeState.WALL:
                bot_chars.append("---")
            elif rec_s is not None and rec_s.state == EdgeState.OBSTACLE:
                bot_chars.append("-x-")
            elif rec_s is not None and rec_s.state == EdgeState.OPEN:
                bot_chars.append("   ")
            else:
                bot_chars.append(" ? ")
        bot_chars.append("+")
        lines.append("".join(bot_chars))
        return "\n".join(lines)

    def to_official_answer_matrix(
        self,
        target_entries: Optional[List[object]] = None,
    ) -> List[List[str]]:
        """Export discovered map + targets into Erebus MapAnswer 4x4-per-tile submission matrix.

        Verified against `MapAnswer.py` & `MapScorer.py`:
        - Dimensions: `(z_tiles * 4 + 1) rows x (x_tiles * 4 + 1) cols`
        - Tokens: `'0'` normal/unknown, `'1'` wall, `'2'` trap, `'3'` swamp, `'4'` checkpoint,
          `'5'` start tile, `'x'` interior obstacle, `'b'/'y'/'g'/'p'/'o'/'r'` room passages,
          and `'H'/'S'/'U'/'F'/'P'/'C'/'O'` placed on wall/boundary cells.
        """
        relevant = [
            coord
            for coord, node in self.tiles.items()
            if (
                node.visited
                or node.is_trap
                or node.is_start
                or node.is_checkpoint
                or node.is_swamp
                or node.room_connection is not None
            )
        ]
        if not relevant:
            relevant = [(0, 0)]

        min_x = min(c[0] for c in relevant)
        max_x = max(c[0] for c in relevant)
        min_z = min(c[1] for c in relevant)
        max_z = max(c[1] for c in relevant)

        rows = (max_z - min_z + 1) * 4 + 1
        cols = (max_x - min_x + 1) * 4 + 1
        matrix: List[List[str]] = [["0"] * cols for _ in range(rows)]

        for gx, gz in relevant:
            node = self.tiles.get((gx, gz))
            if node is None:
                continue
            x0 = (gx - min_x) * 4
            z0 = (gz - min_z) * 4

            cell_val = TERRAIN_TO_MAP_SYMBOL.get(node.terrain, "0")
            if node.room_connection:
                cell_val = str(node.room_connection)
            if node.is_checkpoint:
                cell_val = "4"
            if node.is_swamp:
                cell_val = "3"
            if node.is_trap:
                cell_val = "2"
            if node.is_start or (gx == 0 and gz == 0):
                cell_val = "5"

            for dr in (1, 3):
                for dc in (1, 3):
                    matrix[z0 + dr][x0 + dc] = cell_val

            for sr in (0, 1):
                for sc in (0, 1):
                    if node.subtile_blocked[sr][sc] and cell_val != "5":
                        matrix[z0 + 1 + 2 * sr][x0 + 1 + 2 * sc] = "x"

            # Confirmed walls along tile perimeter edges
            n_rec = self.edges.get(make_edge_key((gx, gz), (gx, gz - 1)))
            if n_rec is not None and n_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0][x0 + k] = "1"
            s_rec = self.edges.get(make_edge_key((gx, gz), (gx, gz + 1)))
            if s_rec is not None and s_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0 + 4][x0 + k] = "1"
            w_rec = self.edges.get(make_edge_key((gx, gz), (gx - 1, gz)))
            if w_rec is not None and w_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0 + k][x0] = "1"
            e_rec = self.edges.get(make_edge_key((gx, gz), (gx + 1, gz)))
            if e_rec is not None and e_rec.state == EdgeState.WALL:
                for k in range(5):
                    matrix[z0 + k][x0 + 4] = "1"

            # Confirmed interior LiDAR half-tile / curved wall subgrid segments (sub-wall lattice 0,2,4)
            ew_trav = (
                (w_rec is not None and w_rec.state == EdgeState.OPEN and w_rec.traversed)
                and (e_rec is not None and e_rec.state == EdgeState.OPEN and e_rec.traversed)
            )
            ns_trav = (
                (n_rec is not None and n_rec.state == EdgeState.OPEN and n_rec.traversed)
                and (s_rec is not None and s_rec.state == EdgeState.OPEN and s_rec.traversed)
            )
            for sr_h in range(5):
                for sc_h in range(5):
                    if not (sr_h in (0, 2, 4) or sc_h in (0, 2, 4)):
                        continue
                    if (sr_h in (0, 4) and sc_h in (0, 4)) or (sr_h == 2 and sc_h == 2 and (ew_trav or ns_trav)):
                        continue
                    if sr_h == 0 and sc_h in (1, 2, 3) and n_rec is not None and n_rec.state == EdgeState.OPEN:
                        continue
                    if sr_h == 4 and sc_h in (1, 2, 3) and s_rec is not None and s_rec.state == EdgeState.OPEN:
                        continue
                    if sc_h == 0 and sr_h in (1, 2, 3) and w_rec is not None and w_rec.state == EdgeState.OPEN:
                        continue
                    if sc_h == 4 and sr_h in (1, 2, 3) and e_rec is not None and e_rec.state == EdgeState.OPEN:
                        continue
                    wh = self.subgrid_wall_hits.get((gx, gz, sr_h, sc_h), 0)
                    fh = self.subgrid_free_hits.get((gx, gz, sr_h, sc_h), 0)
                    if wh >= 3 and (wh > (fh * 2 + 1) or (wh >= 6 and wh > fh + 1)) and matrix[z0 + sr_h][x0 + sc_h] == "0":
                        matrix[z0 + sr_h][x0 + sc_h] = "1"

        if target_entries:
            valid_codes = {"H", "S", "U", "F", "P", "C", "O"}
            x_left = self.origin_x + (min_x - 0.5) * self.tile_size_m
            z_top = self.origin_z + (min_z - 0.5) * self.tile_size_m

            for entry in target_entries:
                status_val = getattr(getattr(entry, "status", None), "value", str(getattr(entry, "status", "")))
                if status_val in ("NEWLY_DETECTED", "AMBIGUOUS_OR_REJECTED"):
                    continue
                if getattr(entry, "report_outcome", "not_transmitted") == "observed_penalty":
                    continue
                if hasattr(entry, "recognition_confidence"):
                    cat_val = str(getattr(entry, "category", ""))
                    rec_conf = float(getattr(entry, "recognition_confidence", 0.0))
                    obs_cnt = int(getattr(entry, "observation_count", 0))
                    loc_conf = float(getattr(entry, "localization_confidence", 1.0))
                    dry_ok = bool(getattr(entry, "dry_run_completed", False))
                    tx_cnt = int(getattr(entry, "transmitted_count", 0))
                    aborted_flag = bool(getattr(entry, "approach_aborted", False) or getattr(entry, "rescue_state_outcome", "") == "aborted")
                    # Preserve genuinely well-observed targets on the official map even when obstacle prevented 9cm approach
                    if aborted_flag and (obs_cnt < 4 or loc_conf < 0.70):
                        continue
                    if cat_val == "cognitive_target" and rec_conf < (COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE - (0.04 if aborted_flag else 0.0)):
                        continue
                    if not dry_ok and tx_cnt == 0 and obs_cnt < 3 and rec_conf < 0.60:
                        continue
                code = str(getattr(entry, "report_code", "")).upper().strip()
                if code not in valid_codes:
                    continue
                wx = float(getattr(entry, "world_x_m", 0.0))
                wz = float(getattr(entry, "world_z_m", 0.0))
                max_w_m = (max_x - min_x + 1) * self.tile_size_m
                max_h_m = (max_z - min_z + 1) * self.tile_size_m
                tx = wx - x_left
                tz = wz - z_top
                if tx < -0.05 or tz < -0.05 or tx > (max_w_m + 0.05) or tz > (max_h_m + 0.05):
                    continue
                tx = max(0.0, min(max_w_m, tx))
                tz = max(0.0, min(max_h_m, tz))

                nx, nz = getattr(entry, "inferred_surface_normal_xz", (0.0, 1.0))
                if abs(nx) >= 0.52 and abs(nz) >= 0.52:
                    # Curved / 45-degree wall matching MapAnswer.py:522-546
                    tile_x_idx = max(0, min((cols - 1) // 4 - 1, int(tx / self.tile_size_m)))
                    x_center = tile_x_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    col_idx = tile_x_idx * 4 + 2
                    if tx < x_center - 0.01:
                        col_idx -= 1
                    elif tx > x_center + 0.01:
                        col_idx += 1
                    tile_z_idx = max(0, min((rows - 1) // 4 - 1, int(tz / self.tile_size_m)))
                    z_center = tile_z_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    row_idx = tile_z_idx * 4 + 2
                    if (tz - z_center) < -0.03:
                        row_idx -= 2
                    elif (tz - z_center) > 0.03:
                        row_idx += 2
                    col_idx = max(0, min(cols - 1, col_idx))
                    row_idx = max(0, min(rows - 1, row_idx))
                elif abs(nx) > abs(nz):
                    # Vertical wall facing East/West
                    col_idx = max(0, min(cols - 1, int(round(tx / self.tile_size_m)) * 4))
                    tile_z_idx = max(0, min((rows - 1) // 4 - 1, int(tz / self.tile_size_m)))
                    z_center = tile_z_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    row_idx = tile_z_idx * 4 + 2
                    if (tz - z_center) < -0.02:
                        row_idx -= 1
                    elif (tz - z_center) > 0.02:
                        row_idx += 1
                    row_idx = max(0, min(rows - 1, row_idx))
                else:
                    # Horizontal wall facing North/South
                    row_idx = max(0, min(rows - 1, int(round(tz / self.tile_size_m)) * 4))
                    tile_x_idx = max(0, min((cols - 1) // 4 - 1, int(tx / self.tile_size_m)))
                    x_center = tile_x_idx * self.tile_size_m + 0.5 * self.tile_size_m
                    col_idx = tile_x_idx * 4 + 2
                    if (tx - x_center) < -0.02:
                        col_idx -= 1
                    elif (tx - x_center) > 0.02:
                        col_idx += 1
                    col_idx = max(0, min(cols - 1, col_idx))

                # Snap target token onto adjacent confirmed wall cell ('1') when localization drifted 1 subcell into floor ('0')
                if matrix[row_idx][col_idx] == "0":
                    best_wall_rc: Optional[Tuple[int, int]] = None
                    best_wall_score = 1e9
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = row_idx + dr, col_idx + dc
                            if 0 <= nr < rows and 0 <= nc < cols and matrix[nr][nc] == "1":
                                step_dist = abs(dr) + abs(dc)
                                # Prefer moving opposite to surface normal (toward backing wall)
                                align = dc * (-nx) + dr * (-nz)
                                sc_w = step_dist - 0.35 * align
                                if sc_w < best_wall_score:
                                    best_wall_score = sc_w
                                    best_wall_rc = (nr, nc)
                    if best_wall_rc is not None:
                        row_idx, col_idx = best_wall_rc

                cur = matrix[row_idx][col_idx]
                if cur in ("0", "1"):
                    matrix[row_idx][col_idx] = code
                elif code not in cur and len(cur) < 2 and all(ch in valid_codes for ch in cur):
                    matrix[row_idx][col_idx] = cur + code

        return matrix

    @staticmethod
    def format_official_matrix_preview(matrix: List[List[str]]) -> str:
        """Render the official 4x4-per-tile MapAnswer matrix as aligned readable rows."""
        return "\n".join("".join(str(cell).rjust(1) for cell in row) for row in matrix)
