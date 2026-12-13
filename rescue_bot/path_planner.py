"""Shortest safe path planning and frontier selection over the discovered MazeMap."""

from dataclasses import dataclass
import heapq
from typing import Dict, Iterable, List, Optional, Set, Tuple

from rescue_bot.config import SWAMP_GAME_TIME_PENALTY_S, WALL_CONFIRM_OBSERVATIONS
from rescue_bot.maze_map import CardinalDirection, EdgeRecord, EdgeState, MazeMap, make_edge_key


@dataclass(frozen=True)
class PlannedRoute:
    """Turn-and-terrain-aware safe route through confirmed traversable maze edges."""

    found: bool
    tiles: List[Tuple[int, int]]
    directions: List[CardinalDirection]
    total_cost: float
    estimated_time_s: float
    reason: str
    estimated_game_time_s: float = 0.0


class PathPlanner:
    """Deterministic Dijkstra path planner operating strictly on known safe traversable edges."""

    def __init__(
        self,
        step_cost: float = 1.0,
        turn_90_cost: float = 0.35,
        swamp_penalty: float = 6.0,
    ) -> None:
        self.step_cost = step_cost
        self.turn_90_cost = turn_90_cost
        self.swamp_penalty = swamp_penalty

    @staticmethod
    def _turn_steps(d1: CardinalDirection, d2: CardinalDirection) -> int:
        diff = abs(int(d1) - int(d2)) % 4
        return min(diff, 4 - diff)

    def plan_path(
        self,
        maze: MazeMap,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        start_dir: Optional[CardinalDirection] = None,
        allow_goal_unvisited: bool = False,
        require_visited_intermediates: bool = True,
    ) -> PlannedRoute:
        """Compute minimum-cost safe route from `start` to `goal` over OPEN, non-trap edges."""
        return self._run_dijkstra(
            maze=maze,
            start=start,
            goal=goal,
            start_dir=start_dir,
            allow_goal_unvisited=allow_goal_unvisited,
            require_visited_intermediates=require_visited_intermediates,
            allow_traversed_blocked=False,
            allow_uncertain_between_visited=False,
        )

    def plan_fallback_return(
        self,
        maze: MazeMap,
        start: Tuple[int, int],
        goal: Tuple[int, int] = (0, 0),
        start_dir: Optional[CardinalDirection] = None,
        allow_traversed_blocked: bool = True,
        allow_uncertain_between_visited: bool = True,
    ) -> PlannedRoute:
        """Bounded fallback planner for return-to-start using traversed/uncertain non-wall non-trap edges."""
        return self._run_dijkstra(
            maze=maze,
            start=start,
            goal=goal,
            start_dir=start_dir,
            allow_goal_unvisited=False,
            require_visited_intermediates=True,
            allow_traversed_blocked=allow_traversed_blocked,
            allow_uncertain_between_visited=allow_uncertain_between_visited,
        )

    def _edge_fallback_penalty(
        self,
        maze: MazeMap,
        cur_tile: Tuple[int, int],
        direction: CardinalDirection,
        allow_traversed_blocked: bool,
        allow_uncertain_between_visited: bool,
    ) -> Optional[float]:
        """Return extra traversal penalty if edge is usable in current planning mode, else None."""
        if maze.is_edge_traversable(cur_tile, direction):
            return 0.0
        nb = maze.neighbor_tile(cur_tile, direction)
        nb_node = maze.tiles.get(nb)
        if nb_node is None or nb_node.is_trap or not nb_node.visited:
            return None
        key = make_edge_key(cur_tile, nb)
        rec: Optional[EdgeRecord] = maze.edges.get(key)
        if rec is None:
            return 12.0 if allow_uncertain_between_visited else None
        if rec.state == EdgeState.WALL:
            # Never cross a confirmed wall; allow only if edge was physically traversed AND wall was unconfirmed noise
            if allow_traversed_blocked and rec.traversed:
                return 8.0
            return None
        if rec.state == EdgeState.OBSTACLE:
            if allow_traversed_blocked and rec.traversed:
                return 8.0 + min(4.0, rec.fail_count * 1.5)
            return None
        if rec.state == EdgeState.UNKNOWN:
            if allow_uncertain_between_visited and rec.wall_votes < WALL_CONFIRM_OBSERVATIONS:
                return 12.0
            return None
        return None

    def _run_dijkstra(
        self,
        maze: MazeMap,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        start_dir: Optional[CardinalDirection],
        allow_goal_unvisited: bool,
        require_visited_intermediates: bool,
        allow_traversed_blocked: bool,
        allow_uncertain_between_visited: bool,
    ) -> PlannedRoute:
        start_node = maze.tiles.get(start)
        goal_node = maze.tiles.get(goal)
        if start_node is None or goal_node is None:
            return PlannedRoute(False, [], [], 0.0, 0.0, "unknown_endpoint", 0.0)
        if start_node.is_trap or goal_node.is_trap:
            return PlannedRoute(False, [], [], 0.0, 0.0, "trap_endpoint", 0.0)
        if not allow_goal_unvisited and not goal_node.visited:
            return PlannedRoute(False, [], [], 0.0, 0.0, "goal_unvisited", 0.0)
        if start == goal:
            return PlannedRoute(True, [start], [], 0.0, 0.0, "already_at_goal", 0.0)

        init_dir = start_dir if start_dir is not None else CardinalDirection.NORTH
        start_state: Tuple[Tuple[int, int], CardinalDirection] = (start, init_dir)

        best_cost: Dict[Tuple[Tuple[int, int], CardinalDirection], float] = {start_state: 0.0}
        parent: Dict[Tuple[Tuple[int, int], CardinalDirection], Tuple[Tuple[int, int], CardinalDirection]] = {}

        # Priority queue key: (cost, steps, tie_rank, tile_coord, dir_int)
        pq: List[Tuple[float, int, int, Tuple[int, int], int]] = [(0.0, 0, 0, start, int(init_dir))]
        visited_states: Set[Tuple[Tuple[int, int], CardinalDirection]] = set()
        goal_state: Optional[Tuple[Tuple[int, int], CardinalDirection]] = None
        goal_steps = 0
        used_fallback_traversed = False
        used_fallback_uncertain = False

        while pq:
            cost, steps, _, cur_tile, cur_dir_int = heapq.heappop(pq)
            cur_dir = CardinalDirection(cur_dir_int)
            state = (cur_tile, cur_dir)
            if state in visited_states:
                continue
            visited_states.add(state)

            if cur_tile == goal:
                goal_state = state
                goal_steps = steps
                break

            for d in CardinalDirection:
                extra_pen = self._edge_fallback_penalty(
                    maze,
                    cur_tile,
                    d,
                    allow_traversed_blocked=allow_traversed_blocked,
                    allow_uncertain_between_visited=allow_uncertain_between_visited,
                )
                if extra_pen is None:
                    continue
                nb = maze.neighbor_tile(cur_tile, d)
                nb_node = maze.tiles.get(nb)
                if nb_node is None or nb_node.is_trap:
                    continue
                if nb != goal and require_visited_intermediates and not nb_node.visited:
                    continue

                turns = self._turn_steps(cur_dir, d) if (steps > 0 or start_dir is not None) else 0
                move_cost = self.step_cost + turns * self.turn_90_cost + extra_pen
                if nb_node.is_swamp:
                    move_cost += self.swamp_penalty

                next_cost = cost + move_cost
                next_state = (nb, d)
                if next_cost + 1e-9 < best_cost.get(next_state, 1e18):
                    best_cost[next_state] = next_cost
                    parent[next_state] = state
                    heapq.heappush(pq, (next_cost, steps + 1, int(d), nb, int(d)))

        if goal_state is None:
            return PlannedRoute(False, [], [], 0.0, 0.0, "unreachable", 0.0)

        # Reconstruct path
        tiles_rev: List[Tuple[int, int]] = []
        dirs_rev: List[CardinalDirection] = []
        cur: Optional[Tuple[Tuple[int, int], CardinalDirection]] = goal_state
        swamp_hops = 0
        total_turns = 0
        while cur is not None and cur != start_state:
            t_coord, d_used = cur
            tiles_rev.append(t_coord)
            dirs_rev.append(d_used)
            node = maze.tiles.get(t_coord)
            if node is not None and node.is_swamp:
                swamp_hops += 1
            prev = parent.get(cur)
            if prev is not None:
                rec = maze.edges.get(make_edge_key(prev[0], t_coord))
                if rec is not None and rec.state != EdgeState.OPEN:
                    if rec.traversed:
                        used_fallback_traversed = True
                    else:
                        used_fallback_uncertain = True
                elif rec is None:
                    used_fallback_uncertain = True
                if prev[1] != d_used:
                    total_turns += self._turn_steps(prev[1], d_used)
            cur = prev
        tiles_rev.append(start)

        tiles = list(reversed(tiles_rev))
        directions = list(reversed(dirs_rev))
        if start_dir is not None and directions and directions[0] != start_dir:
            total_turns += self._turn_steps(start_dir, directions[0])

        est_real_s = goal_steps * 1.35 + total_turns * 0.70 + swamp_hops * 1.5
        est_game_s = goal_steps * 1.35 + total_turns * 0.70 + swamp_hops * SWAMP_GAME_TIME_PENALTY_S
        reason = "ok"
        if used_fallback_traversed:
            reason = "fallback_traversed_reconcile"
        elif used_fallback_uncertain:
            reason = "fallback_uncertain_reval"
        return PlannedRoute(
            found=True,
            tiles=tiles,
            directions=directions,
            total_cost=best_cost[goal_state],
            estimated_time_s=est_real_s,
            reason=reason,
            estimated_game_time_s=est_game_s,
        )

    def find_best_frontier(
        self,
        maze: MazeMap,
        current: Tuple[int, int],
        current_dir: Optional[CardinalDirection] = None,
        frontiers: Optional[Iterable[Tuple[int, int]]] = None,
    ) -> PlannedRoute:
        """Select lowest-cost reachable unvisited frontier tile using safe shortest paths."""
        candidates = list(frontiers) if frontiers is not None else maze.get_frontiers()
        if not candidates:
            return PlannedRoute(False, [], [], 0.0, 0.0, "no_frontiers")

        best_route: Optional[PlannedRoute] = None
        for goal in sorted(candidates):
            route = self.plan_path(
                maze=maze,
                start=current,
                goal=goal,
                start_dir=current_dir,
                allow_goal_unvisited=True,
                require_visited_intermediates=True,
            )
            if not route.found:
                continue
            if best_route is None or (
                route.total_cost + 1e-9 < best_route.total_cost
                or (
                    abs(route.total_cost - best_route.total_cost) <= 1e-9
                    and len(route.tiles) < len(best_route.tiles)
                )
            ):
                best_route = route

        if best_route is None:
            return PlannedRoute(False, [], [], 0.0, 0.0, "no_reachable_frontiers")
        return best_route
