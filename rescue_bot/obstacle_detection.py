"""Unified obstacle and wall detection across custom LiDAR and default E-puck IR profiles."""

from dataclasses import dataclass
import math
from statistics import median
from typing import Dict, List, Optional, Tuple

from rescue_bot.config import (
    MAP_HEADING_ALIGN_TOL_DEG,
    NARROW_LATERAL_CLEARANCE_M,
    OBSTACLE_OPEN_MIN_IR_M,
    OBSTACLE_OPEN_MIN_LIDAR_M,
    OBSTACLE_WALL_MAX_IR_M,
    OBSTACLE_WALL_MAX_LIDAR_M,
    SENSOR_SETTLE_STEPS_AFTER_TURN,
    TIGHT_DIAG_CLEARANCE_M,
)
from rescue_bot.hal import RobotHAL
from rescue_bot.sensors import SensorSuite, wrap_angle_rad


@dataclass(frozen=True)
class DirectionReading:
    """Range reading and wall/open classification for one direction."""

    distance_m: Optional[float]
    status: str  # "wall", "open", "uncertain", "unknown"
    is_blocked: bool
    is_open: bool
    confidence: float


@dataclass(frozen=True)
class ObstacleObservation:
    """Complete multi-directional wall, obstacle, and corridor-centering observation."""

    source: str
    front: DirectionReading
    left: DirectionReading
    back: DirectionReading
    right: DirectionReading
    front_left_diag_m: Optional[float]
    front_right_diag_m: Optional[float]
    corridor_centering_bias_rad: float  # +turn left (CCW) or -turn right (CW) toward corridor center
    yaw_rad: Optional[float]


class ObstacleObserver:
    """Sensor-agnostic wall/passage observer supporting both LiDAR+IMU and IR+Gyro profiles."""

    def __init__(self, hal: RobotHAL, sensors: SensorSuite) -> None:
        self.hal = hal
        self.sensors = sensors

    def _thresholds(self, source: str) -> Tuple[float, float]:
        if source == "lidar":
            return OBSTACLE_WALL_MAX_LIDAR_M, OBSTACLE_OPEN_MIN_LIDAR_M
        return OBSTACLE_WALL_MAX_IR_M, OBSTACLE_OPEN_MIN_IR_M

    def _classify_distance(self, dist: Optional[float], wall_max: float, open_min: float) -> DirectionReading:
        if dist is None:
            return DirectionReading(None, "unknown", False, False, 0.0)
        if dist <= wall_max:
            conf = min(1.0, max(0.65, (wall_max - dist) / max(wall_max, 1e-6) + 0.60))
            return DirectionReading(dist, "wall", True, False, conf)
        if dist >= open_min:
            conf = min(1.0, max(0.65, (dist - open_min) / 0.25 + 0.65))
            return DirectionReading(dist, "open", False, True, conf)
        return DirectionReading(dist, "uncertain", False, False, 0.40)

    def _compute_centering_bias(
        self,
        left: DirectionReading,
        right: DirectionReading,
        source: str,
        diag_bias_rad: float = 0.0,
    ) -> float:
        """Compute small heading trim (rad) keeping the robot centered inside narrow corridors."""
        l_d = left.distance_m
        r_d = right.distance_m
        lat_bias = 0.0
        if l_d is not None and r_d is not None:
            # Only center against nearby lateral walls (ignore wide open side rooms)
            wall_cap = 0.100 if source == "lidar" else 0.115
            left_near = l_d <= wall_cap
            right_near = r_d <= wall_cap
            if left_near and right_near:
                # If left is closer than right (l_d < r_d), steer RIGHT (-yaw): gain*(l_d - r_d) < 0
                gain = 1.6 if source == "lidar" else 0.75
                lat_bias = max(-0.18, min(0.18, gain * (l_d - r_d)))
            else:
                nominal = 0.055 if source == "lidar" else 0.058
                if left_near and l_d < nominal - 0.008:
                    gain = 1.4 if source == "lidar" else 0.70
                    lat_bias = max(-0.14, min(0.0, gain * (l_d - nominal)))
                elif right_near and r_d < nominal - 0.008:
                    gain = 1.4 if source == "lidar" else 0.70
                    lat_bias = min(0.14, max(0.0, gain * (nominal - r_d)))
        return max(-0.20, min(0.20, lat_bias + diag_bias_rad))

    def observe(self) -> ObstacleObservation:
        """Sample LiDAR or IR range sensors and produce unified ObstacleObservation."""
        orient = self.sensors.read_orientation()
        yaw_rad = orient.yaw if orient is not None else None

        scan = self.sensors.read_lidar()
        if scan is not None:
            # Project LiDAR rays onto the robot's ~8.0 cm footprint corridor (+protruding front cameras)
            f_eff = scan.get_corridor_clearance(0.0, half_width_m=0.040, max_angle_deg=55.0)
            l_dist = scan.get_sector_min(90.0, 14.0)
            b_dist = scan.get_corridor_clearance(180.0, half_width_m=0.040, max_angle_deg=55.0)
            r_dist = scan.get_sector_min(-90.0, 14.0)
            fl_diag = scan.get_sector_min(38.0, 10.0)
            fr_diag = scan.get_sector_min(-38.0, 10.0)
            w_max, o_min = self._thresholds("lidar")

            front = self._classify_distance(f_eff, w_max, o_min)
            left = self._classify_distance(l_dist, w_max, o_min)
            back = self._classify_distance(b_dist, w_max, o_min)
            right = self._classify_distance(r_dist, w_max, o_min)
            diag_bias = 0.0
            if fl_diag is not None and fl_diag < 0.056 and (fr_diag is None or fl_diag < fr_diag - 0.004):
                diag_bias = max(-0.14, min(0.0, 2.8 * (fl_diag - 0.056)))
            elif fr_diag is not None and fr_diag < 0.056 and (fl_diag is None or fr_diag < fl_diag - 0.004):
                diag_bias = min(0.14, max(0.0, 2.8 * (0.056 - fr_diag)))
            return ObstacleObservation(
                source="lidar",
                front=front,
                left=left,
                back=back,
                right=right,
                front_left_diag_m=fl_diag,
                front_right_diag_m=fr_diag,
                corridor_centering_bias_rad=self._compute_centering_bias(left, right, "lidar", diag_bias_rad=diag_bias),
                yaw_rad=yaw_rad,
            )

        ir: Dict[str, float] = self.sensors.read_distance_sensors()
        if ir:
            w_max, o_min = self._thresholds("ir_sensors")

            def _min_of(*names: str) -> Optional[float]:
                vals = [ir[n] for n in names if n in ir]
                return min(vals) if vals else None

            if any(k in ir for k in ("ps0", "ps2", "ps5", "ps7")):
                assess = self.sensors.assess_ir_front_hazard(front_stop_thresh_m=w_max)
                b_raw = _min_of("ps3", "ps4")

                front = self._classify_distance(assess.effective_front_m, w_max, o_min)
                left = self._classify_distance(assess.l_raw_m, w_max, o_min)
                # Diagonal rear IRs (ps3/ps4 at +-150 deg) see nearby side walls around ~0.077m;
                # use stricter rear-wall cutoff (0.070m) so side corridor walls do not look like rear walls.
                back = self._classify_distance(b_raw, min(w_max, 0.070), o_min)
                right = self._classify_distance(assess.r_raw_m, w_max, o_min)
                bias = self._compute_centering_bias(
                    left, right, "ir_sensors", diag_bias_rad=assess.centering_bias_rad
                )
                return ObstacleObservation(
                    source="ir_sensors",
                    front=front,
                    left=left,
                    back=back,
                    right=right,
                    front_left_diag_m=assess.fl_diag_m,
                    front_right_diag_m=assess.fr_diag_m,
                    corridor_centering_bias_rad=bias,
                    yaw_rad=yaw_rad,
                )

            vals = list(ir.values())
            front = self._classify_distance(vals[0] if vals else None, w_max, o_min)
            unk = DirectionReading(None, "unknown", False, False, 0.0)
            return ObstacleObservation(
                source="ir_custom",
                front=front,
                left=unk,
                back=unk,
                right=unk,
                front_left_diag_m=None,
                front_right_diag_m=None,
                corridor_centering_bias_rad=0.0,
                yaw_rad=yaw_rad,
            )

        unk = DirectionReading(None, "unknown", False, False, 0.0)
        return ObstacleObservation(
            source="none",
            front=unk,
            left=unk,
            back=unk,
            right=unk,
            front_left_diag_m=None,
            front_right_diag_m=None,
            corridor_centering_bias_rad=0.0,
            yaw_rad=yaw_rad,
        )

    def map_to_world_cardinals(
        self,
        obs: ObstacleObservation,
        heading_yaw_rad: Optional[float] = None,
    ) -> Dict[int, DirectionReading]:
        """Map robot-relative (front, left, back, right) readings to world cardinal indices.

        World cardinal convention matching Webots NUE and MazeMap:
        0 = NORTH (-Z, yaw=0), 1 = WEST (-X, yaw=+90deg), 2 = SOUTH (+Z, yaw=180deg), 3 = EAST (+X, yaw=-90deg).
        Only maps when yaw is within 25 deg of a cardinal axis to prevent diagonal cross-cell corruption.
        """
        yaw = heading_yaw_rad if heading_yaw_rad is not None else obs.yaw_rad
        if yaw is None:
            return {}
        # Compute nearest cardinal: N=0, W=1, S=2, E=3 (+CCW order: +90 deg steps)
        # yaw ~ 0 -> 0 (N), +pi/2 -> 1 (W), +-pi -> 2 (S), -pi/2 -> 3 (E)
        card_idx = int(round(wrap_angle_rad(yaw) / (math.pi / 2.0))) % 4
        card_yaw = wrap_angle_rad(card_idx * (math.pi / 2.0))
        if abs(wrap_angle_rad(yaw - card_yaw)) > math.radians(MAP_HEADING_ALIGN_TOL_DEG):
            return {}

        return {
            card_idx: obs.front,
            (card_idx + 1) % 4: obs.left,
            (card_idx + 2) % 4: obs.back,
            (card_idx + 3) % 4: obs.right,
        }

    def observe_settled(
        self,
        settle_steps: int = SENSOR_SETTLE_STEPS_AFTER_TURN,
        sample_steps: int = 2,
    ) -> ObstacleObservation:
        """Stop motors, wait for sensors/physics to settle after a turn, and return median-filtered reading."""
        self.hal.stop_motors()
        for _ in range(max(0, settle_steps)):
            self.hal.stop_motors()
            if not self.hal.step():
                return self.observe()

        samples: List[ObstacleObservation] = [self.observe()]
        for _ in range(max(0, sample_steps - 1)):
            self.hal.stop_motors()
            if not self.hal.step():
                break
            samples.append(self.observe())

        if len(samples) == 1:
            return samples[0]

        src = samples[-1].source
        w_max, o_min = self._thresholds("lidar" if src == "lidar" else "ir_sensors")

        def _combine_dir(attr: str, wall_cap: Optional[float] = None) -> DirectionReading:
            dists = [getattr(s, attr).distance_m for s in samples if getattr(s, attr).distance_m is not None]
            if not dists:
                return getattr(samples[-1], attr)
            med_d = float(median(dists))
            eff_w = min(w_max, wall_cap) if wall_cap is not None else w_max
            return self._classify_distance(med_d, eff_w, o_min)

        back_cap = 0.070 if src == "ir_sensors" else None
        front = _combine_dir("front")
        left = _combine_dir("left")
        back = _combine_dir("back", wall_cap=back_cap)
        right = _combine_dir("right")

        fl_vals = [s.front_left_diag_m for s in samples if s.front_left_diag_m is not None]
        fr_vals = [s.front_right_diag_m for s in samples if s.front_right_diag_m is not None]
        biases = [s.corridor_centering_bias_rad for s in samples]
        orient = self.sensors.read_orientation()

        return ObstacleObservation(
            source=src,
            front=front,
            left=left,
            back=back,
            right=right,
            front_left_diag_m=float(median(fl_vals)) if fl_vals else None,
            front_right_diag_m=float(median(fr_vals)) if fr_vals else None,
            corridor_centering_bias_rad=float(median(biases)) if biases else 0.0,
            yaw_rad=orient.yaw if orient is not None else samples[-1].yaw_rad,
        )

    @staticmethod
    def is_constricted_corridor(obs: ObstacleObservation) -> bool:
        """Detect genuinely narrow corridors or close corner geometry requiring split incremental steps."""
        l_d = obs.left.distance_m
        r_d = obs.right.distance_m
        crit_side = min(NARROW_LATERAL_CLEARANCE_M, 0.042)
        if l_d is not None and l_d < crit_side:
            return True
        if r_d is not None and r_d < crit_side:
            return True
        if l_d is not None and r_d is not None and (l_d + r_d) < 0.098:
            return True
        front_d = obs.front.distance_m
        front_near = front_d is None or front_d < 0.145
        if front_near and obs.front_left_diag_m is not None and obs.front_left_diag_m < TIGHT_DIAG_CLEARANCE_M:
            return True
        if front_near and obs.front_right_diag_m is not None and obs.front_right_diag_m < TIGHT_DIAG_CLEARANCE_M:
            return True
        return False
