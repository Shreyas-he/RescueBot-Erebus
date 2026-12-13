"""Unified sensor reading and fallback abstraction for Erebus robots."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from rescue_bot.camera import decode_webots_bgra
from rescue_bot.config import (
    DEFAULT_IR_ANGLES_DEG,
    DIAG_CAUTION_IR_M,
    DIAG_CAUTION_SPEED_CAP_RAD_S,
    MIN_BILATERAL_PINCH_DIAG_IR_M,
    MIN_CORROBORATED_FRONT_IR_M,
    MIN_EMERGENCY_DIAG_IR_M,
    MIN_ISOLATED_CORNER_DIAG_IR_M,
    MIN_LATERAL_OPEN_FOR_CORNER_M,
    MIN_SAFE_DIAG_IR_M,
    MIN_SAFE_FRONT_IR_M,
    MIN_SAFE_FRONT_LIDAR_M,
    MIN_START_CLEARANCE_IR_M,
    MIN_START_CLEARANCE_LIDAR_M,
)
from rescue_bot.hal import RobotHAL


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to the canonical [-pi, pi] interval."""
    return math.atan2(math.sin(angle), math.cos(angle))


def rgb_to_hsv_deg(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Convert 8-bit RGB channels to (hue_deg [0, 360), sat [0, 1], val [0, 1])."""
    rf, gf, bf = r / 255.0, g / 255.0, b / 255.0
    cmax = max(rf, gf, bf)
    cmin = min(rf, gf, bf)
    delta = cmax - cmin

    if delta < 1e-9:
        hue = 0.0
    elif cmax == rf:
        hue = 60.0 * (((gf - bf) / delta) % 6.0)
    elif cmax == gf:
        hue = 60.0 * (((bf - rf) / delta) + 2.0)
    else:
        hue = 60.0 * (((rf - gf) / delta) + 4.0)

    sat = 0.0 if cmax < 1e-9 else delta / cmax
    return hue, sat, cmax


@dataclass(frozen=True)
class GpsReading:
    """Global position reading in Webots NUE world meters (x right, y up, z back)."""

    x: float
    y: float
    z: float
    valid: bool = True


@dataclass(frozen=True)
class OrientationReading:
    """Robot orientation reading with yaw in radians (+CCW left around +Y)."""

    roll: float
    pitch: float
    yaw: float
    source: str

    @property
    def yaw_deg(self) -> float:
        """Return yaw angle in degrees."""
        return math.degrees(self.yaw)


@dataclass(frozen=True)
class ColourReading:
    """Downward ground colour sensor reading."""

    r: int
    g: int
    b: int
    hue_deg: float
    saturation: float
    value: float


@dataclass(frozen=True)
class CameraFrame:
    """Captured camera image frame (BGR when NumPy is available)."""

    name: str
    width: int
    height: int
    raw_bgra: bytes
    bgr: Optional[object] = None


@dataclass(frozen=True)
class CardinalDistances:
    """Nearest obstacle distances in meters along robot cardinal directions."""

    front: Optional[float]
    left: Optional[float]
    back: Optional[float]
    right: Optional[float]
    source: str


@dataclass(frozen=True)
class IrFrontAssessment:
    """Geometry-aware classification of forward vs side-wall diagonal IR readings."""

    blocked: bool
    reason: str
    effective_front_m: Optional[float]
    f_raw_m: Optional[float]
    fl_diag_m: Optional[float]
    fr_diag_m: Optional[float]
    l_raw_m: Optional[float]
    r_raw_m: Optional[float]
    caution_side: str
    centering_bias_rad: float
    speed_cap_rad_s: Optional[float]
    ir_snapshot_str: str


@dataclass
class LidarScan:
    """Single horizontal LiDAR range scan with angle-indexed sector queries."""

    ranges: List[float]
    fov_rad: float
    min_range_m: float
    max_range_m: float
    layer_used: int
    center_is_front: bool = True

    def ray_angle_rad(self, index: int) -> float:
        """Compute ray angle relative to robot forward (-Z), +CCW left in radians."""
        n = len(self.ranges)
        if n <= 1:
            return 0.0
        rel = (self.fov_rad / 2.0) - (index / (n - 1)) * self.fov_rad
        if not self.center_is_front:
            rel = wrap_angle_rad(rel + math.pi)
        return rel

    def get_sector_min(
        self,
        center_deg: float,
        half_width_deg: float = 15.0,
        min_valid_m: Optional[float] = None,
    ) -> Optional[float]:
        """Return minimum finite valid range within [center - half_width, center + half_width].

        NaN/negative/invalid readings are ignored rather than treated as open clearance.
        Clustered (<min_range_m) positive hits (>=3 rays) report `min_range_m` as near-contact.
        """
        if not self.ranges:
            return None
        center_rad = math.radians(center_deg)
        half_rad = math.radians(max(0.0, half_width_deg))
        eff_min = self.min_range_m if min_valid_m is None else max(self.min_range_m, float(min_valid_m))
        best: Optional[float] = None
        sub_min_hits = 0
        for idx, dist in enumerate(self.ranges):
            ang = self.ray_angle_rad(idx)
            if abs(wrap_angle_rad(ang - center_rad)) > half_rad:
                continue
            if not math.isfinite(dist) or dist <= 0.0:
                continue
            if dist < eff_min:
                sub_min_hits += 1
                continue
            clamped = min(dist, self.max_range_m)
            if best is None or clamped < best:
                best = clamped
        if best is None and sub_min_hits >= 3:
            return eff_min
        return best

    def get_corridor_clearance(
        self,
        center_deg: float = 0.0,
        half_width_m: float = 0.040,
        max_angle_deg: float = 60.0,
    ) -> Optional[float]:
        """Return nearest obstacle range inside the swept corridor `|dist*sin(rel)| <= half_width_m`."""
        if not self.ranges:
            return None
        center_rad = math.radians(center_deg)
        max_ang_rad = math.radians(max_angle_deg)
        best_fwd: Optional[float] = None
        best_range: Optional[float] = None
        sub_min_hits = 0
        for idx, dist in enumerate(self.ranges):
            if not math.isfinite(dist) or dist <= 0.0:
                continue
            rel = wrap_angle_rad(self.ray_angle_rad(idx) - center_rad)
            if abs(rel) > max_ang_rad:
                continue
            if dist < self.min_range_m:
                sub_min_hits += 1
                continue
            clamped = min(dist, self.max_range_m)
            fwd = clamped * math.cos(rel)
            if fwd <= 0.0:
                continue
            lat = abs(clamped * math.sin(rel))
            if lat <= half_width_m:
                if best_fwd is None or fwd < best_fwd:
                    best_fwd = fwd
                    best_range = clamped
        if best_range is not None:
            return best_range
        if sub_min_hits >= 3:
            return self.min_range_m
        return self.get_sector_min(center_deg, 10.0)

    def invalid_ray_count(self) -> int:
        """Return number of NaN / non-positive invalid rays in the scan."""
        return sum(1 for d in self.ranges if (not math.isfinite(d) or d <= 0.0))


class SensorSuite:
    """High-level sensor acquisition with graceful missing-sensor handling."""

    def __init__(self, hal: RobotHAL) -> None:
        self.hal = hal
        self._gyro_yaw: float = 0.0
        self._gyro_last_time: Optional[float] = None
        self._enc_yaw: float = 0.0
        self._enc_last: Optional[Tuple[float, float]] = None
        self._enc_last_time: Optional[float] = None
        if hasattr(self.hal, "register_step_hook"):
            self.hal.register_step_hook(self.step_integrators)

    def reset_heading_integrators(self, yaw_rad: float = 0.0) -> None:
        """Reset integrated yaw estimates (used only when InertialUnit is absent)."""
        wrapped = wrap_angle_rad(yaw_rad)
        now = self.hal.get_time()
        self._gyro_yaw = wrapped
        self._gyro_last_time = now
        self._enc_yaw = wrapped
        self._enc_last = self.read_encoders()
        self._enc_last_time = now

    def set_heading_estimate(self, yaw_rad: float) -> None:
        """Shift integrated yaw estimates (e.g. after GPS course correction or LoP reset)."""
        wrapped = wrap_angle_rad(yaw_rad)
        now = self.hal.get_time()
        self._gyro_yaw = wrapped
        if self._gyro_last_time is None:
            self._gyro_last_time = now
        self._enc_yaw = wrapped
        if self._enc_last is None:
            self._enc_last = self.read_encoders()
            self._enc_last_time = now

    def step_integrators(self) -> None:
        """Update gyro and encoder yaw integrators at most once per simulation timestamp."""
        now = self.hal.get_time()
        if self.hal.gyro is not None:
            try:
                g = self.hal.gyro.getValues()
                vy = float(g[1])
                if math.isfinite(vy):
                    if self._gyro_last_time is None:
                        self._gyro_last_time = now
                    elif now > self._gyro_last_time:
                        dt = now - self._gyro_last_time
                        self._gyro_yaw = wrap_angle_rad(self._gyro_yaw + vy * dt)
                        self._gyro_last_time = now
            except Exception as exc:
                self.hal.logger.warn(f"Gyro read error: {exc}")

        if self.hal.capabilities.has_encoders:
            encoders = self.read_encoders()
            if encoders is not None:
                if self._enc_last is None or self._enc_last_time is None:
                    self._enc_last = encoders
                    self._enc_last_time = now
                elif now > self._enc_last_time:
                    dl = (encoders[0] - self._enc_last[0]) * self.hal.params.wheel_radius_m
                    dr = (encoders[1] - self._enc_last[1]) * self.hal.params.wheel_radius_m
                    dyaw = (dr - dl) / self.hal.params.axle_track_m
                    self._enc_yaw = wrap_angle_rad(self._enc_yaw + dyaw)
                    self._enc_last = encoders
                    self._enc_last_time = now

    def read_encoders(self) -> Optional[Tuple[float, float]]:
        """Return (left_rad, right_rad) wheel encoder angles, or None if unavailable."""
        left_enc = self.hal.left_encoder
        right_enc = self.hal.right_encoder
        if left_enc is None or right_enc is None:
            return None
        try:
            left = float(left_enc.getValue())
            right = float(right_enc.getValue())
            if not (math.isfinite(left) and math.isfinite(right)):
                return None
            return left, right
        except Exception as exc:
            self.hal.logger.warn(f"Encoder read error: {exc}")
            return None

    def read_gps(self) -> Optional[GpsReading]:
        """Return GPS position in world meters, or None if unavailable/uninitialized."""
        if self.hal.gps is None:
            return None
        try:
            vals = self.hal.gps.getValues()
            x, y, z = float(vals[0]), float(vals[1]), float(vals[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                return None
            return GpsReading(x=x, y=y, z=z, valid=True)
        except Exception as exc:
            self.hal.logger.warn(f"GPS read error: {exc}")
            return None

    def read_orientation(self) -> Optional[OrientationReading]:
        """Read orientation via InertialUnit (primary), Gyro (fallback 1), or encoders."""
        if self.hal.imu is not None:
            try:
                rpy = self.hal.imu.getRollPitchYaw()
                r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
                if math.isfinite(r) and math.isfinite(p) and math.isfinite(y):
                    return OrientationReading(
                        roll=wrap_angle_rad(r),
                        pitch=wrap_angle_rad(p),
                        yaw=wrap_angle_rad(y),
                        source="inertial_unit",
                    )
            except Exception as exc:
                self.hal.logger.warn(f"InertialUnit read error: {exc}")

        self.step_integrators()

        if self.hal.gyro is not None and self._gyro_last_time is not None:
            return OrientationReading(
                roll=0.0,
                pitch=0.0,
                yaw=self._gyro_yaw,
                source="gyro",
            )

        if self.hal.capabilities.has_encoders and self._enc_last is not None:
            return OrientationReading(roll=0.0, pitch=0.0, yaw=self._enc_yaw, source="encoders")

        return None

    def read_accelerometer(self) -> Optional[Tuple[float, float, float]]:
        """Read 3-axis acceleration in m/s^2 if Accelerometer is available."""
        if self.hal.accelerometer is None:
            return None
        try:
            vals = self.hal.accelerometer.getValues()
            ax, ay, az = float(vals[0]), float(vals[1]), float(vals[2])
            if all(math.isfinite(v) for v in (ax, ay, az)):
                return ax, ay, az
            return None
        except Exception as exc:
            self.hal.logger.warn(f"Accelerometer read error: {exc}")
            return None

    def read_lidar(self, layer: Optional[int] = None) -> Optional[LidarScan]:
        """Read a single horizontal LiDAR layer scan, returning None if unavailable."""
        lidar = self.hal.lidar
        if lidar is None:
            return None
        try:
            num_layers = int(lidar.getNumberOfLayers())
            if num_layers <= 0:
                return None
            # For 4-layer Lidar at y=0.046 m, layer 2 (-0.033 rad) reliably hits 0.06 m walls
            chosen_layer = (num_layers // 2) if layer is None else max(0, min(num_layers - 1, layer))
            raw = lidar.getLayerRangeImage(chosen_layer)
            if raw is None:
                return None
            max_r = float(lidar.getMaxRange())
            min_r = float(lidar.getMinRange())
            fov = float(lidar.getFov())
            ranges: List[float] = []
            for v in raw:
                fv = float(v)
                if math.isnan(fv) or (math.isinf(fv) and fv < 0.0) or fv <= 0.0:
                    ranges.append(float("nan"))
                elif math.isinf(fv) or fv > max_r:
                    ranges.append(max_r)
                else:
                    ranges.append(fv)
            return LidarScan(
                ranges=ranges,
                fov_rad=fov,
                min_range_m=min_r,
                max_range_m=max_r,
                layer_used=chosen_layer,
                center_is_front=self.hal.params.lidar_center_is_front,
            )
        except Exception as exc:
            self.hal.logger.warn(f"LiDAR read error: {exc}")
            return None

    def read_lidar_sector(
        self,
        center_rad: float = 0.0,
        half_width_rad: float = math.radians(8.0),
        min_valid_m: float = 0.015,
    ) -> Optional[float]:
        """Query minimum valid LiDAR range within [center_rad - half_width_rad, center_rad + half_width_rad]."""
        scan = self.read_lidar()
        if scan is None:
            return None
        return scan.get_sector_min(
            center_deg=math.degrees(center_rad),
            half_width_deg=math.degrees(half_width_rad),
            min_valid_m=min_valid_m,
        )

    def read_distance_sensors(self) -> Dict[str, float]:
        """Read all available IR distance sensors as {name: distance_m}."""
        readings: Dict[str, float] = {}
        for name, ds in self.hal.distance_sensors.items():
            try:
                val = float(ds.getValue())
                if math.isfinite(val):
                    readings[name] = val
            except Exception as exc:
                self.hal.logger.warn(f"DistanceSensor '{name}' read error: {exc}")
        return readings

    @staticmethod
    def clearance_thresholds(source: str) -> Tuple[float, float]:
        """Return (min_start_clearance_m, emergency_stop_m) calibrated for `source`."""
        if source == "lidar":
            return MIN_START_CLEARANCE_LIDAR_M, MIN_SAFE_FRONT_LIDAR_M
        return MIN_START_CLEARANCE_IR_M, MIN_SAFE_FRONT_IR_M

    def get_cardinal_distances(self) -> CardinalDistances:
        """Return front/left/back/right distances from LiDAR or IR sensor fallback."""
        scan = self.read_lidar()
        if scan is not None:
            return CardinalDistances(
                front=scan.get_sector_min(0.0, 15.0),
                left=scan.get_sector_min(90.0, 15.0),
                back=scan.get_sector_min(180.0, 15.0),
                right=scan.get_sector_min(-90.0, 15.0),
                source="lidar",
            )

        ir = self.read_distance_sensors()
        if ir:
            def _pick_min(names: Tuple[str, ...]) -> Optional[float]:
                vals = [ir[n] for n in names if n in ir]
                return min(vals) if vals else None

            # Use pure lateral IRs (ps5=-90.8 deg, ps2=+89.2 deg) so 45-deg diagonals do not report front walls as side walls
            if any(k in ir for k in DEFAULT_IR_ANGLES_DEG):
                return CardinalDistances(
                    front=_pick_min(("ps0", "ps7")),
                    left=_pick_min(("ps5",)) if "ps5" in ir else _pick_min(("ps6",)),
                    back=_pick_min(("ps3", "ps4")),
                    right=_pick_min(("ps2",)) if "ps2" in ir else _pick_min(("ps1",)),
                    source="ir_sensors",
                )
            vals = list(ir.values())
            return CardinalDistances(
                front=vals[0] if vals else None,
                left=None,
                back=None,
                right=None,
                source="ir_custom",
            )

        return CardinalDistances(front=None, left=None, back=None, right=None, source="none")

    def get_front_diagonal_min_ir(self) -> Optional[float]:
        """Return minimum front-diagonal IR distance (`ps1`, `ps6`), if available."""
        ir = self.read_distance_sensors()
        vals = [ir[name] for name in ("ps1", "ps6") if name in ir]
        return min(vals) if vals else None

    @staticmethod
    def format_ir_snapshot(ir: Dict[str, float]) -> str:
        """Format compact sorted IR sensor snapshot (`ps0..ps7`) for diagnostics."""
        if not ir:
            return "IR=[]"
        items = ", ".join(f"{k}={ir[k]:.3f}" for k in sorted(ir))
        return f"IR=[{items}]"

    def assess_ir_front_hazard(self, front_stop_thresh_m: Optional[float] = None) -> IrFrontAssessment:
        """Distinguish genuine forward/corner obstructions from corridor side walls on default e-puck IRs.

        E-puck IR geometry (`E-puck-custom-default-FLU.proto`):
        - `ps0`/`ps7` (`+14.2/-15.8 deg`) at `(+-0.010, -0.037)` span straight corridor ahead.
        - `ps1`/`ps6` (`+44.2/-45.8 deg`) at `(+-0.025, -0.025)` see centered `+-0.055 m` corridor walls
          at ~`0.042-0.043 m` geometric (`0.034-0.036 m` when slightly off-center).
        """
        stop_thresh = MIN_SAFE_FRONT_IR_M if front_stop_thresh_m is None else float(front_stop_thresh_m)
        ir = self.read_distance_sensors()
        snap = self.format_ir_snapshot(ir)
        if not ir or not any(k in ir for k in DEFAULT_IR_ANGLES_DEG):
            vals = list(ir.values())
            f_val = vals[0] if vals else None
            blocked = f_val is not None and f_val <= stop_thresh
            reason = f"obstacle_front({f_val:.3f}m<={stop_thresh:.3f}m,ir_custom)" if blocked and f_val is not None else "clear"
            return IrFrontAssessment(
                blocked=blocked,
                reason=reason,
                effective_front_m=f_val,
                f_raw_m=f_val,
                fl_diag_m=None,
                fr_diag_m=None,
                l_raw_m=None,
                r_raw_m=None,
                caution_side="none",
                centering_bias_rad=0.0,
                speed_cap_rad_s=None,
                ir_snapshot_str=snap,
            )

        front_vals = [ir[k] for k in ("ps0", "ps7") if k in ir]
        f_raw = min(front_vals) if front_vals else None
        fl_diag = ir.get("ps6")
        fr_diag = ir.get("ps1")
        l_raw = ir.get("ps5") if "ps5" in ir else fl_diag
        r_raw = ir.get("ps2") if "ps2" in ir else fr_diag

        diag_candidates = [(side, val) for side, val in (("left", fl_diag), ("right", fr_diag)) if val is not None]
        diag_min_side, diag_min = min(diag_candidates, key=lambda x: x[1]) if diag_candidates else ("none", None)

        # Gentle centering & speed moderation whenever either diagonal sees close wall/corner proximity
        caution_bias = 0.0
        caution_side = "none"
        speed_cap: Optional[float] = None
        if fl_diag is not None and fl_diag <= DIAG_CAUTION_IR_M and (fr_diag is None or fl_diag < fr_diag - 0.004):
            caution_side = "left"
            caution_bias = max(-0.14, min(0.0, 3.0 * (fl_diag - DIAG_CAUTION_IR_M)))
        elif fr_diag is not None and fr_diag <= DIAG_CAUTION_IR_M and (fl_diag is None or fr_diag < fl_diag - 0.004):
            caution_side = "right"
            caution_bias = min(0.14, max(0.0, 3.0 * (DIAG_CAUTION_IR_M - fr_diag)))
        elif fl_diag is not None and fl_diag <= DIAG_CAUTION_IR_M and fr_diag is not None and fr_diag <= DIAG_CAUTION_IR_M:
            caution_side = "both"
        if diag_min is not None and diag_min <= DIAG_CAUTION_IR_M:
            speed_cap = DIAG_CAUTION_SPEED_CAP_RAD_S

        # 1. Direct forward IR block (`ps0` or `ps7` <= stop threshold)
        if f_raw is not None and f_raw <= stop_thresh:
            eff = min(f_raw, diag_min) if (diag_min is not None and diag_min < f_raw) else f_raw
            return IrFrontAssessment(
                blocked=True,
                reason=f"obstacle_front({f_raw:.3f}m<={stop_thresh:.3f}m,ir_sensors)",
                effective_front_m=eff,
                f_raw_m=f_raw,
                fl_diag_m=fl_diag,
                fr_diag_m=fr_diag,
                l_raw_m=l_raw,
                r_raw_m=r_raw,
                caution_side=caution_side,
                centering_bias_rad=caution_bias,
                speed_cap_rad_s=speed_cap,
                ir_snapshot_str=snap,
            )

        # 2. Emergency outer-shoulder proximity where tire contact is imminent regardless of wall angle
        if diag_min is not None and diag_min <= MIN_EMERGENCY_DIAG_IR_M:
            return IrFrontAssessment(
                blocked=True,
                reason=f"obstacle_front_diag_emergency({diag_min_side}={diag_min:.3f}m<={MIN_EMERGENCY_DIAG_IR_M:.3f}m,ir_sensors)",
                effective_front_m=diag_min,
                f_raw_m=f_raw,
                fl_diag_m=fl_diag,
                fr_diag_m=fr_diag,
                l_raw_m=l_raw,
                r_raw_m=r_raw,
                caution_side=caution_side,
                centering_bias_rad=caution_bias,
                speed_cap_rad_s=speed_cap,
                ir_snapshot_str=snap,
            )

        # 3. Corroborated diagonal obstruction checks (<= MIN_SAFE_DIAG_IR_M = 0.048 m)
        if diag_min is not None and diag_min <= MIN_SAFE_DIAG_IR_M:
            # 3A: Front ray (`ps0`/`ps7`) not wide open -> genuine angled/partial corner obstacle intruding forward
            if f_raw is not None and f_raw <= MIN_CORROBORATED_FRONT_IR_M:
                return IrFrontAssessment(
                    blocked=True,
                    reason=(
                        f"obstacle_front_diag({diag_min_side}={diag_min:.3f}m<={MIN_SAFE_DIAG_IR_M:.3f}m,"
                        f"front={f_raw:.3f}m<={MIN_CORROBORATED_FRONT_IR_M:.3f}m)"
                    ),
                    effective_front_m=diag_min,
                    f_raw_m=f_raw,
                    fl_diag_m=fl_diag,
                    fr_diag_m=fr_diag,
                    l_raw_m=l_raw,
                    r_raw_m=r_raw,
                    caution_side=caution_side,
                    centering_bias_rad=caution_bias,
                    speed_cap_rad_s=speed_cap,
                    ir_snapshot_str=snap,
                )

            # 3B: Bilateral pinch narrower than a standard 0.110 m corridor
            if (
                fl_diag is not None
                and fr_diag is not None
                and fl_diag <= MIN_BILATERAL_PINCH_DIAG_IR_M
                and fr_diag <= MIN_BILATERAL_PINCH_DIAG_IR_M
            ):
                return IrFrontAssessment(
                    blocked=True,
                    reason=(
                        f"obstacle_front_diag_pinch(fl={fl_diag:.3f}m,fr={fr_diag:.3f}m"
                        f"<={MIN_BILATERAL_PINCH_DIAG_IR_M:.3f}m)"
                    ),
                    effective_front_m=diag_min,
                    f_raw_m=f_raw,
                    fl_diag_m=fl_diag,
                    fr_diag_m=fr_diag,
                    l_raw_m=l_raw,
                    r_raw_m=r_raw,
                    caution_side=caution_side,
                    centering_bias_rad=caution_bias,
                    speed_cap_rad_s=speed_cap,
                    ir_snapshot_str=snap,
                )

            # 3C: Isolated corner obstacle in open space (diagonal very close while same-side lateral sensor sees no corridor wall)
            same_side_lat = ir.get("ps5") if diag_min_side == "left" else ir.get("ps2")
            if (
                diag_min <= MIN_ISOLATED_CORNER_DIAG_IR_M
                and (same_side_lat is not None and same_side_lat >= MIN_LATERAL_OPEN_FOR_CORNER_M)
            ):
                return IrFrontAssessment(
                    blocked=True,
                    reason=(
                        f"obstacle_front_diag_corner({diag_min_side}={diag_min:.3f}m<={MIN_ISOLATED_CORNER_DIAG_IR_M:.3f}m,"
                        f"lat={same_side_lat:.3f}m)"
                    ),
                    effective_front_m=diag_min,
                    f_raw_m=f_raw,
                    fl_diag_m=fl_diag,
                    fr_diag_m=fr_diag,
                    l_raw_m=l_raw,
                    r_raw_m=r_raw,
                    caution_side=caution_side,
                    centering_bias_rad=caution_bias,
                    speed_cap_rad_s=speed_cap,
                    ir_snapshot_str=snap,
                )

            # Side-wall grazing / corridor entry while ps0/ps7 straight ahead are clear -> NOT a forward block!
            return IrFrontAssessment(
                blocked=False,
                reason=f"side_wall_caution({diag_min_side}={diag_min:.3f}m,front={f_raw if f_raw is not None else -1:.3f}m)",
                effective_front_m=f_raw,
                f_raw_m=f_raw,
                fl_diag_m=fl_diag,
                fr_diag_m=fr_diag,
                l_raw_m=l_raw,
                r_raw_m=r_raw,
                caution_side=caution_side,
                centering_bias_rad=caution_bias,
                speed_cap_rad_s=speed_cap,
                ir_snapshot_str=snap,
            )

        return IrFrontAssessment(
            blocked=False,
            reason="clear",
            effective_front_m=f_raw,
            f_raw_m=f_raw,
            fl_diag_m=fl_diag,
            fr_diag_m=fr_diag,
            l_raw_m=l_raw,
            r_raw_m=r_raw,
            caution_side=caution_side,
            centering_bias_rad=caution_bias,
            speed_cap_rad_s=speed_cap,
            ir_snapshot_str=snap,
        )

    def read_colour(self) -> Optional[ColourReading]:
        """Read downward 1x1 colour sensor as RGB + HSV."""
        cam = self.hal.colour_sensor
        if cam is None:
            return None
        try:
            img = cam.getImage()
            if not img or len(img) < 3:
                return None
            # Webots Camera.getImage() returns BGRA bytes
            b, g, r = int(img[0]), int(img[1]), int(img[2])
            h, s, v = rgb_to_hsv_deg(r, g, b)
            return ColourReading(r=r, g=g, b=b, hue_deg=h, saturation=s, value=v)
        except Exception as exc:
            self.hal.logger.warn(f"Colour sensor read error: {exc}")
            return None

    def read_camera(self, camera_name: str) -> Optional[CameraFrame]:
        """Capture frame from a named vision camera with strict buffer validation."""
        cam = self.hal.cameras.get(camera_name)
        if cam is None:
            return None
        try:
            raw = cam.getImage()
            width = int(cam.getWidth())
            height = int(cam.getHeight())
            _, bgr, err = decode_webots_bgra(raw, width, height, copy_data=False)
            if err is not None:
                return None
            return CameraFrame(
                name=camera_name,
                width=width,
                height=height,
                raw_bgra=raw,
                bgr=bgr,
            )
        except Exception as exc:
            self.hal.logger.warn(f"Camera '{camera_name}' read error: {exc}")
            return None

    def read_all_cameras(self) -> Dict[str, CameraFrame]:
        """Capture frames from every available vision camera."""
        frames: Dict[str, CameraFrame] = {}
        for name in self.hal.capabilities.camera_names:
            frame = self.read_camera(name)
            if frame is not None:
                frames[name] = frame
        return frames
