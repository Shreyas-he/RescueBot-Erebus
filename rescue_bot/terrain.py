"""Phase 3 official Erebus v26.1 floor/trap/swamp/checkpoint colour classifier."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rescue_bot.config import (
    LOCALIZATION_GPS_Y_ALPHA,
    LOCALIZATION_GPS_Y_BASELINE_ALPHA,
    MAP_SYMBOLS,
    TERRAIN_SPEED_PROFILE_RAD_S,
    TRAP_COLOUR_CONFIRM_STEPS,
    TRAP_DROP_CONFIRM_STEPS,
    TRAP_DROP_DELTA_M,
    TRAP_PENDING_SPEED_RAD_S,
    TerrainType,
)
from rescue_bot.sensors import ColourReading, SensorSuite, rgb_to_hsv_deg


TERRAIN_TO_MAP_SYMBOL: Dict[TerrainType, str] = {
    TerrainType.UNKNOWN: MAP_SYMBOLS["unknown"],
    TerrainType.NORMAL: MAP_SYMBOLS["unknown"],
    TerrainType.TRAP: MAP_SYMBOLS["hole"],
    TerrainType.SWAMP: MAP_SYMBOLS["swamp"],
    TerrainType.CHECKPOINT: MAP_SYMBOLS["checkpoint"],
    TerrainType.PASSAGE_BLUE: MAP_SYMBOLS["passage_1_2"],
    TerrainType.PASSAGE_YELLOW: MAP_SYMBOLS["passage_1_3"],
    TerrainType.PASSAGE_GREEN: MAP_SYMBOLS["passage_1_4"],
    TerrainType.PASSAGE_PURPLE: MAP_SYMBOLS["passage_2_3"],
    TerrainType.PASSAGE_ORANGE: MAP_SYMBOLS["passage_2_4"],
    TerrainType.PASSAGE_RED: MAP_SYMBOLS["passage_3_4"],
}


@dataclass(frozen=True)
class TerrainReading:
    """Classified floor tile beneath the robot's forward-mounted ground colour sensor."""

    terrain: TerrainType
    map_symbol: str
    confidence: float
    r: int
    g: int
    b: int
    hue_deg: float
    saturation: float
    value: float
    recommended_speed_rad_s: float
    is_hazard: bool
    trap_confirmed: bool = False
    hazard_reason: str = ""
    checkpoint_confirmed: bool = False
    terrain_reason: str = ""


def classify_rgb(r: int, g: int, b: int) -> Tuple[TerrainType, float]:
    """Classify an 8-bit ground RGB reading against Erebus v26.1 worldTile/MapAnswer materials.

    Supports both unlit linear diffuse colors and Webots gamma/lighting-scaled values:
    - Trap / Black Hole (`trap TRUE`): rim `0.05 0.05 0.05`, shadowed pit `0.3 0.3 0.3`
    - Swamp (`swamp TRUE`): ochre/brown `0.5176 0.3922 0.1922` (moderate sat, R-B ~ 65-95)
    - Checkpoint (`checkpoint TRUE`): `CorrodedMetal` mottled metallic/rust (`max_c` <= 140 or tarnished chroma spread >= 6)
    - Normal floor (`tileColor 0.635 0.635 0.635`): uniform neutral grey/white (`(152,152,152)` custom shadow, `(162,162,162)` linear, `(249,249,249)` lit)
    - Passages (`MapAnswer.py`): Blue, Yellow, Green, Purple, Orange, Red
    """
    ri = max(0, min(255, int(r)))
    gi = max(0, min(255, int(g)))
    bi = max(0, min(255, int(b)))
    hue, sat, val = rgb_to_hsv_deg(ri, gi, bi)

    max_c = max(ri, gi, bi)
    min_c = min(ri, gi, bi)
    chroma_span = max_c - min_c
    spread = ri - bi  # Distinguishes ochre swamp (spread ~65-95) from vivid orange passage (spread >= 135)

    # 1. Black hole / pit trap: very low brightness, low saturation
    if max_c <= 95 and sat <= 0.45:
        conf = min(1.0, max(0.60, (98.0 - max_c) / 60.0))
        return TerrainType.TRAP, conf

    # 2. Chromatic tiles (passages + ochre swamp)
    if sat >= 0.30:
        # Green passage / unhidden green start tile
        if 80.0 <= hue <= 160.0 and sat >= 0.40 and val >= 0.25:
            return TerrainType.PASSAGE_GREEN, min(1.0, 0.5 + 0.5 * sat)

        # Blue passage (1 <-> 2)
        if 195.0 <= hue <= 255.0 and sat >= 0.42 and val >= 0.25:
            return TerrainType.PASSAGE_BLUE, min(1.0, 0.5 + 0.5 * sat)

        # Purple passage (2 <-> 3)
        if 255.0 < hue <= 332.0 and sat >= 0.35 and val >= 0.22:
            return TerrainType.PASSAGE_PURPLE, min(1.0, 0.5 + 0.5 * sat)

        # Red passage (3 <-> 4)
        if (hue <= 18.0 or hue > 332.0) and sat >= 0.42 and val >= 0.30:
            return TerrainType.PASSAGE_RED, min(1.0, 0.5 + 0.5 * sat)

        # Yellow vs Orange vs Swamp in [18 deg, 80 deg]
        if 18.0 < hue <= 80.0 and ri >= gi - 15 and gi > bi:
            # Orange passage (`0.9, 0.6, 0.1`): very high R-B spread even under bright gamma/light
            if hue <= 56.0 and spread >= 125 and (sat >= 0.52 or val >= 0.88):
                return TerrainType.PASSAGE_ORANGE, min(1.0, 0.55 + 0.45 * sat)

            # Yellow passage (`0.9, 0.9, 0.1`): near-equal R and G, R-B >= 120
            if 48.0 <= hue <= 80.0 and abs(ri - gi) <= 35 and spread >= 110:
                return TerrainType.PASSAGE_YELLOW, min(1.0, 0.55 + 0.45 * sat)

            # Swamp (`0.5176, 0.3922, 0.1922`): warm ochre brown, strictly R > G > B, moderate spread
            if 18.0 < hue <= 50.0 and ri > gi > bi and 35 <= spread < 125 and val >= 0.30:
                return TerrainType.SWAMP, min(1.0, 0.60 + 0.40 * sat)

    # 3. CorrodedMetal checkpoint vs Uniform matte Normal floor
    # Genuine uniform grey normal flooring (e.g. custom shaded (152,152,152), (162,162,162), (249,249,249))
    # has nearly zero saturation & zero R/G/B channel spread.
    if max_c >= 145 and sat < 0.042 and chroma_span <= 5:
        return TerrainType.NORMAL, 0.90

    # Oxidized/tarnished CorrodedMetal: warm/tarnished bronze-grey tint with RGB spread, or darkened metallic pits <= 144
    if (
        (95 < max_c <= 215 and 0.045 <= sat < 0.34 and chroma_span >= 6)
        or (95 < max_c <= 195 and 0.30 <= sat < 0.52 and spread < 52 and chroma_span >= 8)
        or (122 <= max_c <= 172 and chroma_span >= 4 and sat >= 0.028 and (ri - bi) >= 2)
        or (95 < max_c <= 144 and (chroma_span >= 3 or max_c <= 138))
    ):
        conf = min(0.92, max(0.68, 0.68 + chroma_span / 60.0))
        return TerrainType.CHECKPOINT, conf

    if max_c >= 143 and sat < 0.30:
        return TerrainType.NORMAL, 0.88

    # Low-saturation dark fallback
    if val <= 0.36:
        return TerrainType.TRAP, 0.55
    return TerrainType.UNKNOWN, 0.35


class TerrainClassifier:
    """Stateful terrain tracker supporting adaptive speed selection and trap confirmation."""

    def __init__(self, sensors: SensorSuite, max_wheel_speed_rad_s: float = 6.28) -> None:
        self.sensors = sensors
        self.max_wheel_speed_rad_s = max_wheel_speed_rad_s
        self.counts: Dict[TerrainType, int] = {t: 0 for t in TerrainType}
        self.last_reading: Optional[TerrainReading] = None
        self.known_traps: List[Tuple[float, float]] = []
        self.swamp_entries: int = 0
        self.checkpoint_entries: int = 0
        self.trap_detections: int = 0
        self._prev_terrain: TerrainType = TerrainType.UNKNOWN
        self._prev_trap_confirmed: bool = False
        self._prev_checkpoint_confirmed: bool = False

        # Temporal confirmation & standalone calibrated vertical baseline
        self._colour_trap_steps: int = 0
        self._cp_confirm_steps: int = 0
        self._recent_floor_window: List[Tuple[int, int, TerrainType]] = []
        self._y_filt: Optional[float] = None
        self._y_ground: Optional[float] = None
        self._y_samples: int = 0
        self._y_drop_steps: int = 0

    def reset_vertical_baseline(self, y_val: Optional[float] = None) -> None:
        """Reset vertical GPS baseline and confirmation counters (e.g. after LoP relocation)."""
        self._y_filt = y_val
        self._y_ground = y_val
        self._y_samples = 1 if y_val is not None else 0
        self._y_drop_steps = 0
        self._colour_trap_steps = 0
        self._cp_confirm_steps = 0
        self._prev_checkpoint_confirmed = False
        self._recent_floor_window.clear()

    def _update_vertical_drop(self, gps_y: Optional[float]) -> Tuple[bool, str]:
        """Filter vertical GPS fluctuations against calibrated floor height before flagging a drop."""
        if gps_y is None:
            return False, ""
        if self._y_filt is None or self._y_ground is None or self._y_samples == 0:
            self._y_filt = gps_y
            self._y_ground = gps_y
            self._y_samples = 1
            self._y_drop_steps = 0
            return False, ""

        self._y_filt = self._y_filt + LOCALIZATION_GPS_Y_ALPHA * (gps_y - self._y_filt)
        if self._y_samples < 10:
            if abs(gps_y - self._y_ground) <= 0.010:
                self._y_samples += 1
                self._y_ground += (gps_y - self._y_ground) / float(self._y_samples)
        elif abs(gps_y - self._y_ground) <= 0.005 and self._y_drop_steps == 0:
            self._y_ground += LOCALIZATION_GPS_Y_BASELINE_ALPHA * (gps_y - self._y_ground)

        drop_m = max(0.0, self._y_ground - self._y_filt)
        if drop_m >= TRAP_DROP_DELTA_M:
            self._y_drop_steps += 1
        else:
            self._y_drop_steps = 0

        confirmed = self._y_drop_steps >= TRAP_DROP_CONFIRM_STEPS
        detail = (
            f"gps_vertical_drop(raw_y={gps_y:.4f}m, filt_y={self._y_filt:.4f}m, "
            f"base_y={self._y_ground:.4f}m, drop={drop_m:.4f}m, "
            f"frames={self._y_drop_steps}/{TRAP_DROP_CONFIRM_STEPS})"
        )
        return confirmed, detail

    def recommended_speed(self, terrain: TerrainType) -> float:
        """Return safe recommended wheel velocity (rad/s) for `terrain`."""
        speed = TERRAIN_SPEED_PROFILE_RAD_S.get(terrain, 4.0)
        return max(0.0, min(self.max_wheel_speed_rad_s, speed))

    def classify_colour(
        self,
        colour: Optional[ColourReading],
        gps_y: Optional[float] = None,
        drop_confirmed: Optional[bool] = None,
        drop_detail: str = "",
    ) -> TerrainReading:
        """Classify ground colour with temporal trap confirmation and calibrated vertical drop check."""
        local_drop, local_drop_detail = self._update_vertical_drop(gps_y)
        drop_active = drop_confirmed if drop_confirmed is not None else local_drop

        if colour is None and not drop_active:
            self._colour_trap_steps = 0
            reading = TerrainReading(
                terrain=TerrainType.UNKNOWN,
                map_symbol=TERRAIN_TO_MAP_SYMBOL[TerrainType.UNKNOWN],
                confidence=0.0,
                r=0,
                g=0,
                b=0,
                hue_deg=0.0,
                saturation=0.0,
                value=0.0,
                recommended_speed_rad_s=self.recommended_speed(TerrainType.UNKNOWN),
                is_hazard=False,
                trap_confirmed=False,
                hazard_reason="",
            )
            self.counts[TerrainType.UNKNOWN] += 1
            self._prev_trap_confirmed = False
            self.last_reading = reading
            return reading

        if colour is not None:
            r, g, b = colour.r, colour.g, colour.b
            h, s, v = colour.hue_deg, colour.saturation, colour.value
            terrain, conf = classify_rgb(r, g, b)
        else:
            r, g, b = 0, 0, 0
            h, s, v = 0.0, 0.0, 0.0
            terrain, conf = TerrainType.UNKNOWN, 0.0

        trap_confirmed = False
        is_hazard = False
        hazard_reason = ""
        rec_speed = self.recommended_speed(terrain)

        if terrain == TerrainType.TRAP:
            self._colour_trap_steps += 1
            if drop_active or self._colour_trap_steps >= TRAP_COLOUR_CONFIRM_STEPS:
                trap_confirmed = True
                is_hazard = True
                rec_speed = 0.0
                if drop_active:
                    hazard_reason = drop_detail or local_drop_detail
                else:
                    hazard_reason = (
                        f"colour_confirmed(RGB=({r},{g},{b}), max={max(r, g, b)}, "
                        f"frames={self._colour_trap_steps}/{TRAP_COLOUR_CONFIRM_STEPS})"
                    )
            else:
                # Pending frame 1: slow cautiously without triggering false stop or polluting trap map
                rec_speed = min(self.max_wheel_speed_rad_s, TRAP_PENDING_SPEED_RAD_S)
                hazard_reason = (
                    f"colour_pending(RGB=({r},{g},{b}), "
                    f"frames={self._colour_trap_steps}/{TRAP_COLOUR_CONFIRM_STEPS})"
                )
        else:
            self._colour_trap_steps = 0
            if drop_active:
                terrain = TerrainType.TRAP
                conf = 1.0
                trap_confirmed = True
                is_hazard = True
                rec_speed = 0.0
                hazard_reason = drop_detail or local_drop_detail

        checkpoint_confirmed = False
        terrain_reason = f"rgb=({r},{g},{b})->{terrain.value}"
        if colour is not None and not is_hazard:
            chroma_span = max(r, g, b) - min(r, g, b)
            self._recent_floor_window.append((max(r, g, b), chroma_span, terrain))
            if len(self._recent_floor_window) > 12:
                self._recent_floor_window.pop(0)

            if terrain == TerrainType.CHECKPOINT:
                self._cp_confirm_steps += 1
                cp_in_win = sum(1 for _m, _sp, tt in self._recent_floor_window if tt == TerrainType.CHECKPOINT)
                v_vals = [m for m, _sp, _tt in self._recent_floor_window]
                tex_span = (max(v_vals) - min(v_vals)) if v_vals else 0
                if self._cp_confirm_steps >= 2 or cp_in_win >= 2:
                    checkpoint_confirmed = True
                    terrain_reason = (
                        f"cp_confirmed(steps={self._cp_confirm_steps},win={cp_in_win},"
                        f"tex_span={tex_span},chroma={chroma_span},RGB=({r},{g},{b}))"
                    )
                else:
                    terrain_reason = f"cp_pending_1_of_2(RGB=({r},{g},{b}),chroma={chroma_span})"
            else:
                self._cp_confirm_steps = 0
                # Detect textured neutral CorrodedMetal across the 12-frame (~3.6 cm) floor window when
                # brightness fluctuates cleanly with dark metallic dips (uniform 152,152,152 has span=0, dips=0).
                if terrain in (TerrainType.NORMAL, TerrainType.UNKNOWN) and len(self._recent_floor_window) >= 4:
                    v_vals = [m for m, _sp, _tt in self._recent_floor_window[-12:]]
                    tex_span = max(v_vals) - min(v_vals)
                    dark_dips = sum(1 for mv in v_vals if mv <= 143)
                    if tex_span >= 12 and dark_dips >= 2 and min(v_vals) <= 143 and max(r, g, b) <= 170:
                        terrain = TerrainType.CHECKPOINT
                        conf = 0.72
                        checkpoint_confirmed = True
                        rec_speed = self.recommended_speed(TerrainType.CHECKPOINT)
                        terrain_reason = f"cp_texture_var(span={tex_span},dips={dark_dips},RGB=({r},{g},{b}))"
        else:
            self._cp_confirm_steps = 0

        self.counts[terrain] = self.counts.get(terrain, 0) + 1
        if terrain != self._prev_terrain:
            if terrain == TerrainType.SWAMP:
                self.swamp_entries += 1
            self._prev_terrain = terrain

        if checkpoint_confirmed and not self._prev_checkpoint_confirmed:
            self.checkpoint_entries += 1
        self._prev_checkpoint_confirmed = checkpoint_confirmed

        if trap_confirmed and not self._prev_trap_confirmed:
            self.trap_detections += 1
        self._prev_trap_confirmed = trap_confirmed

        reading = TerrainReading(
            terrain=terrain,
            map_symbol=TERRAIN_TO_MAP_SYMBOL[terrain],
            confidence=conf,
            r=r,
            g=g,
            b=b,
            hue_deg=h,
            saturation=s,
            value=v,
            recommended_speed_rad_s=rec_speed,
            is_hazard=is_hazard,
            trap_confirmed=trap_confirmed,
            hazard_reason=hazard_reason,
            checkpoint_confirmed=checkpoint_confirmed,
            terrain_reason=terrain_reason,
        )
        self.last_reading = reading
        return reading

    def classify_current(
        self,
        drop_confirmed: Optional[bool] = None,
        drop_detail: str = "",
    ) -> TerrainReading:
        """Read current floor colour + GPS Y from SensorSuite and classify."""
        colour = self.sensors.read_colour()
        gps = self.sensors.read_gps()
        gps_y = gps.y if gps is not None else None
        return self.classify_colour(colour, gps_y=gps_y, drop_confirmed=drop_confirmed, drop_detail=drop_detail)

    def record_trap_position(
        self,
        x: float,
        z: float,
        min_sep_m: float = 0.08,
        force: bool = False,
    ) -> bool:
        """Remember a confirmed trap location `(x, z)`, refusing unconfirmed transient events."""
        if not force and not (self.last_reading is not None and self.last_reading.trap_confirmed):
            return False
        for kx, kz in self.known_traps:
            if ((kx - x) ** 2 + (kz - z) ** 2) ** 0.5 < min_sep_m:
                return False
        self.known_traps.append((x, z))
        return True
