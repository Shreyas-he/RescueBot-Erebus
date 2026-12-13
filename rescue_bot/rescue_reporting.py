"""Phase 5D compliant Erebus v26.1 rescue reporting manager and stationary verifier.

Verified against official Erebus v26.1 `MainSupervisor.py`, `Victim.py`, and `Robot.py`:
- Supported codes: Victim ('H','U','S'), CognitiveTarget ('F','P','C','O').
- Emitter packet: 9 bytes `struct.pack('i i c', x_cm, z_cm, sym_byte)` in integer cm.
- Rules: robot-to-target <= 0.09 m, reported-pos-to-target <= 0.09 m, stationary >= 1.0 s,
  same-side visibility (surface_normal dot to_robot > 0), no duplicates (-5 penalty).
- Safety default: dry_run=True and enable_live_emitter=False; never auto-retries on
  unconfirmed transmissions since MainSupervisor sends no victim confirmation ACK.
"""

from dataclasses import dataclass
import math
import struct
from typing import Any, Dict, List, Optional, Tuple

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import (
    ALL_REPORT_TYPES,
    AUTO_LOP_STATIONARY_LIMIT_S,
    COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE,
    REPORT_COOLDOWN_S,
    REPORT_MAX_POSITION_UNCERTAINTY_M,
    REPORT_MIN_LOC_CONFIDENCE,
    REPORT_MIN_RECOG_CONFIDENCE,
    REPORT_SAME_SIDE_MIN_COS,
    STOP_VELOCITY_THRESHOLD,
    VICTIM_REPORT_MAX_DIST_M,
    VICTIM_STATIONARY_MIN_S,
)
from rescue_bot.localization import PoseEstimate
from rescue_bot.perception import ReportedTargetRecord
from rescue_bot.target_registry import RegistryStatus, TargetRegistry, TargetRegistryEntry


@dataclass(frozen=True)
class ReportingDecision:
    """Outcome of evaluating and (optionally) dry-run/mock submitting one target."""

    target_id: str
    report_code: str
    eligible: bool
    reason: str
    dry_run: bool
    transmitted: bool
    x_cm: int
    z_cm: int
    packet_bytes: Optional[bytes]
    robot_distance_m: float
    reported_distance_from_robot_m: float
    stationary_s: float
    same_side_cos: float


class StationaryTracker:
    """Tracks continuous zero-velocity stationary duration safely below auto-LoP threshold."""

    def __init__(
        self,
        vel_threshold_rad_s: float = STOP_VELOCITY_THRESHOLD,
        max_planar_jitter_m: float = 0.0025,
    ) -> None:
        self.vel_threshold_rad_s = float(vel_threshold_rad_s)
        self.max_planar_jitter_m = float(max_planar_jitter_m)
        self._stop_start_s: Optional[float] = None
        self._anchor_xz: Optional[Tuple[float, float]] = None
        self._stationary_s: float = 0.0

    def update(
        self,
        sim_time_s: float,
        left_vel_rad_s: float,
        right_vel_rad_s: float,
        pose: Optional[PoseEstimate] = None,
    ) -> float:
        """Update continuous stationary dwell time in simulation seconds."""
        motors_stopped = (
            abs(left_vel_rad_s) < self.vel_threshold_rad_s
            and abs(right_vel_rad_s) < self.vel_threshold_rad_s
        )
        moved = False
        if pose is not None:
            if self._anchor_xz is None:
                self._anchor_xz = (pose.x, pose.z)
            elif math.hypot(pose.x - self._anchor_xz[0], pose.z - self._anchor_xz[1]) > self.max_planar_jitter_m:
                moved = True

        if not motors_stopped or moved:
            self._stop_start_s = None
            self._anchor_xz = (pose.x, pose.z) if pose is not None else None
            self._stationary_s = 0.0
            return 0.0

        if self._stop_start_s is None:
            self._stop_start_s = float(sim_time_s)
            self._anchor_xz = (pose.x, pose.z) if pose is not None else None
            self._stationary_s = 0.0
        else:
            self._stationary_s = max(0.0, float(sim_time_s) - self._stop_start_s)
        return self._stationary_s

    @property
    def stationary_s(self) -> float:
        return self._stationary_s

    @property
    def meets_reporting_dwell(self) -> bool:
        return self._stationary_s >= VICTIM_STATIONARY_MIN_S

    @property
    def near_auto_lop(self) -> bool:
        return self._stationary_s >= (AUTO_LOP_STATIONARY_LIMIT_S - 3.0)


class RescueReportingManager:
    """Validates official Erebus v26.1 constraints, packs 9-byte reports, and prevents duplicates."""

    def __init__(
        self,
        comms: Optional[SupervisorComms] = None,
        registry: Optional[TargetRegistry] = None,
        dry_run: bool = True,
        enable_live_emitter: bool = False,
        min_recog_confidence: float = REPORT_MIN_RECOG_CONFIDENCE,
        min_loc_confidence: float = REPORT_MIN_LOC_CONFIDENCE,
        max_uncertainty_m: float = REPORT_MAX_POSITION_UNCERTAINTY_M,
        min_observations: int = 2,
        cooldown_s: float = REPORT_COOLDOWN_S,
        same_side_min_cos: float = REPORT_SAME_SIDE_MIN_COS,
    ) -> None:
        self.comms = comms
        self.registry = registry or TargetRegistry()
        # Safety gate: emitter transmission is strictly disabled in dry_run or without explicit opt-in
        self.dry_run = bool(dry_run)
        self.enable_live_emitter = bool(enable_live_emitter)
        self.min_recog_confidence = float(min_recog_confidence)
        self.min_loc_confidence = float(min_loc_confidence)
        self.max_uncertainty_m = float(max_uncertainty_m)
        self.min_observations = max(1, int(min_observations))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.same_side_min_cos = float(same_side_min_cos)

        self._last_submit_s: float = -1e9
        self._transmitted_records: List[ReportedTargetRecord] = []
        self._transmitted_normals: List[Tuple[float, float]] = []
        self._dry_run_evaluated_ids: set[str] = set()
        self.decisions_history: List[ReportingDecision] = []

    @staticmethod
    def build_verified_packet(x_m: float, z_m: float, symbol: str) -> Tuple[bytes, int, int]:
        """Pack and strictly verify exact 9-byte Erebus ('i i c') payload in integer centimeters."""
        sym = symbol.strip().upper()
        if sym not in ALL_REPORT_TYPES:
            raise ValueError(f"Unsupported report symbol '{symbol}'.")
        x_cm = int(round(x_m * 100.0))
        z_cm = int(round(z_m * 100.0))
        payload = SupervisorComms.pack_victim_or_target(x_m, z_m, sym)
        if len(payload) != 9:
            raise ValueError(f"Expected 9-byte payload, got {len(payload)} bytes.")
        ux, uz, uc = struct.unpack("i i c", payload)
        if ux != x_cm or uz != z_cm or uc.decode("utf-8") != sym:
            raise ValueError("Packed payload verification mismatch.")
        return payload, x_cm, z_cm

    def _has_spatial_duplicate_record(self, entry: TargetRegistryEntry) -> bool:
        nx_e, nz_e = entry.inferred_surface_normal_xz
        ne_len = math.hypot(nx_e, nz_e)
        for idx, rec in enumerate(self._transmitted_records):
            d = math.hypot(rec.world_xz[0] - entry.world_x_m, rec.world_xz[1] - entry.world_z_m)
            # Check surface-normal agreement so targets on OPPOSITE sides of a thin 1cm wall stay distinct
            same_wall_side = True
            if idx < len(self._transmitted_normals) and ne_len > 1e-6:
                rx, rz = self._transmitted_normals[idx]
                rl = math.hypot(rx, rz)
                if rl > 1e-6:
                    same_wall_side = ((nx_e * rx + nz_e * rz) / (ne_len * rl)) > -0.25
            if rec.report_code == entry.report_code and same_wall_side and d <= 0.095:
                return True
            if rec.category == entry.category and same_wall_side and d <= 0.098:
                return True
        return False

    def evaluate_entry(
        self,
        entry: TargetRegistryEntry,
        robot_x_m: float,
        robot_z_m: float,
        stationary_s: float,
        sim_time_s: float,
    ) -> ReportingDecision:
        """Check every safety, protocol, confidence, and spatial rule without transmitting."""
        x_cm = int(round(entry.world_x_m * 100.0))
        z_cm = int(round(entry.world_z_m * 100.0))
        rep_x_m = x_cm / 100.0
        rep_z_m = z_cm / 100.0

        d_robot = math.hypot(entry.world_x_m - robot_x_m, entry.world_z_m - robot_z_m)
        d_quant = math.hypot(rep_x_m - robot_x_m, rep_z_m - robot_z_m)

        # Surface-normal same-side alignment: vector from target to robot must agree with inferred normal
        to_bot_x = robot_x_m - entry.world_x_m
        to_bot_z = robot_z_m - entry.world_z_m
        to_bot_len = math.hypot(to_bot_x, to_bot_z)
        if to_bot_len > 1e-6:
            nx, nz = entry.inferred_surface_normal_xz
            nlen = math.hypot(nx, nz)
            if nlen > 1e-6:
                same_side_cos = ((nx / nlen) * (to_bot_x / to_bot_len)) + (
                    (nz / nlen) * (to_bot_z / to_bot_len)
                )
            else:
                same_side_cos = 0.0
        else:
            same_side_cos = 1.0

        def _reject(reason: str) -> ReportingDecision:
            return ReportingDecision(
                target_id=entry.target_id,
                report_code=entry.report_code,
                eligible=False,
                reason=reason,
                dry_run=(self.dry_run or not self.enable_live_emitter),
                transmitted=False,
                x_cm=x_cm,
                z_cm=z_cm,
                packet_bytes=None,
                robot_distance_m=d_robot,
                reported_distance_from_robot_m=d_quant,
                stationary_s=stationary_s,
                same_side_cos=same_side_cos,
            )

        if entry.report_code not in ALL_REPORT_TYPES:
            return _reject(f"invalid_code({entry.report_code})")
        if entry.status == RegistryStatus.TRANSMITTED or entry.transmitted_count > 0:
            return _reject("already_transmitted")
        if self._has_spatial_duplicate_record(entry):
            return _reject("spatial_duplicate_suppressed")
        if entry.status == RegistryStatus.AMBIGUOUS_OR_REJECTED or entry.report_outcome == "observed_penalty":
            return _reject(entry.last_rejection_reason or "ambiguous_target")
        if entry.observation_count < self.min_observations:
            return _reject(f"insufficient_observations({entry.observation_count}<{self.min_observations})")
        req_recog = (
            max(self.min_recog_confidence, COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE)
            if entry.category == "cognitive_target"
            else self.min_recog_confidence
        )
        if entry.recognition_confidence < req_recog:
            return _reject(f"low_recog_confidence({entry.recognition_confidence:.2f}<{req_recog:.2f})")
        if entry.localization_confidence < self.min_loc_confidence:
            return _reject(f"low_loc_confidence({entry.localization_confidence:.2f})")
        if entry.position_uncertainty_m > self.max_uncertainty_m:
            return _reject(f"high_pos_uncertainty({entry.position_uncertainty_m:.3f}m)")
        if d_robot > VICTIM_REPORT_MAX_DIST_M or d_quant > VICTIM_REPORT_MAX_DIST_M:
            return _reject(f"outside_9cm_radius(est={d_robot:.3f}m,cm={d_quant:.3f}m)")
        eff_bound_dist = max(d_robot, d_quant) + 0.84 * entry.position_uncertainty_m
        if eff_bound_dist > VICTIM_REPORT_MAX_DIST_M:
            return _reject(
                f"insufficient_loc_margin(d={max(d_robot, d_quant):.3f}m,unc={entry.position_uncertainty_m:.3f}m,eff={eff_bound_dist:.3f}m)"
            )
        if same_side_cos < self.same_side_min_cos:
            return _reject(f"wrong_side_geometry(cos={same_side_cos:.2f})")
        if stationary_s < VICTIM_STATIONARY_MIN_S:
            return _reject(f"stationary_unmet({stationary_s:.2f}s<{VICTIM_STATIONARY_MIN_S:.1f}s)")
        if stationary_s >= (AUTO_LOP_STATIONARY_LIMIT_S - 2.0):
            return _reject(f"near_auto_lop({stationary_s:.2f}s)")
        if (sim_time_s - self._last_submit_s) < self.cooldown_s:
            return _reject("cooldown_active")

        try:
            payload, p_x_cm, p_z_cm = self.build_verified_packet(
                entry.world_x_m, entry.world_z_m, entry.report_code
            )
        except Exception as exc:
            return _reject(f"packet_error({exc})")

        return ReportingDecision(
            target_id=entry.target_id,
            report_code=entry.report_code,
            eligible=True,
            reason="eligible_for_report",
            dry_run=(self.dry_run or not self.enable_live_emitter),
            transmitted=False,
            x_cm=p_x_cm,
            z_cm=p_z_cm,
            packet_bytes=payload,
            robot_distance_m=d_robot,
            reported_distance_from_robot_m=d_quant,
            stationary_s=stationary_s,
            same_side_cos=same_side_cos,
        )

    def process_submission(
        self,
        entry: TargetRegistryEntry,
        robot_x_m: float,
        robot_z_m: float,
        stationary_s: float,
        sim_time_s: float,
    ) -> ReportingDecision:
        """Evaluate entry and either perform dry-run logging or emit via comms when explicitly enabled."""
        decision = self.evaluate_entry(
            entry=entry,
            robot_x_m=robot_x_m,
            robot_z_m=robot_z_m,
            stationary_s=stationary_s,
            sim_time_s=sim_time_s,
        )
        if not decision.eligible or decision.packet_bytes is None:
            return decision

        # Safe dry-run mode (default): never emit real packets to supervisor
        if self.dry_run or not self.enable_live_emitter or self.comms is None:
            if entry.target_id not in self._dry_run_evaluated_ids:
                self._dry_run_evaluated_ids.add(entry.target_id)
                self._last_submit_s = float(sim_time_s)
                rec = ReportedTargetRecord(
                    category="victim" if entry.category == "victim" else "cognitive_target",
                    report_code=entry.report_code,
                    world_xz=(decision.x_cm / 100.0, decision.z_cm / 100.0),
                    reported_sim_time_s=float(sim_time_s),
                    packet_sent=False,
                )
                self._transmitted_records.append(rec)
                self._transmitted_normals.append(entry.inferred_surface_normal_xz)
                self.decisions_history.append(decision)
            return decision

        # Explicit non-dry-run path (mocked emitter tests or future Phase 5E)
        # Send once using settle_stop=False because stationary_s >= 1.0s has already been verified.
        sent = self.comms.send_victim_or_target(
            x_m=decision.x_cm / 100.0,
            z_m=decision.z_cm / 100.0,
            symbol=decision.report_code,
            motion=None,
            settle_stop=False,
        )
        final_decision = ReportingDecision(
            target_id=decision.target_id,
            report_code=decision.report_code,
            eligible=decision.eligible,
            reason="transmitted_pending_supervisor" if sent else "emitter_send_failed",
            dry_run=False,
            transmitted=bool(sent),
            x_cm=decision.x_cm,
            z_cm=decision.z_cm,
            packet_bytes=decision.packet_bytes,
            robot_distance_m=decision.robot_distance_m,
            reported_distance_from_robot_m=decision.reported_distance_from_robot_m,
            stationary_s=decision.stationary_s,
            same_side_cos=decision.same_side_cos,
        )
        self._last_submit_s = float(sim_time_s)
        if sent:
            # Never auto-retry because MainSupervisor gives no victim acceptance ACK
            self.registry.mark_transmitted(entry.target_id, sim_time_s)
            self._transmitted_records.append(
                ReportedTargetRecord(
                    category="victim" if entry.category == "victim" else "cognitive_target",
                    report_code=entry.report_code,
                    world_xz=(decision.x_cm / 100.0, decision.z_cm / 100.0),
                    reported_sim_time_s=float(sim_time_s),
                    packet_sent=True,
                )
            )
            self._transmitted_normals.append(entry.inferred_surface_normal_xz)
        self.decisions_history.append(final_decision)
        return final_decision

    @property
    def transmitted_count(self) -> int:
        return sum(1 for r in self._transmitted_records if r.packet_sent)

    @property
    def dry_run_record_count(self) -> int:
        return sum(1 for r in self._transmitted_records if not r.packet_sent)
