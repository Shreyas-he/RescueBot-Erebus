"""Phase 5D spatial/semantic target registry for multi-frame fusion and duplicate prevention."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple

from rescue_bot.config import (
    COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE,
    REPORT_MAX_POSITION_UNCERTAINTY_M,
    REPORT_MIN_LOC_CONFIDENCE,
    REPORT_MIN_RECOG_CONFIDENCE,
    TARGET_REGISTRY_ASSOC_RADIUS_M,
    TARGET_REGISTRY_MAX_ASSOC_RADIUS_M,
    VICTIM_REPORT_MAX_DIST_M,
)
from rescue_bot.perception import VisualDetection
from rescue_bot.target_localization import LocalizedTargetEstimate


class RegistryStatus(str, Enum):
    """Lifecycle states of a tracked target in the robot's registry."""

    NEWLY_DETECTED = "NEWLY_DETECTED"
    OBSERVED = "OBSERVED"
    CONFIRMED = "CONFIRMED"
    ELIGIBLE = "ELIGIBLE"
    TRANSMITTED = "TRANSMITTED"
    AMBIGUOUS_OR_REJECTED = "AMBIGUOUS_OR_REJECTED"


@dataclass
class TargetRegistryEntry:
    """Consolidated world target entity fused across multiple frames and cameras."""

    target_id: str
    category: str
    report_code: str
    world_x_m: float
    world_z_m: float
    position_uncertainty_m: float
    recognition_confidence: float
    localization_confidence: float
    observation_count: int
    first_seen_s: float
    last_seen_s: float
    cameras_seen: List[str] = field(default_factory=list)
    code_votes: Dict[str, int] = field(default_factory=dict)
    code_weighted_votes: Dict[str, float] = field(default_factory=dict)
    inferred_surface_normal_xz: Tuple[float, float] = (0.0, 1.0)
    last_robot_distance_m: float = 999.0
    reporting_eligible: bool = False
    status: RegistryStatus = RegistryStatus.NEWLY_DETECTED
    transmitted_count: int = 0
    last_transmitted_s: Optional[float] = None
    last_rejection_reason: Optional[str] = None
    ring_sequence: Optional[str] = None
    approach_attempts: int = 0
    approach_aborted: bool = False
    last_approach_s: Optional[float] = None
    dry_run_completed: bool = False
    failed_approach_tiles: List[Tuple[int, int]] = field(default_factory=list)
    deferred_until_visited_count: int = 0
    deferred_until_sim_s: float = 0.0
    deferred_obs_count: int = 0
    deferred_loc_conf: float = 0.0
    deferred_recog_conf: float = 0.0
    deferred_best_hops: int = 999
    rescue_state_outcome: str = "unattempted"
    failed_reasons: List[str] = field(default_factory=list)
    reacquire_scanned: bool = False
    reacquire_reason: Optional[str] = None
    reacquire_positions: List[Tuple[int, int]] = field(default_factory=list)
    last_reacquire_sim_s: float = -1e9
    close_range_confirmed_s: Optional[float] = None
    report_outcome: str = "not_transmitted"
    observed_score_delta: Optional[float] = None
    schedule_status: str = "unattempted"
    schedule_skip_reason: Optional[str] = None
    distinct_viewpoint_count: int = 1
    _last_view_pose_xz: Tuple[float, float] = (0.0, 0.0)
    _last_view_height_px: int = 0
    _weight_sum: float = 0.0
    _wx_sum: float = 0.0
    _wz_sum: float = 0.0

    @property
    def x_cm(self) -> int:
        return int(round(self.world_x_m * 100.0))

    @property
    def z_cm(self) -> int:
        return int(round(self.world_z_m * 100.0))


class TargetRegistry:
    """Associates localized observations into unique target records and prevents duplicate reports."""

    def __init__(
        self,
        assoc_radius_m: float = TARGET_REGISTRY_ASSOC_RADIUS_M,
        max_assoc_radius_m: float = TARGET_REGISTRY_MAX_ASSOC_RADIUS_M,
        confirm_observations: int = 2,
    ) -> None:
        self.assoc_radius_m = float(assoc_radius_m)
        self.max_assoc_radius_m = float(max_assoc_radius_m)
        self.confirm_observations = max(1, int(confirm_observations))
        self._entries: Dict[str, TargetRegistryEntry] = {}
        self._penalized_positions: List[Tuple[str, float, float]] = []
        self._next_id: int = 1

    def _effective_assoc_radius(self, unc_a: float, unc_b: float) -> float:
        return min(self.max_assoc_radius_m, self.assoc_radius_m + 0.5 * (unc_a + unc_b))

    def _find_matching_entry(
        self,
        det: VisualDetection,
        loc: LocalizedTargetEstimate,
    ) -> Optional[TargetRegistryEntry]:
        best_entry: Optional[TargetRegistryEntry] = None
        best_score = 1e9

        for entry in self._entries.values():
            if entry.category != det.category:
                continue
            dist = math.hypot(entry.world_x_m - loc.world_x_m, entry.world_z_m - loc.world_z_m)
            nx_a, nz_a = entry.inferred_surface_normal_xz
            nx_b, nz_b = loc.inferred_surface_normal_xz
            n_dot = (nx_a * nx_b + nz_a * nz_b) / max(1e-6, math.hypot(nx_a, nz_a) * math.hypot(nx_b, nz_b))

            already_done = entry.status == RegistryStatus.TRANSMITTED or entry.dry_run_completed
            rad = self._effective_assoc_radius(entry.position_uncertainty_m, loc.position_uncertainty_m)
            same_code = entry.report_code == det.report_code
            if already_done and n_dot >= 0.0:
                rad = max(rad, 0.098)
            if dist > rad:
                continue

            # Keep separate opposite-wall or adjacent distinct targets, while merging already-reported
            # same-wall fragmentation and genuine victim view flips.
            if not same_code:
                if already_done and n_dot >= 0.0 and dist <= 0.098:
                    pass
                elif det.category == "victim" and n_dot >= 0.35 and dist <= 0.060:
                    pass
                elif dist > 0.048:
                    continue

            score = dist - (0.015 if same_code else 0.0)
            if score < best_score:
                best_score = score
                best_entry = entry
        return best_entry

    def update(
        self,
        det: VisualDetection,
        loc: LocalizedTargetEstimate,
        robot_x_m: float,
        robot_z_m: float,
    ) -> TargetRegistryEntry:
        """Register or refine a localized detection; updates status & eligibility flags."""
        match = self._find_matching_entry(det, loc)
        # Do not create duplicate entries near a penalized false spot unless strong new evidence appears
        if match is None and det.confidence < 0.85:
            for p_cat, px, pz in self._penalized_positions:
                if p_cat == det.category and math.hypot(loc.world_x_m - px, loc.world_z_m - pz) <= 0.10:
                    existing_pen = next(
                        (
                            e
                            for e in self._entries.values()
                            if e.report_outcome == "observed_penalty"
                            and math.hypot(e.world_x_m - px, e.world_z_m - pz) <= 0.10
                        ),
                        None,
                    )
                    if existing_pen is not None:
                        return existing_pen
        inv_var = 1.0 / max(0.008, loc.position_uncertainty_m) ** 2
        if loc.uncertain:
            inv_var *= 0.25
        elif loc.distance_to_robot_m <= 0.14 and loc.position_uncertainty_m <= 0.020:
            # Close-range, low-uncertainty surface lock dominates noisy corridor/swamp estimates
            inv_var *= 2.5

        asp = float((det.diagnostics or {}).get("ellipse_aspect", 1.0))
        size_factor = min(1.5, max(0.35, det.apparent_height_px / 14.0))
        vote_w = max(0.05, det.confidence * size_factor * (0.50 if asp < 0.60 else 1.0))

        if match is None:
            tid = f"T-{self._next_id:04d}"
            self._next_id += 1
            entry = TargetRegistryEntry(
                target_id=tid,
                category=det.category,
                report_code=det.report_code,
                world_x_m=loc.world_x_m,
                world_z_m=loc.world_z_m,
                position_uncertainty_m=loc.position_uncertainty_m,
                recognition_confidence=det.confidence,
                localization_confidence=loc.localization_confidence,
                observation_count=1,
                first_seen_s=det.timestamp_s,
                last_seen_s=det.timestamp_s,
                cameras_seen=[det.camera_name],
                code_votes={det.report_code: 1},
                code_weighted_votes={det.report_code: vote_w},
                inferred_surface_normal_xz=loc.inferred_surface_normal_xz,
                last_robot_distance_m=loc.distance_to_robot_m,
                ring_sequence=det.ring_sequence,
                distinct_viewpoint_count=1,
                _last_view_pose_xz=(float(robot_x_m), float(robot_z_m)),
                _last_view_height_px=int(det.apparent_height_px),
                _weight_sum=inv_var,
                _wx_sum=loc.world_x_m * inv_var,
                _wz_sum=loc.world_z_m * inv_var,
            )
            self._entries[tid] = entry
        else:
            entry = match
            moved_view = math.hypot(robot_x_m - entry._last_view_pose_xz[0], robot_z_m - entry._last_view_pose_xz[1]) >= 0.015
            new_cam = det.camera_name not in entry.cameras_seen
            px_delta = abs(int(det.apparent_height_px) - entry._last_view_height_px) >= 2
            is_independent_view = moved_view or new_cam or px_delta
            if is_independent_view:
                entry.distinct_viewpoint_count += 1
                entry._last_view_pose_xz = (float(robot_x_m), float(robot_z_m))
                entry._last_view_height_px = int(det.apparent_height_px)
            # Downweight stationary redundant identical frames so localization uncertainty isn't artificially halved
            eff_inv_var = inv_var if is_independent_view else (inv_var * 0.25)
            eff_vote_w = vote_w if is_independent_view else (vote_w * 0.45)

            entry.observation_count += 1
            entry.last_seen_s = det.timestamp_s
            if new_cam:
                entry.cameras_seen.append(det.camera_name)
            entry.code_votes[det.report_code] = entry.code_votes.get(det.report_code, 0) + 1
            entry.code_weighted_votes[det.report_code] = (
                entry.code_weighted_votes.get(det.report_code, 0.0) + eff_vote_w
            )
            entry.report_code = max(entry.code_weighted_votes.items(), key=lambda kv: kv[1])[0]
            if det.ring_sequence and entry.report_code == det.report_code:
                entry.ring_sequence = det.ring_sequence

            # Freeze already-transmitted / penalized target coordinates so trailing corridor views never drift logs
            if entry.status != RegistryStatus.TRANSMITTED and entry.report_outcome != "observed_penalty":
                entry._weight_sum += eff_inv_var
                entry._wx_sum += loc.world_x_m * eff_inv_var
                entry._wz_sum += loc.world_z_m * eff_inv_var
                entry.world_x_m = entry._wx_sum / entry._weight_sum
                entry.world_z_m = entry._wz_sum / entry._weight_sum
                # Fused uncertainty shrinks with corroborating independent views down to 8mm floor
                entry.position_uncertainty_m = max(0.008, min(0.10, 1.0 / math.sqrt(entry._weight_sum)))
                entry.recognition_confidence = max(
                    entry.recognition_confidence, 0.55 * entry.recognition_confidence + 0.45 * det.confidence
                )
                entry.localization_confidence = max(
                    0.05, min(1.0, 1.0 - (entry.position_uncertainty_m / 0.09))
                )
                # Average surface normal unit vector
                nx = 0.6 * entry.inferred_surface_normal_xz[0] + 0.4 * loc.inferred_surface_normal_xz[0]
                nz = 0.6 * entry.inferred_surface_normal_xz[1] + 0.4 * loc.inferred_surface_normal_xz[1]
                nlen = math.hypot(nx, nz)
                if nlen > 1e-6:
                    entry.inferred_surface_normal_xz = (nx / nlen, nz / nlen)
            entry.last_robot_distance_m = math.hypot(entry.world_x_m - robot_x_m, entry.world_z_m - robot_z_m)

        self._refresh_entry_status(entry)
        return entry

    def refresh_distances(self, robot_x_m: float, robot_z_m: float) -> None:
        """Update robot-to-target distance and eligibility across active targets."""
        for entry in self._entries.values():
            entry.last_robot_distance_m = math.hypot(entry.world_x_m - robot_x_m, entry.world_z_m - robot_z_m)
            self._refresh_entry_status(entry)

    def _refresh_entry_status(self, entry: TargetRegistryEntry) -> None:
        if entry.report_outcome == "observed_penalty" or entry.rescue_state_outcome == "penalized":
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
            entry.reporting_eligible = False
            entry.last_rejection_reason = "penalized_suppressed"
            return

        if entry.status == RegistryStatus.TRANSMITTED or entry.transmitted_count > 0:
            entry.status = RegistryStatus.TRANSMITTED
            entry.reporting_eligible = False
            return

        if entry.code_weighted_votes:
            total_w = sum(entry.code_weighted_votes.values())
            top_w = entry.code_weighted_votes.get(entry.report_code, 0.0)
            vote_purity = top_w / max(1e-6, total_w)
        else:
            total_votes = sum(entry.code_votes.values())
            top_votes = entry.code_votes.get(entry.report_code, 0)
            vote_purity = top_votes / float(max(1, total_votes))

        if entry.observation_count >= 3 and vote_purity < 0.60:
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
            entry.reporting_eligible = False
            entry.last_rejection_reason = f"unstable_votes(purity={vote_purity:.2f})"
            return

        if entry.category == "victim" and entry.observation_count >= 2 and entry.observation_count < 4 and getattr(entry, "distinct_viewpoint_count", 2) < 1:
            entry.status = RegistryStatus.OBSERVED
            entry.reporting_eligible = False
            entry.last_rejection_reason = "awaiting_independent_view"
            return

        confirmed = entry.observation_count >= self.confirm_observations and vote_purity >= 0.65
        if not confirmed:
            entry.status = (
                RegistryStatus.NEWLY_DETECTED if entry.observation_count == 1 else RegistryStatus.OBSERVED
            )
            entry.reporting_eligible = False
            entry.last_rejection_reason = "awaiting_temporal_confirmation"
            return

        # Eligible only if confidence, uncertainty, and proximity criteria are satisfied
        min_recog = (
            COGNITIVE_REPORT_MIN_RECOG_CONFIDENCE
            if entry.category == "cognitive_target"
            else REPORT_MIN_RECOG_CONFIDENCE
        )
        eligible = (
            entry.recognition_confidence >= min_recog
            and entry.localization_confidence >= REPORT_MIN_LOC_CONFIDENCE
            and entry.position_uncertainty_m <= REPORT_MAX_POSITION_UNCERTAINTY_M
            and entry.last_robot_distance_m <= VICTIM_REPORT_MAX_DIST_M
        )
        entry.reporting_eligible = eligible
        entry.status = RegistryStatus.ELIGIBLE if eligible else RegistryStatus.CONFIRMED
        if not eligible:
            if entry.last_robot_distance_m > VICTIM_REPORT_MAX_DIST_M:
                entry.last_rejection_reason = f"outside_9cm_radius({entry.last_robot_distance_m:.3f}m)"
            elif entry.position_uncertainty_m > REPORT_MAX_POSITION_UNCERTAINTY_M:
                entry.last_rejection_reason = f"high_pos_uncertainty({entry.position_uncertainty_m:.3f}m)"
            elif entry.recognition_confidence < min_recog:
                entry.last_rejection_reason = (
                    f"low_recog_confidence({entry.recognition_confidence:.2f}<{min_recog:.2f})"
                )
            else:
                entry.last_rejection_reason = "low_confidence"
        else:
            entry.last_rejection_reason = None

    def mark_transmitted(self, target_id: str, sim_time_s: float) -> None:
        """Mark target as transmitted (do NOT assume supervisor accepted without proof)."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.transmitted_count += 1
        entry.last_transmitted_s = float(sim_time_s)
        entry.reporting_eligible = False
        entry.status = RegistryStatus.TRANSMITTED

    def mark_rejected(self, target_id: str, reason: str) -> None:
        entry = self._entries.get(target_id)
        if entry is None:
            return
        if entry.status != RegistryStatus.TRANSMITTED:
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
        entry.reporting_eligible = False
        entry.last_rejection_reason = reason

    def mark_dry_run_completed(self, target_id: str) -> None:
        """Mark target evaluated in dry-run rescue cycle without emitting or claiming TRANSMITTED."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.dry_run_completed = True
        entry.rescue_state_outcome = "dry_run_success"
        entry.report_outcome = "dry_run"
        entry.schedule_status = "dry_run_success"
        entry.schedule_skip_reason = None
        entry.last_rejection_reason = "dry_run_evaluated"

    def mark_report_outcome(
        self,
        target_id: str,
        outcome: str,
        score_delta: Optional[float] = None,
    ) -> None:
        """Record observable supervisor outcome distinctly (gain vs penalty vs unverified)."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.report_outcome = str(outcome)
        entry.observed_score_delta = score_delta
        if outcome == "observed_penalty":
            entry.rescue_state_outcome = "penalized"
            entry.schedule_status = "penalized"
            entry.schedule_skip_reason = "observed_score_penalty"
            entry.reporting_eligible = False
            entry.status = RegistryStatus.AMBIGUOUS_OR_REJECTED
            entry.last_rejection_reason = "penalized_suppressed"
            self._penalized_positions.append((entry.category, entry.world_x_m, entry.world_z_m))
        elif outcome == "positive_score_gain":
            entry.rescue_state_outcome = "reported_gain"
            entry.schedule_status = "reported_gain"
            entry.schedule_skip_reason = None
        elif outcome == "unverified":
            entry.rescue_state_outcome = "reported_unverified"
            entry.schedule_status = "reported_unverified"

    def mark_close_range_confirmed(self, target_id: str, sim_time_s: float) -> None:
        entry = self._entries.get(target_id)
        if entry is not None:
            entry.close_range_confirmed_s = float(sim_time_s)

    def mark_reacquire_scanned(
        self,
        target_id: str,
        reason: Optional[str] = None,
        tile: Optional[Tuple[int, int]] = None,
        sim_time_s: Optional[float] = None,
    ) -> None:
        """Record bounded active reacquisition attempt and viewpoint tile for unconfirmed candidates."""
        entry = self._entries.get(target_id)
        if entry is not None:
            entry.reacquire_scanned = True
            if tile is not None and tile not in entry.reacquire_positions:
                entry.reacquire_positions.append(tile)
            if sim_time_s is not None:
                entry.last_reacquire_sim_s = float(sim_time_s)
            if reason is not None:
                entry.reacquire_reason = reason

    def record_scheduler_status(self, target_id: str, status: str, reason: Optional[str] = None) -> None:
        """Record the latest scheduler disposition / skip reason for summary diagnostics."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.schedule_status = str(status)
        entry.schedule_skip_reason = reason

    def get_promising_unconfirmed_targets(
        self,
        now_s: float,
        max_age_s: float = 8.0,
        current_tile: Optional[Tuple[int, int]] = None,
        allow_revisit_new_viewpoint: bool = False,
        include_ambiguous_victims: bool = False,
    ) -> List[TargetRegistryEntry]:
        """Return single/weak-observation (or endgame ambiguous-vote) candidates for bounded reacquisition."""
        candidates: List[TargetRegistryEntry] = []
        for entry in self._entries.values():
            if entry.report_outcome == "observed_penalty" or entry.status == RegistryStatus.TRANSMITTED:
                continue
            if entry.status == RegistryStatus.NEWLY_DETECTED:
                pass
            elif (
                include_ambiguous_victims
                and allow_revisit_new_viewpoint
                and entry.status == RegistryStatus.AMBIGUOUS_OR_REJECTED
                and entry.category == "victim"
                and entry.observation_count >= 3
                and entry.localization_confidence >= 0.70
                and entry.position_uncertainty_m <= 0.030
            ):
                total_v = sum(entry.code_votes.values()) or entry.observation_count
                top_v = entry.code_votes.get(entry.report_code, 0)
                if (top_v / float(max(1, total_v))) < 0.45:
                    continue
            else:
                continue
            if not allow_revisit_new_viewpoint:
                if entry.reacquire_scanned:
                    continue
                if (now_s - entry.last_seen_s) > max_age_s:
                    continue
            else:
                if len(entry.reacquire_positions) >= 2:
                    continue
                if current_tile is not None and current_tile in entry.reacquire_positions:
                    continue
                if (now_s - entry.last_reacquire_sim_s) < 6.0 and entry.reacquire_scanned:
                    continue
            min_loc_eff = 0.22 if allow_revisit_new_viewpoint else 0.35
            if entry.recognition_confidence < 0.48 or entry.localization_confidence < min_loc_eff:
                continue
            if entry.last_robot_distance_m > 0.48:
                continue
            candidates.append(entry)
        candidates.sort(
            key=lambda e: e.recognition_confidence * max(0.35, e.localization_confidence) + (0.25 if e.observation_count >= 3 else 0.0),
            reverse=True,
        )
        return candidates

    def mark_deferred(
        self,
        target_id: str,
        failed_tile: Optional[Tuple[int, int]],
        current_visited_count: int,
        sim_time_s: float,
        reason: str,
        cooldown_s: float = 12.0,
        best_hops: int = 999,
    ) -> None:
        """Defer target after a failed approach so other targets/tiles can be explored first."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        if failed_tile is not None and failed_tile not in entry.failed_approach_tiles:
            entry.failed_approach_tiles.append(failed_tile)
        if reason and reason not in entry.failed_reasons:
            entry.failed_reasons.append(reason)
        entry.deferred_until_visited_count = int(current_visited_count)
        entry.deferred_until_sim_s = float(sim_time_s) + max(0.0, float(cooldown_s))
        entry.deferred_obs_count = int(entry.observation_count)
        entry.deferred_loc_conf = float(entry.localization_confidence)
        entry.deferred_recog_conf = float(entry.recognition_confidence)
        entry.deferred_best_hops = int(best_hops)
        entry.rescue_state_outcome = "deferred"
        entry.last_rejection_reason = reason

    def mark_aborted(self, target_id: str, reason: str) -> None:
        """Mark target rescue attempt aborted cleanly while preserving observation history."""
        entry = self._entries.get(target_id)
        if entry is None:
            return
        entry.approach_aborted = True
        entry.rescue_state_outcome = "aborted"
        if reason and reason not in entry.failed_reasons:
            entry.failed_reasons.append(reason)
        entry.last_rejection_reason = reason

    def entries(self) -> List[TargetRegistryEntry]:
        return list(self._entries.values())

    def get(self, target_id: str) -> Optional[TargetRegistryEntry]:
        return self._entries.get(target_id)

    def clear(self) -> None:
        self._entries.clear()
