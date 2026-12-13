"""Unified Phase 5B/5C/5D multi-camera perception pipeline and temporal tracker."""

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, List, Literal, Optional, Protocol, Tuple

from rescue_bot.camera import CameraMetadata, CapturedCameraFrame
from rescue_bot.cognitive_recognition import CognitiveRecognizer
from rescue_bot.config import (
    PERCEPTION_ASSOC_BEARING_TOL_RAD,
    PERCEPTION_DEFAULT_PROCESS_INTERVAL_S,
    PERCEPTION_MAX_TRACKS,
    PERCEPTION_STALE_TRACK_S,
    PERCEPTION_TEMPORAL_CONFIRM_COUNT,
)
from rescue_bot.victim_recognition import VictimRecognizer


TargetCategory = Literal["victim", "cognitive_target"]


@dataclass(frozen=True)
class VisualDetection:
    """Single-camera 2D detection candidate populated by unified perception."""

    camera_name: str
    category: TargetCategory
    raw_label: str
    report_code: str
    confidence: float
    bbox_xywh: Tuple[int, int, int, int]
    center_norm_xy: Tuple[float, float]
    pixel_area: int
    apparent_height_px: int
    timestamp_s: float
    bearing_rad: float = 0.0
    robot_bearing_rad: float = 0.0
    temporal_confirmed: bool = False
    observation_count: int = 1
    ring_sequence: Optional[str] = None
    ring_sum: Optional[int] = None
    diagnostics: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class RejectedCandidate:
    """Rejected detection candidate preserved for offline/live perception diagnostics."""

    camera_name: str
    category: TargetCategory
    reason: str
    confidence: float
    bbox_xywh: Tuple[int, int, int, int]
    timestamp_s: float
    raw_label: str = ""
    details: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class TargetHypothesis:
    """Aggregated multi-frame hypothesis ready for localization and reporting checks."""

    category: TargetCategory
    report_code: str
    confidence: float
    observation_count: int
    estimated_world_xz: Tuple[float, float]
    distance_to_robot_m: float
    last_seen_s: float


@dataclass(frozen=True)
class ReportedTargetRecord:
    """Deduplication log entry for targets transmitted (or dry-run evaluated) to MainSupervisor."""

    category: TargetCategory
    report_code: str
    world_xz: Tuple[float, float]
    reported_sim_time_s: float
    packet_sent: bool


@dataclass
class TrackedVisualTarget:
    """Bounded short-term temporal visual track for stability & cross-frame confirmation."""

    track_id: int
    category: TargetCategory
    report_code: str
    confidence_ema: float
    observation_count: int
    first_seen_s: float
    last_seen_s: float
    last_robot_bearing_rad: float
    cameras_seen: List[str] = field(default_factory=list)
    code_votes: Dict[str, int] = field(default_factory=dict)
    code_weighted_votes: Dict[str, float] = field(default_factory=dict)
    confirmed: bool = False
    last_detection: Optional[VisualDetection] = None


@dataclass(frozen=True)
class PerceptionFrameResult:
    """Output of a single perception cycle across all available cameras."""

    timestamp_s: float
    skipped_by_interval: bool
    cameras_processed: List[str]
    detections: List[VisualDetection]
    confirmed_detections: List[VisualDetection]
    rejected_candidates: List[RejectedCandidate]
    active_track_count: int
    process_time_ms: float


class TargetClassifierProtocol(Protocol):
    """Interface for lightweight local victim and cognitive-target visual classifiers."""

    def detect(self, frames: Dict[str, CapturedCameraFrame]) -> List[VisualDetection]:
        """Inspect multi-camera BGR frames and return raw 2D visual detections."""


class ConfidenceEstimatorProtocol(Protocol):
    """Interface for scoring detection stability, sharpness, and geometric validity."""

    def score(self, detection: VisualDetection, frame: CapturedCameraFrame) -> float:
        """Return normalized confidence in [0.0, 1.0]."""


class TargetLocalizerProtocol(Protocol):
    """Interface for projecting camera detections into world (x, z) meter coordinates."""

    def estimate_world_xz(
        self,
        detection: VisualDetection,
        camera_meta: CameraMetadata,
        robot_x_m: float,
        robot_z_m: float,
        robot_yaw_rad: float,
    ) -> Optional[Tuple[float, float]]:
        """Estimate target (x, z) world coordinates from robot pose and camera bearing."""


class TargetReporterProtocol(Protocol):
    """Interface for deduplicating and emitting compliant 9-byte Erebus target packets."""

    def should_report(
        self,
        hypothesis: TargetHypothesis,
        robot_x_m: float,
        robot_z_m: float,
        stationary_s: float,
    ) -> bool:
        """Check 0.09 m range, >= 1.0 s stationary dwell, and duplicate-report rules."""

    def submit(self, hypothesis: TargetHypothesis, comms: Any) -> Optional[ReportedTargetRecord]:
        """Pack and transmit the official report packet through SupervisorComms."""


class PerceptionPipelineStub:
    """Phase 5A/5B facade supporting pluggable classifier/localizer/reporter components."""

    def __init__(
        self,
        classifier: Optional[TargetClassifierProtocol] = None,
        confidence_estimator: Optional[ConfidenceEstimatorProtocol] = None,
        localizer: Optional[TargetLocalizerProtocol] = None,
        reporter: Optional[TargetReporterProtocol] = None,
    ) -> None:
        self.classifier = classifier
        self.confidence_estimator = confidence_estimator
        self.localizer = localizer
        self.reporter = reporter
        self.reported_records: List[ReportedTargetRecord] = []

    @property
    def is_recognition_enabled(self) -> bool:
        """True only when classifier components are attached."""
        return self.classifier is not None


def _wrap_rad(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def pixel_x_to_camera_bearing_rad(cx_px: float, width_px: int, fov_rad: float) -> float:
    """Pinhole horizontal bearing in camera frame (positive = left / CCW)."""
    if width_px <= 1 or fov_rad <= 1e-4:
        return 0.0
    half_w = width_px * 0.5
    fx = half_w / max(1e-6, math.tan(fov_rad * 0.5))
    optical_cx = (width_px - 1) * 0.5
    return math.atan2(optical_cx - cx_px, fx)


def _detection_vote_weight(det: VisualDetection) -> float:
    """Compute quality-weighted vote favoring confident, well-resolved, non-oblique views."""
    size_factor = min(1.5, max(0.35, det.apparent_height_px / 14.0))
    asp = float((det.diagnostics or {}).get("ellipse_aspect", 1.0))
    aspect_factor = 0.50 if asp < 0.60 else 1.0
    return max(0.05, det.confidence * size_factor * aspect_factor)


class UnifiedPerceptionPipeline:
    """Multi-camera victim + cognitive-target recognition with temporal tracking and suppression."""

    def __init__(
        self,
        victim_recognizer: Optional[VictimRecognizer] = None,
        cognitive_recognizer: Optional[CognitiveRecognizer] = None,
        process_interval_s: float = PERCEPTION_DEFAULT_PROCESS_INTERVAL_S,
        temporal_confirm_count: int = PERCEPTION_TEMPORAL_CONFIRM_COUNT,
        stale_track_s: float = PERCEPTION_STALE_TRACK_S,
        max_tracks: int = PERCEPTION_MAX_TRACKS,
        assoc_bearing_tol_rad: float = PERCEPTION_ASSOC_BEARING_TOL_RAD,
    ) -> None:
        self.victim_recognizer = victim_recognizer or VictimRecognizer()
        self.cognitive_recognizer = cognitive_recognizer or CognitiveRecognizer()
        self.process_interval_s = max(0.0, float(process_interval_s))
        self.temporal_confirm_count = max(1, int(temporal_confirm_count))
        self.stale_track_s = max(0.2, float(stale_track_s))
        self.max_tracks = max(4, int(max_tracks))
        self.assoc_bearing_tol_rad = max(0.05, float(assoc_bearing_tol_rad))

        self._tracks: List[TrackedVisualTarget] = []
        self._next_track_id: int = 1
        self._last_process_t: float = -1e9
        self._last_robot_yaw_rad: Optional[float] = None

    def reset_tracks(self) -> None:
        """Clear temporal track history cleanly."""
        self._tracks.clear()
        self._last_process_t = -1e9

    def _expire_stale_tracks(self, now_s: float) -> None:
        self._tracks = [
            tr for tr in self._tracks if (now_s - tr.last_seen_s) <= self.stale_track_s
        ]

    def _suppress_frame_duplicates(
        self,
        raw_dets: List[VisualDetection],
    ) -> List[VisualDetection]:
        """Suppress overlapping detections across categories or multiple cameras in one cycle."""
        ordered = sorted(raw_dets, key=lambda d: d.confidence, reverse=True)
        kept: List[VisualDetection] = []
        for det in ordered:
            duplicate = False
            for prev in kept:
                same_cam = det.camera_name == prev.camera_name
                if same_cam:
                    ax, ay, aw, ah = det.bbox_xywh
                    bx, by, bw, bh = prev.bbox_xywh
                    x1 = max(ax, bx)
                    y1 = max(ay, by)
                    x2 = min(ax + aw, bx + bw)
                    y2 = min(ay + ah, by + bh)
                    inter = max(0, x2 - x1) * max(0, y2 - y1)
                    union = max(1, aw * ah + bw * bh - inter)
                    if (inter / float(union)) > 0.35:
                        duplicate = True
                        break
                elif (
                    det.category == prev.category
                    and det.report_code == prev.report_code
                    and abs(_wrap_rad(det.robot_bearing_rad - prev.robot_bearing_rad)) <= self.assoc_bearing_tol_rad
                ):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(det)
        return kept

    def _associate_and_update_tracks(
        self,
        detections: List[VisualDetection],
        now_s: float,
        robot_yaw_delta_rad: float,
    ) -> List[VisualDetection]:
        """Update bounded temporal tracks and annotate detections with confirmation status."""
        if abs(robot_yaw_delta_rad) > 1e-6:
            # Shift expected robot-relative track bearing inversely with robot rotation
            for tr in self._tracks:
                tr.last_robot_bearing_rad = _wrap_rad(tr.last_robot_bearing_rad - robot_yaw_delta_rad)

        self._expire_stale_tracks(now_s)
        updated: List[VisualDetection] = []

        for det in detections:
            best_track: Optional[TrackedVisualTarget] = None
            best_ang = self.assoc_bearing_tol_rad
            for tr in self._tracks:
                if tr.category != det.category:
                    continue
                ang = abs(_wrap_rad(det.robot_bearing_rad - tr.last_robot_bearing_rad))
                if ang <= best_ang:
                    # Also require same code or low prior vote disagreement
                    if tr.report_code == det.report_code or tr.observation_count <= 2:
                        best_ang = ang
                        best_track = tr

            if best_track is None:
                vw = _detection_vote_weight(det)
                tr = TrackedVisualTarget(
                    track_id=self._next_track_id,
                    category=det.category,
                    report_code=det.report_code,
                    confidence_ema=det.confidence,
                    observation_count=1,
                    first_seen_s=now_s,
                    last_seen_s=now_s,
                    last_robot_bearing_rad=det.robot_bearing_rad,
                    cameras_seen=[det.camera_name],
                    code_votes={det.report_code: 1},
                    code_weighted_votes={det.report_code: vw},
                    confirmed=(1 >= self.temporal_confirm_count),
                )
                self._next_track_id += 1
                if len(self._tracks) >= self.max_tracks:
                    self._tracks.sort(key=lambda t: t.last_seen_s)
                    self._tracks.pop(0)
                self._tracks.append(tr)
            else:
                tr = best_track
                vw = _detection_vote_weight(det)
                tr.observation_count += 1
                tr.last_seen_s = now_s
                tr.last_robot_bearing_rad = det.robot_bearing_rad
                if det.camera_name not in tr.cameras_seen:
                    tr.cameras_seen.append(det.camera_name)
                tr.code_votes[det.report_code] = tr.code_votes.get(det.report_code, 0) + 1
                tr.code_weighted_votes[det.report_code] = (
                    tr.code_weighted_votes.get(det.report_code, 0.0) + vw
                )
                # Pick dominant confidence-and-quality weighted class vote
                top_code, top_w = max(tr.code_weighted_votes.items(), key=lambda kv: kv[1])
                total_w = sum(tr.code_weighted_votes.values())
                top_votes = tr.code_votes.get(top_code, 0)
                tr.report_code = top_code
                tr.confidence_ema = 0.55 * tr.confidence_ema + 0.45 * det.confidence
                stability = top_w / max(1e-6, total_w)
                tr.confirmed = (
                    top_votes >= self.temporal_confirm_count
                    and stability >= 0.62
                )

            det_out = VisualDetection(
                camera_name=det.camera_name,
                category=det.category,
                raw_label=det.raw_label,
                report_code=tr.report_code if tr.confirmed else det.report_code,
                confidence=float(0.5 * det.confidence + 0.5 * tr.confidence_ema),
                bbox_xywh=det.bbox_xywh,
                center_norm_xy=det.center_norm_xy,
                pixel_area=det.pixel_area,
                apparent_height_px=det.apparent_height_px,
                timestamp_s=det.timestamp_s,
                bearing_rad=det.bearing_rad,
                robot_bearing_rad=det.robot_bearing_rad,
                temporal_confirmed=tr.confirmed,
                observation_count=tr.observation_count,
                ring_sequence=det.ring_sequence,
                ring_sum=det.ring_sum,
                diagnostics={
                    **(det.diagnostics or {}),
                    "track_id": tr.track_id,
                    "cameras_seen": list(tr.cameras_seen),
                    "code_votes": dict(tr.code_votes),
                },
            )
            tr.last_detection = det_out
            updated.append(det_out)

        return updated

    def process_frames(
        self,
        frames: Dict[str, CapturedCameraFrame],
        timestamp_s: Optional[float] = None,
        robot_yaw_rad: Optional[float] = None,
        force: bool = False,
    ) -> PerceptionFrameResult:
        """Process all valid camera frames into tracked visual detections and rejected candidates."""
        t0 = time.perf_counter()
        valid_frames = {
            name: f for name, f in sorted(frames.items())
            if f is not None and f.valid and f.bgr is not None
        }
        if timestamp_s is not None:
            now_s = float(timestamp_s)
        elif valid_frames:
            now_s = max(float(f.timestamp_s) for f in valid_frames.values())
        else:
            now_s = max(0.0, self._last_process_t)

        if not force and self.process_interval_s > 0.0 and (now_s - self._last_process_t) < self.process_interval_s:
            return PerceptionFrameResult(
                timestamp_s=now_s,
                skipped_by_interval=True,
                cameras_processed=[],
                detections=[],
                confirmed_detections=[],
                rejected_candidates=[],
                active_track_count=len(self._tracks),
                process_time_ms=0.0,
            )

        self._last_process_t = now_s
        yaw_delta = 0.0
        if robot_yaw_rad is not None:
            if self._last_robot_yaw_rad is not None:
                yaw_delta = _wrap_rad(float(robot_yaw_rad) - self._last_robot_yaw_rad)
            self._last_robot_yaw_rad = float(robot_yaw_rad)

        raw_dets: List[VisualDetection] = []
        rejected: List[RejectedCandidate] = []
        processed_names: List[str] = []

        for cam_name, frame in valid_frames.items():
            processed_names.append(cam_name)
            w = max(1, frame.width)
            h = max(1, frame.height)

            v_acc, v_rej = self.victim_recognizer.detect_frame(frame)
            for res in v_acc:
                bearing = pixel_x_to_camera_bearing_rad(res.center_xy[0], w, frame.fov_rad)
                rob_bearing = _wrap_rad(frame.yaw_offset_rad + bearing)
                nx = (res.center_xy[0] - (w - 1) * 0.5) / max(1.0, w * 0.5)
                ny = (res.center_xy[1] - (h - 1) * 0.5) / max(1.0, h * 0.5)
                raw_dets.append(
                    VisualDetection(
                        camera_name=cam_name,
                        category="victim",
                        raw_label=res.report_code,
                        report_code=res.report_code,
                        confidence=res.confidence,
                        bbox_xywh=res.bbox_xywh,
                        center_norm_xy=(nx, ny),
                        pixel_area=res.pixel_area,
                        apparent_height_px=res.apparent_height_px,
                        timestamp_s=frame.timestamp_s,
                        bearing_rad=bearing,
                        robot_bearing_rad=rob_bearing,
                        diagnostics={
                            "template_family": res.template_family,
                            "best_score": round(res.best_score, 4),
                            "second_best_score": round(res.second_best_score, 4),
                            "card_contrast": round(res.card_contrast, 1),
                            "perspective_corrected": res.perspective_corrected,
                            "fov_rad": frame.fov_rad,
                        },
                    )
                )
            for rej in v_rej:
                rejected.append(
                    RejectedCandidate(
                        camera_name=cam_name,
                        category="victim",
                        reason=rej.rejection_reason or "rejected",
                        confidence=rej.confidence,
                        bbox_xywh=rej.bbox_xywh,
                        timestamp_s=frame.timestamp_s,
                        raw_label=rej.report_code,
                        details={"best_score": round(rej.best_score, 4), "contrast": round(rej.card_contrast, 1)},
                    )
                )

            c_acc, c_rej = self.cognitive_recognizer.detect_frame(frame)
            for res in c_acc:
                bearing = pixel_x_to_camera_bearing_rad(res.center_xy[0], w, frame.fov_rad)
                rob_bearing = _wrap_rad(frame.yaw_offset_rad + bearing)
                nx = (res.center_xy[0] - (w - 1) * 0.5) / max(1.0, w * 0.5)
                ny = (res.center_xy[1] - (h - 1) * 0.5) / max(1.0, h * 0.5)
                raw_dets.append(
                    VisualDetection(
                        camera_name=cam_name,
                        category="cognitive_target",
                        raw_label=res.ring_sequence,
                        report_code=res.report_code,
                        confidence=res.confidence,
                        bbox_xywh=res.bbox_xywh,
                        center_norm_xy=(nx, ny),
                        pixel_area=res.pixel_area,
                        apparent_height_px=res.apparent_height_px,
                        timestamp_s=frame.timestamp_s,
                        bearing_rad=bearing,
                        robot_bearing_rad=rob_bearing,
                        ring_sequence=res.ring_sequence,
                        ring_sum=res.ring_sum,
                        diagnostics={
                            "ellipse_aspect": round(res.ellipse_aspect, 3),
                            "perspective_corrected": res.perspective_corrected,
                            "ring_confidences": res.ring_confidences,
                            "fov_rad": frame.fov_rad,
                        },
                    )
                )
            for rej in c_rej:
                rejected.append(
                    RejectedCandidate(
                        camera_name=cam_name,
                        category="cognitive_target",
                        reason=rej.rejection_reason or "rejected",
                        confidence=rej.confidence,
                        bbox_xywh=rej.bbox_xywh,
                        timestamp_s=frame.timestamp_s,
                        raw_label=rej.ring_sequence,
                        details={"ring_sum": rej.ring_sum, "ellipse_aspect": round(rej.ellipse_aspect, 3)},
                    )
                )

        deduped = self._suppress_frame_duplicates(raw_dets)
        tracked = self._associate_and_update_tracks(deduped, now_s=now_s, robot_yaw_delta_rad=yaw_delta)
        confirmed = [d for d in tracked if d.temporal_confirmed]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PerceptionFrameResult(
            timestamp_s=now_s,
            skipped_by_interval=False,
            cameras_processed=processed_names,
            detections=tracked,
            confirmed_detections=confirmed,
            rejected_candidates=rejected,
            active_track_count=len(self._tracks),
            process_time_ms=elapsed_ms,
        )
