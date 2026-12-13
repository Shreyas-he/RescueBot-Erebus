"""Phase 5B/5C/5D offline evaluation harness and passive live perception observer."""

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

from rescue_bot.camera import CameraAcquisition, CameraMetadata, CapturedCameraFrame
from rescue_bot.cognitive_recognition import CognitiveRecognizer
from rescue_bot.config import (
    CAMERA_DEFAULT_FOV_RAD,
    COGNITIVE_PHYSICAL_SIZE_M,
    COGNITIVE_RING_WEIGHTS,
    PERCEPTION_DEFAULT_PROCESS_INTERVAL_S,
    PERCEPTION_TEST_DEFAULT_DIR,
    VICTIM_PHYSICAL_SIZE_M,
)
from rescue_bot.localization import PoseEstimate, RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.perception import UnifiedPerceptionPipeline
from rescue_bot.rescue_reporting import RescueReportingManager, StationaryTracker
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.target_registry import TargetRegistry
from rescue_bot.victim_recognition import VictimRecognizer


def render_synthetic_victim_scene(
    code: str,
    symbol_style: str = "official",
    card_px: int = 16,
    angle_deg: float = 0.0,
    perspective_x_scale: float = 1.0,
    brightness_scale: float = 1.0,
    wall_bgr: Tuple[int, int, int] = (90, 95, 50),
    noise_std: float = 0.0,
    seed: int = 7,
) -> Any:
    """Render an independent 64x40 BGR maze camera scene containing one victim card or clutter."""
    rng = np.random.default_rng(seed)
    canvas = np.full((40, 64, 3), wall_bgr, dtype=np.uint8)
    # Render a neutral white floor band at bottom rows matching live Webots frames
    canvas[30:, :] = (185, 185, 185)

    # Create high-resolution 128x128 sign first, transform independently, then downsample cleanly to 64x40
    hi = np.full((128, 128), 245, dtype=np.uint8)
    if symbol_style == "latin" and code in ("H", "S", "U", "O", "X", "T"):
        font = cv2.FONT_HERSHEY_DUPLEX
        (tw, th), _ = cv2.getTextSize(code, font, 3.1, 10)
        org = ((128 - tw) // 2, (128 + th) // 2)
        cv2.putText(hi, code, org, font, 3.1, 12, 10, cv2.LINE_AA)
    elif symbol_style == "official":
        # Vector-drawn independent Phi ('H'), Psi ('S'), Omega ('U') silhouettes (not copied from classifier)
        if code == "H":
            cv2.circle(hi, (64, 64), 34, 10, 12)
            cv2.line(hi, (64, 18), (64, 110), 10, 12)
            cv2.line(hi, (46, 18), (82, 18), 10, 8)
            cv2.line(hi, (46, 110), (82, 110), 10, 8)
        elif code == "S":
            cv2.ellipse(hi, (64, 46), (34, 32), 0, 0, 180, 10, 12)
            cv2.line(hi, (30, 20), (30, 48), 10, 12)
            cv2.line(hi, (98, 20), (98, 48), 10, 12)
            cv2.line(hi, (64, 18), (64, 110), 10, 12)
            cv2.line(hi, (46, 110), (82, 110), 10, 8)
        elif code == "U":
            cv2.ellipse(hi, (64, 62), (34, 40), 0, 160, 380, 10, 12)
            cv2.line(hi, (22, 102), (48, 102), 10, 10)
            cv2.line(hi, (80, 102), (106, 102), 10, 10)
        elif code == "BLANK":
            pass
    elif symbol_style == "blank":
        pass

    if abs(angle_deg) > 1e-2:
        mat = cv2.getRotationMatrix2D((64.0, 64.0), angle_deg, 1.0)
        hi = cv2.warpAffine(hi, mat, (128, 128), borderValue=245)

    w_px = max(6, int(round(card_px * max(0.55, min(1.25, perspective_x_scale)))))
    h_px = max(6, int(card_px))
    small = cv2.resize(hi, (w_px, h_px), interpolation=cv2.INTER_AREA)
    patch_bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    x0 = max(1, (64 - w_px) // 2)
    y0 = max(1, (30 - h_px) // 2)
    canvas[y0 : y0 + h_px, x0 : x0 + w_px] = patch_bgr

    if abs(brightness_scale - 1.0) > 1e-3:
        canvas = np.clip(canvas.astype(np.float32) * brightness_scale, 0.0, 255.0).astype(np.uint8)
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return canvas


def render_synthetic_cognitive_scene(
    sequence: str,
    diameter_px: int = 22,
    perspective_x_scale: float = 1.0,
    tilt_deg: float = 0.0,
    brightness_scale: float = 1.0,
    wall_bgr: Tuple[int, int, int] = (94, 112, 55),
    noise_std: float = 0.0,
    clip_left_px: int = 0,
    seed: int = 11,
) -> Any:
    """Render an independent 64x40 BGR maze frame containing a 5-ring cognitive target."""
    color_map = {
        "K": (0, 0, 0),
        "R": (0, 0, 255),
        "Y": (0, 255, 255),
        "G": (0, 255, 0),
        "B": (255, 0, 0),
    }
    rng = np.random.default_rng(seed)
    canvas = np.full((40, 64, 3), wall_bgr, dtype=np.uint8)
    canvas[31:, :] = (188, 188, 188)

    hi_size = 200
    hi = np.full((hi_size, hi_size, 3), wall_bgr, dtype=np.uint8)
    mask_alpha = np.zeros((hi_size, hi_size), dtype=np.uint8)
    rad = hi_size // 2 - 4
    ring_w = rad // 5
    for idx in range(5):
        col = color_map.get(sequence[idx], (128, 128, 128))
        r_curr = max(2, rad - idx * ring_w)
        cv2.circle(hi, (hi_size // 2, hi_size // 2), r_curr, col, -1)
        if idx == 0:
            cv2.circle(mask_alpha, (hi_size // 2, hi_size // 2), r_curr, 255, -1)

    rx = max(6, int(round(diameter_px * max(0.50, min(1.2, perspective_x_scale)))))
    ry = max(6, int(diameter_px))
    small = cv2.resize(hi, (rx, ry), interpolation=cv2.INTER_AREA)
    small_a = cv2.resize(mask_alpha, (rx, ry), interpolation=cv2.INTER_NEAREST)

    if abs(tilt_deg) > 1e-2:
        pad = max(rx, ry) + 8
        sq = np.full((pad, pad, 3), wall_bgr, dtype=np.uint8)
        sq_a = np.zeros((pad, pad), dtype=np.uint8)
        ox = (pad - rx) // 2
        oy = (pad - ry) // 2
        sq[oy : oy + ry, ox : ox + rx] = small
        sq_a[oy : oy + ry, ox : ox + rx] = small_a
        mat = cv2.getRotationMatrix2D((pad * 0.5, pad * 0.5), tilt_deg, 1.0)
        small = cv2.warpAffine(sq, mat, (pad, pad), borderValue=wall_bgr)
        small_a = cv2.warpAffine(sq_a, mat, (pad, pad), borderValue=0)

    sh, sw = small.shape[:2]
    x0 = (64 - sw) // 2 - clip_left_px
    y0 = max(1, (31 - sh) // 2)
    for py in range(sh):
        dy = y0 + py
        if dy < 0 or dy >= 40:
            continue
        for px in range(sw):
            dx = x0 + px
            if dx < 0 or dx >= 64:
                continue
            if small_a[py, px] > 0:
                canvas[dy, dx] = small[py, px]

    if abs(brightness_scale - 1.0) > 1e-3:
        canvas = np.clip(canvas.astype(np.float32) * brightness_scale, 0.0, 255.0).astype(np.uint8)
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return canvas


def _bgr_to_frame(
    bgr: Any,
    camera_name: str = "camera_centre",
    fov_rad: float = 1.0,
    yaw_offset_rad: float = 0.0,
    timestamp_s: float = 0.0,
) -> CapturedCameraFrame:
    h, w = bgr.shape[:2]
    return CapturedCameraFrame(
        camera_name=camera_name,
        width=w,
        height=h,
        timestamp_s=timestamp_s,
        fov_rad=fov_rad,
        yaw_offset_rad=yaw_offset_rad,
        bgra=None,
        bgr=bgr,
        valid=True,
        error=None,
    )


def run_phase5_perception_offline_test(logger: RobotLogger) -> Dict[str, Any]:
    """Run independent offline Phase 5B/5C/5D verification suite without Webots."""
    if np is None or cv2 is None:
        raise RuntimeError("NumPy and OpenCV are required for offline perception verification.")

    victim_rec = VictimRecognizer()
    cog_rec = CognitiveRecognizer()
    pipeline = UnifiedPerceptionPipeline(
        victim_recognizer=victim_rec,
        cognitive_recognizer=cog_rec,
        process_interval_s=0.0,
        temporal_confirm_count=2,
    )

    # --- 1. Victim synthetic benchmark (H, S, U + negatives/ambiguous) ---
    victim_classes = ("H", "S", "U", "NEG")
    v_cm: Dict[str, Dict[str, int]] = {gt: {p: 0 for p in victim_classes} for gt in victim_classes}
    v_rejected = 0
    latencies_ms: List[float] = []

    victim_cases: List[Tuple[str, Any]] = []
    for gt in ("H", "S", "U"):
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=15, angle_deg=0.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=13, angle_deg=180.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=14, angle_deg=7.0, perspective_x_scale=0.72, brightness_scale=0.68)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "latin", card_px=15, angle_deg=0.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "latin", card_px=12, angle_deg=-8.0, brightness_scale=1.12, noise_std=4.0)))
        victim_cases.append((gt, render_synthetic_victim_scene(gt, "official", card_px=10, angle_deg=0.0)))
    # Independent negative clutter cases (should predict NEG, never H/S/U)
    victim_cases.append(("NEG", render_synthetic_victim_scene("O", "latin", card_px=15)))
    victim_cases.append(("NEG", render_synthetic_victim_scene("X", "latin", card_px=15)))
    victim_cases.append(("NEG", render_synthetic_victim_scene("BLANK", "official", card_px=15)))
    victim_cases.append(("NEG", np.full((40, 64, 3), (94, 112, 32), dtype=np.uint8)))  # Plain wall

    for idx, (gt, bgr) in enumerate(victim_cases):
        frame = _bgr_to_frame(bgr, timestamp_s=idx * 0.1)
        t0 = time.perf_counter()
        acc, rej = victim_rec.detect_frame(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        v_rejected += len(rej)
        pred = acc[0].report_code if acc else "NEG"
        v_cm[gt][pred] += 1

    v_total = len(victim_cases)
    v_correct = sum(v_cm[c][c] for c in victim_classes)
    v_fp = sum(v_cm["NEG"][c] for c in ("H", "S", "U"))
    v_fn = sum(v_cm[c]["NEG"] for c in ("H", "S", "U"))

    # --- 2. Cognitive target benchmark (F, P, C, O + invalid sums + clutter -> INV) ---
    cog_classes = ("F", "P", "C", "O", "INV")
    c_cm: Dict[str, Dict[str, int]] = {gt: {p: 0 for p in cog_classes} for gt in cog_classes}
    c_rejected = 0

    cog_cases: List[Tuple[str, Any]] = [
        ("F", render_synthetic_cognitive_scene("YYYYY", diameter_px=20)),
        ("F", render_synthetic_cognitive_scene("KRYGB", diameter_px=20, tilt_deg=12.0)),
        ("F", render_synthetic_cognitive_scene("KRGBY", diameter_px=18, perspective_x_scale=0.68)),
        ("F", render_synthetic_cognitive_scene("GRYYY", diameter_px=18, brightness_scale=0.62)),  # +1-1+0+0+0=0 -> F
        ("F", render_synthetic_cognitive_scene("YKRBG", diameter_px=16)),  # 0-2-1+2+1=0 -> F
        ("P", render_synthetic_cognitive_scene("BYYRY", diameter_px=20)),  # Repeated Y adjacent rings (+2+0+0-1+0=+1 -> P)
        ("P", render_synthetic_cognitive_scene("RGGYY", diameter_px=18)),  # -1+1+1+0+0=+1 -> P
        ("C", render_synthetic_cognitive_scene("GGYYY", diameter_px=20)),  # Adjacent G & Y (+2 -> C)
        ("C", render_synthetic_cognitive_scene("BGYRY", diameter_px=18, brightness_scale=0.70)),  # +2+1+0-1+0=+2 -> C
        ("C", render_synthetic_cognitive_scene("BYYYY", diameter_px=14, perspective_x_scale=0.75)),  # +2 -> C
        ("O", render_synthetic_cognitive_scene("GGGYY", diameter_px=20)),  # +3 -> O
        ("O", render_synthetic_cognitive_scene("BRRBG", diameter_px=19, noise_std=5.0)),  # +2-1-1+2+1=+3 -> O
        ("O", render_synthetic_cognitive_scene("BYGYY", diameter_px=13)),  # Low-res 13 px (+2+0+1+0+0=+3 -> O)
        ("INV", render_synthetic_cognitive_scene("KKRYY", diameter_px=20)),  # Sum = -5 (< 0 invalid)
        ("INV", render_synthetic_cognitive_scene("BBGGY", diameter_px=20)),  # Sum = +6 (> 3 invalid)
        ("INV", render_synthetic_cognitive_scene("YKRBG", diameter_px=18, clip_left_px=28)),  # Actually clipped off left border (x0=-5)
        ("INV", np.full((40, 64, 3), (111, 100, 160), dtype=np.uint8)),  # Sky/wall clutter
    ]

    for idx, (gt, bgr) in enumerate(cog_cases):
        frame = _bgr_to_frame(bgr, timestamp_s=idx * 0.1)
        t0 = time.perf_counter()
        acc, rej = cog_rec.detect_frame(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        c_rejected += len(rej)
        pred = acc[0].report_code if acc else "INV"
        c_cm[gt][pred] += 1

    c_total = len(cog_cases)
    c_correct = sum(c_cm[c][c] for c in cog_classes)
    c_fp = sum(c_cm["INV"][c] for c in ("F", "P", "C", "O"))
    c_fn = sum(c_cm[c]["INV"] for c in ("F", "P", "C", "O"))

    # --- 3. Localization, Registry Duplicate Suppression, & Dry-Run Reporting Verification ---
    localizer = TargetLocalizer(robot_profile="default_epuck")
    registry = TargetRegistry()
    reporter = RescueReportingManager(comms=None, registry=registry, dry_run=True, enable_live_emitter=False)

    # Ground truth fixture: victim 'H' centered at world (0.000, -0.080) -> 8.0 cm ahead of robot at (0,0,yaw=0)
    # Distance from camera_centre (0, -0.035) is 0.045 m. With runtime FOV=1.000 rad, fx = 32 / tan(0.5) = 58.57 px.
    # Physical 0.016 m -> apparent_h_px = 0.016 * 58.57 / 0.045 = 20.8 -> 21 px card cleanly inside 0.09 m limit.
    pose = PoseEstimate(
        x=0.0, y=0.0, z=0.0, yaw_rad=0.0,
        start_x=0.0, start_y=0.0, start_z=0.0, start_yaw_rad=0.0,
        distance_from_start_m=0.0, odometry_total_m=0.0,
        heading_source="inertial_unit", teleport_detected=False, yaw_drift_corrected=False, timestamp_s=1.0,
    )
    meta_center = CameraMetadata(
        name="camera_centre", width=64, height=40,
        fov_rad=1.000, fov_deg=math.degrees(1.000), near_m=0.0055,
        sampling_period_ms=32, yaw_offset_deg=0.0, yaw_offset_rad=0.0, expected_buffer_bytes=64 * 40 * 4,
    )
    test_bgr = render_synthetic_victim_scene("H", "official", card_px=21)
    res_p1 = pipeline.process_frames({"camera_centre": _bgr_to_frame(test_bgr, timestamp_s=1.0)}, timestamp_s=1.0)
    res_p2 = pipeline.process_frames({"camera_centre": _bgr_to_frame(test_bgr, timestamp_s=1.1)}, timestamp_s=1.1)

    loc_err_m = -1.0
    dry_run_packet_ok = False
    for det in res_p2.confirmed_detections:
        est = localizer.localize_detection(det, meta_center, pose, sensors=None)
        loc_err_m = math.hypot(est.world_x_m - 0.0, est.world_z_m - (-0.080))
        registry.update(det, est, pose.x, pose.z)
        # Associate second sighting from slight lateral step -> verify single deduplicated registry record
        registry.update(det, est, pose.x, pose.z)

    entries = registry.entries()
    if entries:
        # Unmet stationary (<1.0s) must deny; met stationary (>=1.0s) passes dry-run packet build
        d_unmet = reporter.process_submission(entries[0], pose.x, pose.z, stationary_s=0.5, sim_time_s=1.5)
        d_met = reporter.process_submission(entries[0], pose.x, pose.z, stationary_s=1.2, sim_time_s=2.2)
        dry_run_packet_ok = (
            (not d_unmet.eligible)
            and d_met.eligible
            and d_met.dry_run
            and (not d_met.transmitted)
            and d_met.packet_bytes is not None
            and len(d_met.packet_bytes) == 9
        )

    mean_lat = float(sum(latencies_ms) / max(1, len(latencies_ms)))
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    summary = {
        "victim_accuracy": v_correct / float(v_total),
        "victim_total": v_total,
        "victim_correct": v_correct,
        "victim_fp": v_fp,
        "victim_fn": v_fn,
        "victim_rejected": v_rejected,
        "victim_confusion_matrix": v_cm,
        "cognitive_accuracy": c_correct / float(c_total),
        "cognitive_total": c_total,
        "cognitive_correct": c_correct,
        "cognitive_fp": c_fp,
        "cognitive_fn": c_fn,
        "cognitive_rejected": c_rejected,
        "cognitive_confusion_matrix": c_cm,
        "localization_error_m": loc_err_m,
        "registry_unique_targets": len(entries),
        "dry_run_packet_verified": dry_run_packet_ok,
        "live_reports_sent": 0,
        "mean_frame_latency_ms": mean_lat,
        "p95_frame_latency_ms": p95_lat,
    }

    logger.info(
        "=== Phase 5 Offline Perception Verification Summary (Synthetic Fixtures) ===\n"
        f"  Victims (H/S/U+NEG): {v_correct}/{v_total} ({100.0 * summary['victim_accuracy']:.1f}%), "
        f"FP={v_fp}, FN={v_fn}, rejected_candidates={v_rejected}\n"
        f"  Victim Confusion Matrix: {v_cm}\n"
        f"  Cognitive (F/P/C/O+INV): {c_correct}/{c_total} ({100.0 * summary['cognitive_accuracy']:.1f}%), "
        f"FP={c_fp}, FN={c_fn}, rejected_candidates={c_rejected}\n"
        f"  Cognitive Confusion Matrix: {c_cm}\n"
        f"  Localization Fixture Error (FOV=1.000rad): {loc_err_m:.4f}m | Unique Registry Entries={len(entries)}\n"
        f"  Dry-Run 9B Packet Verified={dry_run_packet_ok} | Live Reports Sent=0\n"
        f"  Latency: mean={mean_lat:.3f}ms/frame, p95={p95_lat:.3f}ms/frame"
    )
    return summary


class PassiveLivePerceptionObserver:
    """Passively observes exploration steps without altering movement, stops, or emitter output."""

    def __init__(
        self,
        hal: Any,
        sensors: Any,
        localizer: RobotLocalizer,
        logger: RobotLogger,
        out_dir: str = PERCEPTION_TEST_DEFAULT_DIR,
        process_interval_s: float = PERCEPTION_DEFAULT_PROCESS_INTERVAL_S,
        maze_map: Optional[Any] = None,
        max_raw_saved: int = 30,
        max_annotated_saved: int = 30,
        max_rejected_saved: int = 20,
    ) -> None:
        self.hal = hal
        self.sensors = sensors
        self.localizer = localizer
        self.logger = logger
        self.maze_map = maze_map
        self.out_path = Path(out_dir)
        self.camera_acq = CameraAcquisition(hal)
        self.pipeline = UnifiedPerceptionPipeline(process_interval_s=process_interval_s)
        self.target_localizer = TargetLocalizer(robot_profile=hal.capabilities.profile)
        self.registry = TargetRegistry()
        self.stationary = StationaryTracker()
        # Strict dry-run enforcement: never transmit live packets during verification runs
        self.reporter = RescueReportingManager(
            comms=None,
            registry=self.registry,
            dry_run=True,
            enable_live_emitter=False,
        )

        self.max_raw_saved = int(max_raw_saved)
        self.max_annotated_saved = int(max_annotated_saved)
        self.max_rejected_saved = int(max_rejected_saved)
        self._raw_saved = 0
        self._ann_saved = 0
        self._rej_saved = 0

        self.detection_rows: List[Dict[str, Any]] = []
        self.rejected_count: int = 0
        self.frames_processed: int = 0
        self.latencies_ms: List[float] = []
        self.unmet_stationary_count: int = 0

        for sub in ("raw", "annotated", "rejected"):
            (self.out_path / sub).mkdir(parents=True, exist_ok=True)

        self._log_camera_runtime_audit()

    def _log_camera_runtime_audit(self) -> None:
        for name, meta in self.camera_acq.all_metadata().items():
            discrepancy = abs(meta.fov_rad - CAMERA_DEFAULT_FOV_RAD) > 0.02
            note = (
                f" [runtime FOV={meta.fov_rad:.3f}rad overrides proto default {CAMERA_DEFAULT_FOV_RAD:.2f}rad]"
                if discrepancy
                else ""
            )
            self.logger.info(
                f"Perception camera '{name}': {meta.width}x{meta.height}, "
                f"fov={meta.fov_rad:.3f}rad ({meta.fov_deg:.1f}deg), near={meta.near_m:.4f}m, "
                f"sampling={meta.sampling_period_ms}ms, yaw={meta.yaw_offset_deg:+.1f}deg{note}"
            )

    def _annotate_and_save(
        self,
        frame: CapturedCameraFrame,
        dets: List[Any],
        rejs: List[Any],
    ) -> None:
        if cv2 is None or frame.bgr is None:
            return
        ts_ms = max(0, int(round(frame.timestamp_s * 1000.0)))
        cam_tag = frame.camera_name

        if dets and self._raw_saved < self.max_raw_saved:
            self._raw_saved += 1
            cv2.imwrite(
                str(self.out_path / "raw" / f"{cam_tag}_t{ts_ms:07d}ms_{self._raw_saved:03d}.png"),
                frame.bgr,
            )

        if dets and self._ann_saved < self.max_annotated_saved:
            self._ann_saved += 1
            vis = frame.bgr.copy()
            for d in dets:
                x, y, w, h = d.bbox_xywh
                col = (0, 255, 0) if d.temporal_confirmed else (0, 215, 255)
                cv2.rectangle(vis, (x, y), (x + w, y + h), col, 1)
                cv2.putText(
                    vis,
                    f"{d.report_code}:{d.confidence:.2f}",
                    (max(0, x), max(8, y - 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.30,
                    col,
                    1,
                )
            cv2.imwrite(
                str(self.out_path / "annotated" / f"{cam_tag}_t{ts_ms:07d}ms_{self._ann_saved:03d}.png"),
                vis,
            )

        if rejs and self._rej_saved < self.max_rejected_saved:
            self._rej_saved += 1
            vis_r = frame.bgr.copy()
            for r in rejs:
                x, y, w, h = r.bbox_xywh
                cv2.rectangle(vis_r, (x, y), (x + w, y + h), (0, 0, 255), 1)
            cv2.imwrite(
                str(self.out_path / "rejected" / f"{cam_tag}_t{ts_ms:07d}ms_{self._rej_saved:03d}.png"),
                vis_r,
            )

    def on_step(self) -> None:
        """HAL post-step observer hook invoked during live exploration."""
        pose = self.localizer.current_pose()
        now = float(self.hal.get_time())
        l_vel = float(getattr(self.hal, "_last_left_vel", 0.0))
        r_vel = float(getattr(self.hal, "_last_right_vel", 0.0))
        stat_s = self.stationary.update(now, l_vel, r_vel, pose=pose)

        if not self.camera_acq.has_cameras:
            return
        frames = self.camera_acq.capture_all(timestamp_s=now, copy_data=False)
        if not frames:
            return

        res = self.pipeline.process_frames(frames, timestamp_s=now, robot_yaw_rad=pose.yaw_rad)
        if res.skipped_by_interval:
            return

        self.frames_processed += len(res.cameras_processed)
        self.latencies_ms.append(res.process_time_ms)
        self.rejected_count += len(res.rejected_candidates)

        self.registry.refresh_distances(pose.x, pose.z)

        per_cam_dets: Dict[str, List[Any]] = {}
        per_cam_rejs: Dict[str, List[Any]] = {}
        for rej in res.rejected_candidates:
            per_cam_rejs.setdefault(rej.camera_name, []).append(rej)

        for det in res.detections:
            per_cam_dets.setdefault(det.camera_name, []).append(det)
            meta = self.camera_acq.get_metadata(det.camera_name)
            if meta is None:
                continue
            est = self.target_localizer.localize_detection(
                det, meta, pose, sensors=self.sensors, maze_map=self.maze_map
            )
            entry = self.registry.update(det, est, pose.x, pose.z)

            dry_dec = self.reporter.process_submission(
                entry=entry,
                robot_x_m=pose.x,
                robot_z_m=pose.z,
                stationary_s=stat_s,
                sim_time_s=now,
            )
            if not dry_dec.eligible and "stationary_unmet" in dry_dec.reason:
                self.unmet_stationary_count += 1

            self.detection_rows.append(
                {
                    "timestamp_s": round(now, 3),
                    "target_id": entry.target_id,
                    "camera": det.camera_name,
                    "category": det.category,
                    "code": det.report_code,
                    "confirmed": det.temporal_confirmed,
                    "conf": round(det.confidence, 3),
                    "world_x_m": round(est.world_x_m, 4),
                    "world_z_m": round(est.world_z_m, 4),
                    "unc_m": round(est.position_uncertainty_m, 4),
                    "robot_dist_m": round(est.distance_to_robot_m, 4),
                    "dry_run_status": dry_dec.reason,
                }
            )
            if det.temporal_confirmed and entry.observation_count == 2:
                self.logger.info(
                    f"Perception CONFIRMED [{entry.target_id}] {det.category} '{entry.report_code}' "
                    f"cam={det.camera_name} pos=({entry.world_x_m:.3f},{entry.world_z_m:.3f}) "
                    f"unc={entry.position_uncertainty_m:.3f}m dry_run={dry_dec.reason}"
                )

        for cname, frame in frames.items():
            dets_c = per_cam_dets.get(cname, [])
            rejs_c = per_cam_rejs.get(cname, [])
            if dets_c or rejs_c:
                self._annotate_and_save(frame, dets_c, rejs_c)

    def finalize_and_write_reports(self, exploration_summary: Any) -> Dict[str, Any]:
        """Persist structured JSON and CSV detection summaries cleanly into `debug/perception_test`."""
        entries = self.registry.entries()
        mean_lat = float(sum(self.latencies_ms) / max(1, len(self.latencies_ms)))
        max_lat = float(max(self.latencies_ms)) if self.latencies_ms else 0.0

        summary_payload = {
            "mode": "phase5_live_perception_test",
            "live_reports_transmitted": 0,
            "exit_command_transmitted": False,
            "camera_metadata": {k: asdict(v) for k, v in self.camera_acq.all_metadata().items()},
            "frames_processed": self.frames_processed,
            "raw_detections_logged": len(self.detection_rows),
            "rejected_candidates": self.rejected_count,
            "unique_targets_registered": len(entries),
            "dry_run_eligible_count": self.reporter.dry_run_record_count,
            "stationary_unmet_events": self.unmet_stationary_count,
            "mean_cycle_latency_ms": round(mean_lat, 3),
            "max_cycle_latency_ms": round(max_lat, 3),
            "saved_images": {
                "raw": self._raw_saved,
                "annotated": self._ann_saved,
                "rejected": self._rej_saved,
            },
            "exploration": asdict(exploration_summary),
            "registry_targets": [
                {
                    "target_id": e.target_id,
                    "category": e.category,
                    "report_code": e.report_code,
                    "ring_sequence": e.ring_sequence,
                    "world_x_m": round(e.world_x_m, 4),
                    "world_z_m": round(e.world_z_m, 4),
                    "x_cm": e.x_cm,
                    "z_cm": e.z_cm,
                    "position_uncertainty_m": round(e.position_uncertainty_m, 4),
                    "recognition_confidence": round(e.recognition_confidence, 3),
                    "localization_confidence": round(e.localization_confidence, 3),
                    "observation_count": e.observation_count,
                    "cameras_seen": e.cameras_seen,
                    "status": e.status.value,
                    "last_rejection_reason": e.last_rejection_reason,
                }
                for e in entries
            ],
        }

        json_path = self.out_path / "perception_summary.json"
        json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        det_csv = self.out_path / "detections_summary.csv"
        if self.detection_rows:
            fieldnames = list(self.detection_rows[0].keys())
            with det_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.detection_rows)

        reg_csv = self.out_path / "registry_summary.csv"
        reg_rows = summary_payload["registry_targets"]
        if reg_rows:
            with reg_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        self.logger.info(
            "=== Phase 5 Live Perception Summary ===\n"
            f"  frames_processed={self.frames_processed} | detections={len(self.detection_rows)} | "
            f"rejected={self.rejected_count} | unique_targets={len(entries)}\n"
            f"  dry_run_eligible={self.reporter.dry_run_record_count} | "
            f"stationary_unmet_events={self.unmet_stationary_count} | live_reports_sent=0\n"
            f"  latency(mean/max)={mean_lat:.2f}ms / {max_lat:.2f}ms | out_dir={self.out_path}"
        )
        return summary_payload
