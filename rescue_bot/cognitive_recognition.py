"""Phase 5C recognition for Erebus v26.1 five-ring concentric cognitive targets.

Verified against official Erebus v26.1 `MainSupervisor.py` (lines 198-249),
`Victim.py` (lines 228-247), and `CognitiveTarget.proto` (lines 1-49):
- Physical size: 0.040 x 0.040 m square plane containing concentric circular disk.
- Five rings indexed 0 (outermost) to 4 (innermost center disk), equal radial widths.
- Colors: K=(-2 Black), R=(-1 Red), Y=(0 Yellow), G=(+1 Green), B=(+2 Blue).
- Valid sums [0..3] map to reporting codes ['F', 'P', 'C', 'O']; sums <0 or >3 are invalid.
- Never infers missing/ambiguous ring colors to force a valid sum.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

from rescue_bot.camera import CapturedCameraFrame
from rescue_bot.config import (
    COGNITIVE_MIN_CONFIDENCE,
    COGNITIVE_MAX_DIAMETER_PX,
    COGNITIVE_MIN_DIAMETER_PX,
    COGNITIVE_MIN_ELLIPSE_ASPECT,
    COGNITIVE_RING_RADIAL_CENTERS,
    COGNITIVE_RING_WEIGHTS,
    COGNITIVE_TARGET_CODES,
)


@dataclass(frozen=True)
class CognitiveCandidateResult:
    """Single cognitive target detection or rejected candidate with ring diagnostics."""

    accepted: bool
    report_code: str
    ring_sequence: str
    ring_sum: Optional[int]
    confidence: float
    camera_name: str
    bbox_xywh: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    apparent_height_px: int
    pixel_area: int
    timestamp_s: float
    ellipse_aspect: float
    perspective_corrected: bool
    ring_confidences: Tuple[float, ...]
    rejection_reason: Optional[str] = None


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = float((x2 - x1) * (y2 - y1))
    union = float(aw * ah + bw * bh - inter)
    return inter / max(1.0, union)


def classify_ring_pixel(
    b: int,
    g: int,
    r: int,
    h: int,
    s: int,
    v: int,
    ref_v_peak: Optional[float] = None,
) -> Tuple[str, float]:
    """Classify a single pixel or median BGR/HSV sample into {'K','R','Y','G','B','UNKNOWN'}."""
    cmax = max(b, g, r)
    cmin = min(b, g, r)
    chroma = cmax - cmin

    # Target Black ('K'): dark and neutral (rejects dark teal walls where chroma/S is higher)
    if v <= 76 and s <= 78 and chroma <= 32:
        conf = max(0.35, min(1.0, (80.0 - v) / 65.0))
        return "K", conf

    # Dark boundary-blended Black ('K') ring sandwiched between high-brightness chromatic rings
    if (
        ref_v_peak is not None
        and ref_v_peak >= 135.0
        and v <= min(94.0, 0.56 * ref_v_peak)
        and cmin <= 24
        and chroma <= 92
    ):
        conf = max(0.45, min(0.92, (105.0 - v) / 65.0))
        return "K", conf

    # Neutral mid/bright grays and whites are never valid chromatic target rings
    if s < 90 or v < 40:
        return "UNKNOWN", 0.0

    # Chromatic target rings with explicit separation from Erebus teal walls (H~94) & slate sky (H~111,S~110)
    # Require low green component on Red so anti-aliased Red+Yellow blend (orange) stays out of 'R'
    if (h <= 11 or h >= 167) and r > g + 28 and r > b + 28 and g <= max(38, int(0.46 * r)):
        margin = min(r - g, r - b)
        return "R", max(0.45, min(1.0, margin / 130.0))

    if 16 <= h <= 42 and min(r, g) > b + 20 and abs(r - g) <= max(50, int(0.58 * max(r, g))):
        margin = min(r - b, g - b)
        return "Y", max(0.45, min(1.0, margin / 130.0))

    if 43 <= h <= 74 and g > r + 28 and g > b + 28:
        margin = min(g - r, g - b)
        return "G", max(0.45, min(1.0, margin / 130.0))

    if 102 <= h <= 136 and s >= 135 and b > g + 35 and b > r + 35:
        margin = min(b - g, b - r)
        return "B", max(0.45, min(1.0, margin / 130.0))

    return "UNKNOWN", 0.0


def decode_ring_sequence(ring_sequence: str) -> Tuple[Optional[int], str]:
    """Compute official Erebus cognitive target sum and reporting code from 5-ring sequence."""
    seq = ring_sequence.strip().upper()
    if len(seq) != 5 or any(ch not in COGNITIVE_RING_WEIGHTS for ch in seq):
        return None, ""
    total = sum(COGNITIVE_RING_WEIGHTS[ch] for ch in seq)
    if 0 <= total < len(COGNITIVE_TARGET_CODES):
        return total, COGNITIVE_TARGET_CODES[total]
    return total, ""


class CognitiveRecognizer:
    """Concentric 5-ring HSV/BGR + perspective ellipse recognizer for native 64x40 Webots frames."""

    def __init__(
        self,
        min_diameter_px: float = COGNITIVE_MIN_DIAMETER_PX,
        max_diameter_px: float = COGNITIVE_MAX_DIAMETER_PX,
        min_ellipse_aspect: float = COGNITIVE_MIN_ELLIPSE_ASPECT,
        min_confidence: float = COGNITIVE_MIN_CONFIDENCE,
        min_minor_axis_px: float = 8.0,
    ) -> None:
        self.min_diameter_px = float(min_diameter_px)
        self.max_diameter_px = float(max_diameter_px)
        self.min_ellipse_aspect = float(min_ellipse_aspect)
        self.min_confidence = float(min_confidence)
        self.min_minor_axis_px = float(min_minor_axis_px)
        self._norm_size = 50
        self._norm_radius = 22.0
        self._precompute_ring_masks()

    def _precompute_ring_masks(self) -> None:
        if np is None:
            self._ring_masks = []
            self._sector_indices = None
            self._rr_grid = None
            return
        n = self._norm_size
        cx = (n - 1) * 0.5
        cy = (n - 1) * 0.5
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        rr = np.hypot(xx - cx, yy - cy) / self._norm_radius
        self._rr_grid = rr
        angles = np.arctan2(yy - cy, xx - cx)
        self._sector_indices = np.floor(((angles + math.pi) / (2.0 * math.pi)) * 8.0).astype(np.int32) % 8
        self._ring_masks = self._build_scaled_ring_masks(1.0)

    def _build_scaled_ring_masks(self, r_outer: float) -> List[Any]:
        if np is None or self._rr_grid is None:
            return []
        rr_s = self._rr_grid / max(0.75, float(r_outer))
        masks: List[Any] = []
        for idx, center_frac in enumerate(COGNITIVE_RING_RADIAL_CENTERS):
            if idx == 4:
                mask = rr_s <= 0.145
            elif idx == 0:
                mask = (rr_s >= 0.825) & (rr_s <= 0.915)
            else:
                mask = (rr_s >= (center_frac - 0.055)) & (rr_s <= (center_frac + 0.055))
            masks.append(mask)
        return masks

    def _estimate_effective_outer_radius(self, patch_bgr: Any) -> float:
        """Auto-calibrate true outer target disk radius against corner background (removes contour bleed)."""
        if np is None or self._rr_grid is None:
            return 1.0
        corner_mask = self._rr_grid >= 1.05
        if not np.any(corner_mask):
            return 1.0
        corner_bg = np.median(patch_bgr[corner_mask].astype(np.float32), axis=0)
        diffs = np.linalg.norm(patch_bgr.astype(np.float32) - corner_bg, axis=2)

        for r_cand in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80):
            ann = (self._rr_grid >= (r_cand - 0.035)) & (self._rr_grid <= (r_cand + 0.025))
            if not np.any(ann):
                continue
            fg_frac = float(np.mean(diffs[ann] >= 26.0))
            if fg_frac >= 0.62:
                return max(0.80, min(1.00, float(r_cand)))
        return 1.0

    def _build_candidate_mask(self, bgr: Any, hsv: Any) -> Tuple[Any, Any]:
        """Build (chromatic_mask, combined_color_or_pure_black_mask) excluding walls/floors."""
        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        red_mask = ((h <= 11) | (h >= 167)) & (s >= 115) & (v >= 45) & ((r - np.maximum(g, b)) >= 32)
        yellow_mask = (h >= 14) & (h <= 42) & (s >= 115) & (v >= 60) & ((np.minimum(r, g) - b) >= 28)
        green_mask = (h >= 44) & (h <= 73) & (s >= 130) & (v >= 45) & ((g - np.maximum(r, b)) >= 34)
        blue_mask = (h >= 102) & (h <= 136) & (s >= 135) & (v >= 50) & ((b - np.maximum(g, r)) >= 38)

        chroma_mask = (red_mask | yellow_mask | green_mask | blue_mask).astype(np.uint8) * 255

        # Neutral pure-black mask (includes slightly wall-blended K boundary pixels cleanly)
        cmax = np.maximum(np.maximum(b, g), r)
        cmin = np.minimum(np.minimum(b, g), r)
        pure_k_mask = ((v <= 72) & (s <= 85) & ((cmax - cmin) <= 32)).astype(np.uint8) * 255
        combined_mask = cv2.bitwise_or(chroma_mask, pure_k_mask)
        return chroma_mask, combined_mask

    def _has_outer_black_collar(self, bgr: Any, cx: float, cy: float, rx: float, ry: float) -> bool:
        """Detect finite outer Black ('K') ring collar surrounding an inner chromatic 4-ring core."""
        if rx < 4.0 or ry < 4.0:
            return False
        img_h, img_w = bgr.shape[:2]
        # Guarantee round(cx +- 1.40 * rx) and round(cy +- 1.40 * ry) remain strictly inside [0, dim-1]
        max_rx = 1.42 * rx + 1.0
        max_ry = 1.42 * ry + 1.0
        if (cx - max_rx) < 0.0 or (cx + max_rx) >= float(img_w) or (cy - max_ry) < 0.0 or (cy + max_ry) >= float(img_h):
            return False

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        collar_k_hits = 0
        collar_samples: List[Any] = []
        bg_samples: List[Any] = []
        for k in range(16):
            ang = (2.0 * math.pi * k) / 16.0
            ca, sa = math.cos(ang), math.sin(ang)
            ix = int(round(cx + 1.12 * rx * ca))
            iy = int(round(cy + 1.12 * ry * sa))
            ox = int(round(cx + 1.40 * rx * ca))
            oy = int(round(cy + 1.40 * ry * sa))
            if not (0 <= ix < img_w and 0 <= iy < img_h and 0 <= ox < img_w and 0 <= oy < img_h):
                return False
            pb, pg, pr = int(bgr[iy, ix, 0]), int(bgr[iy, ix, 1]), int(bgr[iy, ix, 2])
            ph, ps, pv = int(hsv[iy, ix, 0]), int(hsv[iy, ix, 1]), int(hsv[iy, ix, 2])
            col_lbl, _ = classify_ring_pixel(pb, pg, pr, ph, ps, pv)
            if col_lbl == "K":
                collar_k_hits += 1
            collar_samples.append(bgr[iy, ix].astype(np.float32))
            bg_samples.append(bgr[oy, ox].astype(np.float32))

        if collar_k_hits < 11:
            return False
        collar_med = np.median(collar_samples, axis=0)
        bg_med = np.median(bg_samples, axis=0)
        # Finite outer black ring MUST differ visibly from background wall outside 1.40 R
        return float(np.linalg.norm(bg_med - collar_med)) >= 24.0

    def _extract_rectified_patch(
        self,
        bgr: Any,
        contour: Any,
        bbox: Tuple[int, int, int, int],
        expand_outer_k: bool = False,
    ) -> Tuple[Optional[Any], Tuple[float, float], float, bool]:
        """Rectify elliptical foreshortened targets into a canonical 50x50 circular patch."""
        x, y, w, h = bbox
        n = self._norm_size
        target_d = 2.0 * self._norm_radius
        k_scale = 1.25 if expand_outer_k else 1.0

        box_aspect = min(w, h) / float(max(1, max(w, h)))
        # For nearly circular contours (aspect >= 0.85), minEnclosingCircle/bbox center avoids fitEllipse 45deg bias
        if len(contour) >= 5 and box_aspect < 0.85:
            (ecx, ecy), (ma_w, ma_h), angle_deg = cv2.fitEllipse(contour)
            if math.isfinite(ecx) and math.isfinite(ecy) and ma_w > 2.0 and ma_h > 2.0:
                # +1.0 px compensates Webots contour pixel-center vs continuous pixel outer radius
                ma_w = (ma_w + 1.0) * k_scale
                ma_h = (ma_h + 1.0) * k_scale
                major = max(ma_w, ma_h)
                minor = min(ma_w, ma_h)
                aspect = minor / max(1e-6, major)
                if aspect < self.min_ellipse_aspect:
                    return None, (float(ecx), float(ecy)), aspect, False

                sx = target_d / max(4.0, ma_w)
                sy = target_d / max(4.0, ma_h)
                did_warp = aspect < 0.90

                theta = math.radians(angle_deg)
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                dst_c = (n - 1) * 0.5
                m = np.array(
                    [
                        [sx * cos_t, sx * sin_t, dst_c - sx * (cos_t * ecx + sin_t * ecy)],
                        [-sy * sin_t, sy * cos_t, dst_c - sy * (-sin_t * ecx + cos_t * ecy)],
                    ],
                    dtype=np.float32,
                )
                patch = cv2.warpAffine(
                    bgr,
                    m,
                    (n, n),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                return patch, (float(ecx), float(ecy)), aspect, did_warp

        # Circular or small contour path using centroid moments + enclosing radius
        if box_aspect < self.min_ellipse_aspect:
            return None, (x + (w - 1) * 0.5, y + (h - 1) * 0.5), box_aspect, False
        moments = cv2.moments(contour)
        if moments["m00"] > 1e-3:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx = x + (w - 1) * 0.5
            cy = y + (h - 1) * 0.5
        (_, _), c_rad = cv2.minEnclosingCircle(contour)
        cnt_area = float(cv2.contourArea(contour))
        box_fill = cnt_area / float(max(1, w * h))
        # Prevent circumscribed sqrt(2) radius blow-up on square bounding contours (e.g. texture-only frames)
        eff_rad = min(float(c_rad) + 0.5, max(w, h) * 0.52) if box_fill >= 0.85 else (float(c_rad) + 0.5)
        r_px = max(max(w, h) * 0.5, eff_rad) * k_scale
        scale = self._norm_radius / max(2.0, r_px)
        dst_c = (n - 1) * 0.5
        m = np.array(
            [
                [scale, 0.0, dst_c - scale * cx],
                [0.0, scale, dst_c - scale * cy],
            ],
            dtype=np.float32,
        )
        patch = cv2.warpAffine(bgr, m, (n, n), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return patch, (cx, cy), box_aspect, False

    def _classify_rectified_patch(
        self,
        patch_bgr: Any,
        camera_name: str,
        bbox: Tuple[int, int, int, int],
        center_xy: Tuple[float, float],
        ellipse_aspect: float,
        did_warp: bool,
        timestamp_s: float,
    ) -> CognitiveCandidateResult:
        x, y, w, h = bbox

        def _reject(
            reason: str,
            seq: str = "",
            rsum: Optional[int] = None,
            confs: Tuple[float, ...] = (),
            conf: float = 0.0,
        ) -> CognitiveCandidateResult:
            return CognitiveCandidateResult(
                accepted=False,
                report_code="",
                ring_sequence=seq,
                ring_sum=rsum,
                confidence=conf,
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=center_xy,
                apparent_height_px=max(w, h),
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                ellipse_aspect=ellipse_aspect,
                perspective_corrected=did_warp,
                ring_confidences=confs,
                rejection_reason=reason,
            )

        patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        r_outer = self._estimate_effective_outer_radius(patch_bgr)
        ring_masks = self._build_scaled_ring_masks(r_outer) or self._ring_masks
        disk_mask = (self._rr_grid <= (r_outer * 0.94)) if self._rr_grid is not None else None
        if disk_mask is not None and np.any(disk_mask):
            ref_v_peak = float(np.percentile(patch_hsv[disk_mask, 2], 90))
        else:
            ref_v_peak = float(np.percentile(patch_hsv[:, :, 2], 90))
        rings: List[str] = []
        ring_confs: List[float] = []

        for ring_idx, rmask in enumerate(ring_masks):
            pix_bgr = patch_bgr[rmask]
            pix_hsv = patch_hsv[rmask]
            if len(pix_bgr) == 0:
                return _reject(f"empty_ring_{ring_idx}")

            # Check azimuthal consistency across sectors on outer rings (0..2) to reject wall clutter
            if ring_idx <= 2 and self._sector_indices is not None:
                sec_ids = self._sector_indices[rmask]
                sector_votes: List[str] = []
                for sid in range(8):
                    sel = sec_ids == sid
                    if not np.any(sel):
                        continue
                    mb = int(np.median(pix_bgr[sel, 0]))
                    mg = int(np.median(pix_bgr[sel, 1]))
                    mr = int(np.median(pix_bgr[sel, 2]))
                    mh = int(np.median(pix_hsv[sel, 0]))
                    ms = int(np.median(pix_hsv[sel, 1]))
                    mv = int(np.median(pix_hsv[sel, 2]))
                    sc, _ = classify_ring_pixel(mb, mg, mr, mh, ms, mv, ref_v_peak=ref_v_peak)
                    sector_votes.append(sc)
                if not sector_votes:
                    return _reject(f"no_sector_samples_ring_{ring_idx}")

                # Majority sector color + full-ring median corroboration
                counts: Dict[str, int] = {}
                for sv in sector_votes:
                    counts[sv] = counts.get(sv, 0) + 1
                top_sec, top_cnt = max(counts.items(), key=lambda kv: kv[1])
                consistency = top_cnt / float(len(sector_votes))
                mb = int(np.median(pix_bgr[:, 0]))
                mg = int(np.median(pix_bgr[:, 1]))
                mr = int(np.median(pix_bgr[:, 2]))
                mh = int(np.median(pix_hsv[:, 0]))
                ms = int(np.median(pix_hsv[:, 1]))
                mv = int(np.median(pix_hsv[:, 2]))
                med_col, px_conf = classify_ring_pixel(mb, mg, mr, mh, ms, mv, ref_v_peak=ref_v_peak)
                min_req_cons = 0.50 if med_col == top_sec else 0.60
                if top_sec == "UNKNOWN" or consistency < min_req_cons:
                    return _reject(
                        f"inconsistent_ring_{ring_idx}({top_sec},{consistency:.2f})",
                        seq="".join(rings) + ("?" * (5 - len(rings))),
                    )
                label = top_sec
                if med_col != top_sec:
                    px_conf *= 0.85
                rings.append(label)
                ring_confs.append(float(0.6 * px_conf + 0.4 * consistency))
            else:
                mb = int(np.median(pix_bgr[:, 0]))
                mg = int(np.median(pix_bgr[:, 1]))
                mr = int(np.median(pix_bgr[:, 2]))
                mh = int(np.median(pix_hsv[:, 0]))
                ms = int(np.median(pix_hsv[:, 1]))
                mv = int(np.median(pix_hsv[:, 2]))
                label, px_conf = classify_ring_pixel(mb, mg, mr, mh, ms, mv, ref_v_peak=ref_v_peak)
                if label == "UNKNOWN":
                    return _reject(
                        f"unknown_inner_ring_{ring_idx}",
                        seq="".join(rings) + ("?" * (5 - len(rings))),
                    )
                rings.append(label)
                ring_confs.append(float(px_conf))

        seq = "".join(rings)
        ring_sum, report_code = decode_ring_sequence(seq)
        mean_ring_conf = float(sum(ring_confs) / max(1, len(ring_confs)))
        geom_conf = min(1.0, max(0.3, (max(w, h) / 14.0)) * (0.65 + 0.35 * ellipse_aspect))
        conf = max(0.0, min(1.0, 0.72 * mean_ring_conf + 0.28 * geom_conf))

        if not report_code or ring_sum is None:
            return _reject(
                f"invalid_ring_sum({ring_sum})",
                seq=seq,
                rsum=ring_sum,
                confs=tuple(round(c, 3) for c in ring_confs),
                conf=conf * 0.5,
            )

        if conf < self.min_confidence:
            return _reject(
                f"low_confidence({conf:.2f})",
                seq=seq,
                rsum=ring_sum,
                confs=tuple(round(c, 3) for c in ring_confs),
                conf=conf,
            )

        return CognitiveCandidateResult(
            accepted=True,
            report_code=report_code,
            ring_sequence=seq,
            ring_sum=ring_sum,
            confidence=conf,
            camera_name=camera_name,
            bbox_xywh=bbox,
            center_xy=center_xy,
            apparent_height_px=max(w, h),
            pixel_area=w * h,
            timestamp_s=timestamp_s,
            ellipse_aspect=ellipse_aspect,
            perspective_corrected=did_warp,
            ring_confidences=tuple(round(c, 3) for c in ring_confs),
            rejection_reason=None,
        )

    def detect_frame(
        self,
        frame: CapturedCameraFrame,
    ) -> Tuple[List[CognitiveCandidateResult], List[CognitiveCandidateResult]]:
        """Detect 5-ring cognitive targets on one validated BGR camera frame."""
        if not frame.valid or frame.bgr is None or np is None or cv2 is None:
            return [], []

        bgr = frame.bgr
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        chroma_mask, combined_mask = self._build_candidate_mask(bgr, hsv)

        kernel = np.ones((3, 3), dtype=np.uint8)
        closed_chroma = cv2.morphologyEx(chroma_mask, cv2.MORPH_CLOSE, kernel)
        closed_comb = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

        img_h, img_w = bgr.shape[:2]
        eff_max_dim = max(self.max_diameter_px, float(max(img_w, img_h)) * 0.90)
        # Evaluate combined (includes K boundary on teal walls) first, then chroma-only fallback
        candidate_entries: List[Tuple[Tuple[int, int, int, int], Any, bool]] = []
        for mask_img, is_combined in ((closed_comb, True), (closed_chroma, False)):
            contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                max_dim = max(w, h)
                min_dim = min(w, h)
                if max_dim < self.min_diameter_px or max_dim > eff_max_dim or min_dim < 5:
                    continue
                area = cv2.contourArea(cnt)
                if area < 24.0:
                    continue
                fill = area / float(max(1, w * h))
                if fill < 0.42:
                    continue
                # Combined contour must contain at least some chromatic energy unless pure-K test
                roi_chroma = chroma_mask[y : y + h, x : x + w]
                chroma_frac = float(np.mean(roi_chroma > 0))
                if is_combined and chroma_frac < 0.05:
                    continue
                candidate_entries.append(((int(x), int(y), int(w), int(h)), cnt, is_combined))

        accepted: List[CognitiveCandidateResult] = []
        rejected: List[CognitiveCandidateResult] = []
        seen_accepted: List[Tuple[int, int, int, int]] = []
        seen_rejected: List[Tuple[int, int, int, int]] = []

        for bbox, cnt, _is_comb in candidate_entries:
            if any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_accepted):
                continue

            bx, by, bw, bh = bbox
            touches_h_edge = (bx <= 0) or ((bx + bw) >= img_w)
            touches_v_edge = (by <= 0) or ((by + bh) >= img_h)
            touches_border = touches_h_edge or touches_v_edge
            min_dim = min(bw, bh)
            clipped_partial = (
                (touches_border and min_dim < 12)
                or (touches_h_edge and bw < 0.85 * bh)
                or (touches_v_edge and bh < 0.85 * bw)
            )
            if min_dim < self.min_minor_axis_px or clipped_partial:
                reason = (
                    f"clipped_border_partial({bw}x{bh})"
                    if clipped_partial
                    else f"insufficient_minor_width({bw}x{bh})"
                )
                if not any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_rejected):
                    seen_rejected.append(bbox)
                    rejected.append(
                        CognitiveCandidateResult(
                            accepted=False,
                            report_code="",
                            ring_sequence="",
                            ring_sum=None,
                            confidence=0.0,
                            camera_name=frame.camera_name,
                            bbox_xywh=bbox,
                            center_xy=(bx + (bw - 1) * 0.5, by + (bh - 1) * 0.5),
                            apparent_height_px=max(bw, bh),
                            pixel_area=bw * bh,
                            timestamp_s=frame.timestamp_s,
                            ellipse_aspect=min_dim / float(max(1, max(bw, bh))),
                            perspective_corrected=False,
                            ring_confidences=(),
                            rejection_reason=reason,
                        )
                    )
                continue

            patch, center_xy, aspect, did_warp = self._extract_rectified_patch(bgr, cnt, bbox)
            if patch is None:
                if not any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_rejected):
                    seen_rejected.append(bbox)
                    rejected.append(
                        CognitiveCandidateResult(
                            accepted=False,
                            report_code="",
                            ring_sequence="",
                            ring_sum=None,
                            confidence=0.0,
                            camera_name=frame.camera_name,
                            bbox_xywh=bbox,
                            center_xy=center_xy,
                            apparent_height_px=max(bbox[2], bbox[3]),
                            pixel_area=bbox[2] * bbox[3],
                            timestamp_s=frame.timestamp_s,
                            ellipse_aspect=aspect,
                            perspective_corrected=False,
                            ring_confidences=(),
                            rejection_reason=f"bad_ellipse_aspect({aspect:.2f})",
                        )
                    )
                continue

            res = self._classify_rectified_patch(
                patch_bgr=patch,
                camera_name=frame.camera_name,
                bbox=bbox,
                center_xy=center_xy,
                ellipse_aspect=aspect,
                did_warp=did_warp,
                timestamp_s=frame.timestamp_s,
            )
            # Check for finite outer Black ('K') ring collar surrounding an inner chromatic 4-ring core
            if (not res.ring_sequence.startswith("K")) and self._has_outer_black_collar(
                bgr, center_xy[0], center_xy[1], bbox[2] * 0.5, bbox[3] * 0.5
            ):
                patch_k, c_k, asp_k, warp_k = self._extract_rectified_patch(
                    bgr, cnt, bbox, expand_outer_k=True
                )
                if patch_k is not None:
                    bx, by, bw, bh = bbox
                    pad_x = max(1, int(round(bw * 0.125)))
                    pad_y = max(1, int(round(bh * 0.125)))
                    img_h, img_w = bgr.shape[:2]
                    x0 = max(0, bx - pad_x)
                    y0 = max(0, by - pad_y)
                    exp_bbox = (
                        x0,
                        y0,
                        min(img_w - x0, bw + 2 * pad_x),
                        min(img_h - y0, bh + 2 * pad_y),
                    )
                    res_k = self._classify_rectified_patch(
                        patch_bgr=patch_k,
                        camera_name=frame.camera_name,
                        bbox=exp_bbox,
                        center_xy=c_k,
                        ellipse_aspect=asp_k,
                        did_warp=warp_k,
                        timestamp_s=frame.timestamp_s,
                    )
                    if res_k.ring_sequence.startswith("K") and (
                        res_k.accepted or res_k.ring_sum is not None
                    ):
                        res = res_k
                        bbox = exp_bbox
            if res.accepted:
                seen_accepted.append(bbox)
                accepted.append(res)
            elif not any(_bbox_iou(bbox, prev) > 0.55 for prev in seen_rejected):
                seen_rejected.append(bbox)
                rejected.append(res)

        return accepted, rejected
