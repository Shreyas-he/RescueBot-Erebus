"""Phase 5B lightweight local recognition for Erebus v26.1 victim markers (H, S, U).

Verified against official Erebus v26.1 `Victim.proto` and `game/protos/textures/victim_*`:
- Erebus v26.1 renders black medical/Greek-style symbols on a 0.016 x 0.016 m white card:
  victim_harmed -> Phi ('H'), victim_stable -> Psi ('S'), victim_unharmed -> Omega ('U').
- Supports both official Erebus v26.1 symbols and canonical Latin 'H'/'S'/'U' glyph fixtures
  with CLAHE/adaptive contrast, perspective deskewing, template+margin scoring, and distractor
  rejection optimized for native 64x40 Webots frames.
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
    VICTIM_MAX_CARD_AREA_PX,
    VICTIM_MIN_CARD_AREA_PX,
    VICTIM_MIN_CARD_CONTRAST,
    VICTIM_MIN_CLASS_MARGIN,
    VICTIM_MIN_GLYPH_HEIGHT_PX,
    VICTIM_MIN_TEMPLATE_SCORE,
)

# Pre-extracted 20x20 ink masks from official game/protos/textures/victim_*_not_found.png
# Ensures standalone dist/rescue_bot_bundled.py works identically without runtime asset files.
_OFFICIAL_GLYPH_MASKS: Dict[str, Tuple[str, ...]] = {
    "H": (  # victim_harmed_not_found.png (Phi symbol -> report code 'H')
        "00000001111110000000",
        "00000000111100000000",
        "00000000011000000000",
        "00000011111111100000",
        "00011111111111111000",
        "00111000011000011110",
        "01110000011000001110",
        "11110000011000001111",
        "11100000011000000111",
        "11100000011000000111",
        "11100000011000000111",
        "11100000011000000111",
        "11110000011000001111",
        "01110000011000001110",
        "00111100011000111100",
        "00011111111111110000",
        "00000001111110000000",
        "00000000011000000000",
        "00000000111100000000",
        "00000001111110000000",
    ),
    "S": (  # victim_stable_not_found.png (Psi symbol -> report code 'S')
        "11110001111110001111",
        "01110000111100001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "01110000011000001110",
        "00111000011000011100",
        "00111000011000011100",
        "00011100011000111000",
        "00001111111111110000",
        "00000001111110000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000011000000000",
        "00000000111100000000",
        "00000001111110000000",
    ),
    "U": (  # victim_unharmed_not_found.png (Omega symbol -> report code 'U')
        "00000001111111000000",
        "00000111111111110000",
        "00001110000001111000",
        "00011100000000111000",
        "00111100000000111100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111000000000011100",
        "00111100000000111100",
        "00011100000000111000",
        "00011100000000111000",
        "00001110000001110000",
        "11000110000001100011",
        "11111111000011111111",
        "11111111000011111111",
        "11111111000011111111",
    ),
}


@dataclass(frozen=True)
class VictimCandidateResult:
    """Single victim detection or rejected candidate with scoring diagnostics."""

    accepted: bool
    report_code: str
    confidence: float
    camera_name: str
    bbox_xywh: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    apparent_height_px: int
    pixel_area: int
    timestamp_s: float
    template_family: str
    best_score: float
    second_best_score: float
    class_scores: Dict[str, float]
    card_contrast: float
    perspective_corrected: bool
    rejection_reason: Optional[str] = None


def _bits_to_array(rows: Tuple[str, ...]) -> Any:
    arr = np.array([[1.0 if ch == "1" else 0.0 for ch in r] for r in rows], dtype=np.float32)
    return arr


def _rotate_patch(patch: Any, angle_deg: float) -> Any:
    if abs(angle_deg) < 1e-3:
        return patch
    h, w = patch.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
    return cv2.warpAffine(patch, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)


def _norm_patch_for_ncc(patch: Any) -> Tuple[Any, float]:
    centered = patch - float(patch.mean())
    norm = float(np.linalg.norm(centered))
    return centered, norm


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


class VictimRecognizer:
    """Lightweight template + shape recognizer for H/S/U victim signs on native 64x40 frames."""

    def __init__(
        self,
        min_card_area_px: int = VICTIM_MIN_CARD_AREA_PX,
        max_card_area_px: int = VICTIM_MAX_CARD_AREA_PX,
        min_glyph_height_px: int = VICTIM_MIN_GLYPH_HEIGHT_PX,
        min_template_score: float = VICTIM_MIN_TEMPLATE_SCORE,
        min_class_margin: float = VICTIM_MIN_CLASS_MARGIN,
        min_card_contrast: float = VICTIM_MIN_CARD_CONTRAST,
    ) -> None:
        self.min_card_area_px = int(min_card_area_px)
        self.max_card_area_px = int(max_card_area_px)
        self.min_glyph_height_px = int(min_glyph_height_px)
        self.min_template_score = float(min_template_score)
        self.min_class_margin = float(min_class_margin)
        self.min_card_contrast = float(min_card_contrast)
        self.img_h_ctx: int = 0
        self.img_w_ctx: int = 0

        self._templates: Dict[str, List[Tuple[str, Any, float, Any]]] = {"H": [], "S": [], "U": []}
        self._negatives: List[Tuple[Any, float, Any, bool]] = []
        self._build_template_bank()

    def _register_template(self, code: str, family: str, mask20: Any) -> None:
        soft_f = np.clip(mask20.astype(np.float32), 0.0, 1.0)
        centered_s, norm_s = _norm_patch_for_ncc(soft_f)
        self._templates[code].append((family, centered_s, norm_s, soft_f))
        # Also register slightly blurred variant to match 64x40 INTER_AREA anti-aliased strokes
        blurred = cv2.GaussianBlur(soft_f, (3, 3), 0.65)
        centered_b, norm_b = _norm_patch_for_ncc(blurred)
        self._templates[code].append((family, centered_b, norm_b, blurred))

    def _build_latin_mask(self, letter: str, thickness: int = 3, font_id: Optional[int] = None) -> Any:
        canvas = np.zeros((48, 48), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX if font_id is None else font_id
        (tw, th), _ = cv2.getTextSize(letter, font, 1.35, thickness)
        org = ((48 - tw) // 2, (48 + th) // 2)
        cv2.putText(canvas, letter, org, font, 1.35, 255, thickness, cv2.LINE_AA)
        ys, xs = np.where(canvas > 100)
        crop = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        resized = cv2.resize(crop, (20, 20), interpolation=cv2.INTER_AREA)
        return (resized.astype(np.float32) / 255.0)

    def _build_template_bank(self) -> None:
        if np is None or cv2 is None:
            return

        # Family 1: Official Erebus v26.1 symbol templates (0, +-10, 180, 180+-10 deg)
        for code, rows in _OFFICIAL_GLYPH_MASKS.items():
            base = _bits_to_array(rows)
            for base_ang in (0.0, 180.0):
                for tilt in (-10.0, 0.0, 10.0):
                    rot = _rotate_patch(base, base_ang + tilt)
                    self._register_template(code, "official_symbol", rot)

        # Family 2: Clean Latin letters ('H', 'S', 'U') across common sans/duplex stroke styles
        for code in ("H", "S", "U"):
            for font_id in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
                for thickness in (3, 4):
                    latin = self._build_latin_mask(code, thickness=thickness, font_id=font_id)
                    for tilt in (-10.0, 0.0, 10.0):
                        rot = _rotate_patch(latin, tilt)
                        self._register_template(code, "latin_letter", rot)

        # Negative clutter / non-victim distractor shapes (O, X, I, T, solid square)
        for neg_char in ("O", "X", "I", "T"):
            is_circle = neg_char == "O"
            fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX) if is_circle else (cv2.FONT_HERSHEY_SIMPLEX,)
            for font_id in fonts:
                mask = self._build_latin_mask(neg_char, thickness=3, font_id=font_id)
                for variant in (np.clip(mask, 0.0, 1.0), cv2.GaussianBlur(mask, (3, 3), 0.65)):
                    c, n = _norm_patch_for_ncc(variant.astype(np.float32))
                    self._negatives.append((c, n, variant.astype(np.float32), is_circle))
        solid = np.ones((20, 20), dtype=np.float32)
        c, n = _norm_patch_for_ncc(solid)
        self._negatives.append((c, n, solid, False))

    def _score_patch(
        self,
        ink20: Any,
    ) -> Tuple[str, str, float, float, Dict[str, float], float]:
        """Match normalized 20x20 binary glyph against H/S/U template banks and distractors."""
        # Evaluate on soft contrast-normalized glyph (preserves thin strokes at 10-15 px card size)
        soft_cand = np.clip(ink20.astype(np.float32), 0.0, 1.0)
        c_cand, norm_cand = _norm_patch_for_ncc(soft_cand)
        if norm_cand < 1e-4:
            return "", "none", 0.0, 0.0, {"H": 0.0, "S": 0.0, "U": 0.0}, 1.0

        best_per_class: Dict[str, float] = {"H": 0.0, "S": 0.0, "U": 0.0}
        family_per_class: Dict[str, str] = {"H": "none", "S": "none", "U": "none"}

        cand_sum = float(soft_cand.sum())
        for code, bank in self._templates.items():
            for family, tmpl_c, tmpl_n, tmpl_soft in bank:
                if tmpl_n < 1e-4:
                    continue
                ncc = float(np.sum(c_cand * tmpl_c)) / (norm_cand * tmpl_n)
                inter = float(np.sum(np.minimum(soft_cand, tmpl_soft)))
                denom = cand_sum + float(tmpl_soft.sum())
                f1 = (2.0 * inter / denom) if denom > 0 else 0.0
                combined = 0.68 * max(0.0, ncc) + 0.32 * f1
                if combined > best_per_class[code]:
                    best_per_class[code] = combined
                    family_per_class[code] = family

        # Negative clutter; reject closed 'O' (top AND bottom arches closed with hollow center) vs 'Omega'/'U'
        center_core = float(soft_cand[6:14, 7:13].mean())
        center_stem_density = float(soft_cand[5:15, 7:13].mean())
        top_center = float(soft_cand[0:4, 7:13].mean())
        bot_center = float(soft_cand[16:20, 7:13].mean())
        bot_wings = 0.5 * (float(soft_cand[15:20, 0:6].mean()) + float(soft_cand[15:20, 14:20].mean()))
        psi_prongs = 0.5 * (float(soft_cand[0:4, 0:4].mean()) + float(soft_cand[0:4, 16:20].mean()))
        closed_loop_o = (center_core < 0.24) and (top_center >= 0.42) and (bot_center >= 0.42)

        # Lightweight physical stroke-topology adjustment (bounded +-0.07) resolving Phi/Psi/Omega flips
        best_per_class["H"] += 0.05 * min(1.0, center_stem_density * 1.4) + 0.03 * min(1.0, top_center * 1.5) - 0.04 * bot_wings
        best_per_class["S"] += 0.05 * min(1.0, center_stem_density * 1.4) + 0.05 * psi_prongs - 0.05 * bot_wings
        best_per_class["U"] += 0.05 * bot_wings - 0.04 * center_core - (0.04 if bot_center >= 0.52 and top_center >= 0.45 else 0.0)

        neg_best = 0.0
        circle_best = 0.0
        for neg_c, neg_n, neg_bin, is_circle in self._negatives:
            # Never let closed 'O' reject genuine open-bottom 'Omega' or open-top Latin 'U'
            if is_circle and (center_stem_density >= 0.28 or not closed_loop_o):
                continue
            if neg_n < 1e-4:
                continue
            ncc = float(np.sum(c_cand * neg_c)) / (norm_cand * neg_n)
            inter = float(np.sum(np.minimum(soft_cand, neg_bin)))
            denom = cand_sum + float(neg_bin.sum())
            f1 = (2.0 * inter / denom) if denom > 0 else 0.0
            score_val = 0.68 * max(0.0, ncc) + 0.32 * f1
            if is_circle:
                circle_best = max(circle_best, score_val)
            else:
                neg_best = max(neg_best, score_val)
        # Penalize closed circular 'O' distractors that lack both stem and open bottom/top gap
        if closed_loop_o and bot_wings < 0.45:
            circle_best = max(circle_best, 0.78)
        eff_neg = max(neg_best, circle_best + (0.04 if circle_best > 0.0 else 0.0))

        ranked = sorted(best_per_class.items(), key=lambda kv: kv[1], reverse=True)
        top_code, top_score = ranked[0]
        second_score = ranked[1][1]
        return top_code, family_per_class[top_code], top_score, second_score, best_per_class, eff_neg

    def _order_quad_points(self, pts: Any) -> Any:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        rect[0] = pts[int(np.argmin(s))]
        rect[2] = pts[int(np.argmax(s))]
        rect[1] = pts[int(np.argmin(diff))]
        rect[3] = pts[int(np.argmax(diff))]
        return rect

    def _rectify_card_roi(
        self,
        gray_roi: Any,
        contour: Optional[Any],
        origin_xy: Tuple[int, int],
    ) -> Tuple[Any, bool]:
        """Perspective-warp 4-corner white card into canonical square when quad is reliable."""
        if contour is None or gray_roi.size == 0:
            return gray_roi, False
        peri = cv2.arcLength(contour, True)
        if peri < 16.0:
            return gray_roi, False
        approx = cv2.approxPolyDP(contour, 0.06 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            return gray_roi, False

        pts = approx.reshape(4, 2).astype(np.float32)
        pts[:, 0] -= float(origin_xy[0])
        pts[:, 1] -= float(origin_xy[1])
        ordered = self._order_quad_points(pts)
        # Ensure quad spans significant non-degenerate edges
        w_top = float(np.linalg.norm(ordered[1] - ordered[0]))
        h_left = float(np.linalg.norm(ordered[3] - ordered[0]))
        if min(w_top, h_left) < 5.0:
            return gray_roi, False
        side = max(24, int(round(max(w_top, h_left) * 2.0)))
        dst = np.array([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]], dtype=np.float32)
        mat = cv2.getPerspectiveTransform(ordered, dst)
        warped = cv2.warpPerspective(gray_roi, mat, (side, side), flags=cv2.INTER_LINEAR)
        return warped, True

    def _classify_card_patch(
        self,
        patch_gray: Any,
        patch_hsv: Any,
        camera_name: str,
        bbox: Tuple[int, int, int, int],
        timestamp_s: float,
        perspective_corrected: bool,
    ) -> VictimCandidateResult:
        x, y, w, h = bbox
        cx = x + (w - 1) * 0.5
        cy = y + (h - 1) * 0.5

        def _reject(reason: str, conf: float = 0.0, contrast: float = 0.0) -> VictimCandidateResult:
            return VictimCandidateResult(
                accepted=False,
                report_code="",
                confidence=conf,
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family="none",
                best_score=0.0,
                second_best_score=0.0,
                class_scores={"H": 0.0, "S": 0.0, "U": 0.0},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=reason,
            )

        if patch_gray.size == 0 or w < 5 or h < 5:
            return _reject("card_too_small")

        # Reject cognitive targets or colorful walls via saturation check
        sat_ratio = float(np.mean(patch_hsv[:, :, 1] >= 100))
        if sat_ratio > 0.22:
            return _reject("high_color_saturation")

        # Reject unenclosed floor/trap corner step-edges (e.g. bright floor triangle meeting dark border)
        # Real Erebus victim signs frame dark ink inside a neutral bright card with >=3 bright sides.
        if (
            self.img_h_ctx > 0
            and (y + h) >= self.img_h_ctx
            and y >= int(self.img_h_ctx * 0.72)
            and min(w, h) <= 10
        ):
            return _reject("bottom_floor_corner_artifact")

        # Measure interior white card background vs foreground ink contrast
        p10 = float(np.percentile(patch_gray, 10))
        p85 = float(np.percentile(patch_gray, 85))
        contrast = p85 - p10
        if contrast < self.min_card_contrast:
            return _reject("low_internal_contrast", contrast=contrast)
        if p85 < 85.0:
            return _reject("card_too_dark", contrast=contrast)

        # Require card corners / margins not to split cleanly along a wall-floor diagonal shadow
        if min(patch_gray.shape[:2]) >= 8 and self.img_w_ctx > 0:
            c_vals = [
                float(patch_gray[0, 0]),
                float(patch_gray[0, -1]),
                float(patch_gray[-1, 0]),
                float(patch_gray[-1, -1]),
            ]
            bright_corners = sum(1 for cv in c_vals if cv >= (p10 + 0.45 * contrast))
            if bright_corners <= 1 and (x <= 1 or y <= 1 or (x + w) >= (self.img_w_ctx - 1) or (y + h) >= (self.img_h_ctx - 1)):
                return _reject("diagonal_corner_glint", contrast=contrast)

        # Reject unenclosed bipartite diagonal corner edges touching frame boundaries
        if self.img_w_ctx > 0 and (x <= 0 or y <= 0 or (x + w) >= self.img_w_ctx or (y + h) >= self.img_h_ctx):
            edge_medians = (
                float(np.median(patch_gray[0, :])),
                float(np.median(patch_gray[-1, :])),
                float(np.median(patch_gray[:, 0])),
                float(np.median(patch_gray[:, -1])),
            )
            bright_threshold = p10 + 0.50 * contrast
            bright_edges = sum(1 for em in edge_medians if em >= bright_threshold)
            if bright_edges < 2:
                return _reject("unenclosed_border_step_edge", contrast=contrast)
            # Bottom-left/bottom-right floor wedge: touches BOTH bottom and side borders with dark top edge
            touches_bottom = (y + h) >= self.img_h_ctx
            touches_side = (x <= 0) or ((x + w) >= self.img_w_ctx)
            if (
                touches_bottom
                and touches_side
                and y >= int(self.img_h_ctx * 0.60)
                and edge_medians[0] < bright_threshold
                and bright_edges < 3
            ):
                return _reject("bottom_corner_wedge_artifact", contrast=contrast)

        # Contrast-stretch ROI and fuse mild local adaptive thresholding for varying illumination
        norm_gray = np.clip((patch_gray.astype(np.float32) - p10) * (255.0 / max(1.0, contrast)), 0.0, 255.0)
        thr_val = 255.0 * 0.48
        global_ink = norm_gray < thr_val
        if min(patch_gray.shape[:2]) >= 12:
            norm_u8 = np.clip(norm_gray, 0, 255).astype(np.uint8)
            blk = max(5, ((min(norm_u8.shape[:2]) // 2) | 1))
            adapt = cv2.adaptiveThreshold(
                norm_u8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 10
            ) > 0
            ink_mask = np.logical_or(global_ink, np.logical_and(adapt, norm_gray < 255.0 * 0.60)).astype(np.uint8)
        else:
            ink_mask = global_ink.astype(np.uint8)

        # Trim 1-px outer border only when card margin clearly touches darker wall outside
        ih, iw = ink_mask.shape
        if ih >= 8 and iw >= 8:
            border_dark = (
                float(np.mean(ink_mask[0, :]))
                + float(np.mean(ink_mask[-1, :]))
                + float(np.mean(ink_mask[:, 0]))
                + float(np.mean(ink_mask[:, -1]))
            ) * 0.25
            if border_dark > 0.45:
                ink_mask = ink_mask[1:-1, 1:-1]

        ink_ratio = float(np.mean(ink_mask > 0))
        if ink_ratio < 0.08 or ink_ratio > 0.72:
            return _reject(f"invalid_ink_density({ink_ratio:.2f})", contrast=contrast)

        ys, xs = np.where(ink_mask > 0)
        if len(ys) < 6:
            return _reject("insufficient_ink_pixels", contrast=contrast)

        gy0, gy1 = int(ys.min()), int(ys.max())
        gx0, gx1 = int(xs.min()), int(xs.max())
        gh = gy1 - gy0 + 1
        gw = gx1 - gx0 + 1
        if gh < self.min_glyph_height_px or gw < 3:
            return _reject("glyph_too_small", contrast=contrast)
        glyph_aspect = gw / float(max(1, gh))
        if glyph_aspect < 0.35 or glyph_aspect > 2.2:
            return _reject(f"bad_glyph_aspect({glyph_aspect:.2f})", contrast=contrast)

        crop = ink_mask[gy0 : gy1 + 1, gx0 : gx1 + 1].astype(np.float32)
        # Aspect-preserving square pad before 20x20 normalization
        side = max(gh, gw)
        sq = np.zeros((side, side), dtype=np.float32)
        y_off = (side - gh) // 2
        x_off = (side - gw) // 2
        sq[y_off : y_off + gh, x_off : x_off + gw] = crop
        ink20 = cv2.resize(sq, (20, 20), interpolation=cv2.INTER_AREA)

        code, family, best_s, second_s, scores, neg_s = self._score_patch(ink20)
        margin = best_s - second_s

        if not code or best_s < self.min_template_score:
            return VictimCandidateResult(
                accepted=False,
                report_code=code,
                confidence=float(best_s),
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family=family,
                best_score=float(best_s),
                second_best_score=float(second_s),
                class_scores={k: round(float(v), 4) for k, v in scores.items()},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=f"low_template_score({best_s:.2f})",
            )

        if neg_s > best_s:
            return VictimCandidateResult(
                accepted=False,
                report_code="",
                confidence=float(best_s * 0.5),
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family=family,
                best_score=float(best_s),
                second_best_score=float(second_s),
                class_scores={k: round(float(v), 4) for k, v in scores.items()},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=f"distractor_match({neg_s:.2f}>={best_s:.2f})",
            )

        if margin < self.min_class_margin:
            return VictimCandidateResult(
                accepted=False,
                report_code=code,
                confidence=float(best_s * 0.7),
                camera_name=camera_name,
                bbox_xywh=bbox,
                center_xy=(cx, cy),
                apparent_height_px=h,
                pixel_area=w * h,
                timestamp_s=timestamp_s,
                template_family=family,
                best_score=float(best_s),
                second_best_score=float(second_s),
                class_scores={k: round(float(v), 4) for k, v in scores.items()},
                card_contrast=contrast,
                perspective_corrected=perspective_corrected,
                rejection_reason=f"ambiguous_class(margin={margin:.3f})",
            )

        contrast_factor = min(1.0, contrast / 120.0)
        margin_factor = min(1.0, margin / 0.18)
        conf = max(0.0, min(1.0, 0.62 * best_s + 0.23 * margin_factor + 0.15 * contrast_factor))
        return VictimCandidateResult(
            accepted=True,
            report_code=code,
            confidence=conf,
            camera_name=camera_name,
            bbox_xywh=bbox,
            center_xy=(cx, cy),
            apparent_height_px=h,
            pixel_area=w * h,
            timestamp_s=timestamp_s,
            template_family=family,
            best_score=float(best_s),
            second_best_score=float(second_s),
            class_scores={k: round(float(v), 4) for k, v in scores.items()},
            card_contrast=contrast,
            perspective_corrected=perspective_corrected,
            rejection_reason=None,
        )

    def detect_frame(
        self,
        frame: CapturedCameraFrame,
    ) -> Tuple[List[VictimCandidateResult], List[VictimCandidateResult]]:
        """Detect victim candidates on one validated BGR camera frame."""
        if not frame.valid or frame.bgr is None or np is None or cv2 is None:
            return [], []

        bgr = frame.bgr
        img_h, img_w = bgr.shape[:2]
        self.img_h_ctx = img_h
        self.img_w_ctx = img_w
        eff_max_area = max(self.max_card_area_px, int(img_w * img_h * 0.45))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        # Light neutral card mask closed 3x3 so dark glyph strokes stay inside the card blob
        card_mask = ((hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 85)).astype(np.uint8) * 255
        kernel = np.ones((3, 3), dtype=np.uint8)
        card_closed = cv2.morphologyEx(card_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(card_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes: List[Tuple[Tuple[int, int, int, int], Optional[Any]]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if area < self.min_card_area_px or area > eff_max_area:
                continue
            aspect = w / float(max(1, h))
            if aspect < 0.42 or aspect > 2.0:
                continue
            # Ignore full-width white floor strips touching bottom horizon
            if w > int(img_w * 0.72) and y > int(img_h * 0.55):
                continue
            raw_boxes.append(((int(x), int(y), int(w), int(h)), cnt))

        # Tight-crop fallback: when a whole test fixture is a cropped white sign card
        if not raw_boxes and img_w <= 48 and img_h <= 48:
            raw_boxes.append(((0, 0, img_w, img_h), None))

        accepted: List[VictimCandidateResult] = []
        rejected: List[VictimCandidateResult] = []
        seen_boxes: List[Tuple[int, int, int, int]] = []

        for (x, y, w, h), cnt in raw_boxes:
            if any(_bbox_iou((x, y, w, h), prev) > 0.45 for prev in seen_boxes):
                continue
            seen_boxes.append((x, y, w, h))

            roi_gray = gray[y : y + h, x : x + w]
            roi_hsv = hsv[y : y + h, x : x + w]
            warped_gray, did_warp = self._rectify_card_roi(roi_gray, cnt, (x, y))
            eval_gray = warped_gray if did_warp else roi_gray
            # Keep same HSV crop when perspective-warping grayscale; saturation check is card-level
            res = self._classify_card_patch(
                patch_gray=eval_gray,
                patch_hsv=roi_hsv,
                camera_name=frame.camera_name,
                bbox=(x, y, w, h),
                timestamp_s=frame.timestamp_s,
                perspective_corrected=did_warp,
            )
            if res.accepted:
                accepted.append(res)
            else:
                rejected.append(res)

        return accepted, rejected
