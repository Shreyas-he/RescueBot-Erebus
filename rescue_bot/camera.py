"""Hardware-agnostic Webots camera acquisition and validation for Erebus v26.1."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

from rescue_bot.config import (
    CAMERA_CUSTOM_2CAM_YAW_DEG,
    CAMERA_DEFAULT_FOV_RAD,
    CAMERA_DEFAULT_NEAR_M,
    CAMERA_DEFAULT_SAMPLING_PERIOD_MS,
    CAMERA_DEFAULT_YAW_DEG,
)


@dataclass(frozen=True)
class CameraMetadata:
    """Static camera geometry and Webots acquisition configuration."""

    name: str
    width: int
    height: int
    fov_rad: float
    fov_deg: float
    near_m: float
    sampling_period_ms: int
    yaw_offset_deg: float
    yaw_offset_rad: float
    expected_buffer_bytes: int


@dataclass(frozen=True)
class CapturedCameraFrame:
    """Validated camera frame converted into an OpenCV-compatible BGR view."""

    camera_name: str
    width: int
    height: int
    timestamp_s: float
    fov_rad: float
    yaw_offset_rad: float
    bgra: Optional[Any]
    bgr: Optional[Any]
    valid: bool
    error: Optional[str] = None

    def bgr_contiguous(self) -> Optional[Any]:
        """Return a contiguous (H, W, 3) uint8 BGR array only when explicitly requested."""
        if not self.valid or self.bgr is None or np is None:
            return None
        return np.ascontiguousarray(self.bgr)


def validate_camera_buffer(raw: Any, width: int, height: int) -> Tuple[bool, Optional[str]]:
    """Validate raw Webots Camera.getImage() dimensions and byte payload size."""
    if width <= 0 or height <= 0:
        return False, f"invalid_dimensions({width}x{height})"
    if raw is None:
        return False, "empty_buffer(None)"
    try:
        mv = memoryview(raw)
        byte_len = len(mv)
    except TypeError:
        return False, f"unsupported_buffer_type({type(raw).__name__})"

    if byte_len == 0:
        return False, "empty_buffer"
    expected = int(width) * int(height) * 4
    if byte_len != expected:
        return False, f"invalid_buffer_size(got={byte_len},expected={expected})"
    return True, None


def decode_webots_bgra(
    raw: Any,
    width: int,
    height: int,
    copy_data: bool = False,
) -> Tuple[Optional[Any], Optional[Any], Optional[str]]:
    """Convert raw Webots BGRA buffer into (bgra, bgr) uint8 NumPy views without redundant copies."""
    ok, err = validate_camera_buffer(raw, width, height)
    if not ok:
        return None, None, err
    if np is None:
        return None, None, "numpy_unavailable"

    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        if copy_data:
            arr = arr.copy()
        bgra = arr.reshape((int(height), int(width), 4))
        bgr = bgra[:, :, :3]
        if bgr.ndim != 3 or bgr.shape != (int(height), int(width), 3) or bgr.dtype != np.uint8:
            return None, None, f"invalid_decoded_shape({getattr(bgr, 'shape', None)})"
        return bgra, bgr, None
    except Exception as exc:
        return None, None, f"decode_error({exc})"


def resolve_camera_yaw_deg(
    camera_name: str,
    discovered_names: Iterable[str],
    profile: str,
    overrides_deg: Optional[Dict[str, float]] = None,
) -> float:
    """Resolve optical forward yaw angle (deg, FLU CCW positive) for default and custom profiles."""
    if overrides_deg and camera_name in overrides_deg:
        return float(overrides_deg[camera_name])
    names = set(discovered_names)
    has_centre = "camera_centre" in names or "camera_center" in names
    if profile != "default_epuck" and not has_centre and camera_name in CAMERA_CUSTOM_2CAM_YAW_DEG:
        return float(CAMERA_CUSTOM_2CAM_YAW_DEG[camera_name])
    return float(CAMERA_DEFAULT_YAW_DEG.get(camera_name, 0.0))


class CameraAcquisition:
    """Discovers permitted vision cameras, validates frames, and handles headless debug saving."""

    def __init__(
        self,
        hal: Any,
        sampling_period_ms: int = CAMERA_DEFAULT_SAMPLING_PERIOD_MS,
        yaw_overrides_deg: Optional[Dict[str, float]] = None,
        enable_on_init: bool = True,
    ) -> None:
        self.hal = hal
        base_dt = max(1, int(getattr(hal, "time_step", CAMERA_DEFAULT_SAMPLING_PERIOD_MS)))
        req_period = max(base_dt, int(sampling_period_ms))
        self.sampling_period_ms: int = req_period
        self._yaw_overrides_deg = dict(yaw_overrides_deg) if yaw_overrides_deg else {}
        self._metadata: Dict[str, CameraMetadata] = {}
        self._warned_errors: Dict[str, str] = {}

        self._discover_and_configure(enable_on_init=enable_on_init)

    def _safe_float_attr(self, cam: Any, method_name: str, default: float) -> float:
        fn = getattr(cam, method_name, None)
        if not callable(fn):
            return default
        try:
            val = float(fn())
            return val if math.isfinite(val) and val > 0.0 else default
        except Exception:
            return default

    def _safe_int_attr(self, cam: Any, method_name: str, default: int) -> int:
        fn = getattr(cam, method_name, None)
        if not callable(fn):
            return default
        try:
            val = int(fn())
            return val if val > 0 else default
        except Exception:
            return default

    def _discover_and_configure(self, enable_on_init: bool) -> None:
        raw_cameras: Dict[str, Any] = dict(getattr(self.hal, "cameras", {}) or {})
        names = sorted(raw_cameras.keys())
        profile = str(getattr(getattr(self.hal, "capabilities", None), "profile", "default_epuck"))

        for name in names:
            cam = raw_cameras[name]
            if cam is None:
                continue

            if enable_on_init and hasattr(cam, "enable"):
                try:
                    current_period = self._safe_int_attr(cam, "getSamplingPeriod", 0)
                    if current_period != self.sampling_period_ms:
                        cam.enable(self.sampling_period_ms)
                except Exception as exc:
                    self.hal.logger.warn(
                        f"Camera '{name}' enable({self.sampling_period_ms}ms) failed: {exc}"
                    )
                    continue

            width = self._safe_int_attr(cam, "getWidth", 0)
            height = self._safe_int_attr(cam, "getHeight", 0)
            if width <= 0 or height <= 0:
                self.hal.logger.warn(f"Camera '{name}' ignored: invalid dimensions {width}x{height}.")
                continue

            fov_rad = self._safe_float_attr(cam, "getFov", CAMERA_DEFAULT_FOV_RAD)
            near_m = self._safe_float_attr(cam, "getNear", CAMERA_DEFAULT_NEAR_M)
            period = self._safe_int_attr(cam, "getSamplingPeriod", self.sampling_period_ms)
            yaw_deg = resolve_camera_yaw_deg(name, names, profile, self._yaw_overrides_deg)

            self._metadata[name] = CameraMetadata(
                name=name,
                width=width,
                height=height,
                fov_rad=fov_rad,
                fov_deg=math.degrees(fov_rad),
                near_m=near_m,
                sampling_period_ms=period,
                yaw_offset_deg=yaw_deg,
                yaw_offset_rad=math.radians(yaw_deg),
                expected_buffer_bytes=width * height * 4,
            )

    @property
    def camera_names(self) -> List[str]:
        return sorted(self._metadata.keys())

    @property
    def has_cameras(self) -> bool:
        return len(self._metadata) > 0

    def get_metadata(self, camera_name: str) -> Optional[CameraMetadata]:
        return self._metadata.get(camera_name)

    def all_metadata(self) -> Dict[str, CameraMetadata]:
        return dict(self._metadata)

    def capture_diagnostic(
        self,
        camera_name: str,
        timestamp_s: Optional[float] = None,
        copy_data: bool = False,
    ) -> Optional[CapturedCameraFrame]:
        """Acquire and validate a frame, returning validation diagnostics on buffer failures."""
        meta = self._metadata.get(camera_name)
        cam = (getattr(self.hal, "cameras", {}) or {}).get(camera_name)
        if meta is None or cam is None:
            return None

        ts = float(self.hal.get_time()) if timestamp_s is None else float(timestamp_s)
        try:
            raw = cam.getImage()
        except Exception as exc:
            return CapturedCameraFrame(
                camera_name=camera_name,
                width=meta.width,
                height=meta.height,
                timestamp_s=ts,
                fov_rad=meta.fov_rad,
                yaw_offset_rad=meta.yaw_offset_rad,
                bgra=None,
                bgr=None,
                valid=False,
                error=f"getImage_exception({exc})",
            )

        bgra, bgr, err = decode_webots_bgra(raw, meta.width, meta.height, copy_data=copy_data)
        return CapturedCameraFrame(
            camera_name=camera_name,
            width=meta.width,
            height=meta.height,
            timestamp_s=ts,
            fov_rad=meta.fov_rad,
            yaw_offset_rad=meta.yaw_offset_rad,
            bgra=bgra,
            bgr=bgr,
            valid=(err is None),
            error=err,
        )

    def capture(
        self,
        camera_name: str,
        timestamp_s: Optional[float] = None,
        copy_data: bool = False,
    ) -> Optional[CapturedCameraFrame]:
        """Acquire a validated frame, returning None cleanly if the camera or frame is invalid."""
        frame = self.capture_diagnostic(camera_name, timestamp_s=timestamp_s, copy_data=copy_data)
        if frame is None:
            return None
        if not frame.valid:
            err_key = f"{camera_name}:{frame.error}"
            if self._warned_errors.get(camera_name) != err_key:
                self._warned_errors[camera_name] = err_key
                self.hal.logger.warn(f"Camera '{camera_name}' frame invalid: {frame.error}")
            return None
        self._warned_errors.pop(camera_name, None)
        return frame

    def capture_all(
        self,
        timestamp_s: Optional[float] = None,
        copy_data: bool = False,
    ) -> Dict[str, CapturedCameraFrame]:
        """Acquire valid frames from all discovered vision cameras."""
        ts = float(self.hal.get_time()) if timestamp_s is None else float(timestamp_s)
        frames: Dict[str, CapturedCameraFrame] = {}
        for name in self.camera_names:
            frame = self.capture(name, timestamp_s=ts, copy_data=copy_data)
            if frame is not None:
                frames[name] = frame
        return frames

    @staticmethod
    def save_debug_frame(
        frame: CapturedCameraFrame,
        out_dir: Path,
        sample_index: int,
    ) -> Optional[Path]:
        """Write a captured BGR frame headlessly to PNG (no OpenCV GUI windows required)."""
        if not frame.valid or frame.bgr is None or cv2 is None:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        ts_ms = max(0, int(round(frame.timestamp_s * 1000.0)))
        safe_name = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in frame.camera_name)
        target = out_dir / f"{safe_name}_s{int(sample_index):03d}_t{ts_ms:06d}ms.png"
        ok = bool(cv2.imwrite(str(target), frame.bgr))
        return target if ok else None
