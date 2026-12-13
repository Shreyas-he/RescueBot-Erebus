"""Focused automated tests for Phase 5A camera acquisition, validation, and verification mode."""

from pathlib import Path
import shutil
import unittest

import cv2
import numpy as np

from rescue_bot.camera import (
    CameraAcquisition,
    decode_webots_bgra,
    validate_camera_buffer,
)
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import AUTO_LOP_STATIONARY_LIMIT_S, RobotParameters
from rescue_bot.hal import RobotHAL
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase5_camera_test
from rescue_bot.perception import PerceptionPipelineStub
from rescue_bot.sensors import SensorSuite


class _MockDevice:
    def __init__(self, name: str) -> None:
        self.name = name
        self.enabled_periods: list[int] = []

    def getName(self) -> str:
        return self.name

    def enable(self, period_ms: int) -> None:
        self.enabled_periods.append(int(period_ms))


class _MockMotor(_MockDevice):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.velocities: list[float] = []

    def setPosition(self, _pos: float) -> None:
        pass

    def setVelocity(self, vel: float) -> None:
        self.velocities.append(float(vel))

    def getMaxVelocity(self) -> float:
        return 6.28


class _MockCamera(_MockDevice):
    def __init__(
        self,
        name: str,
        width: int,
        height: int,
        bgra: bytes | None,
        fov: float = 0.84,
        near: float = 0.0045,
    ) -> None:
        super().__init__(name)
        self.width = width
        self.height = height
        self.bgra = bgra
        self.fov = fov
        self.near = near

    def getWidth(self) -> int:
        return self.width

    def getHeight(self) -> int:
        return self.height

    def getFov(self) -> float:
        return self.fov

    def getNear(self) -> float:
        return self.near

    def getSamplingPeriod(self) -> int:
        return self.enabled_periods[-1] if self.enabled_periods else 0

    def getImage(self):
        return self.bgra


class _MockEmitter(_MockDevice):
    def __init__(self, name: str = "emitter") -> None:
        super().__init__(name)
        self.packets: list[bytes] = []

    def send(self, data: bytes) -> int:
        self.packets.append(bytes(data))
        return 1


class _MockRobot:
    def __init__(self, devices: dict[str, object], dt_ms: int = 32) -> None:
        self.devices = dict(devices)
        self.dt_ms = dt_ms
        self.sim_time = 0.0
        self.step_count = 0

    def getBasicTimeStep(self) -> int:
        return self.dt_ms

    def getTime(self) -> float:
        return self.sim_time

    def step(self, dt_ms: int) -> int:
        self.step_count += 1
        self.sim_time += dt_ms / 1000.0
        return 0


def _make_bgra_bytes(width: int, height: int, b: int, g: int, r: int, a: int = 255) -> bytes:
    pixel = bytes((b, g, r, a))
    return pixel * (width * height)


class Phase5ACameraTests(unittest.TestCase):
    def test_camera_discovery_default_epuck_and_custom_profiles(self) -> None:
        bgra_3cam = _make_bgra_bytes(64, 40, 10, 20, 30)
        epuck_devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "camera_left": _MockCamera("camera_left", 64, 40, bgra_3cam),
            "camera_centre": _MockCamera("camera_centre", 64, 40, bgra_3cam),
            "camera_right": _MockCamera("camera_right", 64, 40, bgra_3cam),
        }
        hal_epuck = RobotHAL(
            robot=_MockRobot(epuck_devs),
            params=RobotParameters(),
            logger=RobotLogger(level="ERROR"),
        )
        acq_epuck = CameraAcquisition(hal_epuck)
        self.assertEqual(acq_epuck.camera_names, ["camera_centre", "camera_left", "camera_right"])
        self.assertAlmostEqual(acq_epuck.get_metadata("camera_left").yaw_offset_deg, 30.0)
        self.assertAlmostEqual(acq_epuck.get_metadata("camera_centre").yaw_offset_deg, 0.0)
        self.assertAlmostEqual(acq_epuck.get_metadata("camera_right").yaw_offset_deg, -30.0)

        bgra_2cam = _make_bgra_bytes(64, 64, 40, 50, 60)
        custom_devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "lidar": _MockDevice("lidar"),
            "camera_left": _MockCamera("camera_left", 64, 64, bgra_2cam),
            "camera_right": _MockCamera("camera_right", 64, 64, bgra_2cam),
        }
        hal_custom = RobotHAL(
            robot=_MockRobot(custom_devs),
            params=RobotParameters(),
            logger=RobotLogger(level="ERROR"),
        )
        acq_custom = CameraAcquisition(hal_custom)
        self.assertEqual(acq_custom.camera_names, ["camera_left", "camera_right"])
        self.assertAlmostEqual(acq_custom.get_metadata("camera_left").yaw_offset_deg, 25.0)
        self.assertAlmostEqual(acq_custom.get_metadata("camera_right").yaw_offset_deg, -25.0)
        self.assertEqual(acq_custom.get_metadata("camera_left").expected_buffer_bytes, 64 * 64 * 4)

    def test_missing_cameras_handled_gracefully(self) -> None:
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
        }
        hal = RobotHAL(robot=_MockRobot(devs), logger=RobotLogger(level="ERROR"))
        acq = CameraAcquisition(hal)
        self.assertFalse(acq.has_cameras)
        self.assertEqual(acq.camera_names, [])
        self.assertIsNone(acq.capture("camera_centre"))
        self.assertEqual(acq.capture_all(), {})

    def test_webots_bgra_conversion_preserves_bgr_channels_without_redundant_copy(self) -> None:
        # Webots BGRA pixel ordering: B=12, G=88, R=210, A=255
        raw = _make_bgra_bytes(64, 40, b=12, g=88, r=210, a=255)
        bgra, bgr, err = decode_webots_bgra(raw, 64, 40, copy_data=False)
        self.assertIsNone(err)
        self.assertIsNotNone(bgra)
        self.assertIsNotNone(bgr)
        self.assertEqual(bgr.shape, (40, 64, 3))
        self.assertEqual(bgr.dtype, np.uint8)
        self.assertTrue(np.shares_memory(bgra, bgr))
        self.assertEqual(tuple(int(v) for v in bgr[0, 0]), (12, 88, 210))

    def test_invalid_camera_buffer_handling(self) -> None:
        for bad_raw, w, h, expected_err_prefix in (
            (None, 64, 40, "empty_buffer"),
            (b"", 64, 40, "empty_buffer"),
            (b"\x01\x02\x03", 64, 40, "invalid_buffer_size"),
            (b"\x00" * (64 * 40 * 4), 0, 40, "invalid_dimensions"),
        ):
            ok, err = validate_camera_buffer(bad_raw, w, h)
            self.assertFalse(ok)
            self.assertIsNotNone(err)
            self.assertTrue(err.startswith(expected_err_prefix), msg=f"got {err}")

        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "camera_centre": _MockCamera("camera_centre", 64, 40, b"\x00\x01\x02"),
        }
        hal = RobotHAL(robot=_MockRobot(devs), logger=RobotLogger(level="ERROR"))
        acq = CameraAcquisition(hal)
        diag = acq.capture_diagnostic("camera_centre")
        self.assertIsNotNone(diag)
        self.assertFalse(diag.valid)
        self.assertIn("invalid_buffer_size", diag.error or "")
        self.assertIsNone(acq.capture("camera_centre"))
        # SensorSuite compatibility should also reject corrupt buffers safely
        self.assertIsNone(SensorSuite(hal).read_camera("camera_centre"))

    def test_multiple_camera_capture_all(self) -> None:
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "camera_left": _MockCamera("camera_left", 32, 32, _make_bgra_bytes(32, 32, 255, 0, 0)),
            "camera_centre": _MockCamera("camera_centre", 64, 40, _make_bgra_bytes(64, 40, 0, 255, 0)),
            "camera_right": _MockCamera("camera_right", 32, 32, _make_bgra_bytes(32, 32, 0, 0, 255)),
        }
        hal = RobotHAL(robot=_MockRobot(devs), logger=RobotLogger(level="ERROR"))
        acq = CameraAcquisition(hal)
        frames = acq.capture_all(timestamp_s=0.5)
        self.assertEqual(sorted(frames.keys()), ["camera_centre", "camera_left", "camera_right"])
        self.assertEqual(tuple(int(v) for v in frames["camera_left"].bgr[0, 0]), (255, 0, 0))
        self.assertEqual(tuple(int(v) for v in frames["camera_centre"].bgr[0, 0]), (0, 255, 0))
        self.assertEqual(tuple(int(v) for v in frames["camera_right"].bgr[0, 0]), (0, 0, 255))

    def test_camera_verification_mode_stationary_headless_and_no_reports(self) -> None:
        emitter = _MockEmitter("emitter")
        left_m = _MockMotor("left wheel motor")
        right_m = _MockMotor("right wheel motor")
        devs = {
            "left wheel motor": left_m,
            "right wheel motor": right_m,
            "emitter": emitter,
            "camera_left": _MockCamera("camera_left", 64, 40, _make_bgra_bytes(64, 40, 10, 200, 30)),
            "camera_right": _MockCamera("camera_right", 64, 40, _make_bgra_bytes(64, 40, 200, 30, 10)),
        }
        robot = _MockRobot(devs)
        hal = RobotHAL(robot=robot, logger=RobotLogger(level="ERROR"))
        comms = SupervisorComms(hal)

        out_dir = Path("debug") / "_test_phase5a_cam_out"
        if out_dir.exists():
            shutil.rmtree(out_dir)

        try:
            summary = run_phase5_camera_test(
                hal=hal,
                comms=comms,
                logger=RobotLogger(level="ERROR"),
                out_dir=str(out_dir),
                max_samples=2,
                max_sim_s=5.0,
            )
            self.assertEqual(summary["cameras"], ["camera_left", "camera_right"])
            self.assertEqual(summary["valid_counts"], {"camera_left": 2, "camera_right": 2})
            self.assertEqual(summary["invalid_counts"], {"camera_left": 0, "camera_right": 0})
            self.assertEqual(summary["reports_sent"], 0)
            self.assertEqual(len(emitter.packets), 0)
            self.assertLess(summary["elapsed_sim_s"], AUTO_LOP_STATIONARY_LIMIT_S)
            self.assertTrue(all(v == 0.0 for v in left_m.velocities))
            self.assertTrue(all(v == 0.0 for v in right_m.velocities))
            self.assertEqual(len(summary["saved_files"]), 4)
            for p in summary["saved_files"]:
                img = cv2.imread(p)
                self.assertIsNotNone(img)
                self.assertEqual(img.shape, (40, 64, 3))
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir)

    def test_perception_stub_defaults_disabled(self) -> None:
        stub = PerceptionPipelineStub()
        self.assertFalse(stub.is_recognition_enabled)
        self.assertEqual(stub.reported_records, [])


if __name__ == "__main__":
    unittest.main()
