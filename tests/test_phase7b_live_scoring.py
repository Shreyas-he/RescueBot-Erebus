"""Automated regression tests for Phase 7B controlled live scoring, score delta tracking, and safety."""

import json
import math
from pathlib import Path
import shutil
import struct
import unittest

import numpy as np

from rescue_bot.camera import CameraMetadata
from rescue_bot.comms import SupervisorComms
from rescue_bot.config import ALL_REPORT_TYPES, RobotParameters
from rescue_bot.hal import RobotHAL
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase6_autonomous_rescue
from rescue_bot.maze_map import CardinalDirection, MazeMap
from rescue_bot.obstacle_detection import ObstacleObserver
from rescue_bot.path_planner import PathPlanner
from rescue_bot.perception import VisualDetection
from rescue_bot.perception_eval import render_synthetic_cognitive_scene, render_synthetic_victim_scene
from rescue_bot.rescue_coordinator import RescueCoordinator
from rescue_bot.sensors import SensorSuite
from rescue_bot.target_localization import TargetLocalizer
from rescue_bot.terrain import TerrainClassifier
from rescue_bot.watchdog import AntiLopWatchdog


class _MockDev:
    def __init__(self, name: str) -> None:
        self.name = name

    def getName(self) -> str:
        return self.name

    def enable(self, _dt: int) -> None:
        pass


class _MockMotor(_MockDev):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.vel = 0.0

    def setPosition(self, _p: float) -> None:
        pass

    def setVelocity(self, v: float) -> None:
        self.vel = float(v)

    def getMaxVelocity(self) -> float:
        return 6.28


class _MockEncoder(_MockDev):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.val = 0.0

    def getValue(self) -> float:
        return self.val


class _MockGPS(_MockDev):
    def __init__(self, x: float = 0.0, z: float = 0.0) -> None:
        super().__init__("gps")
        self.pos = [x, 0.0, z]

    def getValues(self):
        return list(self.pos)


class _MockIMU(_MockDev):
    def __init__(self) -> None:
        super().__init__("inertial_unit")
        self.rpy = [0.0, 0.0, 0.0]

    def getRollPitchYaw(self):
        return list(self.rpy)


class _MockDist(_MockDev):
    def __init__(self, name: str, val: float = 0.25) -> None:
        super().__init__(name)
        self.val = val

    def getValue(self) -> float:
        return self.val


class _MockCamera(_MockDev):
    def __init__(self, name: str, bgr: np.ndarray, fov: float = 1.0) -> None:
        super().__init__(name)
        self.h, self.w = bgr.shape[:2]
        self.fov = fov
        bgra = np.dstack([bgr, np.full((self.h, self.w), 255, dtype=np.uint8)])
        self.raw = bgra.tobytes()

    def getWidth(self) -> int:
        return self.w

    def getHeight(self) -> int:
        return self.h

    def getFov(self) -> float:
        return self.fov

    def getNear(self) -> float:
        return 0.0055

    def getSamplingPeriod(self) -> int:
        return 32

    def getImage(self) -> bytes:
        return self.raw


class _MockReceiver(_MockDev):
    def __init__(self) -> None:
        super().__init__("receiver")
        self.queue: list[bytes] = []

    def getQueueLength(self) -> int:
        return len(self.queue)

    def getBytes(self) -> bytes:
        return self.queue[0]

    def nextPacket(self) -> None:
        if self.queue:
            self.queue.pop(0)


class _MockEmitter(_MockDev):
    def __init__(self, receiver: _MockReceiver | None = None) -> None:
        super().__init__("emitter")
        self.sent: list[bytes] = []
        self.supervisor_queue: list[bytes] = []
        self.receiver = receiver
        self.supervisor_score: float = 0.0
        self.respond_game_info: bool = True

    def send(self, data: bytes) -> int:
        raw = bytes(data)
        self.sent.append(raw)
        self.supervisor_queue.append(raw)
        return 1

    def tick_supervisor(self) -> None:
        """Emulate MainSupervisor processing AT MOST ONE emitter packet per 32ms tick."""
        if not self.supervisor_queue:
            return
        pkt = self.supervisor_queue.pop(0)
        if len(pkt) == 1 and pkt == b"G" and self.respond_game_info and self.receiver is not None:
            self.receiver.queue.append(struct.pack("c f i i", b"G", float(self.supervisor_score), 450, 450))
        elif len(pkt) == 9:
            _, _, sym = struct.unpack("i i c", pkt)
            code = sym.decode("utf-8")
            self.supervisor_score += 30.0 if code in ("F", "P", "C", "O") else 20.0


class _MockRobot:
    def __init__(self, devs: dict[str, object], dt_ms: int = 32) -> None:
        self.devices = dict(devs)
        self.dt_ms = dt_ms
        self.sim_time = 0.0

    def getBasicTimeStep(self) -> int:
        return self.dt_ms

    def getTime(self) -> float:
        return self.sim_time

    def step(self, dt_ms: int) -> int:
        self.sim_time += dt_ms / 1000.0
        lm = self.devices.get("left wheel motor")
        rm = self.devices.get("right wheel motor")
        gps = self.devices.get("gps")
        imu = self.devices.get("inertial_unit")
        if isinstance(lm, _MockMotor) and isinstance(rm, _MockMotor) and isinstance(gps, _MockGPS) and isinstance(imu, _MockIMU):
            dt_s = dt_ms / 1000.0
            r = 0.020
            axle = 0.052
            vl = lm.vel * r
            vr = rm.vel * r
            v = 0.5 * (vl + vr)
            w = (vr - vl) / axle
            imu.rpy[2] = math.atan2(math.sin(imu.rpy[2] + w * dt_s), math.cos(imu.rpy[2] + w * dt_s))
            gps.pos[0] += (-math.sin(imu.rpy[2])) * v * dt_s
            gps.pos[2] += (-math.cos(imu.rpy[2])) * v * dt_s
        em = self.devices.get("emitter")
        if isinstance(em, _MockEmitter):
            em.tick_supervisor()
        return 0


class Phase7BLiveScoringTests(unittest.TestCase):
    def test_official_protocol_codes_9byte_packing_and_duplicate_guard(self) -> None:
        self.assertEqual(set(ALL_REPORT_TYPES), {"H", "U", "S", "F", "P", "C", "O"})
        rx = _MockReceiver()
        em = _MockEmitter(receiver=rx)
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": em,
            "receiver": rx,
            "camera_centre": _MockCamera("camera_centre", render_synthetic_cognitive_scene("BYYRY", 36), fov=1.0),
            "ps0": _MockDist("ps0", 0.035),
            "ps7": _MockDist("ps7", 0.035),
            "ps1": _MockDist("ps1", 0.15),
            "ps6": _MockDist("ps6", 0.15),
        }
        hal = RobotHAL(_MockRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        maze = MazeMap()
        maze.mark_visited((0, 0))
        coord = RescueCoordinator(
            hal=hal, sensors=sensors, localizer=localizer, terrain=terrain, motion=motion,
            observer=ObstacleObserver(hal, sensors), maze=maze, planner=PathPlanner(),
            comms=comms, logger=RobotLogger(level="ERROR"), dry_run=False, enable_live_emitter=True,
        )

        # Register confirmed cognitive target at ~0.079 m ahead of robot facing North
        pose = localizer.update()
        meta = CameraMetadata("camera_centre", 64, 40, 1.0, math.degrees(1.0), 0.0055, 32, 0.0, 0.0, 10240)
        det = VisualDetection("camera_centre", "cognitive_target", "BYYRY", "P", 0.92, (14, 2, 36, 36), (0.0, 0.0), 1296, 36, 1.0)
        est = TargetLocalizer().localize_detection(det, meta, pose, sensors=sensors)
        coord.registry.update(det, est, pose.x, pose.z)
        coord.registry.update(det, est, pose.x, pose.z)

        # Simulate prior unrelated checkpoint gain (+10) NOT yet polled so pre-report refresh isolates target delta (+30)
        em.supervisor_score = 10.0

        out = coord.execute_rescue_cycle((0, 0), CardinalDirection.NORTH, 180.0, 15.0)
        self.assertEqual(out.outcome, "reported")
        self.assertTrue(out.transmitted)
        self.assertGreaterEqual(out.stationary_s, 1.25)
        self.assertEqual(out.score_before, 10.0)
        self.assertEqual(out.score_after, 40.0)
        self.assertEqual(out.score_delta, 30.0)
        self.assertEqual(out.supervisor_status, "observed_score_gain")

        vict_pkts = [p for p in em.sent if len(p) == 9]
        self.assertEqual(len(vict_pkts), 1)
        x_cm, z_cm, sym = struct.unpack("i i c", vict_pkts[0])
        self.assertEqual(sym, b"P")
        self.assertEqual((x_cm, z_cm), (out.x_cm, out.z_cm))

        # Second nearby target on exact same physical spot (<0.045m, even different code) MUST NOT double-send
        det_dup = VisualDetection("camera_centre", "cognitive_target", "GYYRY", "C", 0.90, (18, 6, 28, 28), (0.0, 0.0), 784, 28, 2.0)
        est_dup = TargetLocalizer().localize_detection(det_dup, meta, pose, sensors=sensors)
        dup_entry = coord.registry.update(det_dup, est_dup, pose.x, pose.z)
        coord.registry.update(det_dup, est_dup, pose.x, pose.z)
        dec_dup = coord.reporter.process_submission(dup_entry, pose.x, pose.z, 1.4, float(hal.get_time()) + 5.0)
        self.assertFalse(dec_dup.transmitted)
        self.assertEqual(len([p for p in em.sent if len(p) == 9]), 1)

    def test_unverified_status_when_supervisor_silent_and_map_exit_disabled_in_phase7b(self) -> None:
        rx = _MockReceiver()
        em = _MockEmitter(receiver=rx)
        em.respond_game_info = False  # No 'G' response -> status must say unverified
        devs = {
            "left wheel motor": _MockMotor("left wheel motor"),
            "right wheel motor": _MockMotor("right wheel motor"),
            "left wheel sensor": _MockEncoder("left wheel sensor"),
            "right wheel sensor": _MockEncoder("right wheel sensor"),
            "gps": _MockGPS(),
            "inertial_unit": _MockIMU(),
            "emitter": em,
            "receiver": rx,
            "camera_centre": _MockCamera("camera_centre", render_synthetic_victim_scene("H", "official", 20), fov=1.0),
            "ps0": _MockDist("ps0", 0.04),
            "ps7": _MockDist("ps7", 0.04),
            "ps2": _MockDist("ps2", 0.04),
            "ps5": _MockDist("ps5", 0.04),
        }
        hal = RobotHAL(_MockRobot(devs), RobotParameters(), RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        comms = SupervisorComms(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors, hal.params.max_wheel_speed_rad_s)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

        out_dir = Path("debug") / "_test_phase7b_live"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            # Even with live target scoring enabled, default Phase 7B keeps submit_map & send_exit OFF!
            summary = run_phase6_autonomous_rescue(
                hal=hal, sensors=sensors, localizer=localizer, terrain=terrain,
                motion=motion, comms=comms, watchdog=watchdog,
                logger=RobotLogger(level="ERROR"),
                dry_run=False, enable_live_scoring=True,
                submit_map_on_finish=False, send_exit_on_finish=False,
                out_dir=str(out_dir), max_explore_sim_s=1.0, print_ascii_map=False,
            )
            self.assertFalse(summary.live_map_submitted)
            self.assertFalse(summary.live_exit_sent)
            self.assertNotIn(b"M", em.sent)
            self.assertNotIn(b"E", em.sent)
            data = json.loads((out_dir / "rescue_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "phase7b_live_scoring")
            self.assertFalse(data["live_map_submitted"])
            self.assertFalse(data["live_exit_sent"])
            if data["reporting_events"]:
                self.assertEqual(data["reporting_events"][0]["supervisor_status"], "unverified_no_game_info")
        finally:
            if out_dir.exists():
                shutil.rmtree(out_dir)


if __name__ == "__main__":
    unittest.main()
