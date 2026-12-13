"""Unit and simulation-loop tests for Phase 2 (HAL, Kinematics, Sensors, Comms, Bundler)."""

import ast
import builtins
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MAIN_SUPERVISOR_DIR = REPO_ROOT / "game" / "controllers" / "MainSupervisor"
if str(MAIN_SUPERVISOR_DIR) not in sys.path:
    # Append after REPO_ROOT so game/controllers/MainSupervisor/tests.py never shadows `tests/`
    sys.path.append(str(MAIN_SUPERVISOR_DIR))

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import AXLE_TRACK_M, RobotParameters, WHEEL_RADIUS_M
from rescue_bot.hal import RobotHAL, ensure_webots_controller_importable
from rescue_bot.kinematics import MotionController
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase2_verification
from rescue_bot.sensors import LidarScan, SensorSuite, wrap_angle_rad
from tools.bundle_controller import bundle_controller


class _MockDevice:
    def __init__(self, name: str) -> None:
        self.name = name
        self.enabled_periods = []

    def getName(self) -> str:
        return self.name

    def enable(self, sampling_period: int) -> None:
        self.enabled_periods.append(sampling_period)


class _MockMotor(_MockDevice):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.position = 0.0
        self.velocity = 0.0
        self.velocity_history = []

    def setPosition(self, pos: float) -> None:
        self.position = pos

    def setVelocity(self, vel: float) -> None:
        self.velocity = float(vel)
        self.velocity_history.append(self.velocity)


class _MockPositionSensor(_MockDevice):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.value = 0.0

    def getValue(self) -> float:
        return self.value


class _MockGPS(_MockDevice):
    def __init__(self, name: str = "gps", pos=(0.0, -0.03, 0.0)) -> None:
        super().__init__(name)
        self.values = list(pos)

    def getValues(self):
        return list(self.values)


class _MockIMU(_MockDevice):
    def __init__(self, name: str = "inertial_unit") -> None:
        super().__init__(name)
        self.rpy = [0.0, 0.0, 0.0]

    def getRollPitchYaw(self):
        return list(self.rpy)


class _MockGyro(_MockDevice):
    def __init__(self, name: str = "gyro") -> None:
        super().__init__(name)
        self.angular_vel = [0.0, 0.0, 0.0]

    def getValues(self):
        return list(self.angular_vel)


class _MockDistanceSensor(_MockDevice):
    def __init__(self, name: str, value: float = 0.5) -> None:
        super().__init__(name)
        self.value = value

    def getValue(self) -> float:
        return self.value


class _MockLidar(_MockDevice):
    def __init__(self, name: str = "lidar", res: int = 512, layers: int = 4) -> None:
        super().__init__(name)
        self.res = res
        self.layers = layers
        self.fov = 2.0 * math.pi
        self.min_range = 0.01
        self.max_range = 1.0
        self.layer_data = [[0.8] * res for _ in range(layers)]

    def getNumberOfLayers(self) -> int:
        return self.layers

    def getMaxRange(self) -> float:
        return self.max_range

    def getMinRange(self) -> float:
        return self.min_range

    def getFov(self) -> float:
        return self.fov

    def getLayerRangeImage(self, layer: int):
        return list(self.layer_data[layer])


class _MockCamera(_MockDevice):
    def __init__(self, name: str, width: int, height: int, bgra: bytes) -> None:
        super().__init__(name)
        self.width = width
        self.height = height
        self.bgra = bgra

    def getWidth(self) -> int:
        return self.width

    def getHeight(self) -> int:
        return self.height

    def getImage(self) -> bytes:
        return self.bgra


class _MockEmitter(_MockDevice):
    def __init__(self, name: str = "emitter") -> None:
        super().__init__(name)
        self.sent_packets = []

    def send(self, data: bytes) -> None:
        self.sent_packets.append(bytes(data))


class _MockReceiver(_MockDevice):
    def __init__(self, name: str = "receiver") -> None:
        super().__init__(name)
        self.queue = []

    def getQueueLength(self) -> int:
        return len(self.queue)

    def getBytes(self) -> bytes:
        return self.queue[0]

    def nextPacket(self) -> None:
        self.queue.pop(0)


class _SimulatedDiffDriveRobot:
    """Kinematic Webots Robot stub that advances pose, encoders, IMU, and comms on step()."""

    def __init__(self, devices: dict, basic_ts_ms: int = 16, max_steps: int = 2000) -> None:
        self.devices = devices
        self.basic_ts_ms = basic_ts_ms
        self.max_steps = max_steps
        self.time = 0.0
        self.steps = 0
        self.x = -0.48
        self.y = -0.03
        self.z = -0.48
        self.yaw = 0.0

    def getBasicTimeStep(self) -> float:
        return float(self.basic_ts_ms)

    def getTime(self) -> float:
        return self.time

    def getDevice(self, name: str):
        return self.devices.get(name)

    def step(self, ms: int) -> int:
        if self.steps >= self.max_steps:
            return -1
        dt = ms / 1000.0
        self.time += dt
        self.steps += 1

        lm = self.devices.get("wheel1 motor")
        rm = self.devices.get("wheel2 motor")
        vl = lm.velocity if lm else 0.0
        vr = rm.velocity if rm else 0.0

        # Differential-drive integration in Webots NUE (-Z forward, +X right, +Y up)
        v_lin = 0.5 * (vl + vr) * WHEEL_RADIUS_M
        omega = (vr - vl) * WHEEL_RADIUS_M / AXLE_TRACK_M

        self.yaw = wrap_angle_rad(self.yaw + omega * dt)
        self.x += -math.sin(self.yaw) * v_lin * dt
        self.z += -math.cos(self.yaw) * v_lin * dt

        if "wheel1 sensor" in self.devices:
            self.devices["wheel1 sensor"].value += vl * dt
        if "wheel2 sensor" in self.devices:
            self.devices["wheel2 sensor"].value += vr * dt
        if "gps" in self.devices:
            self.devices["gps"].values = [self.x, self.y, self.z]
        if "inertial_unit" in self.devices:
            self.devices["inertial_unit"].rpy = [0.0, 0.0, self.yaw]
        if "gyro" in self.devices:
            self.devices["gyro"].angular_vel = [0.0, omega, 0.0]

        # Respond to 'G' requests automatically if emitter & receiver exist
        em = self.devices.get("emitter")
        rc = self.devices.get("receiver")
        if em is not None and rc is not None:
            while getattr(em, "_auto_cursor", 0) < len(em.sent_packets):
                idx = getattr(em, "_auto_cursor", 0)
                pkt = em.sent_packets[idx]
                em._auto_cursor = idx + 1
                if pkt == b"G":
                    rc.queue.append(struct.pack("c f i i", b"G", 10.0, 470, 590))
        return 0


def _make_custom_devices():
    bgra_cam = bytes([10, 20, 30, 255] * (64 * 64))
    bgra_col = bytes([50, 100, 150, 255])  # B=50, G=100, R=150
    lidar = _MockLidar("lidar")
    # Place close wall on right (index 384 -> -90 deg), clear ahead (index 256 -> 0 deg)
    lidar.layer_data[2][256] = 0.45
    lidar.layer_data[2][128] = 0.25
    lidar.layer_data[2][384] = 0.12
    lidar.layer_data[2][0] = 0.30
    return {
        "wheel1 motor": _MockMotor("wheel1 motor"),
        "wheel2 motor": _MockMotor("wheel2 motor"),
        "wheel1 sensor": _MockPositionSensor("wheel1 sensor"),
        "wheel2 sensor": _MockPositionSensor("wheel2 sensor"),
        "gps": _MockGPS("gps"),
        "inertial_unit": _MockIMU("inertial_unit"),
        "lidar": lidar,
        "colour_sensor": _MockCamera("colour_sensor", 1, 1, bgra_col),
        "camera_left": _MockCamera("camera_left", 64, 64, bgra_cam),
        "camera_right": _MockCamera("camera_right", 64, 64, bgra_cam),
        "emitter": _MockEmitter("emitter"),
        "receiver": _MockReceiver("receiver"),
    }


def _make_default_epuck_devices():
    bgra_cam = bytes([10, 20, 30, 255] * (64 * 40))
    bgra_col = bytes([162, 162, 162, 255])
    devs = {
        "wheel1 motor": _MockMotor("wheel1 motor"),
        "wheel2 motor": _MockMotor("wheel2 motor"),
        "wheel1 sensor": _MockPositionSensor("wheel1 sensor"),
        "wheel2 sensor": _MockPositionSensor("wheel2 sensor"),
        "gps": _MockGPS("gps"),
        "gyro": _MockGyro("gyro"),
        "colour_sensor": _MockCamera("colour_sensor", 1, 1, bgra_col),
        "camera_left": _MockCamera("camera_left", 64, 40, bgra_cam),
        "camera_centre": _MockCamera("camera_centre", 64, 40, bgra_cam),
        "camera_right": _MockCamera("camera_right", 64, 40, bgra_cam),
        "emitter": _MockEmitter("emitter"),
        "receiver": _MockReceiver("receiver"),
    }
    for i, val in enumerate([0.35, 0.25, 0.11, 0.40, 0.42, 0.18, 0.28, 0.33]):
        devs[f"ps{i}"] = _MockDistanceSensor(f"ps{i}", val)
    return devs


class Phase2Tests(unittest.TestCase):
    @unittest.skipUnless(MAIN_SUPERVISOR_DIR.is_dir(), "Requires local Erebus MainSupervisor installation")
    def test_custom_robot_json_budget_and_proto_generation(self):
        import ProtoGenerator

        cfg_path = REPO_ROOT / "robot_config" / "custom_robot_2950.json"
        robot_json = json.loads(cfg_path.read_text(encoding="utf-8"))

        captured = {}
        orig_open = builtins.open

        def safe_open(path, mode="r", *args, **kwargs):
            if "w" in mode and str(path).endswith("custom_robot.proto"):
                buf = io.StringIO()

                class _Wrapper:
                    def __enter__(self_inner):
                        return buf

                    def __exit__(self_inner, *a):
                        captured["proto"] = buf.getvalue()

                return _Wrapper()
            return orig_open(path, mode, *args, **kwargs)

        builtins.open = safe_open
        try:
            ok = ProtoGenerator.generate_robot_proto(robot_json)
        finally:
            builtins.open = orig_open

        self.assertTrue(ok)
        proto_text = captured["proto"]
        for dev in (
            "wheel1 motor",
            "wheel1 sensor",
            "wheel2 motor",
            "wheel2 sensor",
            "lidar",
            "gps",
            "inertial_unit",
            "colour_sensor",
            "camera_left",
            "camera_right",
        ):
            self.assertIn(f'"{dev}"', proto_text)

    def test_hal_discovery_and_missing_sensor_graceful_handling(self):
        # 1. Custom 2950 profile
        sim = _SimulatedDiffDriveRobot(_make_custom_devices())
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        self.assertEqual(hal.capabilities.profile, "custom_lidar_imu")
        self.assertTrue(hal.capabilities.has_lidar)
        self.assertTrue(hal.capabilities.has_imu)
        self.assertEqual(hal.capabilities.camera_names, ["camera_left", "camera_right"])
        self.assertEqual(sim.devices["emitter"].enabled_periods, [])  # Emitter never enabled
        self.assertEqual(sim.devices["receiver"].enabled_periods, [32])

        # 2. Default e-puck fallback
        sim_def = _SimulatedDiffDriveRobot(_make_default_epuck_devices())
        hal_def = RobotHAL(robot=sim_def, logger=RobotLogger(level="ERROR"))
        self.assertEqual(hal_def.capabilities.profile, "default_epuck")
        self.assertFalse(hal_def.capabilities.has_lidar)
        self.assertTrue(hal_def.capabilities.has_gyro)
        self.assertEqual(len(hal_def.capabilities.distance_sensor_names), 8)

        # 3. Minimal/missing sensors robot must not crash
        sim_empty = _SimulatedDiffDriveRobot({})
        hal_empty = RobotHAL(robot=sim_empty, logger=RobotLogger(level="ERROR"))
        sensors_empty = SensorSuite(hal_empty)
        motion_empty = MotionController(hal_empty, sensors_empty)
        comms_empty = SupervisorComms(hal_empty)
        self.assertIsNone(sensors_empty.read_gps())
        self.assertIsNone(sensors_empty.read_orientation())
        self.assertIsNone(sensors_empty.read_lidar())
        self.assertIsNone(sensors_empty.read_colour())
        self.assertEqual(sensors_empty.get_cardinal_distances().source, "none")
        self.assertFalse(motion_empty.move_distance(0.1).success)
        self.assertFalse(comms_empty.request_game_info())

    def test_sensors_lidar_angles_colour_and_camera(self):
        sim = _SimulatedDiffDriveRobot(_make_custom_devices())
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)

        # Non-finite GPS is filtered gracefully
        sim.devices["gps"].values = [float("nan"), 0.0, 0.0]
        self.assertIsNone(sensors.read_gps())
        sim.devices["gps"].values = [0.12, -0.03, -0.24]
        gps = sensors.read_gps()
        self.assertIsNotNone(gps)
        self.assertAlmostEqual(gps.x, 0.12)

        # LiDAR cardinal sectors
        card = sensors.get_cardinal_distances()
        self.assertEqual(card.source, "lidar")
        self.assertAlmostEqual(card.front, 0.45, places=3)
        self.assertAlmostEqual(card.left, 0.25, places=3)
        self.assertAlmostEqual(card.right, 0.12, places=3)
        self.assertAlmostEqual(card.back, 0.30, places=3)

        # Unrotated Lidar scan mode (ray 0 = front)
        scan_alt = LidarScan([0.15, 0.8, 0.8, 0.8], 2.0 * math.pi, 0.01, 1.0, 2, center_is_front=False)
        self.assertAlmostEqual(scan_alt.get_sector_min(0.0, 20.0), 0.15, places=3)

        # BGRA -> RGB & HSV verification
        col = sensors.read_colour()
        self.assertIsNotNone(col)
        self.assertEqual((col.r, col.g, col.b), (150, 100, 50))
        self.assertAlmostEqual(col.hue_deg, 30.0, delta=0.5)

        cams = sensors.read_all_cameras()
        self.assertEqual(set(cams.keys()), {"camera_left", "camera_right"})
        self.assertEqual(cams["camera_left"].bgr.shape, (64, 64, 3))

        # Default e-puck IR fallback (ps0/ps7 front, ps5 left, ps2 right, ps3/ps4 back)
        sim_def = _SimulatedDiffDriveRobot(_make_default_epuck_devices())
        hal_def = RobotHAL(robot=sim_def, logger=RobotLogger(level="ERROR"))
        sensors_def = SensorSuite(hal_def)
        card_ir = sensors_def.get_cardinal_distances()
        self.assertEqual(card_ir.source, "ir_sensors")
        self.assertAlmostEqual(card_ir.front, 0.33, places=3)
        self.assertAlmostEqual(card_ir.left, 0.18, places=3)
        self.assertAlmostEqual(card_ir.right, 0.11, places=3)

        # Verify diagonal ps1 (front-right 45 deg) does not mask open lateral ps2 (+89.2 deg)
        sim_diag = _SimulatedDiffDriveRobot(_make_default_epuck_devices())
        sim_diag.devices["ps0"].value = 0.052
        sim_diag.devices["ps7"].value = 0.052
        sim_diag.devices["ps1"].value = 0.114
        sim_diag.devices["ps2"].value = 0.450
        sim_diag.devices["ps5"].value = 0.056
        card_diag = SensorSuite(RobotHAL(robot=sim_diag, logger=RobotLogger(level="ERROR"))).get_cardinal_distances()
        self.assertAlmostEqual(card_diag.front, 0.052, places=3)
        self.assertAlmostEqual(card_diag.left, 0.056, places=3)
        self.assertAlmostEqual(card_diag.right, 0.450, places=3)

    def test_kinematics_forward_backward_and_turns_on_imu_and_gyro_fallback(self):
        for make_fn, expected_source in (
            (_make_custom_devices, "inertial_unit"),
            (_make_default_epuck_devices, "gyro"),
        ):
            sim = _SimulatedDiffDriveRobot(make_fn())
            hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
            sensors = SensorSuite(hal)
            motion = MotionController(hal, sensors)

            # Speed clamping preserves turn curvature
            l_cmd, r_cmd = motion.wheel_speeds_for_twist(0.20, 4.0)
            self.assertLess(l_cmd, r_cmd)
            self.assertLessEqual(max(abs(l_cmd), abs(r_cmd)), 6.28 + 1e-6)

            # Forward 12 cm
            x0, z0 = sim.x, sim.z
            res_f = motion.move_distance(0.12, speed_rad_s=4.5)
            self.assertTrue(res_f.success, msg=res_f.reason)
            self.assertAlmostEqual(math.hypot(sim.x - x0, sim.z - z0), 0.12, delta=0.006)

            # Backward 6 cm
            x1, z1 = sim.x, sim.z
            res_b = motion.move_distance(-0.06, speed_rad_s=4.0)
            self.assertTrue(res_b.success, msg=res_b.reason)
            self.assertAlmostEqual(math.hypot(sim.x - x1, sim.z - z1), 0.06, delta=0.006)

            # Turn left +90 deg
            res_l = motion.turn_left_deg(90.0)
            self.assertTrue(res_l.success, msg=res_l.reason)
            self.assertAlmostEqual(wrap_angle_rad(sim.yaw - math.pi / 2), 0.0, delta=math.radians(2.5))

            # Turn right -90 deg back to 0
            res_r = motion.turn_right_deg(90.0)
            self.assertTrue(res_r.success, msg=res_r.reason)
            self.assertAlmostEqual(wrap_angle_rad(sim.yaw), 0.0, delta=math.radians(2.5))

            self.assertEqual(sensors.read_orientation().source, expected_source)

    @unittest.skipUnless(MAIN_SUPERVISOR_DIR.is_dir(), "Requires local Erebus MainSupervisor installation")
    def test_official_supervisor_comms_protocol_compatibility(self):
        # Cross-verify packet parsing directly with official Robot.set_message()
        ensure_webots_controller_importable()
        import Robot as SupervisorRobotModule

        sim = _SimulatedDiffDriveRobot(_make_custom_devices())
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        motion = MotionController(hal, sensors)
        comms = SupervisorComms(hal)

        class _DummySup:
            pass

        class _DummyErebus:
            rws = _DummySup()

        sup_robot = SupervisorRobotModule.Robot.__new__(SupervisorRobotModule.Robot)
        sup_robot.message = []
        sup_robot.map_data = None

        # Victim & Cognitive Target packets
        for sym in ("H", "S", "U", "F", "P", "C", "O"):
            t_before = sim.time
            ok = comms.send_victim_or_target(0.123, -0.456, sym, motion=motion, settle_stop=True)
            self.assertTrue(ok)
            self.assertGreaterEqual(sim.time - t_before, 1.2)
            pkt = sim.devices["emitter"].sent_packets[-1]
            self.assertEqual(len(pkt), 9)
            sup_robot.set_message(pkt)
            self.assertEqual(sup_robot.message[1], sym)
            self.assertAlmostEqual(sup_robot.message[0][0], 0.12, places=2)
            self.assertAlmostEqual(sup_robot.message[0][2], -0.46, places=2)

        with self.assertRaises(ValueError):
            comms.pack_victim_or_target(0.0, 0.0, "X")

        # Map submission
        sample_map = [
            ["1", "1", "1", "1", "1"],
            ["1", "5", "0", "5", "1"],
            ["1", "0", "0", "0", "1"],
            ["1", "5", "0", "5", "1"],
            ["1", "1", "1", "1", "1"],
        ]
        self.assertTrue(comms.submit_map(sample_map, evaluate=True))
        map_pkt = sim.devices["emitter"].sent_packets[-2]
        eval_pkt = sim.devices["emitter"].sent_packets[-1]
        sup_robot.set_message(map_pkt)
        self.assertEqual(sup_robot.map_data.shape, (5, 5))
        self.assertEqual(sup_robot.map_data[1, 1], "5")
        self.assertEqual(eval_pkt, b"M")

        # Game info & LoP & Exit
        info = comms.wait_for_game_info(timeout_s=0.2)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info.score, 10.0)
        self.assertEqual(info.remaining_game_time_s, 470)

        sim.devices["receiver"].queue.append(struct.pack("c", b"L"))
        comms.poll_packets()
        self.assertTrue(comms.consume_lop_event())
        self.assertFalse(comms.consume_lop_event())

        self.assertTrue(comms.request_lop())
        self.assertEqual(sim.devices["emitter"].sent_packets[-1], b"L")
        self.assertTrue(comms.send_exit())
        self.assertEqual(sim.devices["emitter"].sent_packets[-1], b"E")

    def test_bundler_produces_valid_standalone_controller_and_runs(self):
        out_path = REPO_ROOT / "dist" / "rescue_bot_bundled.py"
        written = bundle_controller(REPO_ROOT / "rescue_bot", out_path)
        src = written.read_text(encoding="utf-8")
        ast.parse(src, filename=str(written))

        spec = importlib.util.spec_from_file_location("rescue_bot_bundled_test", str(written))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sim = _SimulatedDiffDriveRobot(_make_custom_devices(), max_steps=160)
        logger = mod.RobotLogger(level="ERROR")
        hal = mod.RobotHAL(robot=sim, logger=logger)
        sensors = mod.SensorSuite(hal)
        motion = mod.MotionController(hal, sensors)
        comms = mod.SupervisorComms(hal)
        mod.run_phase2_verification(hal, sensors, motion, comms, logger)

        self.assertGreater(sim.steps, 20)
        self.assertIn(b"G", sim.devices["emitter"].sent_packets)

    def test_hal_avoids_getdevice_calls_when_devices_dict_present(self):
        devs = _make_default_epuck_devices()

        class _StrictRobot(_SimulatedDiffDriveRobot):
            def getDevice(self, name: str):
                if name not in self.devices:
                    raise AssertionError(f"Unexpected getDevice probe for missing '{name}'")
                return self.devices[name]

        sim = _StrictRobot(devs)
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        self.assertEqual(hal.capabilities.profile, "default_epuck")

    def test_move_distance_obstacle_guard_and_debug_logging(self):
        # 1. Pre-move blocked obstacle stops before driving into wall
        sim_blocked = _SimulatedDiffDriveRobot(_make_custom_devices())
        sim_blocked.devices["lidar"].layer_data[2][256] = 0.055
        hal = RobotHAL(robot=sim_blocked, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        motion = MotionController(hal, sensors)
        x0, z0 = sim_blocked.x, sim_blocked.z
        res = motion.move_distance(0.10, stop_on_obstacle=True)
        self.assertFalse(res.success)
        self.assertTrue(res.reason.startswith("obstacle_front"), msg=res.reason)
        self.assertAlmostEqual(math.hypot(sim_blocked.x - x0, sim_blocked.z - z0), 0.0, delta=1e-6)

        # 2. Mid-move obstacle dynamically triggers stop & debug log includes cmd velocities + stop reason
        devs = _make_custom_devices()

        class _DynamicObstacleSim(_SimulatedDiffDriveRobot):
            def step(self, ms: int) -> int:
                rc = super().step(ms)
                traveled = math.hypot(self.x - (-0.48), self.z - (-0.48))
                if traveled >= 0.040:
                    self.devices["lidar"].layer_data[2][256] = 0.060
                return rc

        sim_dyn = _DynamicObstacleSim(devs)
        buf = io.StringIO()
        orig_stdout = sys.stdout
        try:
            sys.stdout = buf
            hal_d = RobotHAL(robot=sim_dyn, logger=RobotLogger(level="DEBUG"))
            sensors_d = SensorSuite(hal_d)
            motion_d = MotionController(hal_d, sensors_d)
            res_d = motion_d.move_distance(0.12, speed_rad_s=4.0, stop_on_obstacle=True)
        finally:
            sys.stdout = orig_stdout

        self.assertFalse(res_d.success)
        self.assertTrue(res_d.reason.startswith("obstacle_front"), msg=res_d.reason)
        self.assertLess(res_d.traveled_m, 0.065)
        log_out = buf.getvalue()
        self.assertIn("Wheel command ->", log_out)
        self.assertIn("Move done (+0.120m)", log_out)
        self.assertIn("reason=obstacle_front", log_out)
        self.assertIn("gps_d=", log_out)
        self.assertIn("yaw_delta=", log_out)

    def test_smoke_test_recovers_from_wall_facing_start_and_departs_without_collision(self):
        # Model world1.wbt START_TILE (0,0) walls: topWall z=-0.535, leftWall x=-0.535, open +X & +Z corridors
        class _StartTileWorldSim(_SimulatedDiffDriveRobot):
            def _ray_dist(self, world_angle_rad: float) -> float:
                # Webots NUE heading: yaw=0 -> -Z (0, -1), yaw=-pi/2 -> +X (1, 0), yaw=pi/2 -> -X (-1, 0)
                dx = -math.sin(world_angle_rad)
                dz = -math.cos(world_angle_rad)
                dists = [0.80]
                if dz < -1e-6:  # Facing topWall at z=-0.535
                    dists.append(max(0.001, (-0.535 - self.z) / dz))
                if dx < -1e-6:  # Facing leftWall at x=-0.535
                    dists.append(max(0.001, (-0.535 - self.x) / dx))
                return min(dists)

            def _update_range_sensors(self) -> None:
                if "lidar" in self.devices:
                    lidar = self.devices["lidar"]
                    n = lidar.res
                    for idx in range(n):
                        rel = (lidar.fov / 2.0) - (idx / (n - 1)) * lidar.fov
                        lidar.layer_data[2][idx] = self._ray_dist(self.yaw + rel)
                if "ps0" in self.devices:
                    angles_deg = {
                        "ps0": -14.2,
                        "ps1": -44.2,
                        "ps2": -89.2,
                        "ps3": -149.2,
                        "ps4": 150.8,
                        "ps5": 90.8,
                        "ps6": 45.8,
                        "ps7": 15.8,
                    }
                    for name, deg in angles_deg.items():
                        d_center = self._ray_dist(self.yaw + math.radians(deg))
                        gap = max(0.002, d_center - 0.036)
                        # Approximate Webots teal-wall IR reflectance inflation (~2.78x)
                        self.devices[name].value = min(0.80, gap * 2.78)

            def step(self, ms: int) -> int:
                rc = super().step(ms)
                self._update_range_sensors()
                # Assert robot never penetrates topWall or leftWall (center radius 0.037m)
                if self.z < -0.535 + 0.037 or self.x < -0.535 + 0.037:
                    raise AssertionError(f"Wall collision at ({self.x:.3f}, {self.z:.3f})!")
                return rc

        # Case A: Default E-puck rotated facing topWall (yaw=0.0, reproducing user's LoP/wall-facing state)
        sim_ir = _StartTileWorldSim(_make_default_epuck_devices(), max_steps=1500)
        sim_ir.yaw = 0.0
        sim_ir._update_range_sensors()
        hal_ir = RobotHAL(robot=sim_ir, logger=RobotLogger(level="ERROR"))
        sensors_ir = SensorSuite(hal_ir)
        motion_ir = MotionController(hal_ir, sensors_ir)
        comms_ir = SupervisorComms(hal_ir)
        res_ir = run_phase2_verification(hal_ir, sensors_ir, motion_ir, comms_ir, hal_ir.logger, post_test_hold_s=0.5)
        self.assertTrue(res_ir["forward_1_ok"])
        self.assertTrue(res_ir["backward_ok"])
        self.assertTrue(res_ir["turn_left_ok"])
        self.assertTrue(res_ir["turn_right_ok"])
        self.assertTrue(res_ir["forward_2_ok"])
        self.assertGreaterEqual(res_ir["net_displacement_m"], 0.10)

        # Case B: Custom 2950 LiDAR + IMU starting in initial open corridor direction (yaw = -pi/2 -> +X)
        sim_custom = _StartTileWorldSim(_make_custom_devices(), max_steps=1500)
        sim_custom.yaw = -math.pi / 2.0
        sim_custom._update_range_sensors()
        hal_c = RobotHAL(robot=sim_custom, logger=RobotLogger(level="ERROR"))
        sensors_c = SensorSuite(hal_c)
        motion_c = MotionController(hal_c, sensors_c)
        comms_c = SupervisorComms(hal_c)
        res_c = run_phase2_verification(hal_c, sensors_c, motion_c, comms_c, hal_c.logger, post_test_hold_s=0.5)
        self.assertEqual(res_c["profile"], "custom_lidar_imu")
        self.assertTrue(res_c["forward_1_ok"])
        self.assertTrue(res_c["backward_ok"])
        self.assertTrue(res_c["turn_left_ok"])
        self.assertTrue(res_c["turn_right_ok"])
        self.assertTrue(res_c["forward_2_ok"])
        self.assertGreaterEqual(res_c["net_displacement_m"], 0.10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
