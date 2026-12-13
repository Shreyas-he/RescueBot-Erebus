"""Phase 3 tests: localization, terrain classification, anti-LoP watchdog, compatibility & bundle."""

import ast
import importlib.util
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rescue_bot.comms import SupervisorComms
from rescue_bot.config import TerrainType
from rescue_bot.hal import RobotHAL, audit_hal_against_custom_config, validate_custom_robot_config
from rescue_bot.kinematics import MotionController
from rescue_bot.localization import RobotLocalizer
from rescue_bot.logging_utils import RobotLogger
from rescue_bot.main import run_phase3_verification
from rescue_bot.sensors import ColourReading, SensorSuite, wrap_angle_rad
from rescue_bot.terrain import TerrainClassifier, classify_rgb
from rescue_bot.watchdog import AntiLopWatchdog
from tests.test_phase2 import _SimulatedDiffDriveRobot, _make_custom_devices, _make_default_epuck_devices
from tools.bundle_controller import bundle_controller


class Phase3Tests(unittest.TestCase):
    def test_localization_fusion_noise_filtering_and_start_tracking(self):
        rng = random.Random(42)

        class _NoisyGpsSim(_SimulatedDiffDriveRobot):
            def step(self, ms: int) -> int:
                rc = super().step(ms)
                if "gps" in self.devices:
                    self.devices["gps"].values = [
                        self.x + rng.gauss(0.0, 0.0025),
                        self.y,
                        self.z + rng.gauss(0.0, 0.0025),
                    ]
                return rc

        sim = _NoisyGpsSim(_make_custom_devices(), max_steps=600)
        sim.yaw = -math.pi / 2.0  # Facing +X open corridor
        sim.devices["inertial_unit"].rpy = [0.0, 0.0, sim.yaw]

        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        motion = MotionController(hal, sensors, localizer=localizer)

        hal.step()
        init_pose = localizer.update()
        self.assertAlmostEqual(init_pose.start_x, -0.48, delta=0.01)
        self.assertAlmostEqual(init_pose.start_z, -0.48, delta=0.01)

        res = motion.move_distance(0.18, speed_rad_s=4.5, stop_on_trap=False)
        self.assertTrue(res.success, msg=res.reason)
        pose = localizer.update()

        self.assertAlmostEqual(pose.x, sim.x, delta=0.008)
        self.assertAlmostEqual(pose.z, sim.z, delta=0.008)
        self.assertAlmostEqual(pose.start_x, init_pose.start_x, delta=1e-6)
        self.assertAlmostEqual(pose.distance_from_start_m, 0.18, delta=0.01)
        self.assertGreaterEqual(pose.odometry_total_m, 0.175)
        self.assertAlmostEqual(localizer.distance_to(init_pose.start_x, init_pose.start_z), pose.distance_from_start_m, delta=1e-6)

    def test_localization_gyro_drift_correction_and_teleport_handling(self):
        class _DriftingGyroSim(_SimulatedDiffDriveRobot):
            def __init__(self, devices):
                super().__init__(devices, max_steps=1000)
                self.gyro_bias = 0.12  # +0.12 rad/s artificial drift in reported gyro

            def step(self, ms: int) -> int:
                rc = super().step(ms)
                if "gyro" in self.devices:
                    # Physical yaw stayed along corridor, but gyro falsely reports bias
                    self.devices["gyro"].angular_vel[1] += self.gyro_bias
                return rc

        sim = _DriftingGyroSim(_make_default_epuck_devices())
        sim.yaw = -math.pi / 2.0  # Travel +X in world
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        sensors.reset_heading_integrators(-math.pi / 2.0)
        localizer = RobotLocalizer(hal, sensors)

        hal.step()
        # Drive straight forward with open-loop identical commands so true world track = +X (-pi/2)
        for _ in range(70):
            hal.set_wheel_velocities(4.5, 4.5)
            # Keep physical trajectory true to -pi/2 while sensors accumulate gyro bias
            sim.yaw = -math.pi / 2.0
            hal.step()

        pose = localizer.update()
        self.assertGreaterEqual(localizer.drift_corrections, 1)
        self.assertIn("gps_course", pose.heading_source)

        # Transient single-frame GPS spike must be rejected
        prev_x, prev_z = pose.x, pose.z
        sim.devices["gps"].values = [prev_x + 0.50, sim.y, prev_z + 0.50]
        localizer._last_update_t = -1.0  # force sample within same test
        sim.time += 0.032
        spike_pose = localizer.update()
        self.assertAlmostEqual(spike_pose.x, prev_x, delta=0.02)

        # Persistent 2-step relocation jump must be accepted cleanly
        sim.x, sim.z = -0.48, -0.48
        sim.devices["gps"].values = [-0.48, -0.03, -0.48]
        sim.time += 0.032
        localizer.update()
        sim.time += 0.032
        jumped = localizer.update()
        self.assertTrue(jumped.teleport_detected)
        self.assertAlmostEqual(jumped.x, -0.48, delta=0.005)
        self.assertGreaterEqual(localizer.teleport_count, 1)

    def test_terrain_classifier_official_colors_and_speed_profiles(self):
        cases = [
            # Live & linear Normal floor
            ((249, 249, 249), TerrainType.NORMAL, "0", 4.5),
            ((162, 162, 162), TerrainType.NORMAL, "0", 4.5),
            # Trap rim & pit (linear, gamma, lit)
            ((13, 13, 13), TerrainType.TRAP, "2", 0.0),
            ((65, 65, 65), TerrainType.TRAP, "2", 0.0),
            ((77, 77, 77), TerrainType.TRAP, "2", 0.0),
            # Swamp (linear, gamma, lit)
            ((132, 100, 49), TerrainType.SWAMP, "3", 6.0),
            ((189, 167, 120), TerrainType.SWAMP, "3", 6.0),
            ((225, 199, 143), TerrainType.SWAMP, "3", 6.0),
            # Checkpoint CorrodedMetal range
            ((120, 118, 114), TerrainType.CHECKPOINT, "4", 3.5),
            ((145, 134, 122), TerrainType.CHECKPOINT, "4", 3.5),
            # Official Passageways (linear and gamma/lit)
            ((26, 26, 230), TerrainType.PASSAGE_BLUE, "b", 4.2),
            ((90, 90, 243), TerrainType.PASSAGE_BLUE, "b", 4.2),
            ((230, 230, 26), TerrainType.PASSAGE_YELLOW, "y", 4.2),
            ((255, 255, 107), TerrainType.PASSAGE_YELLOW, "y", 4.2),
            ((0, 204, 0), TerrainType.PASSAGE_GREEN, "g", 4.2),
            ((0, 255, 0), TerrainType.PASSAGE_GREEN, "g", 4.2),
            ((76, 26, 153), TerrainType.PASSAGE_PURPLE, "p", 4.2),
            ((176, 107, 240), TerrainType.PASSAGE_PURPLE, "p", 4.2),
            ((230, 153, 26), TerrainType.PASSAGE_ORANGE, "o", 4.2),
            ((243, 202, 90), TerrainType.PASSAGE_ORANGE, "o", 4.2),
            ((255, 240, 107), TerrainType.PASSAGE_ORANGE, "o", 4.2),
            ((230, 26, 26), TerrainType.PASSAGE_RED, "r", 4.2),
            ((255, 107, 107), TerrainType.PASSAGE_RED, "r", 4.2),
        ]

        sim = _SimulatedDiffDriveRobot(_make_default_epuck_devices())
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        clf = TerrainClassifier(sensors)

        for rgb, expected_type, expected_sym, expected_speed in cases:
            t_type, conf = classify_rgb(*rgb)
            self.assertEqual(t_type, expected_type, msg=f"RGB {rgb} got {t_type} (conf={conf})")
            self.assertAlmostEqual(clf.recommended_speed(t_type), expected_speed, places=2)
            reading = clf.classify_colour(ColourReading(rgb[0], rgb[1], rgb[2], 0.0, 0.0, 0.0))
            self.assertEqual(reading.map_symbol, expected_sym)
            if t_type == TerrainType.TRAP and not reading.trap_confirmed:
                self.assertAlmostEqual(reading.recommended_speed_rad_s, 1.2, places=2)
            else:
                self.assertAlmostEqual(reading.recommended_speed_rad_s, expected_speed, places=2)

        # Normal floor (-0.031m) + 1-2 noisy -0.036m jitter samples MUST stay NORMAL, NOT trap
        clf_y = TerrainClassifier(sensors)
        for sample_y in (-0.030, -0.031, -0.031, -0.036, -0.035):
            r_norm = clf_y.classify_colour(ColourReading(249, 249, 249, 0.0, 0.0, 0.97), gps_y=sample_y)
            self.assertEqual(r_norm.terrain, TerrainType.NORMAL)
            self.assertFalse(r_norm.is_hazard)
            self.assertEqual(clf_y.known_traps, [])

        # Sustained large drop (>= 0.008m filtered below -0.031m baseline) DOES confirm TRAP
        r_drop = None
        for _ in range(12):
            r_drop = clf_y.classify_colour(ColourReading(249, 249, 249, 0.0, 0.0, 0.97), gps_y=-0.055)
        self.assertIsNotNone(r_drop)
        assert r_drop is not None
        self.assertEqual(r_drop.terrain, TerrainType.TRAP)
        self.assertTrue(r_drop.is_hazard)
        self.assertTrue(r_drop.trap_confirmed)
        self.assertIn("gps_vertical_drop", r_drop.hazard_reason)

    def test_false_positive_trap_regression_on_normal_floor_with_gps_y_noise(self):
        # Reproduce exact Phase 3 live failure conditions: default_epuck at y=-0.031 with 2.5mm noise
        # and explicit spikes past the old -0.0335 cutoff while colour_sensor reads RGB=(249,249,249)
        rng = random.Random(2026)

        class _NoisyDefaultEpuckSim(_SimulatedDiffDriveRobot):
            def __init__(self, devices):
                super().__init__(devices, max_steps=1500)
                self.y = -0.031
                self._jitter_seq = [-0.031, -0.0338, -0.0345, -0.0352, -0.0315, -0.0340, -0.0305]

            def step(self, ms: int) -> int:
                rc = super().step(ms)
                y_val = (
                    self._jitter_seq[self.steps % len(self._jitter_seq)]
                    if self.steps < 30
                    else (self.y + rng.gauss(0.0, 0.0025))
                )
                self.devices["gps"].values = [
                    self.x + rng.gauss(0.0, 0.0025),
                    y_val,
                    self.z + rng.gauss(0.0, 0.0025),
                ]
                return rc

        devs = _make_default_epuck_devices()
        devs["colour_sensor"].bgra = bytes([249, 249, 249, 255])
        sim = _NoisyDefaultEpuckSim(devs)
        sim.yaw = -math.pi / 2.0

        logger = RobotLogger(level="ERROR")
        hal = RobotHAL(robot=sim, logger=logger)
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        comms = SupervisorComms(hal)
        watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

        summary = run_phase3_verification(
            hal,
            sensors,
            localizer,
            terrain,
            motion,
            comms,
            watchdog,
            logger,
            post_test_hold_s=0.3,
        )
        self.assertEqual(summary["segments_attempted"], 2)
        self.assertEqual(summary["segments_completed"], 2)
        self.assertFalse(summary["trap_detected"])
        self.assertFalse(summary["trap_recovered"])
        self.assertEqual(summary["watchdog_recoveries"], 0)
        self.assertEqual(len(terrain.known_traps), 0)
        self.assertFalse(localizer.has_fallen_into_trap())
        self.assertTrue(summary["turn_check_ok"])
        self.assertGreaterEqual(summary["distance_from_start_m"], 0.17)
        self.assertEqual(summary["lop_count"], 0)

        # Single-frame transient dark RGB followed by normal white floor must NOT record known_traps
        self.assertFalse(terrain.record_trap_position(0.0, 0.0))
        terrain.classify_colour(ColourReading(30, 30, 30, 0.0, 0.0, 0.12), gps_y=-0.031)
        self.assertFalse(terrain.last_reading.trap_confirmed)
        self.assertFalse(terrain.record_trap_position(0.0, 0.0))
        terrain.classify_colour(ColourReading(249, 249, 249, 0.0, 0.0, 0.97), gps_y=-0.031)
        self.assertEqual(len(terrain.known_traps), 0)

        # Genuine sustained pit plunge (-0.017m below -0.031m baseline) DOES arm watchdog 'trap_drop'
        sim.y = -0.048
        for _ in range(15):
            hal.set_wheel_velocities(3.0, 3.0)
            hal.step()
        self.assertTrue(localizer.has_fallen_into_trap())
        self.assertEqual(watchdog.check_progress().stall_type, "trap_drop")

    def test_trap_avoidance_and_safe_recovery(self):
        class _TrapAheadSim(_SimulatedDiffDriveRobot):
            def step(self, ms: int) -> int:
                rc = super().step(ms)
                # Downward colour sensor sits +0.030m ahead along heading; trap edge sits at x >= -0.24
                sensor_x = self.x + (-math.sin(self.yaw) * 0.030)
                if sensor_x >= -0.24:
                    self.devices["colour_sensor"].bgra = bytes([40, 40, 40, 255])  # Dark trap rim/pit
                else:
                    self.devices["colour_sensor"].bgra = bytes([249, 249, 249, 255])  # Normal floor
                return rc

        sim = _TrapAheadSim(_make_custom_devices(), max_steps=1500)
        sim.yaw = -math.pi / 2.0  # +X
        sim.devices["inertial_unit"].rpy = [0.0, 0.0, sim.yaw]
        sim.devices["colour_sensor"].bgra = bytes([249, 249, 249, 255])

        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        comms = SupervisorComms(hal)
        watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

        res = motion.move_distance(0.32, speed_rad_s=4.5, stop_on_trap=True, adapt_speed_to_terrain=True)
        self.assertFalse(res.success)
        self.assertEqual(res.reason, "trap_detected")
        # Robot center stayed safely short of the pit at x=-0.24
        self.assertLess(sim.x, -0.235)
        self.assertGreaterEqual(len(terrain.known_traps), 1)

        recovered = watchdog.recover_from_trap(back_up_m=0.055)
        self.assertTrue(recovered)
        self.assertLess(sim.x, -0.28)
        self.assertNotEqual(terrain.classify_current().terrain, TerrainType.TRAP)

    def test_anti_lop_watchdog_stall_loop_prevention_and_official_lop(self):
        class _StallableSim(_SimulatedDiffDriveRobot):
            def __init__(self, devices):
                super().__init__(devices, max_steps=2000)
                self.freeze_motion = False

            def step(self, ms: int) -> int:
                saved = (self.x, self.y, self.z, self.yaw)
                rc = super().step(ms)
                if self.freeze_motion:
                    self.x, self.y, self.z, self.yaw = saved
                    if "gps" in self.devices:
                        self.devices["gps"].values = [self.x, self.y, self.z]
                    if "inertial_unit" in self.devices:
                        self.devices["inertial_unit"].rpy = [0.0, 0.0, self.yaw]
                    if "gyro" in self.devices:
                        self.devices["gyro"].angular_vel = [0.0, 0.0, 0.0]
                return rc

        sim = _StallableSim(_make_custom_devices())
        hal = RobotHAL(robot=sim, logger=RobotLogger(level="ERROR"))
        sensors = SensorSuite(hal)
        localizer = RobotLocalizer(hal, sensors)
        terrain = TerrainClassifier(sensors)
        motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        comms = SupervisorComms(hal)
        watchdog = AntiLopWatchdog(
            hal,
            sensors,
            localizer,
            terrain,
            motion,
            comms,
            translation_stall_s=1.0,
            rotation_stall_s=1.0,
            max_consecutive_recoveries=2,
            recovery_cooldown_s=0.1,
            recovery_window_s=20.0,
        )

        hal.step()
        # 1. Translational stall detection
        sim.freeze_motion = True
        hal.set_wheel_velocities(4.5, 4.5)
        status = watchdog.check_progress()
        for _ in range(40):
            hal.step()
            status = watchdog.check_progress()
            if status.stuck:
                break
        self.assertTrue(status.stuck)
        self.assertEqual(status.stall_type, "translational_stall")

        # 2. Recoveries capped cleanly by loop prevention guard (max=2 -> 3rd refused)
        sim.freeze_motion = False
        self.assertTrue(watchdog.perform_stuck_recovery(status))
        for _ in range(5):
            hal.step()
        self.assertTrue(watchdog.perform_stuck_recovery(status))
        for _ in range(5):
            hal.step()
        self.assertFalse(watchdog.perform_stuck_recovery(status))
        self.assertTrue(watchdog.loop_prevented)

        # 3. Official 'L' Lack of Progress notification resyncs pose & loop guard cleanly
        sim.x, sim.z, sim.yaw = -0.48, -0.48, 0.0
        sim.devices["gps"].values = [-0.48, -0.03, -0.48]
        sim.devices["inertial_unit"].rpy = [0.0, 0.0, 0.0]
        sim.devices["receiver"].queue.append(struct.pack("c", b"L"))
        handled = watchdog.poll_and_handle_official_lop(align_if_blocked=True)
        self.assertTrue(handled)
        self.assertEqual(comms.lop_count, 1)
        self.assertFalse(watchdog.loop_prevented)
        resynced = localizer.current_pose()
        self.assertAlmostEqual(resynced.x, -0.48, delta=0.005)
        self.assertAlmostEqual(abs(wrap_angle_rad(resynced.yaw_rad)), math.pi / 2.0, delta=0.05)

    def test_custom_robot_validation_and_phase3_smoke_simulation(self):
        cfg_path = REPO_ROOT / "robot_config" / "custom_robot_2950.json"
        val = validate_custom_robot_config(str(cfg_path))
        self.assertTrue(val.valid, msg=val.errors)
        self.assertEqual(val.total_cost, 2950)
        self.assertEqual(val.budget, 3000)

        # Audit against live custom HAL vs default HAL
        sim_c = _SimulatedDiffDriveRobot(_make_custom_devices())
        hal_c = RobotHAL(robot=sim_c, logger=RobotLogger(level="ERROR"))
        _, missing_c = audit_hal_against_custom_config(hal_c, str(cfg_path))
        self.assertEqual(missing_c, [])

        sim_d = _SimulatedDiffDriveRobot(_make_default_epuck_devices())
        hal_d = RobotHAL(robot=sim_d, logger=RobotLogger(level="ERROR"))
        _, missing_d = audit_hal_against_custom_config(hal_d, str(cfg_path))
        self.assertIn("lidar", missing_d)
        self.assertIn("inertial_unit", missing_d)

        # Illegal over-budget & bad resolution JSON rejected cleanly
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw["camera_left"]["custom"] = [256, 256]  # pushes cost over 3000
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(raw, tmp)
            tmp_path = Path(tmp.name)
        try:
            bad_val = validate_custom_robot_config(str(tmp_path))
            self.assertFalse(bad_val.valid)
        finally:
            tmp_path.unlink(missing_ok=True)

        # Full end-to-end Phase 3 smoke run inside world1 START_TILE corridor (+trap at x=-0.18..-0.06)
        rng_w = random.Random(7)

        class _World1CorridorSim(_SimulatedDiffDriveRobot):
            def __init__(self, devices, base_y: float = -0.031):
                super().__init__(devices, max_steps=2000)
                self.y = base_y
                self.base_y = base_y

            def _ray_dist(self, world_angle_rad: float) -> float:
                dx = -math.sin(world_angle_rad)
                dz = -math.cos(world_angle_rad)
                dists = [0.80]
                if dz < -1e-6:
                    dists.append(max(0.001, (-0.535 - self.z) / dz))
                if dx < -1e-6:
                    dists.append(max(0.001, (-0.535 - self.x) / dx))
                return min(dists)

            def _update_world_sensors(self) -> None:
                sensor_x = self.x + (-math.sin(self.yaw) * 0.030)
                sensor_z = self.z + (-math.cos(self.yaw) * 0.030)
                if -0.18 <= sensor_x <= -0.06 and -0.54 <= sensor_z <= -0.42:
                    self.devices["colour_sensor"].bgra = bytes([40, 40, 40, 255])
                else:
                    self.devices["colour_sensor"].bgra = bytes([249, 249, 249, 255])
                if "gps" in self.devices:
                    self.devices["gps"].values = [
                        self.x + rng_w.gauss(0.0, 0.0025),
                        self.base_y + rng_w.gauss(0.0, 0.0025),
                        self.z + rng_w.gauss(0.0, 0.0025),
                    ]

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
                        self.devices[name].value = min(0.80, max(0.002, d_center - 0.036) * 2.78)

            def step(self, ms: int) -> int:
                rc = super().step(ms)
                self._update_world_sensors()
                if self.z < -0.535 + 0.037 or self.x < -0.535 + 0.037:
                    raise AssertionError(f"Wall collision at ({self.x:.3f}, {self.z:.3f})!")
                return rc

        # 1. Default 2-segment smoke test on safe normal floor (both default_epuck and custom_lidar_imu)
        for dev_factory, init_yaw, base_y in (
            (_make_default_epuck_devices, 0.0, -0.031),
            (_make_custom_devices, -math.pi / 2.0, 0.0),
        ):
            sim = _World1CorridorSim(dev_factory(), base_y=base_y)
            sim.yaw = init_yaw
            sim._update_world_sensors()
            logger = RobotLogger(level="ERROR")
            hal = RobotHAL(robot=sim, logger=logger)
            sensors = SensorSuite(hal)
            localizer = RobotLocalizer(hal, sensors)
            terrain = TerrainClassifier(sensors)
            motion = MotionController(hal, sensors, localizer=localizer, terrain=terrain)
            comms = SupervisorComms(hal)
            watchdog = AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)

            summary = run_phase3_verification(
                hal,
                sensors,
                localizer,
                terrain,
                motion,
                comms,
                watchdog,
                logger,
                post_test_hold_s=0.4,
            )
            self.assertEqual(summary["segments_completed"], 2)
            self.assertEqual(summary["segments_attempted"], 2)
            self.assertFalse(summary["trap_detected"])
            self.assertTrue(summary["turn_check_ok"])
            self.assertGreaterEqual(summary["distance_from_start_m"], 0.17)
            self.assertEqual(len(terrain.known_traps), 0)
            self.assertEqual(summary["lop_count"], 0)
            self.assertIn("normal", summary["terrain_seen"])

        # 2. Extended 4-segment corridor probe DOES catch and recover from actual trap at (3,0)
        sim_trap = _World1CorridorSim(_make_default_epuck_devices(), base_y=-0.031)
        sim_trap.yaw = -math.pi / 2.0
        sim_trap._update_world_sensors()
        logger_t = RobotLogger(level="ERROR")
        hal_t = RobotHAL(robot=sim_trap, logger=logger_t)
        sensors_t = SensorSuite(hal_t)
        localizer_t = RobotLocalizer(hal_t, sensors_t)
        terrain_t = TerrainClassifier(sensors_t)
        motion_t = MotionController(hal_t, sensors_t, localizer=localizer_t, terrain=terrain_t)
        comms_t = SupervisorComms(hal_t)
        watchdog_t = AntiLopWatchdog(hal_t, sensors_t, localizer_t, terrain_t, motion_t, comms_t)
        sum_trap = run_phase3_verification(
            hal_t,
            sensors_t,
            localizer_t,
            terrain_t,
            motion_t,
            comms_t,
            watchdog_t,
            logger_t,
            max_probe_segments=4,
            post_test_hold_s=0.2,
        )
        self.assertGreaterEqual(sum_trap["segments_completed"], 2)
        self.assertTrue(sum_trap["trap_detected"])
        self.assertTrue(sum_trap["trap_recovered"])
        self.assertGreaterEqual(len(terrain_t.known_traps), 1)

    def test_phase3_bundler_produces_valid_standalone_controller(self):
        out_path = REPO_ROOT / "dist" / "rescue_bot_bundled.py"
        written = bundle_controller(REPO_ROOT / "rescue_bot", out_path)
        src = written.read_text(encoding="utf-8")
        ast.parse(src, filename=str(written))

        spec = importlib.util.spec_from_file_location("rescue_bot_phase3_bundle_test", str(written))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sim = _SimulatedDiffDriveRobot(_make_default_epuck_devices(), max_steps=600)
        sim.devices["colour_sensor"].bgra = bytes([249, 249, 249, 255])
        logger = mod.RobotLogger(level="ERROR")
        hal = mod.RobotHAL(robot=sim, logger=logger)
        sensors = mod.SensorSuite(hal)
        localizer = mod.RobotLocalizer(hal, sensors)
        terrain = mod.TerrainClassifier(sensors)
        motion = mod.MotionController(hal, sensors, localizer=localizer, terrain=terrain)
        comms = mod.SupervisorComms(hal)
        watchdog = mod.AntiLopWatchdog(hal, sensors, localizer, terrain, motion, comms)
        summary = mod.run_phase3_verification(
            hal, sensors, localizer, terrain, motion, comms, watchdog, logger, post_test_hold_s=0.2
        )
        self.assertGreaterEqual(summary["segments_completed"], 1)
        self.assertIn(b"G", sim.devices["emitter"].sent_packets)


if __name__ == "__main__":
    unittest.main(verbosity=2)
