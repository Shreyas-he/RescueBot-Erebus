"""Phase 10.1 regression tests for standalone competition startup, dispatch, banner, and dry-run isolation."""

import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_CTRL = REPO_ROOT / "release" / "rescue_bot_controller.py"
DIST_CTRL = REPO_ROOT / "dist" / "rescue_bot_bundled.py"

_MOCK_CONTROLLER_PY = '''
import struct

class _Cam:
    def __init__(self, name):
        self.name = name
    def enable(self, ms): pass
    def getSamplingPeriod(self): return 32
    def getWidth(self): return 64
    def getHeight(self): return 64
    def getFov(self): return 1.0
    def getNear(self): return 0.0055
    def getImage(self): return bytes([128, 128, 128, 255] * (64 * 64))

class _Lidar:
    def enable(self, ms): pass
    def enablePointCloud(self): pass
    def getSamplingPeriod(self): return 32
    def getHorizontalResolution(self): return 360
    def getNumberOfLayers(self): return 3
    def getFov(self): return 6.283185307179586
    def getMinRange(self): return 0.01
    def getMaxRange(self): return 1.0
    def getLayerRangeImage(self, layer): return [0.04] * 360

class _Dev:
    def __init__(self, name):
        self.name = name
        self.sent = []
    def enable(self, ms): pass
    def getSamplingPeriod(self): return 32
    def setPosition(self, v): pass
    def setVelocity(self, v): pass
    def getValue(self): return 0.0
    def getValues(self):
        if self.name == "colour_sensor":
            return [248.0, 248.0, 248.0]
        return [0.0, 0.0, 0.0]
    def getRollPitchYaw(self): return [0.0, 0.0, 0.0]
    def send(self, payload):
        self.sent.append(payload)
    def getQueueLength(self): return 0
    def getBytes(self): return b""
    def nextPacket(self): pass

class Robot:
    def __init__(self):
        self._t = 0.0
        self.devices = {
            "wheel1 motor": _Dev("wheel1 motor"),
            "wheel2 motor": _Dev("wheel2 motor"),
            "wheel1 sensor": _Dev("wheel1 sensor"),
            "wheel2 sensor": _Dev("wheel2 sensor"),
            "lidar": _Lidar(),
            "gps": _Dev("gps"),
            "inertial_unit": _Dev("inertial_unit"),
            "colour_sensor": _Dev("colour_sensor"),
            "camera_left": _Cam("camera_left"),
            "camera_right": _Cam("camera_right"),
            "emitter": _Dev("emitter"),
            "receiver": _Dev("receiver"),
        }
    def getBasicTimeStep(self): return 32
    def getTime(self): return self._t
    def step(self, ms):
        self._t += ms / 1000.0
        return -1 if self._t >= 0.45 else 0
    def getDevice(self, n):
        return self.devices.get(n)
    def getDeviceByIndex(self, i):
        return None
    def getNumberOfDevices(self):
        return 0
'''


class Phase101StandaloneStartupTests(unittest.TestCase):
    def _run_isolated(self, cli_args, env_overrides=None):
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td)
            ctrl_dir = work_root / "robot0Controller"
            ctrl_dir.mkdir(parents=True, exist_ok=True)
            target_py = ctrl_dir / "robot0Controller.py"
            shutil.copy2(UPLOAD_CTRL, target_py)
            (ctrl_dir / "controller.py").write_text(_MOCK_CONTROLLER_PY, encoding="utf-8")

            env = os.environ.copy()
            for k in ("RESCUE_BOT_PHASE", "RESCUE_BOT_SMOKE", "RESCUE_BOT_EXPLORE_TIME_S", "RESCUE_BOT_LIVE_SCORING"):
                env.pop(k, None)
            if env_overrides:
                env.update(env_overrides)

            proc = subprocess.run(
                [sys.executable, str(target_py), *cli_args],
                cwd=str(ctrl_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return proc

    def test_zero_arg_spurious_webots_args_and_stale_env_dispatch_full_competition(self) -> None:
        cases = [
            ("zero_args", [], {}),
            ("empty_controller_arg_and_flag", ["", "--webots-port=1234"], {}),
            ("stale_env_vars_and_empty_arg", [""], {"RESCUE_BOT_PHASE": "4", "RESCUE_BOT_SMOKE": "1", "RESCUE_BOT_EXPLORE_TIME_S": "5"}),
        ]
        for label, argv, env_ov in cases:
            with self.subTest(case=label):
                proc = self._run_isolated(argv, env_ov)
                combined = proc.stdout + "\n" + proc.stderr
                self.assertEqual(proc.returncode, 0, msg=combined)
                self.assertIn("RESCUEBOT COMPETITION CONTROLLER STARTUP VERIFICATION", combined)
                self.assertIn("version_build      : phase8_6_standalone_2950", combined)
                self.assertIn("execution_mode     : phase8_competition_live (STANDALONE_COMPETITION_DEFAULT)", combined)
                self.assertIn("active_phase       : 6", combined)
                self.assertIn("robot_profile      : custom_lidar_imu", combined)
                self.assertIn("perception_enabled : True", combined)
                self.assertIn("rescue_coord       : True", combined)
                self.assertIn("live_scoring       : True", combined)
                self.assertIn("map_submission     : True", combined)
                self.assertIn("exit_packet        : True", combined)
                self.assertIn("time_budget_s      : 480.0", combined)
                self.assertIn("map_submitted=True", combined)
                self.assertIn("exit_sent=True", combined)

    def test_explicit_dry_run_and_offline_flags_never_transmit_live(self) -> None:
        proc_dry = self._run_isolated(["--rescue-dry-run-test", "--max-time", "0.3"])
        out_dry = proc_dry.stdout + "\n" + proc_dry.stderr
        self.assertEqual(proc_dry.returncode, 0, msg=out_dry)
        self.assertIn("execution_mode     : phase6_rescue_dry_run (CLI_EXPLICIT)", out_dry)
        self.assertIn("live_scoring       : False", out_dry)
        self.assertIn("map_submission     : False", out_dry)
        self.assertIn("exit_packet        : False", out_dry)
        self.assertIn("live_reports_sent=0, map_submitted=False, exit_sent=False", out_dry)

        proc_off = self._run_isolated(["--perception-offline-test"])
        self.assertEqual(proc_off.returncode, 0, msg=proc_off.stdout + "\n" + proc_off.stderr)
        self.assertIn("Live Reports Sent=0", proc_off.stdout)

    def test_bundle_ast_clean_imports_and_no_personal_paths(self) -> None:
        from tools.bundle_controller import bundle_controller

        with tempfile.TemporaryDirectory() as tmp:
            dist_path = (
                DIST_CTRL
                if DIST_CTRL.exists()
                else bundle_controller(
                    REPO_ROOT / "rescue_bot",
                    Path(tmp) / "rescue_bot_bundled.py",
                )
            )
            for path, expected_default in ((UPLOAD_CTRL, True), (dist_path, False)):
                txt = path.read_text(encoding="utf-8")
                tree = ast.parse(txt, filename=str(path))
                bad = [
                    n for n in ast.walk(tree)
                    if (isinstance(n, ast.ImportFrom) and n.module and "rescue_bot" in n.module)
                    or (isinstance(n, ast.Import) and any("rescue_bot" in a.name for a in n.names))
                ]
                self.assertEqual(bad, [], msg=f"Unresolved internal imports in {path}")
                for hit in ("C:\\Erebus", "Shreyas", "C:\\Users"):
                    self.assertNotIn(hit.lower(), txt.lower())
                self.assertIn(
                    f"STANDALONE_COMPETITION_DEFAULT: bool = {expected_default}",
                    txt,
                )


if __name__ == "__main__":
    unittest.main()
