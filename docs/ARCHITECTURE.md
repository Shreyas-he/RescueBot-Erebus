# System Architecture

<div align="center">
  <img src="../assets/architecture.svg" alt="RescueBot Layered Architecture" width="100%"/>
</div>

## Design Philosophy
`RescueBot` is organized as a modular 23-file Python package (`rescue_bot/`) that compiles via an AST bundler (`tools/bundle_controller.py`) into one dependency-contained upload file (`release/rescue_bot_controller.py`) with zero external repository dependencies at competition runtime.

## Module Responsibilities

| Layer | Module | Core Responsibility |
| --- | --- | --- |
| **Config & Logging** | `config.py`, `logging_utils.py` | Geometry (`0.120 m` tile / `0.060 m` half-tile), thresholds, terrain rules, structured `RobotLogger` |
| **Hardware Abstraction** | `hal.py`, `sensors.py`, `camera.py` | Auto-discovery (`custom_robot_2950.json` & `default_epuck` fallback), velocity control, LiDAR sectors, BGRA->BGR cameras |
| **Localization & Env** | `localization.py`, `terrain.py`, `obstacle_detection.py` | GPS+IMU+encoder pose estimation, Y-drop trap sensing, RGB floor/checkpoint/swamp/passage classification, swept LiDAR clearance |
| **Computer Vision** | `victim_recognition.py`, `cognitive_recognition.py`, `perception.py` | H/S/U template + topology classifier, 5-ring HSV cognitive classifier, multi-camera spatial/temporal deduplication |
| **Target Pipeline** | `target_localization.py`, `target_registry.py`, `rescue_reporting.py`, `rescue_coordinator.py` | Camera FOV + LiDAR range projection, Kalman uncertainty refinement, approach candidate planning, 9B `'i i c'` packing |
| **Mapping & Navigation** | `maze_map.py`, `path_planner.py`, `exploration.py`, `kinematics.py`, `watchdog.py` | `4x4` subgrid `MapAnswer` serialization, turn/swamp-weighted Dijkstra, 14-state exploration FSM, PID control, anti-LoP watchdog |
| **Comms & Packaging** | `comms.py`, `perception_eval.py`, `main.py` | Tick-isolated supervisor emitter/receiver (`'G'`, `'L'`, `'M'`, `'E'`), synthetic perception benchmark, CLI/standalone dispatch |

## Standalone Entrypoint Architecture (Phase 10.1)
Webots launches `robot0Controller.py` directly without user CLI flags and may pass empty `controllerArgs` (`""`). Inside `main.py`, the packaged release sets `STANDALONE_COMPETITION_DEFAULT = True`: unless an explicit diagnostic/dry-run CLI flag (`--rescue-dry-run-test`, `--perception-offline-test`, `--camera-test`, `--phase`, etc.) is provided on `sys.argv`, `main()` dispatches full competition execution (`phase="6"`, `competition_mode=True`, `confirm_live=True`, `submit_map=True`, `send_exit=True`, `480.0 s` match budget) and prints a startup verification banner.
