<div align="center">
  <img src="assets/banner.svg" alt="RescueBot-Erebus Hero Banner" width="100%"/>
</div>

<div align="center">

[![Python 3.11](https://img.shields.io/badge/Python-3.11-0ea5e9?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Webots R2023b](https://img.shields.io/badge/Webots-R2023b-0f766e?style=flat-square)](https://cyberbotics.com/)
[![Erebus v26.1](https://img.shields.io/badge/Erebus-v26.1-0284c7?style=flat-square)](https://erebus.rcj.cloud/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-14b8a6?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Robot Budget](https://img.shields.io/badge/Robot%20Budget-2950%2F3000-06b6d4?style=flat-square)](robot_config/custom_robot_2950.json)
[![CI](https://github.com/Shreyas-he/RescueBot-Erebus/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreyas-he/RescueBot-Erebus/actions/workflows/ci.yml)

</div>

**RescueBot-Erebus** is a modular autonomous rescue robot software stack engineered for **RoboCupJunior Rescue Simulation (Erebus v26.1)** in **Webots R2023b**. It combines `360°` LiDAR swept-corridor navigation, GPS + InertialUnit + encoder localization, hybrid DFS + Dijkstra maze exploration, perspective-rectified OpenCV victim and cognitive target recognition, compliant `9-byte` target reporting, `4×4` subgrid official map serialization, and autonomous return-to-start exit execution—packaged into both a clean 23-module codebase (`rescue_bot/`) and a verified single-file competition bundle (`release/rescue_bot_controller.py`).

---

## Table of Contents

- [Project Highlights](#project-highlights)
- [Visual Demonstration](#visual-demonstration)
- [Verified Performance Metrics](#verified-performance-metrics)
- [Technology Stack](#technology-stack)
- [System Architecture & Autonomous Workflows](#system-architecture--autonomous-workflows)
- [Robot Hardware Configuration](#robot-hardware-configuration)
- [Computer Vision & Rescue Reporting](#computer-vision--rescue-reporting)
- [Mapping & Scoring Protocol](#mapping--scoring-protocol)
- [Installation & Quick Start](#installation--quick-start)
- [Development & Diagnostic Modes](#development--diagnostic-modes)
- [Repository Structure](#repository-structure)
- [Automated Testing & CI](#automated-testing--ci)
- [Known Limitations & Roadmap](#known-limitations--roadmap)
- [Acknowledgments & Licensing](#acknowledgments--licensing)

---

## Project Highlights

- **Standalone Competition Verification (World 1):** **199.03 official points**, **86.55% map correctness**, **0 Loss of Progress (LoP)**, **0 misidentification penalties**, **0.0015 m** final return error, finishing cleanly in **5m 16s** (`2m 44s` remaining).
- **Multi-World Reliability:** Verified across three distinct Erebus competition worlds (**200.87 average points** and **3/3 autonomous exits** in the selected Phase 8.6 build; up to **245.68** historical best).
- **Single-File Production Bundler:** AST-based packager (`tools/bundle_controller.py`) compiles 23 modular source files into a self-contained competition file (`release/rescue_bot_controller.py`, zero internal imports, automatic Webots startup with no CLI arguments required).
- **Zero-Trust Sensor & Safety Discipline:** Uses only competition-permitted onboard sensors (`custom_robot_2950.json` + default E-puck fallback), never accesses hidden simulator world data, and preserves automatic Erebus LoP and dry-run test guards.

---

## Visual Demonstration

### Autonomously Discovered `33 × 33` Map Matrix (World 1 — 86.55% Official Correctness)
Rendered directly from verified standalone simulation output (`60` visited tiles, `63` walls, `67` edges, `0` remaining frontiers):

<div align="center">
  <img src="assets/discovered_map_world1.svg" alt="Discovered 33x33 World 1 Official Map Matrix" width="88%"/>
</div>

### Real Onboard Camera Perception Captures
Annotated `64 × 40` diagnostic frames recorded passively during early E-puck perception testing (`debug/perception_test/annotated/`):

| Human Victim (`H`) Detection | Cognitive Target (`C`) Detection | Cognitive Target (`P`) Detection |
| :---: | :---: | :---: |
| <img src="assets/screenshots/perception_victim_h_annotated.png" width="220" alt="Victim H Annotated"/> | <img src="assets/screenshots/perception_cognitive_c_annotated.png" width="220" alt="Cognitive C Annotated"/> | <img src="assets/screenshots/perception_cognitive_p_annotated.png" width="220" alt="Cognitive P Annotated"/> |

---

## Verified Performance Metrics

> **Note:** Modular simulations, standalone direct-upload simulations, controlled offline CV fixtures, and `unittest` checks are reported separately to keep comparisons strictly accurate.

<div align="center">
  <img src="assets/performance_chart.svg" alt="Verified Performance and Score Breakdown" width="100%"/>
</div>

### 1. Final Standalone Direct-Upload Simulation (World 1 — `MainSupervisorWindow`)
Controller: [`release/rescue_bot_controller.py`](release/rescue_bot_controller.py) (`version_build: phase8_6_standalone_2950`) with [`release/custom_robot_2950.json`](release/custom_robot_2950.json).

| Category | Result | Score / Value |
| --- | --- | ---: |
| Cognitive Targets Identified | `2` (`F`, `P`) — 0 penalties | **+60.00 pts** |
| Human Victims Identified | `1` (`S`, correct type) — 0 penalties | **+18.75 pts** |
| Checkpoints Found | `1` confirmed CorrodedMetal tile | **+10.00 pts** |
| Official Map Bonus | `86.55%` correctness (`33 × 33` matrix) | **+101.40 pts** |
| Autonomous Exit Bonus | Returned to `(0, 0)` within `1.5 mm` | **+8.88 pts** |
| **Total Official Score** | **0 LoP, 5m 16s elapsed (`2m 44s` remaining)** | **199.03 pts** |

<details>
<summary>2. Three-World Modular Comparison, Offline CV Fixtures &amp; Test Suite Summary</summary>

#### Modular Three-World Evaluation (`custom_robot_2950.json`, 480 s budget)
| Controller Version | World 1 | World 2 | World 3 | 3-World Avg | Autonomous Exits | Status |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| **Phase 8.6 (Selected Release)** | **231.06** | **201.36** | 170.18 | **200.87** | **3 / 3** | Published `main` + `release/` |
| **Phase 9 (Conservative Time Margin)** | 170.08 | 125.01 | **197.94** | 164.34 | 3 / 3 | Archived separately in local dev |

*Earlier World 1 runs achieved `245.68` (Phase 8.3 baseline) and `283.1` (Phase 8.6 modular run).*

#### Controlled Synthetic Offline Perception Benchmark (`--perception-offline-test`)
- **Victim Recognition (`H/S/U + NEG`):** `21 / 22` (`95.5%`), `0` false positives, `1` false negative
- **Cognitive Recognition (`F/P/C/O + INV`):** `15 / 17` (`88.2%`), `0` false positives, `1` false negative
- **Localization Fixture Error (`FOV = 1.000 rad`):** `0.0005 m` | **Mean latency:** `~4.1 ms / frame`

#### Local Automated Test Suite (`unittest`)
- **Pre-release workspace run:** `113 / 113` passing after Phase 10.1 (`107` standalone non-simulator tests executed in clean CI + `2` local Erebus `MainSupervisor` `ProtoGenerator`/`Robot` checks skipped cleanly when `game/` is absent).

</details>

---

## Technology Stack

Every component listed below is directly implemented in `rescue_bot/` or verified in `tests/`:

| Domain | Technologies & Methods | Engineering Purpose |
| --- | --- | --- |
| **Core Language & Simulator** | Python 3.11, Webots R2023b, Erebus v26.1 | Real-time `32 ms` simulation stepping and supervisor protocol comms |
| **Computer Vision** | OpenCV, NumPy, Pillow | BGRA-to-BGR acquisition, adaptive thresholding, perspective warping, `H/S/U` template/topology scoring, `5-ring` HSV cognitive decoding |
| **Perception & Estimation** | Pinhole projection + LiDAR/wall raycast + Inverse-variance Kalman fusion | `3D -> 2D` planar target localization with distance-uncertainty bounds |
| **Navigation & Mapping** | Hybrid DFS + Turn/Swamp-Weighted Dijkstra, 14-State FSM, `4×4` subgrid occupancy | Unknown maze exploration, corridor centering, obstacle/trap avoidance, official map matrix export |
| **Control & Safety** | Differential PID twist/heading controller, Anti-LoP Watchdog, Slip/Progress check | Accurate turns (`InertialUnit` + gyro fallback), wheel-slip decoupling in swamps, `< 20 s` auto-LoP guard |
| **Verification & CI** | Python `unittest`, AST single-file bundler, GitHub Actions | `107` CI unit/subprocess tests, Python 3.11 bytecode check, JSON budget validation, SHA-256 bundle audit |

---

## System Architecture & Autonomous Workflows

<div align="center">
  <img src="assets/architecture.svg" alt="RescueBot Layered Architecture Diagram" width="100%"/>
</div>

### Autonomous Decision-Making Flow (`exploration.py`)

```mermaid
flowchart TD
    START([Webots Startup]) --> INIT["INITIALIZE & CALIBRATE<br/>Hardware profile, GPS origin, IMU yaw"]
    INIT --> OBS["OBSERVE<br/>Settled LiDAR/IR + Terrain + Pose sync"]
    OBS -->|Low match time| RET["RETURN_TO_START<br/>Safe Dijkstra route to (0,0)"]
    OBS -->|Confirmed target queued| RES["RESCUE_TARGET<br/>Execute RescueCoordinator cycle"]
    OBS -->|Explore| SEL["SELECT_DIRECTION<br/>DFS unvisited neighbor -> Dijkstra frontier"]
    SEL -->|Target tile chosen| MOVE["ALIGN -> MOVE_FORWARD<br/>Corridor centering & GPS+Encoder check"]
    MOVE -->|Arrived| UMAP["UPDATE_MAP<br/>Mark visited, edge OPEN, LiDAR subgrid"]
    MOVE -->|Wall / Trap / Slip| SAF["HANDLE_OBSTACLE / HANDLE_TRAP / RECOVER"]
    SAF --> OBS
    UMAP --> OBS
    SEL -->|0 frontiers remain| ENDG["ENDGAME_OPTIMIZATION<br/>Revisit deferred & ambiguous candidates"]
    ENDG --> RET
    RET -->|Inside start tile| FIN["Transmit 'M' Map Matrix -> Wait ticks -> Transmit 'E' Exit"]
```

### Rescue Target Processing Flow (`rescue_coordinator.py`, `rescue_reporting.py`)

```mermaid
flowchart LR
    F["64x64 Camera Frames"] --> D["H/S/U or F/P/C/O Detection"]
    D --> L["TargetLocalizer<br/>Runtime FOV + LiDAR Raycast"]
    L --> R["TargetRegistry<br/>Viewpoint-Weighted Kalman Fusion"]
    R --> A["Approach Planner<br/>Host-Tile Priority + LOS Check"]
    A --> C["Close Reacquire & Creep<br/>Target <= 0.062 m (< 0.090 m limit)"]
    C --> W["Stationary Dwell >= 1.35 s<br/>Radial Margin & Same-Side Validation"]
    W --> E["Emit 9-Byte ('i i c') Report + Poll 'G' Score"]
```

Further details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ALGORITHMS.md](docs/ALGORITHMS.md).

---

## Robot Hardware Configuration

<div align="center">
  <img src="assets/hardware_config.svg" alt="Custom 2950-point Robot Hardware Diagram" width="100%"/>
</div>

The controller uses [`robot_config/custom_robot_2950.json`](robot_config/custom_robot_2950.json) (`2950 / 3000` points: dual `wheel1/2` motors + encoders, `360°` LiDAR, GPS, `InertialUnit`, `colour_sensor`, twin angled `64×64` cameras `camera_left`/`camera_right` at `±25°`, plus supervisor `emitter`/`receiver`) and retains full fallback compatibility for the default Webots E-puck. See [docs/HARDWARE.md](docs/HARDWARE.md).

---

## Computer Vision & Rescue Reporting

- **Victim Classification (`victim_recognition.py`):** Fuses adaptive and global ink masks, rectifies perspective tilt on `0.016 × 0.016 m` plaques, scores `H/S/U` (`Phi/Psi/Omega` + Latin glyph templates), and rejects closed `'O'` shapes vs `'Omega'`/`'U'` loops.
- **Cognitive Target Classification (`cognitive_recognition.py`):** Rectifies elliptical `0.040 × 0.040 m` 5-ring plaques and sums HSV/BGR radial ring codes (`K=-2, R=-1, Y=0, G=+1, B=+2` -> `F, P, C, O`).
- **Reporting Compliance (`rescue_reporting.py`):** Enforces `<= 0.090 m` distance (`<= 0.062 m` positioning target), same-side surface geometry, `>= 1.0 s` stationary velocity dwell (`1.376 s` observed), strict spatial duplicate filtering across opposite wall faces, and exact 9-byte `'i i c'` cm packets.

---

## Mapping & Scoring Protocol

- **Texture-Verified Checkpoints (`terrain.py`):** Combines RGB bounds with a 12-frame brightness-variance signature to accept genuine `CorrodedMetal` checkpoints while rejecting uniform grey flooring (`RGB~(152,152,152)`).
- **Subgrid & `MapAnswer` Serialization (`maze_map.py`):** Fuses settled LiDAR scans onto `0.030 m` (`4×4` per tile) lattices for half-tile walls, records traps/swamps/checkpoints/passages, snaps confirmed targets onto wall surfaces, and isolates `'M'` map submission from `'E'` exit transmission on separate supervisor ticks (`comms.py`).

---

## Installation & Quick Start

> **Zero External AI Dependencies:** No Antigravity environment, AI subscription, or paid API keys are needed to install, verify, or compete with this robot.

1. Install **Python 3.11** ([python.org](https://www.python.org/downloads/)), **Webots R2023b** ([cyberbotics.com](https://cyberbotics.com/)), and **Erebus v26.1** ([github.com/robocup-junior/erebus/releases](https://github.com/robocup-junior/erebus/releases)).
2. Clone and install dependencies:
   ```powershell
   git clone https://github.com/Shreyas-he/RescueBot-Erebus.git
   cd RescueBot-Erebus
   pip install -r requirements.txt
   ```
3. Open `<EREBUS_DIR>/game/worlds/world1.wbt` in Webots.
4. In the **Erebus MainSupervisor** Robot Window:
   - Keep **Remote** mode disabled and automatic **Lack of Progress** enabled.
   - Load [`release/custom_robot_2950.json`](release/custom_robot_2950.json) via **Load robot JSON** (reset world if prompted).
   - Load [`release/rescue_bot_controller.py`](release/rescue_bot_controller.py) via **Load controller** (`robot0Controller`).
5. Click **Run**. The standalone controller prints its startup banner (`version_build : phase8_6_standalone_2950`) and runs the full `480 s` competition mission automatically with no manual CLI flags or env vars.

Full step-by-step setup (including Windows MySQL OpenSSL `PATH` isolation) is in [docs/INSTALLATION.md](docs/INSTALLATION.md).

---

## Development & Diagnostic Modes

All terminal diagnostic and dry-run commands keep live scoring packets **disabled (`0` live reports)**:

```powershell
# Offline synthetic perception & packet benchmark (no Webots needed)
python release/rescue_bot_controller.py --perception-offline-test

# Safe integrated dry-run against Webots <extern> controller (0 live score transmissions)
python -m rescue_bot.main --phase 6 --competition-mode --rescue-dry-run-test

# Rebuild standalone release bundle from modular source
python tools/bundle_controller.py --out-file release/rescue_bot_controller.py --competition-entry --build-id phase8_6_standalone_2950
```

---

## Repository Structure

```text
RescueBot-Erebus/
├── .github/
│   ├── workflows/ci.yml               # Python 3.11 CI: compile, JSON audit, bundle check, offline CV & unittest
│   ├── ISSUE_TEMPLATE/                # Bug report & feature templates
│   └── pull_request_template.md
├── assets/                            # Original dark-theme SVGs, 33x33 map render, annotated camera frames
├── docs/                              # Architecture, algorithms, hardware, installation, benchmarks, troubleshooting
├── release/
│   ├── rescue_bot_controller.py       # Verified zero-arg standalone competition controller (Phase 8.6 + 10.1)
│   └── custom_robot_2950.json         # Legal 2950/3000 Erebus custom robot definition
├── rescue_bot/                        # 23 modular Python packages (exact source of release controller)
├── robot_config/
│   └── custom_robot_2950.json
├── tests/                             # Automated regression suite (unit + isolated controller subprocess tests)
├── tools/
│   └── bundle_controller.py           # AST-based single-file competition packager
├── CHANGELOG.md
├── CONTRIBUTING.md
├── README.md
├── SECURITY.md
├── requirements.txt
└── requirements-dev.txt
```

---

## Automated Testing & CI

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push/PR to `main` under **Python 3.11** (`ubuntu-latest`):
- Bytecode compilation (`python -m compileall -q rescue_bot tools tests release`)
- Custom robot budget validation (`2950 / 3000 pts`)
- AST & SHA-256 rebuild check confirming `rescue_bot/` produces byte-identical `release/rescue_bot_controller.py`
- Offline synthetic perception benchmark (`--perception-offline-test`, `0` live packets)
- Non-simulator unit + subprocess regression suite (`python -m unittest discover -s tests -v`; the local Erebus `ProtoGenerator` test is skipped cleanly when `game/` is absent, and CI does not launch live Webots physics).

---

## Known Limitations & Roadmap

- **Current Limitations (detailed in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)):**
  - World-to-world map correctness varies across irregular/half-tile or swamp-dense maps (`25.63%` in World 2 vs `86.55%` in World 1).
  - Phase 8.6 maximizes exploration yield with tighter exit buffers (`2 s` left on World 2, `16 s` left on World 3).
  - Occasional target misidentifications (`-5`) occur on steep oblique corners or low-pixel victims (though `0` penalties occurred in the `199.03` World 1 standalone run).
- **Future Roadmap:** Adaptive half-tile frontier probing for curved/narrow rooms, safer dynamic swamp-multiplier return reserves (building on experimental Phase 9 findings), and close-range viewpoint tie-breaking for ambiguous human victims.

---

## Acknowledgments & Licensing

- **Competition Platform & Simulator:** [RoboCupJunior](https://junior.robocup.org/), [Erebus Rescue Simulation v26.1](https://erebus.rcj.cloud/) ([robocup-junior/erebus](https://github.com/robocup-junior/erebus)), and [Cyberbotics Webots R2023b](https://cyberbotics.com/).
- **Open-Source Libraries:** [NumPy](https://numpy.org/), [OpenCV (`opencv-python`)](https://opencv.org/), and [Pillow](https://python-pillow.org/).
- **Licensing Status:** This repository publishes only original `rescue_bot` controller code, tests, diagrams, and configuration authored for Erebus v26.1—no third-party simulator source files or world maps are redistributed here. **A `LICENSE` file has intentionally been left pending maintainer approval** before selecting a specific OSI open-source license (`MIT`, `Apache-2.0`, etc.).
