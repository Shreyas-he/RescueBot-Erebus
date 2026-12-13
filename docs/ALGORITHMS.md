# Algorithms & Control Flows

## 1. Autonomous Navigation State Machine (`AutonomousExplorer`)

```mermaid
flowchart TD
    INIT["INITIALIZE & CALIBRATE<br/>Hardware audit, GPS origin, IMU/probe yaw"] --> OBS["OBSERVE<br/>Settled LiDAR/IR scan + Terrain + Pose sync"]
    OBS -->|"Time budget low"| RET["RETURN_TO_START<br/>Dijkstra / Fallback to (0,0)"]
    OBS -->|"Pending high-value target"| RES["RESCUE_TARGET<br/>RescueCoordinator cycle"]
    OBS -->|"Normal exploration"| SEL["SELECT_DIRECTION<br/>DFS adjacent preference -> Dijkstra frontier"]
    SEL -->|"Unvisited neighbor"| ALN["ALIGN -> MOVE_FORWARD -> UPDATE_MAP"]
    ALN -->|"Obstacle / Trap / Slip"| REC["HANDLE_OBSTACLE / HANDLE_TRAP / RECOVER"]
    REC --> OBS
    ALN -->|"Arrived (GPS + Encoder validated)"| OBS
    SEL -->|"No frontiers left"| END["ENDGAME_OPTIMIZATION<br/>Reconsider deferred & obs=1 victims"]
    END --> RET
    RET -->|"At start (0,0)"| FIN["FINISHED<br/>Map ('M') -> Supervisor ticks -> Exit ('E')"]
```

### Hybrid Exploration & Path Planning (`PathPlanner`)
- **Adjacent Frontier Priority:** Evaluates open unvisited neighbors with a turn-aligned bias (`N -> E -> S -> W` deterministic tiebreaking).
- **Turn- & Swamp-Weighted Dijkstra:** Routes across verified `EdgeState.OPEN` non-trap edges using edge traversal costs (`step_cost=1.0`, `turn_90_cost=0.35`, `swamp_penalty=6.0`).
- **Map Reconciliation:** If obstacles transiently invalidate a previously traversed corridor, `MazeMap.reconcile_traversed_edges()` reopens non-trap traversed edges while protecting against repeated trap or confirmed-wall hazards.

### Motion Validation & Safety (`MotionController`, `AntiLopWatchdog`)
- **Corridor Centering:** Computes proportional lateral steering trim from left/right LiDAR sector minima (`90°`, `-90°`) and forward diagonal clearance (`±38°`).
- **Slip & Progress Validation:** Compares wheel encoder distance against directional GPS projection; flags `suspected_slip` or `insufficient_progress` before falsely marking an unreached tile as visited.
- **Anti-LoP Watchdog:** Monitors stationary idle time (`< 20 s` Erebus auto-LoP threshold), stall windows, vertical GPS `Y` drops (`trap_drop`), and official `'L'` relocation packets.

---

## 2. Rescue Target Processing Flowchart (`RescueCoordinator`)

```mermaid
flowchart LR
    CAM["Camera Frames<br/>(64x64 BGRA->BGR)"] --> PER["VictimRecognizer (H/S/U)<br/>CognitiveRecognizer (F/P/C/O)"]
    PER --> LOC["TargetLocalizer<br/>Runtime FOV + LiDAR/Wall Raycast"]
    LOC --> REG["TargetRegistry<br/>Inverse-Variance Kalman Fusion<br/>Viewpoint Independence Weighting"]
    REG -->|"Confirmed & reachable"| APP["Safe Approach Planning<br/>Host-tile preference + Obstacle avoid"]
    APP --> REACQ["Close Reacquisition & Fine Creep<br/>Target <= 0.062 m inside 0.090 m limit"]
    REACQ -->|"Clear LOS & stable purity"| DWELL["Stationary Verification<br/>Zero velocity >= 1.35 s (> 1.0 s rule)"]
    DWELL -->|"Radial margin <= 0.090 m"| TX["Pack & Emit 9-Byte ('i i c') Report<br/>Poll 'G' GameInfo Delta"]
```

### Victim Recognition (`victim_recognition.py`)
- Adaptive + global ink mask fusion extracts dark symbol contours inside bright `0.016 × 0.016 m` plaques.
- Perspective warp normalizes rotated candidates and compares against multi-angle templates (`H/Phi`, `S/Psi`, `U/Omega` + Latin glyphs), using closed-loop `'O'` vs open `'Omega'`/`'U'` topological checks to suppress circular distractors.

### Cognitive Target Recognition (`cognitive_recognition.py`)
- Elliptical contour detection locates `0.040 × 0.040 m` concentric 5-ring plaques.
- Perspective-rectified radial ring sampling classifies `K=-2, R=-1, Y=0, G=+1, B=+2` in HSV/BGR color space and sums ring weights (`0=F, 1=P, 2=C, 3=O`).

---

## 3. Mapping & Terrain Classification (`terrain.py`, `maze_map.py`)
- **CorrodedMetal Checkpoint Filtering:** Distinguishes metallic checkpoints from uniform grey flooring (`RGB~(152,152,152)`) using a 12-frame brightness-variance texture detector plus spatial multi-hit confirmation (`update_tile_terrain`), correcting weak transient false positives if contradictory `NORMAL` frames accumulate.
- **Subgrid & `4x4` Matrix Serialization:** Projects settled LiDAR rays into `0.030 m` (`4x4` per tile) free/wall lattices to capture half-tile and interior walls, snaps confirmed targets onto adjacent wall cells, and emits `'M'` prior to `'E'` on separate supervisor ticks.
