# Performance Evaluation & Benchmarks

<div align="center">
  <img src="../assets/performance_chart.svg" alt="RescueBot Verified Performance Chart" width="100%"/>
</div>

Each benchmark tier below is reported distinctly and never conflated with general real-world accuracy.

---

## 1. Final Corrected Standalone Direct-Upload Verification (World 1)
Executed directly through Erebus `MainSupervisorWindow` (`robot0Controller.py`, `custom_robot_2950.json`, zero CLI args, zero env vars):

| Metric | Verified Result | Source Evidence |
| --- | --- | --- |
| **Final Official Score** | **199.03 points** | Erebus GameLog (`12-13-26 20,50,08`) |
| **Map Correctness** | **86.55%** (`33 × 33` matrix) | Official `MapScorer` evaluation |
| **Match Time / Remaining** | **5m 16s** (`2m 44s` remaining) | `05:16 Successful Exit` |
| **Lack of Progress (LoP)** | **0** | Official log & controller summary |
| **Misidentification Penalties** | **0** (`0 × -5`) | Official log & registry |
| **Targets Scored** | `2` cognitive (`F +30`, `P +30`), `1` victim (`S +18.75`), `1` checkpoint (`+10`) | Official log |
| **Bonuses** | Map Bonus **+101.40**, Exit Bonus **+8.88** | Official log |
| **Coverage** | **60** visited tiles, **63** walls, **67** edges, **0** frontiers remaining | `rescue_summary.json` |
| **Return Accuracy** | Returned cleanly, final start error **0.0015 m** (~2 mm) | `final_distance_from_start_m` |

### Discovered World 1 Map Matrix (`33 × 33`)
<div align="center">
  <img src="../assets/discovered_map_world1.svg" alt="Discovered 33x33 World 1 Official Map Matrix" width="85%"/>
</div>

---

## 2. Three-World Modular Competition Comparison
Evaluated across Erebus v26.1 Worlds 1, 2, and 3 (`480 s` match budget, `custom_robot_2950.json`):

| Build Variant | World 1 | World 2 | World 3 | 3-World Average | Autonomous Exits | Status |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| **Phase 8.6 (Selected Release)** | **231.06** | **201.36** | 170.18 | **200.87** | **3 / 3** | Published `main` + `release/` |
| **Phase 9 (Conservative Time Margin)** | 170.08 | 125.01 | **197.94** | 164.34 | 3 / 3 | Archived in dev workspace only |

- *Historical Single-World Best:* Phase 8.3 achieved `245.68` on World 1 (`87.8%` map correctness), and an earlier Phase 8.6 World 1 run (`181559`) reached `283.1`.

---

## 3. Synthetic Offline Perception Benchmark
Measured on controlled synthetic 64×40/64×64 test fixtures (`python release/rescue_bot_controller.py --perception-offline-test`):
- **Victims (`H/S/U + NEG`):** **`21 / 22` (`95.5%`)**, `FP = 0`, `FN = 1`
- **Cognitive Targets (`F/P/C/O + INV`):** **`15 / 17` (`88.2%`)**, `FP = 0`, `FN = 1`
- **Localization Fixture Error (`FOV = 1.000 rad`):** `0.0005 m`
- **Mean Frame Latency:** `~4.1 ms / frame` (`0` live transmissions)

*Note:* Synthetic fixtures test geometric/color invariants deterministically and do **not** represent unconstrained real-camera accuracy.

---

## 4. Automated Regression Suite
- **Local Pre-Release Run (Phase 10.1):** `113 / 113` tests passed in `18.336 s` (covers HAL, kinematics, localization, terrain filtering, LiDAR corridors, mapping, path planning, perception boundaries, rescue scheduling, reporting safety, and isolated standalone controller dispatch).
- **Clean CI Run (`RescueBot-Erebus`):** `107` simulator-free unit + subprocess tests executed cleanly on every push (`2` local Erebus `MainSupervisor` `ProtoGenerator`/`Robot` checks cleanly skipped when `game/` files are absent).
