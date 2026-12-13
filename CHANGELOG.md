# Changelog

All notable verified milestones leading to the `v1.0.0` portfolio release are summarized below.

## [v1.0.0] - 2026-12-13 (Recommended Competition Release: Phase 8.6 + Phase 10.1 Startup Fix)
### Verified Competition Highlights
- **Direct-Upload Standalone Simulation (World 1):** `199.03` pts, `86.55%` Map Correctness, `0` LoP, `0` misidentifications, `5m 16s` duration (`2m 44s` remaining), `1.5 mm` return-to-start error.
- **3-World Modular Evaluation:** `200.87` avg (`231.06` W1, `201.36` W2, `170.18` W3) with `3/3` autonomous exits.

### Engineering Changes Included in Release Branch
- **Phase 10.1:** Fixed zero-argument / Webots `controllerArgs ""` / stale env-var startup dispatch inside `main.py` (`STANDALONE_COMPETITION_DEFAULT`), added competition startup verification banner and read-only diagnostic fallback.
- **Phase 8.6:** Added uncertainty-aware radial reporting margin, O-loop vs Omega/U stroke topology refinement, distinct-viewpoint localization weighting, host-tile approach retention, obstacle retry protection, endgame ambiguous-victim tiebreaks, and official target map retention.
- **Phase 8.1 – 8.5:** Eliminated `RGB=(152,152,152)` false checkpoints via 12-frame texture detection, sequential tick-isolated map/exit submission (`'M'` then `'E'`), subgrid wall mapping, and duplicate-target suppression.
- **Phase 2 – 7:** Built modular HAL (`custom_robot_2950.json` + default E-puck), kinematics with GPS/encoder directional validation, hybrid DFS+Dijkstra exploration, H/S/U victim & F/P/C/O cognitive recognition pipelines, and 9-byte Erebus protocol reporting.

### Development Branch Note
- An experimental **Phase 9** conservative-time-margin branch (`164.34` 3-world avg, `39–61 s` exit buffer, `197.94` on World 3) was evaluated separately in the local development workspace and intentionally left out of `main` so published `rescue_bot/` matches `release/rescue_bot_controller.py` byte-for-byte.
