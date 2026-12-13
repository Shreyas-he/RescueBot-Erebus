# Troubleshooting & Known Limitations

## Known Engineering Limitations

1. **Cross-World Map Correctness Variance (`25.63%` in World 2 vs `86.55%` in World 1):**
   - Complex mazes containing narrow half-tile openings, curved walls, or dense swamp clusters (`5×–8×` time drain) can leave secondary rooms unexplored when corridor edges appear obstructed (`World 2` stopped at 31 tiles, and Room 4 cells are excluded by official `MapScorer` scoring).
2. **Tight Return Margins on Swamp-Dense Worlds:**
   - The recommended Phase 8.6 strategy maximizes exploration coverage and scoring (`200.87` 3-world avg), exiting World 2 with `2 s` remaining and World 3 with `16 s` remaining. (An experimental Phase 9 margin variant trades `~36.5` avg points for `39–61 s` exit buffers.)
3. **Occasional Victim / Cognitive Misidentifications (`-5` Penalties):**
   - Steep camera perspective angles, small `0.016 m` human victim glyphs near wall corners, or thin-wall cross-boundary localization errors can occasionally cause misclassifications or `-5` penalties (though `0` penalties occurred in the final `199.03` World 1 verification).
4. **Offline Benchmark Residual Edge Cases:**
   - In synthetic fixtures, 1 `H` victim sample (`21/22`) and 1 `F`/`C` cognitive sample (`15/17`) remain misclassified/rejected under strict false-positive suppression.

---

## Common Setup Issues & Solutions

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| Webots fails to launch or crashes with OpenSSL DLL error on Windows | MySQL `bin` directory earlier on `PATH` shadows Webots `libcrypto`/`libssl` | Launch Webots from a PowerShell session whose process `PATH` omits MySQL entries |
| Console logs `profile=default_epuck` instead of `custom_lidar_imu` | `custom_robot_2950.json` not loaded or world not reset afterward | Load `release/custom_robot_2950.json` via MainSupervisorWindow and reset/reload world |
| Controller explores 61 tiles then exits with 0 rescue cycles & auto-LoPs | Old non-standalone bundle or `--phase 4` used instead of `release/rescue_bot_controller.py` | Unload old `robot0Controller` and upload `release/rescue_bot_controller.py` (`version_build : phase8_6_standalone_2950`) |
| `No module named 'cv2'` or `numpy` on controller startup | Webots points to system/embedded Python lacking dependencies | Point Webots Python preference to Python 3.11 and run `pip install -r requirements.txt` |
| External controller stays in `dry_run=True` during terminal launch | Safe default prevents accidental live scoring in CLI mode | Normal for dev/tests; upload `release/rescue_bot_controller.py` or pass `--phase 6 --competition-mode --confirm-live` explicitly |
