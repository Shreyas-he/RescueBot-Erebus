# Contributing to RescueBot-Erebus

Contributions that improve reliability, test coverage, documentation, or portability while respecting RoboCupJunior Erebus competition rules are welcome.

## Competition Ethics & Guidelines
- Do not add hardcoded maze coordinates, hardcoded victim locations, or privileged simulator queries.
- Keep diagnostic and dry-run modes strictly non-transmitting unless live scoring is intentionally enabled for match execution.
- Preserve compatibility for both `custom_robot_2950.json` and the default Webots E-puck fallback profile.

## Development Workflow
1. Create a feature branch from `main`.
2. Make modular edits under `rescue_bot/` and add regression tests under `tests/`.
3. Verify compilation, offline perception tests, and the automated regression suite:
   ```bash
   python -m compileall -q rescue_bot tools tests release
   python -m unittest discover -s tests -v
   ```
4. If `rescue_bot/` changed, rebuild `release/rescue_bot_controller.py`:
   ```bash
   python tools/bundle_controller.py --out-file release/rescue_bot_controller.py --competition-entry --build-id phase8_6_standalone_2950
   ```
5. Open a Pull Request describing changes and test verification.
