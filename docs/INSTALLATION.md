# Installation & Quick Start Guide (Windows / Webots R2023b / Erebus v26.1)

No Antigravity workspace, AI tools, paid services, or API keys are required to run this robot.

## Prerequisites
1. **Python 3.11** (64-bit) — install from [python.org](https://www.python.org/downloads/) and ensure Python is added to `PATH`.
2. **Webots R2023b** — download and install from [cyberbotics.com](https://cyberbotics.com/).
3. **Erebus v26.1** — download the official RoboCupJunior Erebus release from [github.com/robocup-junior/erebus/releases](https://github.com/robocup-junior/erebus/releases) and extract it to a local directory (for example, `C:\Erebus\erebus-26.1\`).
4. **Clone this repository & install Python dependencies:**
   ```powershell
   git clone https://github.com/Shreyas-he/RescueBot-Erebus.git
   cd RescueBot-Erebus
   pip install -r requirements.txt
   ```
   *(Verify Webots uses the Python 3.11 environment where `numpy`, `opencv-python`, and `pillow` are installed via Webots Preferences -> General -> Python command.)*

> **Windows MySQL Note:** If MySQL is installed in your system `PATH`, MySQL's `libcrypto-3-x64.dll` / `libssl-3-x64.dll` can conflict with Webots on Windows. Launch Webots from a shell session with MySQL removed from `PATH` for that process only without changing system settings.

---

## Running the Competition Controller in Erebus (Recommended Direct-Upload Method)

1. Start **Webots R2023b** and open `<EREBUS_DIR>/game/worlds/world1.wbt` (or `world2.wbt` / `world3.wbt`).
2. In the **Erebus MainSupervisor** Robot Window:
   - Ensure **Remote** / `<extern>` controller mode is **disabled** (`robot0Controller` active).
   - Ensure automatic **Lack of Progress (LoP)** remains **enabled** under competition rules.
3. Load the custom robot configuration:
   - Click **Load robot JSON** (`Robot Customiser`) and select `release/custom_robot_2950.json`.
   - Reload/reset the world if prompted so Webots instantiates `custom_robot.proto`.
4. Load the standalone controller:
   - Click **Load controller** (`robot0Controller`) and select `release/rescue_bot_controller.py`.
5. Click **Run** in the MainSupervisor Robot Window.
6. With zero manual CLI flags or environment variables, `rescue_bot_controller.py` prints its competition startup banner (`version_build : phase8_6_standalone_2950`) and autonomously executes exploration, rescue reporting, `'M'` map submission, and `'E'` exit.
7. View itemized events (`Target`, `Victim`, `Checkpoint`, `Map Bonus`, `Exit Bonus`) directly in the MainSupervisor **History** panel or `<EREBUS_DIR>/game/logs/`.

---

## Development, Offline Benchmarks & Dry-Run Commands

All development tests keep live emitter scoring **disabled** by default:

```powershell
# Run full non-simulator automated test suite
python -m unittest discover -s tests -v

# Run standalone offline perception benchmark (no Webots needed, 0 live packets)
python release/rescue_bot_controller.py --perception-offline-test

# Safe dry-run simulation against <extern> Webots controller (0 live score packets)
python -m rescue_bot.main --phase 6 --competition-mode --rescue-dry-run-test

# Verify Python compilation and custom robot JSON legality
python -m compileall -q rescue_bot tools tests release
python -c "from rescue_bot.hal import validate_custom_robot_config; print(validate_custom_robot_config('robot_config/custom_robot_2950.json'))"
```
