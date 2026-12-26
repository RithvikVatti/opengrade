# OpenGrade

An open-source (MIT), local-first color grading studio, `.cube` / `.dctl` generator, **CapCut Desktop** direct LUT importer, and **DaVinci Resolve Studio** 6-zone PowerGrade tool.

![OpenGrade UI](assets/opengrade-ui.png)

## Features
* **6-Zone (1/6th-per-node) Color Engine:** Splits tonal range into 6 smooth overlapping bands (`Z1 Blacks` → `Z6 Speculars`) with **Skin Tone Protection**, **Neutral White Anchor**, and a **6-Channel Color Shifter** (Red, Yellow, Green, Cyan, Blue, Magenta).
* **Adaptive Film Simulations:** `Obscura (Foggy Teal)`, `Vintage Film (Top Gun)`, `Fuji Classic Chrome`, `Fuji Eterna Cinema`, `Fuji Velvia 50`, `Editorial`, `Nostalgic 90s`, and `Clean Rec.709`.
* **CopyCat Reference Matching:** Match any still/frame with 6-point trimmed tone curve + 6-zone split-toning + optional **MobileNetV3** vision AI (`VisionGradeNet`) or BYOK **Gemini / Claude / Grok**.
* **Camera Log Profiles:** Rec.709, **Apple Log 2 (Apple Wide Gamut)**, Apple Log, Sony S-Log3, ARRI LogC3, Panasonic V-Log, Canon Log 3.
* **Direct Integrations:**
  * **CapCut Desktop (macOS & Windows):** One-click **Send directly to CapCut** installs `.cube` + thumbnail into CapCut's `Resources/Lut` library.
  * **DaVinci Resolve Studio:** Native `UIManager` panel (`Workspace → Scripts → Utility → OpenGrade`) + 8-node PowerGrade builder (`01 CST/Log` → `6× 1/6th Zone CDLs` → `08 Film Look`).
  * **macOS GPU `.mp4` Export:** Hardware-accelerated `AVFoundation + CoreImage` video export with Fog, Halation, Grain, and Vignette.

## Quickstart

### macOS
Double-click **`OpenGrade.app`** (or run from terminal):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python -m opengrade.cli ui
```

### Windows 10 / 11
1. Install Python 3.9+ from [python.org](https://www.python.org/downloads/windows/) (check **"Add Python to PATH"**).
2. Double-click **`install_windows.bat`** (creates `.venv`, installs CPU-safe PyTorch & dependencies, runs self-test).
3. Double-click **`OpenGrade.bat`** to launch OpenGrade in Edge/Chrome app mode.

*(Note: GPU `.mp4` video export is macOS-only via AVFoundation; on Windows, OpenGrade extracts frames in-browser and exports `.cube` LUTs, `.dctl` shaders, and imports directly into CapCut Desktop.)*

## License
MIT
