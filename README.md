# 🛰️ FSOC Coarse-Alignment Virtual Camera Tracker

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15-green?logo=qt&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-red?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)
![SIH](https://img.shields.io/badge/SIH-2025-orange)

**AI-assisted virtual camera system for coarse alignment of Free Space Optical Communication (FSOC) terminals**

*Problem Statement: SIH25169 | Organization: ISRO | Category: Software / Smart Automation*

</div>

---

## 📖 Overview

This prototype addresses **SIH Problem Statement PS26169** — building an AI-assisted virtual camera system that:

- **Detects** a simulated moving laser beacon using computer vision
- **Continuously tracks** the beacon with Kalman-filtered state estimation
- **Reacquires** lock via an intelligent spiral search when the beacon is lost
- **Runs entirely in software** — no optical hardware required

Designed for the **coarse alignment stage** of mobile FSOC terminals, where rapid and robust pointing is critical before fine alignment kicks in.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎯 **Multi-beacon tracking** | Track single or multiple laser beacons simultaneously |
| 📐 **Kalman Filter** | Smooth, predictive state estimation for fast-moving targets |
| 🔄 **Spiral Reacquisition** | Auto-recovers lock using an expanding spiral search |
| 🌪️ **Disturbance Simulation** | Configurable turbulence, vibration, and noise sliders |
| 📊 **Real-time Metrics** | Live performance logging with CSV export |
| 🖥️ **Standalone GUI** | PyQt5 operator interface, no command line needed |
| 📦 **Deployable EXE** | One-click build to a portable Windows executable |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Windows (for `.exe` build; simulation runs cross-platform)

### Setup & Run

```bash
# Clone the repo
git clone https://github.com/<your-username>/fsoc-tracker.git
cd fsoc-tracker

# Create a virtual environment
py -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Launch the application
python main.py
```

Click **Start** in the GUI, then experiment with:
- **Trajectory** — circular, linear, random walk
- **Beacon count** — single or multiple targets
- **Turbulence / Vibration / Noise sliders** — watch the AI tracker maintain lock and spiral-search to reacquire when disturbed

---

## 🏗️ Build Standalone EXE

```bash
build_exe.bat
```

Output: `dist\FSOC_Tracker.exe` — fully portable, no Python installation needed.

---

## 🗂️ Project Structure

```
fsoc-tracker/
├── main.py                      # Application entry point
├── requirements.txt             # Python dependencies
├── build_exe.bat                # PyInstaller build script
├── run.bat                      # Quick-launch helper
├── run_tests.bat                # Run test suite
├── smoke_test.py                # Headless pipeline sanity check
│
├── src/
│   ├── scene.py                 # Virtual world + moving beacon targets
│   ├── camera.py                # Virtual pan-tilt camera + disturbance model
│   ├── tracker.py               # CV detection + Kalman-filtered tracking
│   ├── controller.py            # PID centering loop + spiral reacquisition
│   ├── metrics.py               # Real-time performance logging / CSV export
│   └── gui.py                   # PyQt5 operator interface
│
├── docs/
│   ├── technical_report.md      # Full design & module documentation
│   └── user_manual.md           # End-user guide
│
├── tests/                       # pytest test suite
├── models/                      # Saved model weights / configs
├── scripts/                     # Utility/helper scripts
└── logs/                        # Runtime logs (CSV exports)
```

---

## 🔬 Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Scene / World│────▶│ Virtual Cam  │────▶│  CV Tracker  │
│  (Beacons)   │     │ (Pan-Tilt +  │     │ (Detection + │
│              │     │  Disturbance)│     │  Kalman)     │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                          ┌───────▼───────┐
                                          │  PID Controller│
                                          │ + Spiral Search│
                                          └───────┬───────┘
                                                  │
                                          ┌───────▼───────┐
                                          │  Metrics / GUI │
                                          │  (PyQt5 + CSV) │
                                          └───────────────┘
```

---

## 📋 Deliverables (PS26169 Mapping)

| Required Deliverable | Location |
|---|---|
| Standalone application | `build_exe.bat` → `dist/FSOC_Tracker.exe` |
| Source code (documented, modular) | `src/` |
| Technical report | `docs/technical_report.md` |
| User manual | `docs/user_manual.md` |
| Performance log / CSV export | In-app **Export Log** button → `logs/` |

---

## 🧪 Running Tests

```bash
# Full test suite
run_tests.bat

# Headless smoke test (no GUI required)
python smoke_test.py
```

---

## 🤝 Contributing

This is a **SIH 2025 competition project**. Contributions from team members are welcome via pull requests. Please follow the existing code style and add tests for new features.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Made with ❤️ for <strong>Smart India Hackathon 2025</strong> | Team for ISRO Problem Statement SIH25169
</div>
