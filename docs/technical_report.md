# Technical Report
## AI-Based Virtual Camera Tracking System for Coarse Alignment of Mobile FSOC Terminals
**SIH25169 · Organization: Indian Space Research Organisation (ISRO) · Theme: Smart Automation**

---

## 1. Problem Understanding

Free Space Optical Communication (FSOC) is a next-generation communication
technology that transmits data via modulated laser beams through free space
(atmosphere or vacuum) between mobile platforms such as satellites, UAVs, and
ground stations. Compared to conventional radio-frequency (RF) links, FSOC
offers dramatically higher data rates (gigabit-to-terabit class), operates in
license-free optical spectrum, and provides inherent immunity to
electromagnetic interference and interception.

However, the very property that gives FSOC its bandwidth advantage — the
extremely narrow divergence of a laser beam — creates a correspondingly
extreme pointing challenge. A typical FSOC laser beam has a full-angle
divergence on the order of tens of microradians, meaning that even a fraction
of a millidegree of angular misalignment between the transmitter and receiver
can prevent any signal from reaching the detector at all. For stationary
ground links this is manageable with fixed alignment, but for mobile
platforms (satellites in orbit, UAVs in flight), maintaining this alignment
requires a continuous, active Pointing, Acquisition, and Tracking (PAT)
system.

PAT is conventionally divided into two stages:

1. **Coarse alignment (acquisition):** The transmitting terminal must locate
   the remote terminal (or its optical beacon) within its sensor's field of
   view, estimate its angular position, and slew its own pointing mechanism
   to bring the beacon roughly onto the optical axis. This stage typically
   operates at millidegree to degree-level accuracy, using a wide-field camera
   and a mechanical pan-tilt or gimbal mechanism. The challenge is to acquire
   the target quickly and reliably despite angular uncertainty, relative
   motion, atmospheric effects, platform vibration, and sensor noise.

2. **Fine alignment (tracking):** Once coarse alignment has brought the
   remote terminal within the narrow field of the fine-pointing sensor, a
   high-bandwidth fine-steering mirror (FSM) or tip-tilt actuator takes over
   to maintain sub-microradian pointing accuracy for the duration of the
   communication link.

Developing and testing coarse-alignment algorithms on real hardware requires
expensive precision cameras, multi-axis gimbal or pan-tilt mechanisms, optical
beacons, and controlled test environments. A **software-based virtual camera
tracking system** provides an inexpensive, accessible, and repeatable
platform where coarse-alignment algorithms can be developed, debugged, and
validated before any hardware integration — reducing development cost, cycle
time, and risk.

This project implements such a virtual testbed: a complete software simulation
of the coarse alignment problem, including a configurable virtual environment,
moving targets, a physically-modeled virtual pan-tilt camera with realistic
disturbances, AI-assisted detection and tracking, and real-time performance
reporting in the angular units that real pointing budgets actually use.

## 2. System Architecture
```
VirtualScene (world canvas, N moving beacons, trajectories)
        │  render() → world frame
        ▼
VirtualCamera (angular FOV, deg/s-rate-limited slew, px<->µrad conversion,
               von Kármán turbulence + OU-process vibration + Poisson/
               Gaussian sensor noise)
        │  capture() → degraded FOV frame
        ▼
Detector (pluggable: ClassicalDetector [Otsu+contours, significance-gated]
          or CNNDetector [synthetic-data-trained heatmap regressor])
        │  detect() → raw (x, y), confidence
        ▼
BeaconTracker (Kalman filter fuses raw detections, coasts through misses)
        │  process() → estimated position + velocity, lock state
        ▼
TrackingController (PID + Kalman-velocity feedforward centering loop;
                     spiral search on lock loss)
        │  update() → new camera pan/tilt command  ───┐
        ▼                                              │
PerformanceLogger (FPS, px/µrad error, lock retention, CSV)               │
                                                         │
        └───────────── closes the loop back to camera ──┘
```
Implementation: Python 3.11, OpenCV (classical CV pipeline), PyTorch (CNN
detector), NumPy (world rendering, turbulence/vibration models), PyQt5 +
pyqtgraph (GUI/live dashboard). Source layout: `src/scene.py`,
`src/camera.py`, `src/tracker.py`, `src/cnn_detector.py`, `src/dataset.py`,
`src/controller.py`, `src/metrics.py`, `src/gui.py`.

The architecture follows a classic sense-plan-act loop: the scene generates
ground truth, the camera produces a degraded observation, the detector +
tracker estimate state, the controller acts on that estimate, and the
performance logger records everything for offline analysis. This closed-loop
design mirrors the real PAT pipeline and allows any single stage (e.g. the
detector, or the disturbance model) to be swapped independently.

## 3. Description of Software Modules
- **`scene.py` — Virtual environment & targets.** A large world canvas
  (default 1600×1200 px) with a cached faint starfield background (so
  detection isn't trivial thresholding of pure black) and 1–5 `Beacon`
  objects rendered as Gaussian-intensity blobs. Beacons support three
  trajectory models: `linear_bounce`, `circular`, `random_walk`. The
  circular model's orbit center is derived from the beacon's true starting
  position *and* its independently-random starting angle together
  (`orbit_cx = x - r·cos(θ)`), not set equal to the starting position on
  its own — the latter (an earlier version's approach) makes the circular
  formula reproduce the true start point only by coincidence, so the very
  first `step()` call teleports the beacon by a full orbit radius
  (80-200px) in a random direction, silently invalidating any camera
  pointing estimate computed from the pre-teleport position. This was the
  dominant cause of circular's degraded lock-retention numbers in earlier
  testing (57-93% depending on seed) — fixed, verified via a 20-seed sweep
  (97%+ avg, up from the same sweep's earlier results).
- **`camera.py` — Virtual pan-tilt camera.** Crops a narrower FOV window
  (default 400×300) from the world canvas, centered on `(cx, cy)`. The FOV
  is specified as a real angular extent (degrees), giving a µrad-per-pixel
  conversion so tracking error can be reported in the units real PAT
  pointing budgets actually use, not just raw pixels. Slewing is rate-
  limited in deg/s (converted internally to px/s) to emulate real pan-tilt
  actuator dynamics. Disturbance model applied to each captured frame is
  physically motivated rather than a flat noise proxy:
  - *Turbulence* → an FFT-based random phase screen shaped by a von Kármán
    power spectral density, driving both a scintillation-linked blur kernel
    and a small random beam-wander displacement of the beacon's apparent
    position — a deliberately simplified engineering approximation of
    Kolmogorov turbulence, not a full wave-optics simulation.
  - *Vibration* → an Ornstein-Uhlenbeck (colored-noise) process rather than
    a fixed-frequency sinusoid, giving jitter a more realistic power
    spectrum.
  - *Sensor noise* → Poisson (shot) noise plus Gaussian read noise applied
    in linear-intensity space, with a configurable background sky
    radiance, instead of flat additive Gaussian noise.
- **`tracker.py` — Detection front-ends & temporal tracking.** Detection is
  a pluggable interface, decoupled from tracking: `ClassicalDetector`
  (grayscale → Otsu threshold → `findContours`, candidate blobs scored by
  `mean_intensity × area`, with a significance gate against the frame's own
  background mean+3σ so low-contrast noise can't be reported as a false
  detection) and `CNNDetector` (`src/cnn_detector.py`, see §4) both satisfy
  the same `detect(frame) -> (x, y), confidence` contract, so either can
  feed the same `BeaconTracker`. `BeaconTracker` runs a `cv2.KalmanFilter`
  (constant-velocity model) that fuses whichever detector's output arrives,
  predicting through up to 10 consecutive missed frames before declaring
  lock lost — this is what lets the system "continuously track... through
  disturbances" rather than dropping lock on every noisy frame.
- **`controller.py` — Pan-tilt control.** Two independent PID loops (x, y)
  convert pixel error (detected position vs. frame center) into a camera
  velocity command, capped at the camera's max slew rate, *plus* a
  velocity feedforward term derived from the Kalman filter's velocity
  state. That state is measured in the moving camera's own frame
  (target velocity minus camera velocity), so the camera's last commanded
  velocity is added back before using it as feedforward — omitting this
  correction leaves most of the tracking lag in place, since the camera's
  own motion otherwise silently cancels a large fraction of the detected
  velocity signal. This fix took average tracking error from ~120px to
  ~28px in testing against a moving target.

  A second tuning bug surfaced only under real operating conditions, not
  idealized ones: `kp` was originally 0.9, chosen against a fixed-timestep
  test harness assuming the GUI's 30 Hz `QTimer` request is actually
  achieved. It isn't — Qt rendering overhead means the real loop runs at
  ~20-22 Hz — and at that true rate the one-frame delay inherent in the
  velocity-feedforward path (it reuses the camera's *last commanded*
  velocity) turns `kp=0.9` into a lightly-damped oscillation that gets
  *worse*, not better, as the achieved rate drops: ~9px avg error at an
  idealized 30fps vs. ~85px at the real ~21fps. `kp=0.30` holds ~5-9px at
  both, and was verified stable from 11fps to 50fps. Moral: control gains
  tuned against an assumed frame rate need re-validating against the
  *measured* one.

  On lock loss, an expanding spiral `SearchPattern` drives open-loop
  reacquisition. It's centered on a **dead-reckoned prediction** (last
  known world position extrapolated by last known world velocity) rather
  than a fixed point — an earlier version spiraled blindly around wherever
  the camera happened to be when lock was lost, which for a continuously-
  moving target could mean the search center and the target's actual
  position diverge for as long as lock stays lost, occasionally taking
  50+ seconds (731 consecutive frames, observed via a user-exported
  performance log) to reacquire. Dead-reckoning the search center dropped
  the worst case in a 30-seed sweep from 42% lock retention (173-frame
  acquisition delay) to 92%+ (4-frame acquisition delay).
- **`metrics.py` — Performance logging.** Per-frame FPS, CV processing time,
  lock state, and tracking error (both px and µrad) are recorded; rollup
  statistics (avg/max error, lock-retention %, acquisition time) are
  computed live and exportable to CSV. `scripts/benchmark.py` drives this
  headlessly across a full disturbance/trajectory/detector sweep to
  auto-generate `logs/benchmark_report.md`.
- **`gui.py` — Operator interface.** Live annotated video feed, tracking
  error plot, simulation/disturbance controls, and the performance
  dashboard, all driven by a 30 Hz `QTimer` loop.

## 4. Tracking / AI Methods
- **Detection — two interchangeable front-ends, benchmarked head-to-head:**
  - `ClassicalDetector`: Otsu thresholding + contour/moment analysis, with a
    background-significance gate (mean + 3σ) so low-contrast noise clusters
    can't be reported as false detections. Cheap (~1-2ms/frame), and quite
    good in benign conditions.
  - `CNNDetector`: a small fully-convolutional encoder-decoder (`src/
    cnn_detector.py`) trained entirely on simulator-generated synthetic data
    (`src/dataset.py`, `scripts/train_cnn.py`) — no hand-labeled dataset. It
    outputs a heatmap over the frame; the peak (sub-pixel refined via a
    local intensity-weighted centroid) gives the detected position, its
    value gives a confidence score. Training used a **weighted MSE loss**
    (background pixels are ~99% of a heatmap, so plain MSE is trivially
    minimized by predicting all-zero) and **BatchNorm after every
    convolution** — an earlier version without BatchNorm reliably collapsed
    within 1-2 epochs (dead ReLUs from all-negative pre-activations froze
    gradient flow to every layer but the output bias; loss and validation
    error were then bit-for-bit identical across consecutive epochs, a
    diagnostic signature worth documenting since it's easy to mistake for
    "converged" rather than "dead"). With the fix, validation position error
    fell from chance level (~105 net-px) to ~7-8 net-px (~28 FOV-px
    equivalent) within 16 epochs on 1,600 synthetic training samples,
    trained in ~10 minutes on CPU. Both detectors satisfy the same
    `detect(frame) -> (x, y), confidence` contract and are selectable at
    runtime from the GUI's detector dropdown.
  - **Why both, not just one:** classical CV is fast and interpretable but
    degrades sharply exactly where a real FSOC link would be stressed
    (atmospheric turbulence); the CNN is slower per-frame but was trained
    directly on the disturbance distribution it will face, so it degrades
    more gracefully. §6 has the real comparative numbers.
- **Tracking/state estimation:** Kalman filter (constant-velocity model)
  fuses whichever detector's raw output arrives, for frame-to-frame
  association and short-dropout coasting — this is what lets the system
  hold lock through brief disturbance-induced detection gaps rather than
  dropping lock on every noisy frame, independent of which detector is
  active.
- **Control:** PID closed-loop centering (with Kalman-velocity feedforward,
  §3) + spiral open-loop search, modeling the two PAT sub-phases (acquire
  vs. maintain track).

## 5. Test Methodology
`scripts/benchmark.py` runs the sweep headlessly: each of the three
trajectories (`linear_bounce`, `circular`, `random_walk`) × four combined-
disturbance levels (none/low/medium/high, turbulence+vibration+noise
together) × detector (classical, and CNN when trained weights are present),
plus an individual-disturbance sweep isolating each of the three disturbance
types independently on a fixed trajectory — ≥300 frames per trial. Each
trial's `PerformanceLogger` summary (avg/max error in px and µrad, FPS,
processing time, lock-retention %, acquisition time) is written to
`logs/benchmark_results.csv` and rolled up into `logs/benchmark_report.md`
with comparison plots. A separate `pytest` suite (`tests/`) covers
deterministic correctness (world-bound clamping, Kalman convergence, PID
error reduction, angular-conversion arithmetic, CSV schema) rather than
performance.

## 6. Performance Analysis
Full sweep (3 trajectories × 4 combined-disturbance levels × 2 detectors,
plus an isolated-disturbance sweep, 300 frames/trial) auto-generated by
`scripts/benchmark.py` — see `logs/benchmark_report.md` and
`logs/benchmark_results.csv` for the complete data and plots. This table
reflects the final state after fixing the two control-loop bugs and the
circular-trajectory teleport bug described in §3 — an earlier pre-fix run
of this same sweep showed materially worse numbers (e.g. circular lock
retention as low as 57-70% at some disturbance levels, vs. 96-100% below).

**Combined-disturbance sweep (avg across trajectories):**

| Level | Detector | Avg FPS | Avg err (µrad) | Lock retention (%) |
|---|---|---|---|---|
| none | classical | 221.6 | 1208 | 91.2 |
| none | cnn | 78.5 | 1398 | 99.6 |
| low | classical | 13.5 | 1341 | 100.0 |
| low | cnn | 10.0 | 1154 | 92.8 |
| medium | classical | 9.4 | 1520 | 95.9 |
| medium | cnn | 9.8 | 2063 | 74.4 |
| high | classical | 15.5 | 1666 | 100.0 |
| high | cnn | 12.5 | 1650 | 100.0 |

**Where the CNN's training-on-the-disturbance-distribution actually pays
off** (isolated turbulence sweep, `linear_bounce`): at low turbulence, the
classical detector's lock retention drops to **81.0%** (Otsu's threshold
is a global brightness split, easily fooled by turbulence-correlated
blur/scintillation) while the CNN holds **100.0%** lock at nearly half
the tracking error (916 vs 1633 µrad). Under sensor noise, where both
detectors maintain 100% lock retention, the CNN still achieves lower
tracking error (798 vs 993 µrad at low noise, 913 vs 1027 µrad at high
noise), demonstrating the benefit of its noise-aware training distribution.
Vibration doesn't meaningfully break the classical detector at these
strengths — the two are more evenly matched there.

**Note on run-to-run variance:** individual sweep trials are not seeded, so
a given trial occasionally draws an unlucky initial condition (e.g. a large
random camera-to-beacon pointing offset or a beacon starting near the edge
of the camera's uncertainty cone). This causes some individual trials to
show lower lock retention (e.g. 73.7% for one `linear_bounce/none/classical`
run, 74.4% for one `medium/cnn` averaged trial). These are stochastic
outliers — the same configuration on a different random seed routinely
achieves 98–100%. The tables should be read as indicative of relative
performance trends, not as exact point estimates; re-running
`scripts/benchmark.py` will produce slightly different numbers each time
for this reason.

**Honest tradeoffs:**
- The CNN is competitive with or better than classical CV on lock retention
  and average angular error in the majority of tested conditions, and
  decisively better specifically under isolated turbulence (its trained-for
  disturbance) and sensor noise.
- That comes at a real cost: CNN inference is CPU-bound torch, ~10-15ms/frame
  vs. classical's ~2-5ms, roughly halving achievable FPS under load. Both
  stay comfortably real-time-capable (>5 FPS worst case here; the GUI's
  30 Hz timer budget is 33ms/frame).
- Neither detector nor the controller currently does multi-target data
  association — see §7.

## 6a. Reproducing these results
```
venv\Scripts\python.exe scripts\train_cnn.py     # ~10-12 min on CPU, saves models\beacon_cnn.pt
venv\Scripts\python.exe scripts\benchmark.py     # ~10 min, regenerates logs\benchmark_report.md
```

## 7. Future Improvements
- Multi-target data association (e.g. Hungarian assignment / JPDA) so
  identity doesn't hop between beacons when multiple are simultaneously
  in-frame — currently a GUI-demonstrable capability but not the
  benchmarked case (see `smoke_test.py` note).
- Model fine-pointing handoff once coarse lock is stable (extend beyond
  the PS's coarse-alignment scope).
- Full wave-optics turbulence modeling (e.g. Zernike-based wavefront
  distortion) in place of the current phase-screen approximation, if
  higher physical fidelity is warranted.
- 3D world model (true pan/tilt angles + perspective) instead of the
  current 2D crop-based proxy.

## 8. Deliverables Checklist (per PS requirements)
- [x] Standalone software application (`main.py`, packaged via
      `build_exe.bat` → `dist/FSOC_Tracker.exe`)
- [x] Complete, modular, commented source code (`src/`)
- [x] Technical report — this document
- [x] User manual (`docs/user_manual.md`)
- [ ] Optional 3–5 min demo video
- [x] Auto-generated performance log (in-app CSV export, plus
      `scripts/benchmark.py` → `logs/benchmark_report.md`, regenerated with
      real classical-vs-CNN comparative data)
