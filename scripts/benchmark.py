"""Automated performance benchmark: sweeps trajectory x disturbance level x
detector (classical CV vs trained CNN), runs each trial headlessly through
the real simulation pipeline, and auto-generates the 'Performance Log'
deliverable (CSV + markdown report + plots) required by the problem
statement -- no GUI, no manual test-running.

Run from the project root:
    venv\\Scripts\\python.exe scripts\\benchmark.py
"""

import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.camera import VirtualCamera
from src.cnn_detector import CNNDetector
from src.controller import TrackingController
from src.metrics import PerformanceLogger
from src.scene import VirtualScene
from src.tracker import BeaconTracker, ClassicalDetector

WORLD_W, WORLD_H = 1600, 1200
FOV_W, FOV_H = 400, 300
DT = 1 / 30.0

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
PLOT_DIR = os.path.join(LOG_DIR, "plots")

TRAJECTORIES = ("linear_bounce", "circular", "random_walk")
COMBINED_LEVELS = {"none": 0.0, "low": 0.25, "medium": 0.5, "high": 0.85}
INDIVIDUAL_LEVELS = {"low": 0.3, "high": 0.8}
DETECTORS = ("classical", "cnn")


def make_detector(name):
    if name == "classical":
        return ClassicalDetector()
    det = CNNDetector()
    return det if det.available else None


def run_trial(trajectory, turbulence, vibration, noise, detector_name, n_frames):
    detector = make_detector(detector_name)
    if detector is None:
        return None

    scene = VirtualScene(WORLD_W, WORLD_H, num_beacons=1, trajectory=trajectory, speed=140.0)
    camera = VirtualCamera(WORLD_W, WORLD_H, FOV_W, FOV_H)
    camera.cx, camera.cy = scene.initial_pointing_estimate()
    camera.disturbance.turbulence = turbulence
    camera.disturbance.vibration = vibration
    camera.disturbance.noise = noise

    tracker = BeaconTracker(detector=detector)
    controller = TrackingController(camera, FOV_W, FOV_H)
    metrics = PerformanceLogger(error_window=n_frames)

    for _ in range(n_frames):
        scene.update(DT)
        world = scene.render()
        frame, _ = camera.capture(world, DT)
        result = tracker.process(frame)
        error_px = controller.update(result, DT)
        error_urad = camera.px_to_urad(error_px) if error_px is not None else None
        metrics.record(result["locked"], error_px, result["proc_time_ms"], error_urad)

    return metrics.summary()


def sweep():
    rows = []
    t0 = time.time()

    print("=== Combined-disturbance sweep (trajectory x level x detector) ===")
    for traj in TRAJECTORIES:
        for level_name, level in COMBINED_LEVELS.items():
            for det_name in DETECTORS:
                summary = run_trial(traj, level, level, level, det_name, n_frames=300)
                if summary is None:
                    print(f"  skip {det_name} (unavailable)")
                    continue
                row = {"sweep": "combined", "trajectory": traj, "condition": level_name,
                       "turbulence": level, "vibration": level, "noise": level,
                       "detector": det_name, **summary}
                rows.append(row)
                print(f"  {traj:14s} {level_name:6s} {det_name:9s} "
                      f"fps={summary['avg_fps']:.1f} lock={summary['lock_retention_pct']:5.1f}% "
                      f"err={summary['avg_error_urad']:6.0f}urad")

    print("=== Individual-disturbance sweep (linear_bounce, fixed) ===")
    for dist_type in ("turbulence", "vibration", "noise"):
        for level_name, level in INDIVIDUAL_LEVELS.items():
            for det_name in DETECTORS:
                kwargs = {"turbulence": 0.0, "vibration": 0.0, "noise": 0.0}
                kwargs[dist_type] = level
                summary = run_trial("linear_bounce", kwargs["turbulence"], kwargs["vibration"],
                                     kwargs["noise"], det_name, n_frames=300)
                if summary is None:
                    continue
                row = {"sweep": "individual", "trajectory": "linear_bounce",
                       "condition": f"{dist_type}_{level_name}", "detector": det_name,
                       **kwargs, **summary}
                rows.append(row)
                print(f"  {dist_type:11s} {level_name:5s} {det_name:9s} "
                      f"fps={summary['avg_fps']:.1f} lock={summary['lock_retention_pct']:5.1f}% "
                      f"err={summary['avg_error_urad']:6.0f}urad")

    print(f"\nTotal sweep time: {time.time() - t0:.1f}s, {len(rows)} trials")
    return rows


def write_csv(rows, path):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_plots(rows):
    os.makedirs(PLOT_DIR, exist_ok=True)
    combined = [r for r in rows if r["sweep"] == "combined"]
    if not combined:
        return

    levels = list(COMBINED_LEVELS.keys())
    dets = sorted(set(r["detector"] for r in combined))

    # tracking error (urad) vs disturbance level, averaged across trajectories
    fig, ax = plt.subplots(figsize=(6, 4))
    for det in dets:
        ys = []
        for lvl in levels:
            vals = [r["avg_error_urad"] for r in combined if r["detector"] == det and r["condition"] == lvl]
            ys.append(sum(vals) / len(vals) if vals else float("nan"))
        ax.plot(levels, ys, marker="o", label=det)
    ax.set_xlabel("Combined disturbance level")
    ax.set_ylabel("Avg tracking error (urad)")
    ax.set_title("Tracking error vs disturbance (avg over trajectories)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "error_vs_disturbance.png"), dpi=130)
    plt.close(fig)

    # lock retention vs disturbance level
    fig, ax = plt.subplots(figsize=(6, 4))
    for det in dets:
        ys = []
        for lvl in levels:
            vals = [r["lock_retention_pct"] for r in combined if r["detector"] == det and r["condition"] == lvl]
            ys.append(sum(vals) / len(vals) if vals else float("nan"))
        ax.plot(levels, ys, marker="o", label=det)
    ax.set_xlabel("Combined disturbance level")
    ax.set_ylabel("Lock retention (%)")
    ax.set_title("Lock retention vs disturbance (avg over trajectories)")
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "lock_retention_vs_disturbance.png"), dpi=130)
    plt.close(fig)

    print(f"plots written to {PLOT_DIR}")


def write_report(rows, path):
    combined = [r for r in rows if r["sweep"] == "combined"]
    individual = [r for r in rows if r["sweep"] == "individual"]
    dets = sorted(set(r["detector"] for r in rows))

    lines = ["# Automated Performance Report", "",
             "Auto-generated by `scripts/benchmark.py`. Do not hand-edit; re-run the "
             "script to refresh after code changes.", ""]

    lines.append("## Combined-disturbance sweep (avg across trajectories)")
    lines.append("")
    lines.append("| Level | Detector | Avg FPS | Avg proc (ms) | Avg err (px) | Avg err (urad) | Max err (urad) | Lock retention (%) | Acquisition (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for lvl in COMBINED_LEVELS:
        for det in dets:
            vals = [r for r in combined if r["condition"] == lvl and r["detector"] == det]
            if not vals:
                continue
            n = len(vals)
            avg = lambda k: sum(v[k] for v in vals) / n
            acq = [v["acquisition_time_s"] for v in vals if v["acquisition_time_s"] is not None]
            acq_s = f"{sum(acq)/len(acq):.2f}" if acq else "--"
            lines.append(f"| {lvl} | {det} | {avg('avg_fps'):.1f} | {avg('avg_proc_time_ms'):.2f} | "
                         f"{avg('avg_error_px'):.1f} | {avg('avg_error_urad'):.0f} | "
                         f"{avg('max_error_urad'):.0f} | {avg('lock_retention_pct'):.1f} | {acq_s} |")

    lines += ["", "## Individual-disturbance sweep (linear_bounce trajectory)", "",
             "| Disturbance | Level | Detector | Avg FPS | Avg err (urad) | Lock retention (%) |",
             "|---|---|---|---|---|---|"]
    for r in individual:
        dist_type, level_name = r["condition"].rsplit("_", 1)
        lines.append(f"| {dist_type} | {level_name} | {r['detector']} | {r['avg_fps']:.1f} | "
                     f"{r['avg_error_urad']:.0f} | {r['lock_retention_pct']:.1f} |")

    if len(dets) >= 2 and "high" in COMBINED_LEVELS:
        high_rows = [r for r in combined if r["condition"] == "high"]
        classical_hi = [r["lock_retention_pct"] for r in high_rows if r["detector"] == "classical"]
        cnn_hi = [r["lock_retention_pct"] for r in high_rows if r["detector"] == "cnn"]
        if classical_hi and cnn_hi:
            lines += ["", "## Headline comparison (high combined disturbance)", "",
                     f"- Classical CV lock retention: {sum(classical_hi)/len(classical_hi):.1f}%",
                     f"- CNN detector lock retention: {sum(cnn_hi)/len(cnn_hi):.1f}%"]

    lines += ["", "## Plots", "",
             "![error vs disturbance](plots/error_vs_disturbance.png)", "",
             "![lock retention vs disturbance](plots/lock_retention_vs_disturbance.png)"]

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"report written to {path}")


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    rows = sweep()
    write_csv(rows, os.path.join(LOG_DIR, "benchmark_results.csv"))
    write_plots(rows)
    write_report(rows, os.path.join(LOG_DIR, "benchmark_report.md"))


if __name__ == "__main__":
    main()
