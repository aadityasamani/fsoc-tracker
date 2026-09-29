"""PyQt5 GUI: live virtual-camera view with tracking overlay, simulation
controls (trajectory, disturbances, detector selection), a pan/tilt gimbal
readout, and a real-time performance dashboard."""

import math
import os
import time

try:
    # Must import before PyQt5/pyqtgraph: on Windows, loading Qt's bundled
    # DLLs first and torch's (MKL/OpenMP) DLLs second causes a DLL init
    # failure (WinError 1114) that torch's own import-time try/except
    # swallows, silently leaving CNNDetector.available False as if no
    # trained weights existed. Importing torch first avoids the conflict.
    import torch  # noqa: F401
except Exception:
    pass

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from .camera import VirtualCamera
from .cnn_detector import CNNDetector
from .controller import TrackingController
from .metrics import PerformanceLogger
from .scene import Beacon, VirtualScene
from .tracker import BeaconTracker, ClassicalDetector

WORLD_W, WORLD_H = 1600, 1200
FOV_W, FOV_H = 400, 300

DARK_STYLESHEET = """
QWidget { background-color: #0b1518; color: #d8f3ea; font-family: 'Segoe UI', sans-serif; }
QMainWindow { background-color: #0b1518; }
QGroupBox { border: 1px solid #1f3a3a; border-radius: 6px; margin-top: 10px;
            font-weight: bold; color: #6fe8c8; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QPushButton { background-color: #123236; border: 1px solid #2e7d6f; border-radius: 4px;
              padding: 5px 10px; color: #d8f3ea; }
QPushButton:hover { background-color: #1a4a45; }
QPushButton:pressed { background-color: #0d2624; }
QComboBox, QSpinBox { background-color: #0f2427; border: 1px solid #2e7d6f;
                       border-radius: 3px; padding: 2px 4px; }
QSlider::groove:horizontal { height: 4px; background: #1f3a3a; border-radius: 2px; }
QSlider::handle:horizontal { background: #00e5a0; width: 12px; margin: -5px 0; border-radius: 6px; }
QLabel { color: #d8f3ea; }
"""


class Slider(QWidget):
    def __init__(self, label, minimum, maximum, value, step=1, on_change=None):
        super().__init__()
        self._scale = 100.0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.name_label = QLabel(label)
        self.name_label.setFixedWidth(90)
        self.value_label = QLabel(f"{value:.2f}")
        self.value_label.setFixedWidth(40)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(int(minimum * self._scale))
        self.slider.setMaximum(int(maximum * self._scale))
        self.slider.setValue(int(value * self._scale))
        self.slider.valueChanged.connect(self._changed)
        self._on_change = on_change
        layout.addWidget(self.name_label)
        layout.addWidget(self.slider)
        layout.addWidget(self.value_label)

    def _changed(self, raw):
        v = raw / self._scale
        self.value_label.setText(f"{v:.2f}")
        if self._on_change:
            self._on_change(v)

    def value(self):
        return self.slider.value() / self._scale


class GimbalWidget(QWidget):
    """Illustrative pan/tilt pointing indicator: camera boresight offset
    from the center of its slew range, mapped to real angular units via
    VirtualCamera.urad_per_px."""

    def __init__(self, max_deg=3.0):
        super().__init__()
        self.setFixedSize(110, 110)
        self.max_deg = max_deg
        self.pan_deg = 0.0
        self.tilt_deg = 0.0

    def set_angles(self, pan_deg, tilt_deg):
        self.pan_deg = pan_deg
        self.tilt_deg = tilt_deg
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        r = min(w, h) / 2 - 8

        p.setPen(QPen(QColor("#2e7d6f"), 1))
        p.setBrush(QColor("#0d1f22"))
        p.drawEllipse(int(cx - r), int(cy - r), int(2 * r), int(2 * r))

        p.setPen(QPen(QColor("#1b3a3a"), 1))
        p.drawLine(int(cx - r), int(cy), int(cx + r), int(cy))
        p.drawLine(int(cx), int(cy - r), int(cx), int(cy + r))

        nx = max(-1.0, min(1.0, self.pan_deg / self.max_deg))
        ny = max(-1.0, min(1.0, self.tilt_deg / self.max_deg))
        px, py = cx + nx * r, cy + ny * r
        p.setPen(QPen(QColor("#00e5a0"), 2))
        p.setBrush(QColor("#00e5a0"))
        p.drawEllipse(int(px - 5), int(py - 5), 10, 10)
        p.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "AI-Based Virtual Camera Tracking System — FSOC Coarse Alignment (SIH25169)"
        )
        self.resize(1320, 880)

        self.scene = VirtualScene(WORLD_W, WORLD_H, num_beacons=1,
                                   trajectory="linear_bounce", speed=140.0)
        self.camera = VirtualCamera(WORLD_W, WORLD_H, FOV_W, FOV_H)
        self.camera.cx, self.camera.cy = self.scene.initial_pointing_estimate()
        self.detectors = {
            "Classical CV": ClassicalDetector(),
            "AI (CNN)": CNNDetector(),
        }
        self.tracker = BeaconTracker(detector=self.detectors["Classical CV"])
        self.controller = TrackingController(self.camera, FOV_W, FOV_H)
        self.metrics = PerformanceLogger()

        self.running = False
        self._last_t = time.perf_counter()

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.setInterval(33)  # ~30 FPS

    # ---------------------------------------------------------- UI layout
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        header = QLabel(
            "SIH25169 &middot; ISRO &middot; Smart Automation &nbsp;|&nbsp; "
            "AI-Based Virtual Camera Tracking System for Coarse Alignment of "
            "Mobile FSOC Terminals"
        )
        header.setTextFormat(Qt.RichText)
        header.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #00e5a0; "
            "padding: 6px 2px; border-bottom: 1px solid #1f3a3a;"
        )
        outer.addWidget(header)

        root = QHBoxLayout()
        outer.addLayout(root)

        # --- video panel -------------------------------------------------
        video_col = QVBoxLayout()
        self.video_label = QLabel()
        self.video_label.setFixedSize(FOV_W * 2, FOV_H * 2)
        self.video_label.setStyleSheet("background-color: black; border: 1px solid #2e7d6f;")
        video_col.addWidget(self.video_label)

        self.status_label = QLabel("Status: stopped")
        self.status_label.setStyleSheet("font-weight: bold; font-size: 14px; color: #d8f3ea;")
        video_col.addWidget(self.status_label)

        self.plot = pg.PlotWidget(title="Tracking Error (px) over time")
        self.plot.setBackground("#0b1518")
        self.plot.setYRange(0, 150)
        self.plot.setLabel("bottom", "frame")
        self.plot.setLabel("left", "error (px)")
        self.plot_curve = self.plot.plot(pen=pg.mkPen(color="#00e5a0", width=2))
        self._plot_x, self._plot_y = [], []
        video_col.addWidget(self.plot)

        root.addLayout(video_col, stretch=3)

        # --- control panel -------------------------------------------------
        panel = QVBoxLayout()

        sim_box = QGroupBox("Simulation")
        sim_layout = QGridLayout(sim_box)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self._toggle_run)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self._reset)
        self.export_btn = QPushButton("Export Log (CSV)")
        self.export_btn.clicked.connect(self._export_log)
        sim_layout.addWidget(self.start_btn, 0, 0)
        sim_layout.addWidget(self.reset_btn, 0, 1)
        sim_layout.addWidget(self.export_btn, 1, 0, 1, 2)

        sim_layout.addWidget(QLabel("Trajectory"), 2, 0)
        self.trajectory_box = QComboBox()
        self.trajectory_box.addItems(Beacon.TRAJECTORIES)
        self.trajectory_box.currentTextChanged.connect(self._apply_trajectory)
        sim_layout.addWidget(self.trajectory_box, 2, 1)

        sim_layout.addWidget(QLabel("# Beacons"), 3, 0)
        self.beacon_spin = QSpinBox()
        self.beacon_spin.setRange(1, 5)
        self.beacon_spin.setValue(1)
        self.beacon_spin.valueChanged.connect(self._apply_num_beacons)
        sim_layout.addWidget(self.beacon_spin, 3, 1)

        sim_layout.addWidget(QLabel("Detector"), 4, 0)
        self.detector_box = QComboBox()
        self.detector_box.addItems(list(self.detectors.keys()))
        self.detector_box.currentTextChanged.connect(self._apply_detector)
        sim_layout.addWidget(self.detector_box, 4, 1)
        panel.addWidget(sim_box)

        dist_box = QGroupBox("Disturbances")
        dist_layout = QVBoxLayout(dist_box)
        self.turb_slider = Slider("Turbulence", 0, 1, 0.0,
                                   on_change=lambda v: setattr(self.camera.disturbance, "turbulence", v))
        self.vib_slider = Slider("Vibration", 0, 1, 0.0,
                                  on_change=lambda v: setattr(self.camera.disturbance, "vibration", v))
        self.noise_slider = Slider("Noise", 0, 1, 0.0,
                                    on_change=lambda v: setattr(self.camera.disturbance, "noise", v))
        self.speed_slider = Slider("Target speed", 20, 400, 140,
                                    on_change=self._apply_speed)
        dist_layout.addWidget(self.turb_slider)
        dist_layout.addWidget(self.vib_slider)
        dist_layout.addWidget(self.noise_slider)
        dist_layout.addWidget(self.speed_slider)
        panel.addWidget(dist_box)

        pointing_box = QGroupBox("Pan/Tilt Pointing")
        pointing_layout = QHBoxLayout(pointing_box)
        self.gimbal = GimbalWidget(max_deg=3.0)
        pointing_layout.addWidget(self.gimbal)
        fov_w_deg, fov_h_deg = self.camera.fov_deg
        self.fov_label = QLabel(
            f"FOV: {fov_w_deg:.2f}° x {fov_h_deg:.2f}°\n"
            f"Scale: {self.camera.urad_per_px:.0f} µrad/px\n"
            f"Max slew: {self.camera.max_slew_deg_s:.1f} °/s"
        )
        self.fov_label.setStyleSheet("color: #9fd8c8; font-size: 11px;")
        pointing_layout.addWidget(self.fov_label)
        panel.addWidget(pointing_box)

        stats_box = QGroupBox("Performance")
        stats_layout = QGridLayout(stats_box)
        self.stat_labels = {}
        for i, key in enumerate([
            "FPS", "Proc time (ms)", "Lock status", "Tracking error (px)",
            "Tracking error (µrad)", "Lock retention (%)", "Acquisition time (s)", "Frames",
        ]):
            name = QLabel(key + ":")
            val = QLabel("--")
            val.setStyleSheet("font-weight: bold; color: #00e5a0;")
            stats_layout.addWidget(name, i, 0)
            stats_layout.addWidget(val, i, 1)
            self.stat_labels[key] = val
        panel.addWidget(stats_box)

        panel.addStretch(1)
        root.addLayout(panel, stretch=1)

    # ---------------------------------------------------------- handlers
    def _toggle_run(self):
        self.running = not self.running
        if self.running:
            self.start_btn.setText("Pause")
            self.status_label.setText("Status: running")
            self._last_t = time.perf_counter()
            self.timer.start()
        else:
            self.start_btn.setText("Start")
            self.status_label.setText("Status: paused")
            self.timer.stop()

    def _reset(self):
        self.timer.stop()
        self.running = False
        self.start_btn.setText("Start")
        traj = self.trajectory_box.currentText()
        speed = self.speed_slider.value()
        self.scene = VirtualScene(WORLD_W, WORLD_H, num_beacons=self.beacon_spin.value(),
                                   trajectory=traj, speed=speed)
        self.camera = VirtualCamera(WORLD_W, WORLD_H, FOV_W, FOV_H)
        self.camera.cx, self.camera.cy = self.scene.initial_pointing_estimate()
        self.camera.disturbance.turbulence = self.turb_slider.value()
        self.camera.disturbance.vibration = self.vib_slider.value()
        self.camera.disturbance.noise = self.noise_slider.value()
        self.tracker.reset()
        self.controller = TrackingController(self.camera, FOV_W, FOV_H)
        self.metrics.reset()
        self._plot_x, self._plot_y = [], []
        self.plot_curve.setData([], [])
        self.status_label.setText("Status: stopped")

    def _apply_trajectory(self, name):
        for b in self.scene.beacons:
            b.trajectory = name

    def _apply_num_beacons(self, n):
        self.scene.set_num_beacons(n, trajectory=self.trajectory_box.currentText(),
                                    speed=self.speed_slider.value())

    def _apply_speed(self, v):
        for b in self.scene.beacons:
            b.speed = v

    def _apply_detector(self, name):
        detector = self.detectors.get(name)
        if detector is None:
            return
        if name == "AI (CNN)" and not detector.available:
            reason = getattr(detector, "unavailable_reason", "weights or dependencies missing")
            self.status_label.setText(
                f"Status: AI (CNN) unavailable ({reason}) — staying on Classical CV")
            self.detector_box.blockSignals(True)
            self.detector_box.setCurrentText("Classical CV")
            self.detector_box.blockSignals(False)
            return
        self.tracker.set_detector(detector)
        self.status_label.setText(f"Status: detector set to {name}")

    def _export_log(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export performance log", "performance_log.csv", "CSV (*.csv)")
        if path:
            self.metrics.export_csv(path)
            self.status_label.setText(f"Status: log exported to {os.path.basename(path)}")

    # ---------------------------------------------------------- sim loop
    def _tick(self):
        now = time.perf_counter()
        dt = min(now - self._last_t, 0.1)
        self._last_t = now

        self.scene.update(dt)
        world = self.scene.render()
        frame, (ox, oy) = self.camera.capture(world, dt)

        result = self.tracker.process(frame)
        error_px = self.controller.update(result, dt)
        error_urad = self.camera.px_to_urad(error_px) if error_px is not None else None
        self.metrics.record(result["locked"], error_px, result["proc_time_ms"], error_urad)

        self._draw_overlay(frame, result)
        self._show_frame(frame)
        self._update_stats(result, error_px, error_urad)
        self._update_gimbal()

    def _update_gimbal(self):
        pan_urad = (self.camera.cx - self.camera.world_w / 2) * self.camera.urad_per_px
        tilt_urad = (self.camera.cy - self.camera.world_h / 2) * self.camera.urad_per_px
        self.gimbal.set_angles(math.degrees(pan_urad * 1e-6), math.degrees(tilt_urad * 1e-6))

    def _draw_overlay(self, frame, result):
        detector = self.tracker.detector
        if isinstance(detector, CNNDetector) and detector.available and detector.last_heatmap is not None:
            heat = np.clip(detector.last_heatmap, 0, 1)
            heat_resized = cv2.resize(heat, (frame.shape[1], frame.shape[0]))
            heat_color = cv2.applyColorMap((heat_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            cv2.addWeighted(frame, 0.72, heat_color, 0.28, 0, dst=frame)

        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.line(frame, (cx - 10, cy), (cx + 10, cy), (0, 255, 0), 1)
        cv2.line(frame, (cx, cy - 10), (cx, cy + 10), (0, 255, 0), 1)

        if result["position"] is not None:
            px, py = int(result["position"][0]), int(result["position"][1])
            color = (0, 255, 0) if result["locked"] else (0, 165, 255)
            cv2.circle(frame, (px, py), 14, color, 2)

        label = "LOCKED" if result["locked"] else "SEARCHING"
        color = (0, 255, 0) if result["locked"] else (0, 0, 255)
        cv2.putText(frame, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, self.tracker.detector.name, (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    def _show_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (FOV_W * 2, FOV_H * 2), interpolation=cv2.INTER_NEAREST)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    def _update_stats(self, result, error_px, error_urad):
        s = self.metrics.summary()
        self.stat_labels["FPS"].setText(f"{s['avg_fps']:.1f}")
        self.stat_labels["Proc time (ms)"].setText(f"{s['avg_proc_time_ms']:.2f}")
        self.stat_labels["Lock status"].setText("LOCKED" if result["locked"] else "SEARCHING")
        self.stat_labels["Tracking error (px)"].setText(
            f"{error_px:.1f}" if error_px is not None else "--")
        self.stat_labels["Tracking error (µrad)"].setText(
            f"{error_urad:.0f}" if error_urad is not None else "--")
        self.stat_labels["Lock retention (%)"].setText(f"{s['lock_retention_pct']:.1f}")
        self.stat_labels["Acquisition time (s)"].setText(
            f"{s['acquisition_time_s']:.2f}" if s["acquisition_time_s"] else "--")
        self.stat_labels["Frames"].setText(str(s["frames"]))

        if error_px is not None:
            self._plot_x.append(self.metrics.frame_count)
            self._plot_y.append(error_px)
            if len(self._plot_x) > 300:
                self._plot_x = self._plot_x[-300:]
                self._plot_y = self._plot_y[-300:]
            self.plot_curve.setData(self._plot_x, self._plot_y)


def run():
    import sys
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
