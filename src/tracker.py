"""Detection front-ends (frame -> raw beacon position) decoupled from the
temporal tracker (Kalman filter + lock/miss logic), so the classical CV
detector and the learned CNN detector (src/cnn_detector.py) are
interchangeable without touching any tracking or control code."""

import time

import cv2
import numpy as np


class ClassicalDetector:
    """Otsu threshold + contour analysis: picks the largest, brightest blob."""

    name = "Classical CV"

    def __init__(self, min_blob_area=4):
        self.min_blob_area = min_blob_area

    def detect(self, frame_bgr):
        """Returns ((x, y), confidence in [0,1]) or (None, 0.0). Otsu always
        finds *some* split even on pure background noise, so a winning
        contour is only accepted if its mean intensity is statistically
        significant above the frame's own background level (mean + 3*std)
        -- otherwise low-contrast noise clusters get reported as detections."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        bg_mean, bg_std = float(gray.mean()), float(gray.std())
        significance_floor = bg_mean + 3.0 * bg_std

        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_score = -1.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_blob_area:
                continue
            m = cv2.moments(c)
            if m["m00"] == 0:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1)
            mean_intensity = cv2.mean(gray, mask=mask)[0]
            if mean_intensity < significance_floor:
                continue
            score = mean_intensity * area
            if score > best_score:
                best_score = score
                best = (cx, cy, mean_intensity / 255.0)

        if best is None:
            return None, 0.0
        return (best[0], best[1]), best[2]


class BeaconTracker:
    """Fuses a Detector's per-frame position estimate with a constant-
    velocity Kalman filter, coasting through brief detection dropouts
    (noise, turbulence, occlusion) instead of dropping lock immediately."""

    def __init__(self, detector=None, max_misses_before_drop=10, detect_threshold=0.0):
        self.detector = detector or ClassicalDetector()
        self.kalman = self._make_kalman()
        self.locked = False
        self.miss_count = 0
        self.max_misses_before_drop = max_misses_before_drop
        self.detect_threshold = detect_threshold
        self.last_measured_pos = None

    @staticmethod
    def _make_kalman():
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                          [0, 1, 0, 0]], np.float32)
        kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                         [0, 1, 0, 1],
                                         [0, 0, 1, 0],
                                         [0, 0, 0, 1]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        return kf

    def set_detector(self, detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self.kalman = self._make_kalman()
        self.locked = False
        self.miss_count = 0
        self.last_measured_pos = None

    def process(self, frame_bgr):
        """Run detection + tracking on one frame. Returns a dict with the
        estimated (x, y) position in frame coords, whether a fresh detection
        was made this frame, whether the tracker currently holds lock,
        detector confidence, and processing time in milliseconds."""
        t0 = time.perf_counter()

        detection, confidence = self.detector.detect(frame_bgr)
        if detection is not None and confidence < self.detect_threshold:
            detection = None

        detected_this_frame = detection is not None

        if detected_this_frame:
            meas = np.array([[np.float32(detection[0])], [np.float32(detection[1])]])
            if not self.locked:
                self.kalman.statePre = np.array(
                    [[detection[0]], [detection[1]], [0], [0]], np.float32)
                self.kalman.statePost = self.kalman.statePre.copy()
            self.kalman.predict()
            est = self.kalman.correct(meas)
            self.locked = True
            self.miss_count = 0
            self.last_measured_pos = detection
            pos = (float(est[0, 0]), float(est[1, 0]))
            vel = (float(est[2, 0]), float(est[3, 0]))
        elif self.locked:
            est = self.kalman.predict()
            self.miss_count += 1
            pos = (float(est[0, 0]), float(est[1, 0]))
            vel = (float(est[2, 0]), float(est[3, 0]))
            if self.miss_count > self.max_misses_before_drop:
                self.locked = False
                self.miss_count = 0
        else:
            pos = None
            vel = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "position": pos,
            "velocity": vel,
            "detected": detected_this_frame,
            "locked": self.locked,
            "confidence": confidence,
            "proc_time_ms": elapsed_ms,
        }
