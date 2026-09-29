import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tracker import BeaconTracker, ClassicalDetector


def _blob_frame(w=200, h=150, cx=100, cy=75, radius=6, intensity=255):
    frame = np.full((h, w, 3), 5, dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    blob = intensity * np.exp(-dist2 / (2 * radius ** 2))
    for c in range(3):
        frame[:, :, c] = np.clip(frame[:, :, c].astype(np.float32) + blob, 0, 255).astype(np.uint8)
    return frame


def test_classical_detector_finds_blob_near_true_position():
    frame = _blob_frame(cx=120, cy=60)
    detector = ClassicalDetector()
    pos, confidence = detector.detect(frame)
    assert pos is not None
    assert abs(pos[0] - 120) < 3
    assert abs(pos[1] - 60) < 3
    assert confidence > 0


def test_classical_detector_returns_none_on_starfield_background():
    # A perfectly flat frame is degenerate for Otsu thresholding (zero
    # variance -> undefined split); real "no beacon" frames always carry
    # the low-level starfield noise texture from scene.py, which isn't.
    rng = np.random.default_rng(0)
    stars = rng.integers(0, 12, size=(150, 200), dtype=np.uint8)
    frame = np.repeat(stars[:, :, None], 3, axis=2)
    detector = ClassicalDetector()
    pos, confidence = detector.detect(frame)
    assert pos is None
    assert confidence == 0.0


class _StubDetector:
    """Feeds a scripted sequence of (position_or_None, confidence) to the
    tracker so Kalman lock/coast/drop logic can be tested deterministically."""

    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.i = 0

    def detect(self, frame_bgr):
        result = self.sequence[min(self.i, len(self.sequence) - 1)]
        self.i += 1
        return result


def test_tracker_acquires_lock_on_detection():
    tracker = BeaconTracker(detector=_StubDetector([((100, 100), 1.0)] * 5))
    result = None
    for _ in range(5):
        result = tracker.process(np.zeros((1, 1, 3), dtype=np.uint8))
    assert result["locked"] is True
    assert result["position"] is not None


def test_tracker_coasts_through_brief_dropout_then_drops():
    seq = [((100, 100), 1.0)] * 3 + [(None, 0.0)] * 20
    tracker = BeaconTracker(detector=_StubDetector(seq), max_misses_before_drop=10)
    locks = []
    for _ in range(len(seq)):
        result = tracker.process(np.zeros((1, 1, 3), dtype=np.uint8))
        locks.append(result["locked"])
    # locked for the initial detections, coasts for a while, then drops
    assert locks[2] is True
    assert locks[5] is True  # still coasting within max_misses_before_drop
    assert locks[-1] is False  # eventually dropped after sustained dropout


def test_tracker_reacquires_after_drop():
    seq = [((50, 50), 1.0)] * 2 + [(None, 0.0)] * 15 + [((80, 80), 1.0)] * 3
    tracker = BeaconTracker(detector=_StubDetector(seq), max_misses_before_drop=10)
    result = None
    for _ in range(len(seq)):
        result = tracker.process(np.zeros((1, 1, 3), dtype=np.uint8))
    assert result["locked"] is True
    assert abs(result["position"][0] - 80) < 5
