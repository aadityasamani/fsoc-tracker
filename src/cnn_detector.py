"""Small fully-convolutional heatmap regressor for beacon detection, trained
entirely on simulator-generated synthetic data (src/dataset.py, scripts/
train_cnn.py). Wrapped in CNNDetector to satisfy the same Detector interface
as ClassicalDetector (src/tracker.py) -- a drop-in swap at runtime, and the
two are directly benchmarked head-to-head in scripts/benchmark.py."""

import os

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR = None
except Exception as e:
    # torch missing, or a DLL/runtime load failure (e.g. transient conflict
    # with another process using torch concurrently) -- either way, fall
    # back to classical-detector-only rather than crashing the app.
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(e)

import sys

NET_W, NET_H = 160, 120
_BASE = getattr(sys, '_MEIPASS', os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(_BASE, "models", "beacon_cnn.pt")


if TORCH_AVAILABLE:
    class BeaconHeatmapNet(nn.Module):
        """Tiny encoder-decoder: two stride-2 downsamples for receptive
        field / noise robustness, then nearest-upsample back to full
        resolution. Cheap enough for real-time CPU inference at 160x120."""

        def __init__(self):
            super().__init__()
            # BatchNorm after every conv: without it this net reliably collapses
            # within 1-2 epochs (all-negative pre-activations -> dead ReLUs ->
            # zero gradient upstream of the head, loss freezes on a constant
            # background-only prediction). Confirmed by observation: identical
            # train_mse/val_mse bit-for-bit across consecutive epochs pre-fix.
            self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.pool2 = nn.MaxPool2d(2)
            self.bottleneck = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
            self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
            self.dec2 = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
            self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
            self.dec1 = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(inplace=True))
            self.head = nn.Conv2d(8, 1, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool1(e1))
            b = self.bottleneck(self.pool2(e2))
            d2 = self.dec2(self.up2(b))
            d1 = self.dec1(self.up1(d2))
            return torch.sigmoid(self.head(d1))
else:
    BeaconHeatmapNet = None


def _refine_peak(heat, idx, radius=3):
    """Sub-pixel refinement: intensity-weighted centroid in a small window
    around the argmax, since the heatmap is at 2.5x-downsampled resolution."""
    y0, x0 = idx
    h, w = heat.shape
    y1, y2 = max(0, y0 - radius), min(h, y0 + radius + 1)
    x1, x2 = max(0, x0 - radius), min(w, x0 + radius + 1)
    patch = heat[y1:y2, x1:x2]
    ys, xs = np.mgrid[y1:y2, x1:x2]
    wsum = patch.sum()
    if wsum <= 1e-6:
        return float(y0), float(x0)
    return float((ys * patch).sum() / wsum), float((xs * patch).sum() / wsum)


class CNNDetector:
    name = "AI (CNN)"

    def __init__(self, model_path=MODEL_PATH, confidence_threshold=0.15):
        self.available = False
        self.unavailable_reason = ""
        self.last_heatmap = None
        self.confidence_threshold = confidence_threshold
        if not TORCH_AVAILABLE:
            self.unavailable_reason = f"PyTorch import error: {TORCH_IMPORT_ERROR}"
            return
        if not os.path.exists(model_path):
            self.unavailable_reason = f"Weights not found: {model_path}"
            return
        try:
            self.model = BeaconHeatmapNet()
            state = torch.load(model_path, map_location="cpu")
            self.model.load_state_dict(state)
            self.model.eval()
            self.available = True
        except Exception as e:
            self.available = False
            self.unavailable_reason = f"Failed to load weights: {e}"

    def detect(self, frame_bgr):
        if not self.available:
            return None, 0.0
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small.astype(np.float32) / 255.0)[None, None, :, :]
        with torch.no_grad():
            heat = self.model(x)[0, 0].numpy()
        self.last_heatmap = heat

        idx = np.unravel_index(np.argmax(heat), heat.shape)
        confidence = float(heat[idx])
        if confidence < self.confidence_threshold:
            return None, confidence

        py, px = _refine_peak(heat, idx)
        fx = px / NET_W * w
        fy = py / NET_H * h
        return (fx, fy), confidence
