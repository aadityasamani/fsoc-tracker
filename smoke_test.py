"""Headless smoke test: runs the sim loop for N frames without a GUI to
verify the core pipeline (scene -> camera -> tracker -> controller ->
metrics) works end-to-end before launching the Qt app. This is a pipeline
sanity check, not a performance benchmark -- see scripts/benchmark.py for
statistically meaningful, multi-seed, multi-trajectory performance numbers."""

import random

from src.camera import VirtualCamera
from src.controller import TrackingController
from src.metrics import PerformanceLogger
from src.scene import VirtualScene
from src.tracker import BeaconTracker

random.seed(3)

WORLD_W, WORLD_H = 1600, 1200
FOV_W, FOV_H = 400, 300

# single beacon: the classical detector has no multi-target data
# association, so with >1 beacon in frame the "tracked" identity can hop
# between them -- see docs/technical_report.md future-work note. The
# multi-beacon case is a GUI-demonstrable capability, not the benchmarked one.
scene = VirtualScene(WORLD_W, WORLD_H, num_beacons=1, trajectory="linear_bounce", speed=150)
camera = VirtualCamera(WORLD_W, WORLD_H, FOV_W, FOV_H)
camera.cx, camera.cy = scene.initial_pointing_estimate()
camera.disturbance.turbulence = 0.3
camera.disturbance.vibration = 0.2
camera.disturbance.noise = 0.15
tracker = BeaconTracker()
controller = TrackingController(camera, FOV_W, FOV_H)
metrics = PerformanceLogger()

dt = 1 / 30.0
N = 300
for i in range(N):
    scene.update(dt)
    world = scene.render()
    frame, offset = camera.capture(world, dt)
    result = tracker.process(frame)
    error_px = controller.update(result, dt)
    error_urad = camera.px_to_urad(error_px) if error_px is not None else None
    metrics.record(result["locked"], error_px, result["proc_time_ms"], error_urad)

print("frame shape:", frame.shape)
print("summary:", metrics.summary())
assert frame.shape == (FOV_H, FOV_W, 3)
print("OK: smoke test passed")
