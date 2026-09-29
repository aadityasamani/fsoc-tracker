import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.camera import VirtualCamera


def test_slew_rate_is_respected():
    cam = VirtualCamera(2000, 2000, fov_w=200, fov_h=150, max_slew_deg_s=5.0)
    start_x, start_y = cam.cx, cam.cy
    dt = 1 / 30.0
    cam.point_towards(start_x + 100000, start_y, dt)  # far target, should clamp to max step
    moved = math.hypot(cam.cx - start_x, cam.cy - start_y)
    assert moved <= cam.max_slew_px_s * dt + 1e-6


def test_px_to_urad_conversion():
    cam = VirtualCamera(2000, 2000, fov_w=200, fov_h=150, urad_per_px=80.0)
    assert cam.px_to_urad(10) == 800.0
    assert cam.px_to_urad(0) == 0.0


def test_fov_deg_matches_formula():
    cam = VirtualCamera(2000, 2000, fov_w=400, fov_h=300, urad_per_px=80.0)
    deg_w, deg_h = cam.fov_deg
    expected_w = math.degrees(400 * 80.0 * 1e-6)
    expected_h = math.degrees(300 * 80.0 * 1e-6)
    assert abs(deg_w - expected_w) < 1e-9
    assert abs(deg_h - expected_h) < 1e-9


def test_capture_returns_correct_shape():
    cam = VirtualCamera(1600, 1200, fov_w=400, fov_h=300)
    world = np.zeros((1200, 1600, 3), dtype=np.uint8)
    frame, (x0, y0) = cam.capture(world, 1 / 30.0)
    assert frame.shape == (300, 400, 3)
    assert frame.dtype == np.uint8


def test_disturbances_do_not_crash_at_max_strength():
    cam = VirtualCamera(1600, 1200, fov_w=400, fov_h=300)
    cam.disturbance.turbulence = 1.0
    cam.disturbance.vibration = 1.0
    cam.disturbance.noise = 1.0
    world = np.full((1200, 1600, 3), 128, dtype=np.uint8)
    for _ in range(20):
        frame, _ = cam.capture(world, 1 / 30.0)
        assert frame.shape == (300, 400, 3)
        assert frame.dtype == np.uint8


def test_nudge_stays_within_world_bounds():
    cam = VirtualCamera(1600, 1200, fov_w=400, fov_h=300)
    for _ in range(50):
        cam.nudge(10000, 10000)
    assert cam.cx <= 1600 - 200
    assert cam.cy <= 1200 - 150
