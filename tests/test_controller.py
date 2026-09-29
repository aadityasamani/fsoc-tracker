import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.controller import PID, SearchPattern, TrackingController
from src.camera import VirtualCamera


def test_pid_reduces_constant_error_output_direction():
    pid = PID(kp=1.0, ki=0.0, kd=0.0)
    out = pid.step(10.0, 0.1)
    assert out > 0  # positive error -> positive correction
    out_neg = pid.step(-10.0, 0.1)
    assert out_neg < 0


def test_pid_output_limit_is_respected():
    pid = PID(kp=100.0, ki=0.0, kd=0.0, out_limit=5.0)
    out = pid.step(1000.0, 0.1)
    assert out <= 5.0


def test_search_pattern_radius_resets_after_max():
    sp = SearchPattern(max_radius=50, growth=1000.0, angular_speed=1.0)
    for _ in range(5):
        sp.offset(0.1)
    assert sp._radius <= 50 or sp._radius == 15.0  # either still bounded or just reset


def test_controller_centers_camera_on_offset_target():
    camera = VirtualCamera(2000, 2000, fov_w=400, fov_h=300, max_slew_deg_s=50.0)
    controller = TrackingController(camera, 400, 300, kp=1.5, ki=0.0, kd=0.1)
    start_cx = camera.cx
    # target consistently to the right of frame center -> camera should slew +x
    for _ in range(20):
        result = {"locked": True, "position": (300.0, 150.0)}
        controller.update(result, 1 / 30.0)
    assert camera.cx > start_cx


def test_controller_search_mode_moves_camera_when_unlocked():
    camera = VirtualCamera(2000, 2000, fov_w=400, fov_h=300)
    controller = TrackingController(camera, 400, 300)
    start = (camera.cx, camera.cy)
    for _ in range(30):
        controller.update({"locked": False, "position": None}, 1 / 30.0)
    assert (camera.cx, camera.cy) != start
