"""Synthetic training-data generator for the learned beacon detector: draws
random scenes and disturbance levels from the same simulation pipeline used
at runtime (VirtualScene + VirtualCamera), so the CNN trains on exactly the
distribution it will see live -- no hand-labeled dataset needed."""

import random

import cv2
import numpy as np

from .camera import VirtualCamera
from .scene import VirtualScene

NET_W, NET_H = 160, 120
FOV_W, FOV_H = 400, 300
WORLD_W, WORLD_H = 1600, 1200


def _randomize_disturbance(camera):
    """Half the samples are drawn from the harder [0.5, 1.0] range so the
    network sees plenty of high-disturbance cases, not just the easy mode."""
    hard = random.random() < 0.5
    lo = 0.5 if hard else 0.0
    camera.disturbance.turbulence = random.uniform(lo, 1.0)
    camera.disturbance.vibration = random.uniform(lo, 1.0)
    camera.disturbance.noise = random.uniform(lo, 1.0)


def generate_sample():
    """Returns (input[NET_H,NET_W] float32 in [0,1], heatmap[NET_H,NET_W]
    float32 in [0,1], had_target: bool)."""
    n_beacons = random.randint(1, 3)
    trajectory = random.choice(("linear_bounce", "circular", "random_walk"))
    scene = VirtualScene(WORLD_W, WORLD_H, num_beacons=n_beacons,
                          trajectory=trajectory, speed=random.uniform(20, 300))
    camera = VirtualCamera(WORLD_W, WORLD_H, FOV_W, FOV_H)
    _randomize_disturbance(camera)

    for _ in range(random.randint(0, 5)):
        scene.update(1 / 30)

    if random.random() < 0.7:
        # bias pointing near a beacon so most samples actually contain a
        # target (with some jitter so it isn't always dead-center) -- a
        # uniformly random boresight makes ~70% of crops empty background,
        # which starves the positive-class training signal.
        target = random.choice(scene.beacons)
        camera.cx = target.x + random.uniform(-FOV_W * 0.4, FOV_W * 0.4)
        camera.cy = target.y + random.uniform(-FOV_H * 0.4, FOV_H * 0.4)
        camera.cx = min(max(camera.cx, FOV_W / 2), WORLD_W - FOV_W / 2)
        camera.cy = min(max(camera.cy, FOV_H / 2), WORLD_H - FOV_H / 2)
    else:
        camera.cx = random.uniform(FOV_W / 2, WORLD_W - FOV_W / 2)
        camera.cy = random.uniform(FOV_H / 2, WORLD_H - FOV_H / 2)

    world = scene.render()
    frame, (x0, y0) = camera.capture(world, 1 / 30)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    inp = small.astype(np.float32) / 255.0

    sx, sy = NET_W / FOV_W, NET_H / FOV_H
    best, best_d = None, None
    for b in scene.beacons:
        fx, fy = b.x - x0, b.y - y0
        if 0 <= fx < FOV_W and 0 <= fy < FOV_H:
            d = (fx - FOV_W / 2) ** 2 + (fy - FOV_H / 2) ** 2
            if best is None or d < best_d:
                best, best_d = (fx * sx, fy * sy), d

    heatmap = np.zeros((NET_H, NET_W), dtype=np.float32)
    had_target = best is not None
    if had_target:
        yy, xx = np.mgrid[0:NET_H, 0:NET_W]
        sigma = 2.2
        heatmap = np.exp(-((xx - best[0]) ** 2 + (yy - best[1]) ** 2) / (2 * sigma ** 2))
        heatmap = heatmap.astype(np.float32)

    return inp, heatmap, had_target


def generate_batch(batch_size):
    xs, ys = [], []
    for _ in range(batch_size):
        x, y, _ = generate_sample()
        xs.append(x)
        ys.append(y)
    x_arr = np.stack(xs)[:, None, :, :]
    y_arr = np.stack(ys)[:, None, :, :]
    return x_arr, y_arr
