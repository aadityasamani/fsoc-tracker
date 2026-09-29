"""Virtual environment: a large world canvas containing one or more moving
optical beacons (the remote FSOC terminal's laser signature)."""

import math
import random

import numpy as np


class Beacon:
    """A single moving light source (simulated laser beacon)."""

    TRAJECTORIES = ("linear_bounce", "circular", "random_walk")

    def __init__(self, world_w, world_h, trajectory="linear_bounce",
                 speed=120.0, radius=6, intensity=255, margin_x=0, margin_y=0):
        self.world_w = world_w
        self.world_h = world_h
        # bound roaming to the region the camera can actually center its FOV
        # on (it can't point past the world edge) -- otherwise the beacon
        # can wander into a geometrically unreachable corner and produce
        # large "tracking error" that reflects clamped camera travel, not
        # detector/controller quality.
        self.x_lo, self.x_hi = margin_x, world_w - margin_x
        self.y_lo, self.y_hi = margin_y, world_h - margin_y
        self.trajectory = trajectory
        self.speed = speed
        self.radius = radius
        self.intensity = intensity

        self.x = random.uniform(self.x_lo + (self.x_hi - self.x_lo) * 0.15,
                                 self.x_hi - (self.x_hi - self.x_lo) * 0.15)
        self.y = random.uniform(self.y_lo + (self.y_hi - self.y_lo) * 0.15,
                                 self.y_hi - (self.y_hi - self.y_lo) * 0.15)
        angle = random.uniform(0, 2 * math.pi)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed

        # circular trajectory state. Angular rate is *not* cached here --
        # it's derived from self.speed every step (see step()) so that (a)
        # live speed-slider changes actually take effect on an orbiting
        # beacon, and (b) switching the trajectory dropdown to "circular"
        # after construction uses the speed in effect at that moment
        # instead of silently replaying whatever speed the beacon was
        # constructed with.
        self.orbit_r = random.uniform(80, 200)
        self.orbit_theta = random.uniform(0, 2 * math.pi)
        # orbit_cx/cy is the center implied by the beacon's *actual* starting
        # position sitting at angle orbit_theta on the circle -- not the
        # starting position itself. Setting orbit_cx=self.x/orbit_cy=self.y
        # (as an earlier version of this code did) makes the very first
        # step() jump the beacon by a full orbit_r (80-200px) to whatever
        # point orbit_theta happens to land on, since that's an independently
        # drawn random angle unrelated to where the beacon actually starts.
        # That silently invalidates the camera's initial pointing estimate
        # before frame 1 even renders, forcing an unplanned full search --
        # confirmed as the actual cause of circular's degraded lock-retention
        # numbers (not curvature/Kalman mismatch as originally suspected).
        self.orbit_cx = self.x - self.orbit_r * math.cos(self.orbit_theta)
        self.orbit_cy = self.y - self.orbit_r * math.sin(self.orbit_theta)

    def step(self, dt):
        if self.trajectory == "linear_bounce":
            self.x += self.vx * dt
            self.y += self.vy * dt
            if self.x < self.x_lo or self.x > self.x_hi:
                self.vx *= -1
                self.x = min(max(self.x, self.x_lo), self.x_hi)
            if self.y < self.y_lo or self.y > self.y_hi:
                self.vy *= -1
                self.y = min(max(self.y, self.y_lo), self.y_hi)

        elif self.trajectory == "circular":
            omega = self.speed / max(self.orbit_r, 1.0)
            self.orbit_theta += omega * dt
            self.x = self.orbit_cx + self.orbit_r * math.cos(self.orbit_theta)
            self.y = self.orbit_cy + self.orbit_r * math.sin(self.orbit_theta)
            self.x = min(max(self.x, self.x_lo), self.x_hi)
            self.y = min(max(self.y, self.y_lo), self.y_hi)

        elif self.trajectory == "random_walk":
            self.vx += random.uniform(-1, 1) * self.speed * dt
            self.vy += random.uniform(-1, 1) * self.speed * dt
            norm = math.hypot(self.vx, self.vy) or 1.0
            self.vx = self.vx / norm * self.speed
            self.vy = self.vy / norm * self.speed
            self.x = min(max(self.x + self.vx * dt, self.x_lo), self.x_hi)
            self.y = min(max(self.y + self.vy * dt, self.y_lo), self.y_hi)


class VirtualScene:
    """Owns the world canvas and all beacons in it."""

    def __init__(self, world_w=1600, world_h=1200, num_beacons=1,
                 trajectory="linear_bounce", speed=120.0, margin_x=200, margin_y=150):
        self.world_w = world_w
        self.world_h = world_h
        self.margin_x = margin_x
        self.margin_y = margin_y
        self.beacons = [
            Beacon(world_w, world_h, trajectory=trajectory, speed=speed,
                   margin_x=margin_x, margin_y=margin_y)
            for _ in range(max(1, num_beacons))
        ]
        self._background = self._make_background()

    def _make_background(self):
        rng = np.random.default_rng(seed=42)
        stars = rng.integers(0, 12, size=(self.world_h, self.world_w), dtype=np.uint8)
        bg = np.repeat(stars[:, :, None], 3, axis=2)
        return bg

    def initial_pointing_estimate(self, uncertainty_px=180.0):
        """A real coarse-alignment stage never starts from zero knowledge --
        it begins from an orbit/attitude-propagated pointing estimate with
        some residual uncertainty cone, and the job of this system is to
        lock onto the beacon within that cone. Returns an (x, y) camera
        boresight near a random beacon, offset by that uncertainty, for
        callers to seed VirtualCamera.cx/cy with. The spiral SearchPattern
        remains the fallback for the residual offset and for reacquisition
        after a mid-track lock loss."""
        target = random.choice(self.beacons)
        x = target.x + random.uniform(-uncertainty_px, uncertainty_px)
        y = target.y + random.uniform(-uncertainty_px, uncertainty_px)
        return (min(max(x, self.margin_x), self.world_w - self.margin_x),
                min(max(y, self.margin_y), self.world_h - self.margin_y))

    def set_num_beacons(self, n, trajectory="linear_bounce", speed=120.0):
        n = max(1, n)
        while len(self.beacons) < n:
            self.beacons.append(
                Beacon(self.world_w, self.world_h, trajectory=trajectory, speed=speed,
                       margin_x=self.margin_x, margin_y=self.margin_y)
            )
        while len(self.beacons) > n:
            self.beacons.pop()

    def update(self, dt):
        for b in self.beacons:
            b.step(dt)

    def render(self):
        """Render the full world as a grayscale-ish BGR canvas with faint
        starfield background and bright Gaussian beacon blobs."""
        canvas = self._background.copy()

        for b in self.beacons:
            _draw_gaussian_blob(canvas, int(b.x), int(b.y), b.radius, b.intensity)

        return canvas


def _draw_gaussian_blob(canvas, cx, cy, radius, intensity):
    h, w = canvas.shape[:2]
    size = radius * 4
    x0, x1 = max(0, cx - size), min(w, cx + size)
    y0, y1 = max(0, cy - size), min(h, cy + size)
    if x1 <= x0 or y1 <= y0:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    blob = intensity * np.exp(-dist2 / (2 * radius ** 2))
    region = canvas[y0:y1, x0:x1]
    for c in range(3):
        region[:, :, c] = np.clip(region[:, :, c].astype(np.float32) + blob, 0, 255).astype(np.uint8)
