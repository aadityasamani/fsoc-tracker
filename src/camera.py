"""Virtual pan-tilt camera: crops a narrow field-of-view window out of the
world canvas, subject to a mechanical slew-rate limit expressed in real
angular units (deg/s), and degrades the resulting frame with disturbance
models tied to actual FSOC/PAT engineering quantities:

- turbulence: an FFT-synthesized phase screen shaped by an approximate
  von Karman spatial-frequency spectrum drives both a scintillation blur
  kernel and an angle-of-arrival ("beam wander") boresight shift. This is
  a single-screen proxy for full wave-optics propagation, not a physically
  calibrated Cn^2/r0 model -- good enough to produce turbulence-correlated
  degradation rather than i.i.d. blur, documented as a simplification.
- vibration: an Ornstein-Uhlenbeck (mean-reverting colored-noise) process
  gives platform jitter a realistic band-limited power spectrum instead of
  a single fixed sinusoid.
- sensor noise: Poisson shot noise at a configurable photon gain plus
  additive Gaussian read noise and a background sky-radiance pedestal,
  applied in linear-intensity space.
"""

import math
import random

import cv2
import numpy as np


class DisturbanceConfig:
    def __init__(self):
        self.turbulence = 0.0   # 0..1, phase-screen strength
        self.vibration = 0.0    # 0..1, OU-process jitter amplitude
        self.noise = 0.0        # 0..1, shot+read noise / sky pedestal amplitude
        self.motion_blur = True  # derive blur from camera slew speed


class VirtualCamera:
    def __init__(self, world_w, world_h, fov_w=320, fov_h=240,
                 urad_per_px=80.0, max_slew_deg_s=3.0):
        self.world_w = world_w
        self.world_h = world_h
        self.fov_w = fov_w
        self.fov_h = fov_h

        # angular pointing model: instantaneous FOV per pixel (urad), and
        # the mechanical slew limit converted from real deg/s into the
        # px/s used internally by the crop/pointing logic.
        self.urad_per_px = urad_per_px
        self.max_slew_deg_s = max_slew_deg_s
        self.max_slew_px_s = math.radians(max_slew_deg_s) * 1e6 / urad_per_px

        self.cx = world_w / 2.0
        self.cy = world_h / 2.0
        self._last_vx = 0.0
        self._last_vy = 0.0

        self.disturbance = DisturbanceConfig()
        self._t = 0.0
        self._vib_x = 0.0
        self._vib_y = 0.0

    def px_to_urad(self, px):
        return px * self.urad_per_px

    @property
    def velocity(self):
        """Camera's own last commanded slew velocity (px/s), needed by the
        controller to convert a frame-relative (i.e. moving-reference-frame)
        velocity estimate back into a world-frame one for feedforward."""
        return self._last_vx, self._last_vy

    @property
    def fov_deg(self):
        return (math.degrees(self.fov_w * self.urad_per_px * 1e-6),
                math.degrees(self.fov_h * self.urad_per_px * 1e-6))

    def point_towards(self, target_x, target_y, dt):
        """Slew the camera center towards (target_x, target_y), respecting
        the max mechanical slew rate. This models the pan-tilt actuator."""
        dx = target_x - self.cx
        dy = target_y - self.cy
        dist = math.hypot(dx, dy)
        max_step = self.max_slew_px_s * dt
        if dist <= max_step or dist == 0:
            vx, vy = dx / dt if dt > 0 else 0, dy / dt if dt > 0 else 0
            self.cx, self.cy = target_x, target_y
        else:
            step_x = dx / dist * max_step
            step_y = dy / dist * max_step
            self.cx += step_x
            self.cy += step_y
            vx, vy = step_x / dt if dt > 0 else 0, step_y / dt if dt > 0 else 0

        self.cx = min(max(self.cx, self.fov_w / 2), self.world_w - self.fov_w / 2)
        self.cy = min(max(self.cy, self.fov_h / 2), self.world_h - self.fov_h / 2)
        self._last_vx, self._last_vy = vx, vy

    def nudge(self, dx_px, dy_px):
        """Directly offset the camera center (used by open-loop search scan)."""
        self.cx = min(max(self.cx + dx_px, self.fov_w / 2), self.world_w - self.fov_w / 2)
        self.cy = min(max(self.cy + dy_px, self.fov_h / 2), self.world_h - self.fov_h / 2)

    def capture(self, world_canvas, dt):
        """Crop the FOV window and apply disturbances. Returns BGR frame and
        the world-space (x,y) offset of the crop, so callers can correct
        detections back to true camera pointing if desired."""
        self._t += dt

        turb_blur_sigma = 0.0
        turb_wander_x = turb_wander_y = 0.0
        if self.disturbance.turbulence > 0:
            screen = self._phase_screen(self.disturbance.turbulence)
            turb_blur_sigma, turb_wander_x, turb_wander_y = self._turbulence_effects(screen)

        jitter_x, jitter_y = self._vibration_jitter(dt)

        cx = min(max(self.cx + jitter_x + turb_wander_x, self.fov_w / 2),
                  self.world_w - self.fov_w / 2)
        cy = min(max(self.cy + jitter_y + turb_wander_y, self.fov_h / 2),
                  self.world_h - self.fov_h / 2)

        x0 = int(cx - self.fov_w / 2)
        y0 = int(cy - self.fov_h / 2)
        frame = world_canvas[y0:y0 + self.fov_h, x0:x0 + self.fov_w].copy()

        if frame.shape[0] != self.fov_h or frame.shape[1] != self.fov_w:
            frame = cv2.resize(frame, (self.fov_w, self.fov_h))

        frame = self._apply_disturbances(frame, turb_blur_sigma)
        return frame, (x0, y0)

    # ------------------------------------------------------- disturbances
    @staticmethod
    def _phase_screen(strength01, n=24, kappa0=0.15):
        """FFT-synthesized random phase screen shaped by an approximate
        von Karman PSD ~ (kappa^2 + kappa0^2)^(-11/6). Simplified single-
        layer proxy for atmospheric turbulence, not calibrated wave optics."""
        fx = np.fft.fftfreq(n)
        fy = np.fft.fftfreq(n)
        fx, fy = np.meshgrid(fx, fy)
        kappa = np.sqrt(fx ** 2 + fy ** 2)
        psd = 0.023 * (kappa ** 2 + kappa0 ** 2) ** (-11.0 / 6.0)
        psd[0, 0] = 0.0
        white = np.random.normal(size=(n, n)) + 1j * np.random.normal(size=(n, n))
        screen = np.fft.ifft2(white * np.sqrt(psd)).real
        screen *= (0.3 + strength01 * 2.5)
        return screen

    def _turbulence_effects(self, screen):
        n = screen.shape[0]
        c = n // 2
        blur_sigma = 0.3 + float(np.std(screen)) * 1.8
        gy, gx = np.gradient(screen)
        wander_x = float(gx[c, c]) * self.disturbance.turbulence * 40.0
        wander_y = float(gy[c, c]) * self.disturbance.turbulence * 40.0
        return blur_sigma, wander_x, wander_y

    def _vibration_jitter(self, dt):
        """Ornstein-Uhlenbeck process: dx = -theta*x*dt + sigma*sqrt(2*theta*dt)*N(0,1).
        Gives band-limited colored jitter (bandwidth ~theta) instead of a
        single fixed vibration frequency."""
        d = self.disturbance
        if d.vibration <= 0 or dt <= 0:
            self._vib_x *= 0.9
            self._vib_y *= 0.9
            return self._vib_x, self._vib_y

        theta = 9.0
        sigma = d.vibration * 14.0
        noise_std = sigma * math.sqrt(2 * theta * dt)
        self._vib_x += -theta * self._vib_x * dt + random.gauss(0, noise_std)
        self._vib_y += -theta * self._vib_y * dt + random.gauss(0, noise_std)
        return self._vib_x, self._vib_y

    def _apply_disturbances(self, frame, turb_blur_sigma):
        d = self.disturbance

        if turb_blur_sigma > 0.15:
            k = int(max(1, round(turb_blur_sigma * 3))) * 2 + 1
            frame = cv2.GaussianBlur(frame, (k, k), turb_blur_sigma)

        if d.motion_blur:
            speed = math.hypot(self._last_vx, self._last_vy)
            if speed > 50:
                klen = int(min(15, speed / 80))
                if klen >= 2:
                    kernel = np.zeros((klen, klen))
                    kernel[klen // 2, :] = 1.0 / klen
                    frame = cv2.filter2D(frame, -1, kernel)

        if d.noise > 0:
            frame = self._sensor_model(frame, d.noise)

        return frame

    @staticmethod
    def _sensor_model(frame, noise01):
        """Poisson shot noise at a variable photon gain (lower gain => fewer
        photons per intensity unit => proportionally more shot noise, as in
        a real detector) plus additive Gaussian read noise and a background
        sky-radiance pedestal. Engineering proxy, not a calibrated sensor."""
        f = frame.astype(np.float32) + noise01 * 18.0
        photon_gain = max(0.6, 6.0 * (1.0 - noise01))
        counts = np.clip(f, 0, None) * photon_gain
        shot = np.random.poisson(counts).astype(np.float32) / photon_gain
        read_noise = np.random.normal(0, 1.0 + noise01 * 5.0, f.shape).astype(np.float32)
        f = shot + read_noise
        return np.clip(f, 0, 255).astype(np.uint8)
