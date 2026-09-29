"""Closed-loop pan-tilt controller: drives the virtual camera to keep the
tracked beacon centered (PID on pixel error), and falls back to an
open-loop spiral search pattern to reacquire the target when lock is lost."""

import math


class PID:
    def __init__(self, kp, ki, kd, out_limit=None):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit = out_limit
        self._integral = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0

    def step(self, error, dt):
        if dt <= 0:
            return 0.0
        self._integral += error * dt
        derivative = (error - self._prev_error) / dt
        self._prev_error = error
        out = self.kp * error + self.ki * self._integral + self.kd * derivative
        if self.out_limit is not None:
            out = max(-self.out_limit, min(self.out_limit, out))
        return out


class SearchPattern:
    """Expanding spiral scan used for open-loop reacquisition when the
    tracker has lost lock (coarse-alignment 'acquire' phase). Defaults are
    sized so the spiral reaches the camera's full effective pointing range
    (~700-800px from center, given the 1600x1200 world / 400x300 FOV) in
    roughly 12-13s, with successive loops spaced closer than the FOV width
    so a sweep reliably catches the target rather than stepping over it."""

    def __init__(self, max_radius=800, growth=60.0, angular_speed=2.5):
        self.max_radius = max_radius
        self.growth = growth
        self.angular_speed = angular_speed
        self.reset()

    def reset(self):
        self._theta = 0.0
        self._radius = 15.0

    def offset(self, dt):
        """Advance the spiral and return its current (x, y) offset from
        whatever center the caller is sweeping around -- an *absolute*
        offset, not an incremental step, so it can be added to a moving
        (dead-reckoned) center rather than only ever accumulating around a
        fixed point."""
        self._theta += self.angular_speed * dt
        self._radius += self.growth * dt
        if self._radius > self.max_radius:
            self._radius = 15.0
        return self._radius * math.cos(self._theta), self._radius * math.sin(self._theta)


class TrackingController:
    """Ties tracker output to camera commands: closed-loop centering when
    locked, spiral search when not. PID-only control has persistent
    steady-state lag chasing a moving target because it only reacts to
    present position error. The Kalman filter's velocity state is added as
    a feedforward term to fix this -- but that state is the derivative of
    a position measured *in the moving camera frame* (frame_pos = world_pos
    - camera_pos), so it's target-velocity-minus-camera-velocity, not the
    target's true world velocity. Adding the camera's own last commanded
    velocity back in recovers the world-frame estimate before it's used as
    feedforward; skipping that step (as an earlier version of this file
    did) leaves most of the lag in place because the reference frame's own
    motion silently cancels a large fraction of the detected velocity.

    kp is deliberately low (0.30, not a more aggressive value like 0.9).
    The Qt event loop's actual achieved tick rate is well below the 30 Hz
    the QTimer requests (rendering/paint overhead pushes real frame time to
    ~45-50ms, i.e. ~20-22 fps in practice) -- and the feedforward path above
    has an inherent one-frame delay (it reuses the camera's *last commanded*
    velocity). At the higher gain that delay produces a lightly-damped
    oscillation that gets worse, not better, as the effective loop rate
    drops -- confirmed empirically: kp=0.9 gives ~9px avg error at an
    idealized 30fps but ~85px at the real ~21fps rate, while kp=0.30 holds
    ~5-9px at both. Don't raise kp back up without re-testing at a
    realistic (measured, not assumed) frame rate."""

    def __init__(self, camera, fov_w, fov_h, kp=0.30, ki=0.02, kd=0.12):
        self.camera = camera
        self.center_x = fov_w / 2.0
        self.center_y = fov_h / 2.0
        self.pid_x = PID(kp, ki, kd, out_limit=camera.max_slew_px_s)
        self.pid_y = PID(kp, ki, kd, out_limit=camera.max_slew_px_s)
        self.search = SearchPattern()
        self.was_locked = False
        # world-frame dead-reckoning state, captured at the moment lock was
        # last held, so a lost-lock search can chase where the target
        # actually should be now instead of blindly spiralling around
        # wherever the camera happened to be when it lost it.
        self._last_world_x = None
        self._last_world_y = None
        self._last_world_vx = 0.0
        self._last_world_vy = 0.0
        self._unlocked_elapsed = 0.0

    def update(self, tracker_result, dt):
        if tracker_result["locked"] and tracker_result["position"] is not None:
            if not self.was_locked:
                self.pid_x.reset()
                self.pid_y.reset()
                self.search.reset()
            px, py = tracker_result["position"]
            err_x = px - self.center_x
            err_y = py - self.center_y
            frame_rel_vx, frame_rel_vy = tracker_result.get("velocity") or (0.0, 0.0)
            cam_vx, cam_vy = self.camera.velocity
            ff_vx, ff_vy = frame_rel_vx + cam_vx, frame_rel_vy + cam_vy
            limit = self.camera.max_slew_px_s
            vx = max(-limit, min(limit, self.pid_x.step(err_x, dt) + ff_vx))
            vy = max(-limit, min(limit, self.pid_y.step(err_y, dt) + ff_vy))
            target_x = self.camera.cx + vx * dt
            target_y = self.camera.cy + vy * dt
            self.camera.point_towards(target_x, target_y, dt)
            self.was_locked = True
            # world_pos = camera_pos + frame-relative offset from boresight
            self._last_world_x = self.camera.cx + err_x
            self._last_world_y = self.camera.cy + err_y
            self._last_world_vx, self._last_world_vy = ff_vx, ff_vy
            self._unlocked_elapsed = 0.0
            return math.hypot(err_x, err_y)
        else:
            self._unlocked_elapsed += dt
            off_x, off_y = self.search.offset(dt)
            if self._last_world_x is not None:
                predicted_x = self._last_world_x + self._last_world_vx * self._unlocked_elapsed
                predicted_y = self._last_world_y + self._last_world_vy * self._unlocked_elapsed
                target_x, target_y = predicted_x + off_x, predicted_y + off_y
            else:
                # never locked yet this run -- spiral around current aim
                target_x, target_y = self.camera.cx + off_x, self.camera.cy + off_y
            self.camera.point_towards(target_x, target_y, dt)
            self.was_locked = False
            return None
