"""Real-time performance logging: FPS, acquisition time, tracking error
statistics, lock-retention rate, and per-frame processing time. Exportable
to CSV as the 'Performance Log' deliverable."""

import csv
import time
from collections import deque


class PerformanceLogger:
    def __init__(self, error_window=300):
        self.start_time = time.perf_counter()
        self.frame_count = 0
        self.locked_frame_count = 0
        self.acquisition_time_s = None
        self._acquire_start = None
        self._was_locked = False

        self.errors = deque(maxlen=error_window)
        self.errors_urad = deque(maxlen=error_window)
        self.fps_history = deque(maxlen=error_window)
        self.proc_time_history = deque(maxlen=error_window)

        self._last_frame_t = time.perf_counter()
        self._rows = []

    def reset(self):
        self.__init__(error_window=self.errors.maxlen)

    def record(self, locked, error_px, proc_time_ms, error_urad=None):
        now = time.perf_counter()
        frame_dt = now - self._last_frame_t
        self._last_frame_t = now
        fps = 1.0 / frame_dt if frame_dt > 0 else 0.0

        self.frame_count += 1
        self.fps_history.append(fps)
        self.proc_time_history.append(proc_time_ms)

        if locked:
            self.locked_frame_count += 1
            if error_px is not None:
                self.errors.append(error_px)
            if error_urad is not None:
                self.errors_urad.append(error_urad)
            if not self._was_locked:
                if self._acquire_start is not None:
                    self.acquisition_time_s = now - self._acquire_start
                self._acquire_start = None
        else:
            if self._acquire_start is None:
                self._acquire_start = now

        self._was_locked = locked

        self._rows.append({
            "frame": self.frame_count,
            "t_s": round(now - self.start_time, 4),
            "locked": locked,
            "error_px": round(error_px, 3) if error_px is not None else "",
            "error_urad": round(error_urad, 2) if error_urad is not None else "",
            "fps": round(fps, 2),
            "proc_time_ms": round(proc_time_ms, 3),
        })

    @property
    def avg_fps(self):
        return sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0.0

    @property
    def avg_proc_time_ms(self):
        return sum(self.proc_time_history) / len(self.proc_time_history) if self.proc_time_history else 0.0

    @property
    def avg_error_px(self):
        return sum(self.errors) / len(self.errors) if self.errors else 0.0

    @property
    def max_error_px(self):
        return max(self.errors) if self.errors else 0.0

    @property
    def avg_error_urad(self):
        return sum(self.errors_urad) / len(self.errors_urad) if self.errors_urad else 0.0

    @property
    def max_error_urad(self):
        return max(self.errors_urad) if self.errors_urad else 0.0

    @property
    def lock_retention_pct(self):
        if self.frame_count == 0:
            return 0.0
        return 100.0 * self.locked_frame_count / self.frame_count

    def export_csv(self, path):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "frame", "t_s", "locked", "error_px", "error_urad", "fps", "proc_time_ms"])
            writer.writeheader()
            writer.writerows(self._rows)

    def summary(self):
        return {
            "frames": self.frame_count,
            "avg_fps": round(self.avg_fps, 2),
            "avg_proc_time_ms": round(self.avg_proc_time_ms, 3),
            "avg_error_px": round(self.avg_error_px, 3),
            "max_error_px": round(self.max_error_px, 3),
            "avg_error_urad": round(self.avg_error_urad, 1),
            "max_error_urad": round(self.max_error_urad, 1),
            "lock_retention_pct": round(self.lock_retention_pct, 2),
            "acquisition_time_s": (
                round(self.acquisition_time_s, 3) if self.acquisition_time_s else None
            ),
        }
