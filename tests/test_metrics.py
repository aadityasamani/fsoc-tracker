import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.metrics import PerformanceLogger


def test_lock_retention_pct_arithmetic():
    m = PerformanceLogger()
    for _ in range(7):
        m.record(True, 5.0, 1.0, error_urad=400.0)
    for _ in range(3):
        m.record(False, None, 1.0)
    assert m.frame_count == 10
    assert abs(m.lock_retention_pct - 70.0) < 1e-9


def test_avg_and_max_error():
    m = PerformanceLogger()
    for e in (2.0, 4.0, 6.0):
        m.record(True, e, 1.0, error_urad=e * 80)
    assert abs(m.avg_error_px - 4.0) < 1e-9
    assert m.max_error_px == 6.0
    assert m.max_error_urad == 480.0


def test_acquisition_time_recorded_after_unlock_then_lock():
    m = PerformanceLogger()
    m.record(False, None, 1.0)
    m.record(False, None, 1.0)
    m.record(True, 1.0, 1.0, error_urad=80.0)
    assert m.acquisition_time_s is not None
    assert m.acquisition_time_s >= 0


def test_csv_export_has_correct_headers_and_row_count():
    m = PerformanceLogger()
    for _ in range(5):
        m.record(True, 1.0, 1.0, error_urad=80.0)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "log.csv")
        m.export_csv(path)
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert reader.fieldnames == ["frame", "t_s", "locked", "error_px", "error_urad", "fps", "proc_time_ms"]
        assert len(rows) == 5


def test_summary_keys_present():
    m = PerformanceLogger()
    m.record(True, 1.0, 1.0, error_urad=80.0)
    s = m.summary()
    for key in ("frames", "avg_fps", "avg_proc_time_ms", "avg_error_px", "max_error_px",
                "avg_error_urad", "max_error_urad", "lock_retention_pct", "acquisition_time_s"):
        assert key in s
