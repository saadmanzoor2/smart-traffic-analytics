"""Unit tests for the parts of the pipeline that do not need the YOLO model.

Run:  python -m pytest -q
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.color_utils import detect_color  # noqa: E402
from src.data_mining import (build_time_windows, cluster_traffic, find_peaks,  # noqa: E402
                             forecast_next_window, make_lag_features, train_classifier)
from src.extraction import build_vehicle_table, direction_from_motion  # noqa: E402
from src.video_utils import InvalidVideoError, get_video_info, validate_extension  # noqa: E402


# ------------------------------------------------------------------ fixtures
def synthetic_detections(seconds=40, fps=10, seed=0) -> pd.DataFrame:
    """Vehicles drive top->bottom; traffic is light, then heavy, then medium."""
    rng = np.random.default_rng(seed)
    rows, vid = [], 0
    rate = lambda t: 0.1 if t < 13 else (0.6 if t < 26 else 0.3)  # noqa: E731  arrivals/frame
    for f in range(seconds * fps):
        t = f / fps
        if rng.random() < rate(t):
            vid += 1
            vtype = rng.choice(["car", "car", "car", "truck", "bus", "motorcycle"])
            speed = 200 if t < 13 else (60 if t < 26 else 120)
            for k in range(fps * 2):
                frame = f + k
                y = 50 + speed * k / fps
                if y > 700 or frame >= seconds * fps:
                    break
                rows.append({"frame": frame, "timestamp_sec": frame / fps, "vehicle_id": vid,
                             "vehicle_type": vtype, "confidence": 0.8, "color": "white",
                             "x1": 300, "y1": y - 30, "x2": 380, "y2": y + 30,
                             "center_x": 340.0, "center_y": y, "box_area": 4800.0,
                             "crossed_line": "down"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ video utils
def test_validate_extension():
    validate_extension("traffic.MP4")
    with pytest.raises(InvalidVideoError):
        validate_extension("notes.txt")


def test_invalid_video_file(tmp_path):
    bad = tmp_path / "fake.mp4"
    bad.write_text("this is not a video")
    with pytest.raises(InvalidVideoError):
        get_video_info(bad)


def test_valid_video_info(tmp_path):
    path = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(20):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    info = get_video_info(path)
    assert info.width == 64 and info.height == 48 and info.fps == pytest.approx(10)


# ------------------------------------------------------------------ colour & extraction
@pytest.mark.parametrize("bgr,expected", [((0, 0, 220), "red"), ((220, 0, 0), "blue"),
                                          ((245, 245, 245), "white"), ((10, 10, 10), "black")])
def test_detect_color(bgr, expected):
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = bgr
    assert detect_color(img, (10, 10, 90, 90)) == expected


def test_direction():
    assert direction_from_motion(0, 300, 1000) == "down"
    assert direction_from_motion(-300, 10, 1000) == "left"
    assert direction_from_motion(5, 5, 1000) == "stationary"


def test_vehicle_table_filters_short_tracks():
    det = synthetic_detections(seconds=10)
    short = det[det.vehicle_id == det.vehicle_id.min()].head(2).assign(vehicle_id=9999)
    veh = build_vehicle_table(pd.concat([det, short]), 1280, 720, min_frames=3)
    assert 9999 not in set(veh.vehicle_id)
    assert set(veh.direction) <= {"down", "stationary"}


# ------------------------------------------------------------------ data mining
def test_windows_and_mining():
    det = synthetic_detections()
    win = build_time_windows(det, 40, 1280, 720, window_sec=1.0)
    assert len(win) == 40
    assert win["vehicle_count"].sum() > 0
    # heavy phase (13-26 s) must have more vehicles than the light phase (0-13 s)
    assert win.loc[15:25, "vehicle_count"].mean() > win.loc[0:12, "vehicle_count"].mean()

    clus = cluster_traffic(win)
    assert set(clus.labels) <= {"Low", "Medium", "High"}
    heavy_level = clus.labels.loc[15:25].mode().iat[0]
    assert heavy_level == "High"

    peaks = find_peaks(win)
    assert peaks["threshold"] > peaks["mean"]

    cls = train_classifier(win, clus.labels)
    assert cls is not None
    assert cls.metrics.loc["Random Forest", "accuracy"] >= cls.metrics.loc["Baseline (majority class)", "accuracy"]

    fc = forecast_next_window(win, clus.centroids)
    assert fc is not None and fc.next_window_level in {"Low", "Medium", "High"}
    assert {"MAE", "RMSE", "R2"} <= set(fc.metrics.columns)


def test_lag_features_have_no_leakage():
    win = pd.DataFrame({"vehicle_count": range(10), "start_sec": range(10)})
    lagged = make_lag_features(win)
    assert (lagged["lag_1"] == lagged["vehicle_count"] - 1).all()
    assert (lagged["rolling_mean_3"] == lagged["vehicle_count"] - 2).all()


def test_empty_detections():
    win = build_time_windows(pd.DataFrame(columns=["timestamp_sec"]), 5, 100, 100)
    assert len(win) == 5 and win["vehicle_count"].sum() == 0
