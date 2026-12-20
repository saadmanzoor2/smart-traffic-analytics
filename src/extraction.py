"""Turn frame-level detections into one structured row per vehicle.

detections.csv  -> one row per (vehicle, frame)   : raw, detailed
vehicles.csv    -> one row per unique vehicle      : summarised, analysis-ready
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _mode(series: pd.Series, ignore: tuple = ()) -> str:
    s = series[~series.isin(ignore)]
    if s.empty:
        s = series
    return s.mode().iat[0] if not s.mode().empty else "unknown"


def direction_from_motion(dx: float, dy: float, diag: float) -> str:
    """Dominant movement direction in image coordinates.

    Small movement (< 5% of the frame diagonal) is treated as stationary.
    'down' means moving towards the bottom of the frame (usually towards the camera).
    """
    if np.hypot(dx, dy) < 0.05 * diag:
        return "stationary"
    if abs(dy) >= abs(dx):
        return "down" if dy > 0 else "up"
    return "right" if dx > 0 else "left"


def build_vehicle_table(detections: pd.DataFrame, width: int, height: int,
                        min_frames: int = config.MIN_TRACK_FRAMES) -> pd.DataFrame:
    cols = ["vehicle_id", "vehicle_type", "color", "first_seen_sec", "last_seen_sec",
            "duration_sec", "frames_detected", "avg_confidence", "max_confidence",
            "start_x", "start_y", "end_x", "end_y", "direction",
            "avg_speed_px_per_sec", "avg_box_area", "crossed_line"]
    if detections.empty:
        return pd.DataFrame(columns=cols)

    diag = float(np.hypot(width, height))
    records = []
    for vid, g in detections.sort_values("frame").groupby("vehicle_id"):
        if len(g) < min_frames:          # drop flickering false tracks
            continue
        first, last = g.iloc[0], g.iloc[-1]
        dx = last.center_x - first.center_x
        dy = last.center_y - first.center_y
        steps = np.hypot(g.center_x.diff(), g.center_y.diff()).sum()
        duration = float(last.timestamp_sec - first.timestamp_sec)
        records.append({
            "vehicle_id": int(vid),
            "vehicle_type": _mode(g.vehicle_type),
            "color": _mode(g.color, ignore=("unknown",)),
            "first_seen_sec": round(float(first.timestamp_sec), 2),
            "last_seen_sec": round(float(last.timestamp_sec), 2),
            "duration_sec": round(duration, 2),
            "frames_detected": int(len(g)),
            "avg_confidence": round(float(g.confidence.mean()), 3),
            "max_confidence": round(float(g.confidence.max()), 3),
            "start_x": first.center_x, "start_y": first.center_y,
            "end_x": last.center_x, "end_y": last.center_y,
            "direction": direction_from_motion(dx, dy, diag),
            "avg_speed_px_per_sec": round(float(steps / duration), 1) if duration > 0 else 0.0,
            "avg_box_area": round(float(g.box_area.mean()), 1),
            "crossed_line": g["crossed_line"].iat[0] if "crossed_line" in g else "no",
        })
    return pd.DataFrame(records, columns=cols)
