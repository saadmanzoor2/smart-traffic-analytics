"""Approximate vehicle colour detection using the HSV colour space.

Method: take the central part of the bounding box (to avoid road/background),
convert pixels to HSV, assign each pixel to a named colour using hue /
saturation / value rules, and return the most frequent colour.

This is a heuristic, not a trained model: lighting, shadows, glass and
low resolution all affect it. It is reported as "approximate" in the app.
"""
from __future__ import annotations

import cv2
import numpy as np

COLOR_NAMES = ["black", "white", "gray", "red", "orange", "yellow",
               "green", "blue", "unknown"]


def _classify_pixels(hsv: np.ndarray) -> np.ndarray:
    """Vectorised rule-based colour label for every pixel (returns index into COLOR_NAMES)."""
    h = hsv[..., 0].astype(np.int16)   # OpenCV hue range: 0-179
    s = hsv[..., 1].astype(np.int16)   # saturation 0-255
    v = hsv[..., 2].astype(np.int16)   # brightness 0-255

    labels = np.full(h.shape, COLOR_NAMES.index("unknown"), dtype=np.int8)
    low_sat = s < 50

    # achromatic colours first (low saturation or very dark)
    labels[v < 50] = COLOR_NAMES.index("black")
    labels[low_sat & (v >= 50) & (v < 170)] = COLOR_NAMES.index("gray")
    labels[low_sat & (v >= 170)] = COLOR_NAMES.index("white")

    chroma = (~low_sat) & (v >= 50)
    labels[chroma & ((h < 8) | (h >= 165))] = COLOR_NAMES.index("red")
    labels[chroma & (h >= 8) & (h < 22)] = COLOR_NAMES.index("orange")
    labels[chroma & (h >= 22) & (h < 35)] = COLOR_NAMES.index("yellow")
    labels[chroma & (h >= 35) & (h < 85)] = COLOR_NAMES.index("green")
    labels[chroma & (h >= 85) & (h < 135)] = COLOR_NAMES.index("blue")
    return labels


def detect_color(frame_bgr: np.ndarray, box: tuple[float, float, float, float]) -> str:
    """Return the dominant colour name inside the central region of a box."""
    x1, y1, x2, y2 = (int(round(c)) for c in box)
    h, w = frame_bgr.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return "unknown"

    # central 50% of the box (body of the vehicle, less background)
    cx1, cx2 = x1 + bw // 4, x2 - bw // 4
    cy1, cy2 = y1 + bh // 4, y2 - bh // 4
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return "unknown"
    crop = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    counts = np.bincount(_classify_pixels(hsv).ravel(), minlength=len(COLOR_NAMES))
    counts[COLOR_NAMES.index("unknown")] = 0
    if counts.sum() == 0:
        return "unknown"
    return COLOR_NAMES[int(counts.argmax())]
