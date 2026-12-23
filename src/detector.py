"""Vehicle detection (YOLOv8) + tracking (ByteTrack) over a whole video.

For every processed frame this module:
  1. runs YOLO to find vehicles (car, motorcycle, bus, truck),
  2. lets ByteTrack give each vehicle a persistent ID across frames,
  3. estimates the vehicle colour,
  4. checks whether the vehicle crossed a virtual counting line,
  5. draws boxes/IDs on the frame and writes an annotated video,
  6. stores one structured row per detection (-> detections.csv).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import pandas as pd

from . import config
from .color_utils import detect_color
from .extraction import build_vehicle_table
from .video_utils import get_video_info, make_browser_playable

ProgressFn = Callable[[float, str], None]


def load_model():
    """Load a fresh YOLO model. A fresh object also means a fresh tracker state."""
    from ultralytics import YOLO  # imported lazily: heavy import
    weights = config.YOLO_WEIGHTS if config.YOLO_WEIGHTS.exists() else "yolov8n.pt"
    return YOLO(str(weights))


def _draw(frame, box, label, color, thickness=2):
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_overlay(frame, line_y, counted, crossed, frame_no, ts):
    w = frame.shape[1]
    cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 2)
    panel = [f"Frame {frame_no}  t={ts:.1f}s",
             f"Track IDs so far: {counted}",
             f"Crossed line: {crossed}"]
    cv2.rectangle(frame, (8, 8), (270, 20 + 22 * len(panel)), (0, 0, 0), -1)
    for i, text in enumerate(panel):
        cv2.putText(frame, text, (16, 30 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)


def process_video(video_path: str | Path, run_dir: str | Path,
                  confidence: float = config.DEFAULT_CONFIDENCE,
                  frame_stride: int = config.DEFAULT_FRAME_STRIDE,
                  img_size: int = config.DEFAULT_IMG_SIZE,
                  max_seconds: float | None = None,
                  progress: ProgressFn | None = None) -> dict:
    """Run the full detection + tracking + extraction pipeline on one video.

    Returns a summary dict; all artefacts are written inside ``run_dir``.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    info = get_video_info(video_path)
    frame_stride = max(1, int(frame_stride))
    last_frame = info.frame_count
    if max_seconds:
        last_frame = min(last_frame, int(max_seconds * info.fps))

    # Downscale very large videos: YOLO resizes to 640 anyway, so 4K only costs time.
    scale = min(1.0, config.MAX_PROCESS_WIDTH / info.width) if info.width else 1.0
    out_w, out_h = int(info.width * scale) // 2 * 2, int(info.height * scale) // 2 * 2

    model = load_model()
    cap = cv2.VideoCapture(str(video_path))
    raw_out = run_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(1.0, info.fps / frame_stride), (out_w, out_h))

    line_y = int(out_h * config.COUNT_LINE_POSITION)
    last_cy: dict[int, float] = {}
    crossed: dict[int, str] = {}
    seen_ids: set[int] = set()
    rows: list[dict] = []
    started = time.time()
    frame_no = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        if frame_no >= last_frame:
            break
        if frame_no % frame_stride:
            continue
        ts = frame_no / info.fps
        if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        result = model.track(frame, persist=True, tracker=config.TRACKER_CONFIG,
                             classes=list(config.VEHICLE_CLASSES), conf=confidence,
                             iou=config.DEFAULT_IOU, imgsz=img_size, verbose=False)[0]
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int)
            for box, cf, cl, tid in zip(xyxy, confs, clss, ids):
                x1, y1, x2, y2 = (float(v) for v in box)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                vtype = config.VEHICLE_CLASSES.get(int(cl), "vehicle")
                colour = detect_color(frame, (x1, y1, x2, y2))
                seen_ids.add(int(tid))

                # virtual line crossing (counted once per vehicle)
                prev = last_cy.get(tid)
                if prev is not None and tid not in crossed:
                    if prev < line_y <= cy:
                        crossed[tid] = "down"
                    elif prev > line_y >= cy:
                        crossed[tid] = "up"
                last_cy[tid] = cy

                rows.append({
                    "frame": frame_no, "timestamp_sec": round(ts, 3),
                    "vehicle_id": int(tid), "vehicle_type": vtype,
                    "confidence": round(float(cf), 4), "color": colour,
                    "x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1),
                    "center_x": round(cx, 1), "center_y": round(cy, 1),
                    "box_area": round((x2 - x1) * (y2 - y1), 1),
                })
                _draw(frame, (x1, y1, x2, y2), f"#{tid} {vtype} {cf:.2f}",
                      config.CLASS_COLORS_BGR.get(vtype, (255, 255, 255)))

        _draw_overlay(frame, line_y, len(seen_ids), len(crossed), frame_no, ts)
        writer.write(frame)
        if progress and last_frame:
            progress(min(1.0, (frame_no + 1) / last_frame),
                     f"Frame {frame_no + 1}/{last_frame} | track IDs so far: {len(seen_ids)}")

    cap.release()
    writer.release()
    elapsed = time.time() - started

    columns = ["frame", "timestamp_sec", "vehicle_id", "vehicle_type", "confidence", "color",
               "x1", "y1", "x2", "y2", "center_x", "center_y", "box_area"]
    detections = pd.DataFrame(rows, columns=columns)
    detections["crossed_line"] = detections["vehicle_id"].map(crossed).fillna("no")
    detections.to_csv(run_dir / "detections.csv", index=False)

    min_frames = max(config.MIN_TRACK_FRAMES,
                     round(config.MIN_TRACK_SECONDS * info.fps / frame_stride))
    vehicles = build_vehicle_table(detections, out_w, out_h, min_frames)
    vehicles.to_csv(run_dir / "vehicles.csv", index=False)

    if progress:
        progress(1.0, "Encoding video for browser playback...")
    final_video = make_browser_playable(raw_out, run_dir / "annotated.mp4")
    if final_video != raw_out and raw_out.exists():
        raw_out.unlink()

    processed_frames = len(range(0, last_frame, frame_stride))
    summary = {
        "video": info.to_dict(),
        "video_name": Path(video_path).name,
        "processed_resolution": [out_w, out_h],
        "settings": {"confidence": confidence, "frame_stride": frame_stride,
                     "img_size": img_size, "max_seconds": max_seconds,
                     "count_line_position": config.COUNT_LINE_POSITION,
                     "min_track_frames": min_frames},
        "processed_frames": processed_frames,
        "processing_seconds": round(elapsed, 1),
        "processing_fps": round(processed_frames / elapsed, 2) if elapsed else 0,
        "total_detections": int(len(detections)),
        "raw_track_ids": len(seen_ids),
        "unique_vehicles": int(len(vehicles)),
        "line_crossings": int((vehicles["crossed_line"] != "no").sum()),
        "vehicles_by_type": vehicles["vehicle_type"].value_counts().to_dict() if len(vehicles) else {},
        "annotated_video": final_video.name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
