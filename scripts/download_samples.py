"""Download the sample traffic videos and YOLO weights used for the demo.

    python scripts/download_samples.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    # Highway traffic, 4K, ~21 s - Roboflow Supervision example videos
    ROOT / "data/sample_videos/vehicles.mp4":
        "https://media.roboflow.com/supervision/video-examples/vehicles.mp4",
    # Top-down parking-lot cars, 30 s - Intel IoT DevKit sample videos (CC-BY 4.0)
    ROOT / "data/sample_videos/car-detection.mp4":
        "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
    # YOLOv8 nano weights (COCO-pretrained) - Ultralytics
    ROOT / "models/yolov8n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
}


def main() -> None:
    for path, url in FILES.items():
        if path.exists():
            print(f"✓ {path.relative_to(ROOT)} already exists")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"↓ {url}")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:  # keep going with the other files
            print(f"  failed: {e}", file=sys.stderr)
            continue
        print(f"✓ saved {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
