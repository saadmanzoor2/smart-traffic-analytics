"""Command-line pipeline: process a video and print the data mining results.

Example:
    python scripts/process_video.py data/sample_videos/vehicles.mp4 --report
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from src import config  # noqa: E402
from src.data_mining import run_full_analysis  # noqa: E402
from src.detector import process_video  # noqa: E402
from src.report import build_pdf_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--conf", type=float, default=config.DEFAULT_CONFIDENCE)
    ap.add_argument("--stride", type=int, default=config.DEFAULT_FRAME_STRIDE)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--window", type=float, default=config.DEFAULT_WINDOW_SECONDS)
    ap.add_argument("--report", action="store_true", help="also build a PDF report")
    args = ap.parse_args()

    config.ensure_dirs()
    run_dir = config.RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.video.stem[:30]}"

    def progress(p: float, msg: str) -> None:
        print(f"\r[{p * 100:5.1f}%] {msg:<60}", end="", flush=True)

    s = process_video(args.video, run_dir, args.conf, args.stride, max_seconds=args.max_seconds,
                      progress=progress)
    print(f"\n\nUnique vehicles: {s['unique_vehicles']}  by type: {s['vehicles_by_type']}")
    print(f"Line crossings: {s['line_crossings']}  |  {s['processing_fps']} frames/s")

    a = run_full_analysis(run_dir, args.window)
    c = a["clustering"]
    print(f"\nTraffic levels ({c.method}, silhouette={c.silhouette}):\n{c.centroids}")
    if a["classification"]:
        print(f"\nClassification (cross-validated):\n{a['classification'].metrics}")
    if a["forecast"]:
        f = a["forecast"]
        print(f"\nForecasting:\n{f.metrics}\nNext window: {f.next_window_count} -> {f.next_window_level}")
    if args.report:
        print("\nReport:", build_pdf_report(a, run_dir / "traffic_report.pdf"))
    print("Outputs in:", run_dir)


if __name__ == "__main__":
    main()
