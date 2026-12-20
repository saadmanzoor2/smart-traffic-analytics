"""Video helpers: validation, metadata, frame extraction and browser-friendly encoding."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config


class InvalidVideoError(ValueError):
    """Raised when a file is not a readable video."""


@dataclass
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float

    def to_dict(self) -> dict:
        return asdict(self)


def validate_extension(filename: str) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise InvalidVideoError(f"Unsupported file type '{ext}'. Allowed: {allowed}")


def get_video_info(path: str | Path) -> VideoInfo:
    """Open a video with OpenCV and read its basic properties.

    Raises InvalidVideoError if OpenCV cannot decode at least one frame.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise InvalidVideoError(f"OpenCV could not open '{path}'.")
    try:
        ok, _ = cap.read()
        if not ok:
            raise InvalidVideoError(f"'{path}' contains no readable frames.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0 or fps > 240:          # some files report garbage FPS
            fps = 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return VideoInfo(str(path), float(fps), frames, width, height,
                     round(frames / fps, 2) if fps else 0.0)


def extract_frames(path: str | Path, every_n_seconds: float = 1.0,
                   max_frames: int = 12) -> list[tuple[int, float, np.ndarray]]:
    """Return evenly spaced frames as (frame_number, timestamp_sec, RGB image)."""
    info = get_video_info(path)
    step = max(1, int(round(info.fps * every_n_seconds)))
    cap = cv2.VideoCapture(str(path))
    frames = []
    idx = 0
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        frames.append((idx, round(idx / info.fps, 2), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        idx += step
    cap.release()
    return frames


def _ffmpeg_binary() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def make_browser_playable(src: Path, dst: Path) -> Path:
    """Re-encode an OpenCV (mp4v) video to H.264 so browsers can play it.

    Falls back to the original file if ffmpeg is not available.
    """
    exe = _ffmpeg_binary()
    if exe is None:
        return src
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, timeout=600)
        return dst
    except (subprocess.SubprocessError, OSError):
        return src
