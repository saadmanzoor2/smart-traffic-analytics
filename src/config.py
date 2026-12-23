"""Central configuration for the Smart Traffic Analytics project.

Every tunable number lives here so the rest of the code never hard-codes it.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAMPLE_VIDEO_DIR = DATA_DIR / "sample_videos"
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"
RUNS_DIR = OUTPUT_DIR / "runs"          # one sub-folder per processed video
UPLOAD_DIR = OUTPUT_DIR / "uploads"

# ---------------------------------------------------------------- model
# YOLOv8 nano: smallest/fastest YOLO model, runs on a normal laptop CPU.
# If the file is missing, Ultralytics downloads it automatically.
YOLO_WEIGHTS = MODELS_DIR / "yolov8n.pt"
TRACKER_CONFIG = "bytetrack.yaml"        # ByteTrack config shipped with Ultralytics

# COCO class ids that are vehicles -> readable names.
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ---------------------------------------------------------------- processing defaults
DEFAULT_CONFIDENCE = 0.35   # ignore detections below this confidence
DEFAULT_IOU = 0.5           # Non-Maximum Suppression IoU threshold
DEFAULT_IMG_SIZE = 640      # YOLO input size
DEFAULT_FRAME_STRIDE = 1    # process every Nth frame (2 = twice as fast)
MAX_PROCESS_WIDTH = 1280   # larger videos (e.g. 4K) are downscaled for speed
# A track counts as a vehicle only if it was detected for at least this long.
# Shorter tracks are mostly flicker: distant vehicles that YOLO finds, loses and finds again.
MIN_TRACK_SECONDS = 0.5
MIN_TRACK_FRAMES = 3       # lower limit, for low-FPS videos or a large frame stride
COUNT_LINE_POSITION = 0.55  # virtual counting line, as a fraction of frame height

# ---------------------------------------------------------------- upload validation
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_MB = 500

# ---------------------------------------------------------------- data mining
DEFAULT_WINDOW_SECONDS = 1.0   # length of one time window used for aggregation
TRAFFIC_LEVELS = ["Low", "Medium", "High"]
RANDOM_STATE = 42

# Box colours (BGR) for drawing each class on the video.
CLASS_COLORS_BGR = {
    "car": (0, 200, 255),
    "motorcycle": (255, 120, 0),
    "bus": (0, 220, 0),
    "truck": (200, 0, 200),
}


def ensure_dirs() -> None:
    """Create output folders if they do not exist yet."""
    for d in (OUTPUT_DIR, RUNS_DIR, UPLOAD_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
