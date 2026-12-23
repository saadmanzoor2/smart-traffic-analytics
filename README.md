# 🚦 AI-Based Smart Traffic Video Analytics & Data Mining System

A web application that turns raw traffic video into a **structured dataset** and then **mines** it for
traffic patterns, density levels and short-term forecasts.

*BS Data Science, 5th semester, Data Mining course project. Riphah International University, Lahore.*

![Detection example](docs/images/detection_example.jpg)

## What it does

| Stage | Technique | Output |
|---|---|---|
| Video input | OpenCV: read FPS, resolution, frames; downscale 4K to 1280 px | frames |
| Detection | **YOLOv8n** (COCO-pretrained): car, motorcycle, bus, truck | boxes + class + confidence |
| Tracking | **ByteTrack**: unique ID per vehicle across frames | each vehicle counted once; tracks shorter than 0.5 s are dropped as flicker |
| Extraction | HSV colour heuristic, motion direction, pixel speed, virtual counting line | `detections.csv`, `vehicles.csv` |
| Feature engineering | aggregation into time windows (count, flow, occupancy, speed, heavy-vehicle ratio) | `windows.csv` |
| Descriptive mining | distributions, cross-tabs, correlation, peak detection (mean + 1σ) | charts, peak periods |
| Clustering | **K-Means** (k = 3, elbow + silhouette) → Low / Medium / High | traffic level per window |
| Classification | **Decision Tree** and **Random Forest** vs. majority baseline, stratified k-fold CV | accuracy, macro-F1, confusion matrix, tree rules |
| Forecasting | lag features → **Linear Regression** and **Random Forest Regressor** vs. naive baseline, time-ordered split | MAE, RMSE, R², next-window forecast |
| Reporting | Streamlit dashboard, CSV downloads, PDF report | `traffic_report.pdf` |

## Architecture

```
            ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐
 video ───► │ OpenCV       │──►│ YOLOv8n      │──►│ ByteTrack    │──►│ colour, direction│
            │ frames, FPS  │   │ detection    │   │ unique IDs   │   │ line crossing    │
            └──────────────┘   └──────────────┘   └──────────────┘   └────────┬─────────┘
                                                                              ▼
 ┌────────────────────┐   ┌──────────────────────┐   ┌──────────────────────────────────┐
 │ Streamlit dashboard│◄──│ Data Mining & ML     │◄──│ structured data                  │
 │ charts, CSV, PDF   │   │ EDA · peaks · K-Means│   │ detections.csv → vehicles.csv    │
 └────────────────────┘   │ DT/RF · forecasting  │   │ → windows.csv (time windows)     │
                          └──────────────────────┘   └──────────────────────────────────┘
```

## Project structure

```
smart-traffic-analytics/
├── app.py                    # Streamlit web app (5 pages)
├── src/
│   ├── config.py             # all settings and thresholds in one place
│   ├── video_utils.py        # validation, metadata, frame extraction, H.264 re-encoding
│   ├── detector.py           # YOLO + ByteTrack loop, drawing, line counting
│   ├── color_utils.py        # HSV-based vehicle colour
│   ├── extraction.py         # per-vehicle table: direction, speed, duration
│   ├── data_mining.py        # windows, EDA, peaks, K-Means, classifiers, forecasting
│   └── report.py             # PDF report
├── scripts/
│   ├── process_video.py      # run the full pipeline from the command line
│   └── download_samples.py   # download sample videos + YOLO weights
├── tests/test_pipeline.py    # unit tests (no model needed)
├── data/sample_videos/       # demo videos (downloaded, not in git)
├── models/                   # yolov8n.pt (downloaded, not in git)
└── outputs/runs/<run>/       # results of each processed video
```

## Setup

```bash
git clone https://github.com/saadmanzoor2/smart-traffic-analytics.git
cd smart-traffic-analytics
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/download_samples.py
```

## Run

```bash
streamlit run app.py                 # web app at http://localhost:8501
python scripts/process_video.py data/sample_videos/vehicles.mp4 --report   # command line
python -m pytest -q                  # tests
```

## Results on the sample highway video

`vehicles.mp4`: 21.5 s, 25 FPS, 4K (processed at 1280×720), laptop CPU, no GPU.

| Metric | Value |
|---|---|
| Processing speed | ~6 frames/s on a 4-core CPU |
| Unique vehicles | 12 (9 car, 3 truck), from 25 raw track IDs |
| Counting-line crossings | 9 |
| K-Means silhouette | 0.451 (22 one-second windows) |

Traffic-level classification (stratified 2-fold CV, because the smallest class has only 2 windows):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (majority class) | 0.636 | 0.259 |
| Decision Tree (depth 3) | 0.591 | **0.431** |
| Random Forest | **0.682** | 0.411 |

With 22 windows these scores are only indicative: the Random Forest gets just one more window right than the
baseline. The gain in macro-F1 shows that the models do find the smaller classes sometimes.

Next-window forecasting: on this short clip **no ML model beat the naive "same as last window" baseline**
(MAE 0.40 vehicles). The app reports this honestly and uses the baseline. Forecasting needs hours of footage
from the same camera; use *"Use all processed runs as historical data"* to accumulate it.

![Report page](docs/images/report_page-3.png)

## Detection vs. prediction

- **Detection (YOLO)** is *measurement*: it looks at pixels that exist and says "there is a car here,
  confidence 0.87". Every count in the dashboard comes from real detections; nothing is hard-coded.
- **Machine-learning prediction** is *inference from history*: it estimates something not yet observed
  (the next window) from past patterns. Its quality depends on how much history exists, so it is always
  compared against a baseline.

## Limitations

- YOLOv8n is pretrained on COCO, not fine-tuned on local traffic. Small, distant or occluded vehicles,
  rickshaws and top-down camera angles are detected less reliably.
- A vehicle visible for less than half a second is not counted. A vehicle that is lost for long and found again
  can still get a second ID. The count was not checked against a manual count.
- Colour is an HSV heuristic; lighting, shadows and glass affect it.
- Speed is in pixels per second (no camera calibration), so it is only comparable within one camera view.
- Traffic levels are discovered **relative to the analysed footage**, not to a city-wide standard.
- The classifier learns K-Means labels: high accuracy means the states are consistent, not that the future is known.

## Future work

- Fine-tune YOLO on a local dataset (rickshaws, Pakistani road conditions).
- Camera calibration for real speed in km/h; per-lane counting.
- Long-term data collection for hourly/daily forecasting (e.g. ARIMA or gradient boosting with time features).
- Live RTSP camera streams.

## Data sources and credits

- `vehicles.mp4`: [Roboflow Supervision](https://github.com/roboflow/supervision) example videos.
- `car-detection.mp4`: [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos) (CC-BY 4.0).
- YOLOv8 and ByteTrack integration: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- ByteTrack: Zhang et al., *"ByteTrack: Multi-Object Tracking by Associating Every Detection Box"*, ECCV 2022.
