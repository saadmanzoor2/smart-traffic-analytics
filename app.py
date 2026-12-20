"""Streamlit web app: AI-Based Smart Traffic Video Analytics & Data Mining System.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, ui
from src.data_mining import forecast_next_window, load_history, run_full_analysis
from src.report import build_pdf_report
from src.ui import LEVEL_COLORS
from src.video_utils import InvalidVideoError, extract_frames, get_video_info, validate_extension

config.ensure_dirs()
st.set_page_config(page_title="Smart Traffic Analytics", page_icon="🚦", layout="wide")
ui.apply_theme()

COLOR_SWATCH = {"white": "#E4E6E1", "black": "#23272E", "gray": "#8E959E", "red": "#E0412F",
                "blue": "#1D4E9E", "green": "#1FA35B", "yellow": "#FFC72C", "orange": "#F28C28",
                "unknown": "#C4C8C0"}


# ---------------------------------------------------------------- helpers
def list_runs() -> list[Path]:
    runs = [p for p in config.RUNS_DIR.glob("*") if (p / "summary.json").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


@st.cache_data(show_spinner="Running data mining analysis...")
def cached_analysis(run_dir: str, window_sec: float, mtime: float) -> dict:
    return run_full_analysis(Path(run_dir), window_sec)


@st.cache_data(show_spinner="Extracting frames...")
def cached_frames(path: str, every: float):
    # thumbnails are enough for display; keeps 4K frames from bloating the page
    import cv2
    out = []
    for fn, ts, img in extract_frames(path, every, max_frames=8):
        scale = 480 / img.shape[1]
        out.append((fn, ts, cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img))
    return out


def current_analysis() -> dict | None:
    run = st.session_state.get("run_dir")
    if not run or not (Path(run) / "summary.json").exists():
        return None
    window = st.session_state.get("window_sec", config.DEFAULT_WINDOW_SECONDS)
    return cached_analysis(run, window, (Path(run) / "summary.json").stat().st_mtime)


def need_run() -> dict | None:
    a = current_analysis()
    if a is None:
        st.info("No video has been analysed yet. Open **Process a video** in the sidebar, "
                "or pick an earlier run there.")
    return a


def level_shares(windows: pd.DataFrame) -> dict[str, float]:
    return windows["traffic_level"].value_counts(normalize=True).to_dict()


# ---------------------------------------------------------------- sidebar
ui.sidebar_brand()
PAGES = ["Home", "Process a video", "Dashboard", "Data mining & ML", "Reports & downloads"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.write("")

runs = list_runs()
if runs:
    names = [r.name for r in runs]
    cur = Path(st.session_state["run_dir"]).name if st.session_state.get("run_dir") else names[0]
    choice = st.sidebar.selectbox("Analysis run", names, index=names.index(cur) if cur in names else 0)
    st.session_state["run_dir"] = str(config.RUNS_DIR / choice)
st.session_state["window_sec"] = st.sidebar.select_slider(
    "Time window for mining (seconds)", options=[0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
    value=st.session_state.get("window_sec", config.DEFAULT_WINDOW_SECONDS),
    help="Detections are grouped into windows of this length before mining.")
st.sidebar.caption("YOLOv8n detection, ByteTrack tracking, scikit-learn models")


# ================================================================ HOME
if page == "Home":
    ui.page_header("Smart Traffic Video Analytics",
                   "Turn road footage into a dataset of every vehicle, then mine it for "
                   "traffic patterns, congestion levels and short-term forecasts.", hero=True)

    a = current_analysis()
    st.subheader("How a video travels through the system")
    st.write("Each stage hands structured output to the next, so every chart you see "
             "traces back to real detections in the footage.")
    ui.pipeline_road()

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        if a:
            s, win = a["summary"], a["windows"]
            st.subheader("Latest analysis")
            st.caption(f"{s['video_name']}, processed {s['created']}")
            ui.traffic_signal(level_shares(win))
        else:
            st.subheader("No footage analysed yet")
            ui.traffic_signal(None)
            st.write("Process a sample highway video to light up this signal with real data.")
    with right:
        if a:
            st.subheader("At a glance")
            ui.plates([(s["unique_vehicles"], "vehicles tracked"),
                       (s["line_crossings"], "crossed the count line"),
                       (f"{s['video']['duration_sec']}s", "of footage"),
                       (int(win["vehicle_count"].max()), "most vehicles in one window")], quiet_from=2)

    st.subheader("Processed runs")
    if runs:
        rows = []
        for r in runs:
            s = json.loads((r / "summary.json").read_text())
            rows.append({"Run": r.name, "Video": s["video_name"],
                         "Length (s)": s["video"]["duration_sec"],
                         "Vehicles": s["unique_vehicles"], "Processed": s["created"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.write("Runs you process will be listed here.")


# ================================================================ PROCESS A VIDEO
elif page == "Process a video":
    ui.page_header("Process a video", "Upload traffic footage or use a sample, "
                   "then run detection, tracking and data extraction.")
    samples = sorted(p for p in config.SAMPLE_VIDEO_DIR.glob("*") if p.suffix.lower() in config.ALLOWED_EXTENSIONS)
    src_mode = st.radio("Video source", ["Upload a video", "Use a sample video"], horizontal=True,
                        index=1 if samples else 0)
    video_path: Path | None = None

    if src_mode == "Upload a video":
        up = st.file_uploader("Traffic video (mp4, avi, mov or mkv)",
                              type=[e[1:] for e in config.ALLOWED_EXTENSIONS])
        if up is not None:
            try:
                validate_extension(up.name)
                if up.size > config.MAX_UPLOAD_MB * 1024 * 1024:
                    raise InvalidVideoError(f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
                safe = re.sub(r"[^A-Za-z0-9._-]", "_", up.name)
                video_path = config.UPLOAD_DIR / safe
                video_path.write_bytes(up.getbuffer())
                get_video_info(video_path)            # validates it is a real, readable video
            except InvalidVideoError as e:
                st.error(f"This file can't be used: {e} Upload a different video.")
                video_path = None
    else:
        if samples:
            names = [p.name for p in samples]
            default = names.index("vehicles.mp4") if "vehicles.mp4" in names else 0
            pick = st.selectbox("Sample video", names, index=default)
            video_path = config.SAMPLE_VIDEO_DIR / pick
        else:
            st.warning("No sample videos found. Run `python scripts/download_samples.py`, then reload.")

    if video_path:
        info = get_video_info(video_path)
        ui.plates([(f"{info.duration_sec:.1f}s", "length"), (f"{info.fps:.0f}", "frames per second"),
                   (f"{info.frame_count:,}", "frames in total"),
                   (f"{info.width}×{info.height}", "resolution")], quiet_from=2)

        if st.toggle("Show frames extracted by OpenCV"):
            every = st.slider("One frame every N seconds", 0.5, 10.0,
                              float(max(1.0, round(info.duration_sec / 8, 1))))
            frames = cached_frames(str(video_path), every)
            cols = st.columns(4)
            for i, (fn, ts, img) in enumerate(frames):
                cols[i % 4].image(img, caption=f"Frame {fn} at {ts}s", use_container_width=True)

        st.subheader("Settings")
        s1, s2, s3 = st.columns(3)
        conf = s1.slider("Minimum detection confidence", 0.10, 0.90, config.DEFAULT_CONFIDENCE, 0.05,
                         help="YOLO detections below this confidence are ignored.")
        stride = s2.selectbox("Process every Nth frame", [1, 2, 3, 4], index=0,
                              help="2 runs twice as fast with slightly weaker tracking.")
        limit = s3.number_input("Seconds to process (0 for the whole video)", 0, 3600, 0)
        n = info.frame_count if not limit else min(info.frame_count, limit * info.fps)
        st.caption(f"Expected time on a laptop CPU: about {max(1, int(n / stride / 6))} seconds.")

        if st.button("Process video", type="primary"):
            run_name = f"{time.strftime('%Y%m%d-%H%M%S')}_{video_path.stem[:30]}"
            run_dir = config.RUNS_DIR / run_name
            bar = st.progress(0.0, text="Loading the YOLO model...")
            from src.detector import process_video
            try:
                summary = process_video(video_path, run_dir, confidence=conf, frame_stride=stride,
                                        max_seconds=limit or None,
                                        progress=lambda p, msg: bar.progress(p, text=msg))
            except Exception as e:  # show the error instead of crashing the app
                st.error(f"Processing stopped: {e}")
                st.stop()
            st.session_state["run_dir"] = str(run_dir)
            bar.progress(1.0, text="Video processed")
            ui.plates([(summary["unique_vehicles"], "vehicles tracked"),
                       (summary["line_crossings"], "crossed the count line"),
                       (f"{summary['processing_seconds']}s", "processing time")], quiet_from=2)
            st.video(str(run_dir / summary["annotated_video"]))
            st.success("Video processed. Open **Dashboard** or **Data mining & ML** to explore the results.")


# ================================================================ DASHBOARD
elif page == "Dashboard":
    a = need_run()
    if a:
        s, veh, det, win = a["summary"], a["vehicles"], a["detections"], a["windows"]
        ui.page_header("Dashboard", f"{s['video_name']}, processed {s['created']} "
                       f"at confidence {s['settings']['confidence']}")
        ui.plates([(s["unique_vehicles"], "vehicles tracked"),
                   (s["line_crossings"], "crossed the count line"),
                   (int(win["vehicle_count"].max()), "most vehicles in one window"),
                   (f"{veh['avg_confidence'].mean():.2f}" if len(veh) else "–", "average confidence"),
                   (f"{s['total_detections']:,}", "detection rows"),
                   (f"{s['processing_fps']}", "frames processed per second")], quiet_from=3)

        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader("Processed video")
            vid = Path(st.session_state["run_dir"]) / s["annotated_video"]
            if vid.exists():
                st.video(str(vid))
        with right:
            st.subheader("Congestion")
            ui.traffic_signal(level_shares(win))

        st.subheader("Traffic over time")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=win["start_sec"], y=win["vehicle_count"], mode="lines",
                                 line=dict(color="#9AA1AA", width=2), name="vehicles", showlegend=False))
        for lvl, col in LEVEL_COLORS.items():
            sub = win[win["traffic_level"] == lvl]
            fig.add_trace(go.Scatter(x=sub["start_sec"], y=sub["vehicle_count"], mode="markers",
                                     marker=dict(color=col, size=13, line=dict(color="white", width=2)),
                                     name=lvl))
        fig.add_hline(y=a["peaks"]["threshold"], line_dash="dot", line_color="#5B6472",
                      annotation_text="peak threshold")
        fig.update_layout(xaxis_title="time (s)", yaxis_title="vehicles in window", height=340,
                          legend=dict(orientation="h", y=1.12))
        ui.chart(fig)

        if len(veh):
            c1, c2 = st.columns(2)
            tc = veh["vehicle_type"].value_counts().reset_index()
            c1.plotly_chart(px.pie(tc, names="vehicle_type", values="count", hole=0.55,
                                   title="Vehicle types")
                            .update_traces(textinfo="label+value", textposition="outside")
                            .update_layout(showlegend=False, height=340, margin=dict(l=50, r=50, t=60, b=30)),
                            use_container_width=True, theme=None)
            cc = veh["color"].value_counts().reset_index()
            c2.plotly_chart(px.bar(cc, x="color", y="count", title="Colours (approximate)", color="color",
                                   color_discrete_map=COLOR_SWATCH)
                            .update_traces(marker_line_color="#23272E", marker_line_width=1)
                            .update_layout(showlegend=False, height=340), use_container_width=True, theme=None)

        c1, c2 = st.columns(2)
        if len(veh):
            dc = veh["direction"].value_counts().reset_index()
            c1.plotly_chart(px.bar(dc, x="direction", y="count", title="Movement direction")
                            .update_layout(height=320), use_container_width=True, theme=None)
        c2.plotly_chart(px.area(win, x="start_sec", y="occupancy_pct",
                                title="Share of the frame covered by vehicles (%)")
                        .update_traces(line_color="#0B6B47", fillcolor="rgba(11,107,71,0.25)")
                        .update_layout(height=320, xaxis_title="time (s)", yaxis_title="occupancy %"),
                        use_container_width=True, theme=None)

        st.subheader("Where vehicles drive")
        st.caption("Heat-map of vehicle centres; the bright bands are the lanes.")
        if len(det):
            hm = px.density_heatmap(det, x="center_x", y="center_y", nbinsx=48, nbinsy=27,
                                    color_continuous_scale=[[0, "#23272E"], [0.25, "#1D4E9E"],
                                                            [0.6, "#FFC72C"], [1, "#FFFFFF"]])
            hm.update_yaxes(autorange="reversed")
            hm.update_layout(height=380, plot_bgcolor="#23272E")
            ui.chart(hm)

        st.subheader("Extracted vehicle dataset")
        st.dataframe(veh, hide_index=True, use_container_width=True)


# ================================================================ DATA MINING & ML
elif page == "Data mining & ML":
    a = need_run()
    if a:
        win, desc, peaks = a["windows"], a["descriptive"], a["peaks"]
        clus, cls, fc = a["clustering"], a["classification"], a["forecast"]
        ui.page_header("Data mining & machine learning",
                       f"{len(win)} time windows of {st.session_state['window_sec']}s each, "
                       "built from the extracted vehicle data")
        t1, t2, t3, t4, t5 = st.tabs(["Features", "Patterns & peaks", "Clustering",
                                      "Classification", "Forecasting"])

        with t1:
            st.markdown("Detections are grouped into **time windows**. Each window becomes one row of "
                        "features, and this table is what the algorithms learn from.")
            st.dataframe(win, hide_index=True, use_container_width=True)
            num = win[["vehicle_count", "new_vehicles", "occupancy_pct", "avg_speed_px_s", "heavy_ratio"]]
            ui.chart(px.imshow(num.corr().round(2), text_auto=True, zmin=-1, zmax=1,
                               color_continuous_scale=[[0, "#E0412F"], [0.5, "#FFFFFF"], [1, "#1D4E9E"]],
                               title="Correlation between features"))

        with t2:
            b = peaks["busiest_window"]
            ui.plates([(f"{b['start_sec']:.1f}s", "busiest window starts"),
                       (int(b["vehicle_count"]), "vehicles in that window"),
                       (len(peaks["peak_windows"]), "peak windows"),
                       (peaks["threshold"], "peak threshold (mean + 1 std)")], quiet_from=2)
            st.markdown(f"A window counts as a **peak** when its vehicle count is above "
                        f"mean + 1 standard deviation: {peaks['mean']} + {peaks['std']} = "
                        f"**{peaks['threshold']}**.")
            st.dataframe(peaks["peak_windows"], hide_index=True, use_container_width=True)
            if desc:
                c1, c2 = st.columns(2)
                c1.markdown("**Vehicle type by colour**")
                c1.dataframe(desc["type_by_color"], use_container_width=True)
                c2.markdown("**Vehicle type by direction**")
                c2.dataframe(desc["type_by_direction"], use_container_width=True)
                st.markdown("**Statistical summary of vehicles**")
                st.dataframe(desc["numeric_summary"], use_container_width=True)

        with t3:
            st.markdown("**K-Means** groups windows with similar vehicle count, road occupancy and speed, "
                        "without any labels. The clusters are then named Low, Medium and High by a "
                        "congestion score: more vehicles, more occupancy and slower movement mean heavier traffic.")
            ui.plates([(clus.method, "method"),
                       (f"{clus.silhouette:.3f}" if clus.silhouette is not None else "n/a",
                        "silhouette score (−1 to 1)"),
                       (len(win), "windows clustered")], quiet_from=1)
            for n in clus.notes:
                st.warning(n)
            st.dataframe(clus.centroids, use_container_width=True)
            l, r = st.columns(2)
            l.plotly_chart(px.scatter(win, x="vehicle_count", y="occupancy_pct", color="traffic_level",
                                      size="avg_speed_px_s", color_discrete_map=LEVEL_COLORS,
                                      title="Clusters (bubble size is speed)"),
                           use_container_width=True, theme=None)
            if not clus.elbow.empty:
                r.plotly_chart(px.line(clus.elbow, x="k", y="inertia", markers=True,
                                       title="Elbow method for choosing k"),
                               use_container_width=True, theme=None)

        with t4:
            if cls is None:
                st.warning("There are too few windows per class for cross-validation. "
                           "Process a longer video or choose a shorter time window.")
            else:
                st.markdown(f"Supervised models learn to assign the traffic level from window features. "
                            f"They are evaluated with **stratified {cls.n_splits}-fold cross-validation** "
                            f"and compared with a baseline that always guesses the most common level.")
                best = cls.metrics.loc[cls.best_model_name]
                base = cls.metrics.loc["Baseline (majority class)"]
                ui.plates([(f"{best['accuracy']:.2f}", f"{cls.best_model_name} accuracy"),
                           (f"{best['macro_f1']:.2f}", f"{cls.best_model_name} macro F1"),
                           (f"{base['accuracy']:.2f}", "baseline accuracy")], quiet_from=2)
                st.dataframe(cls.metrics, use_container_width=True)
                c1, c2 = st.columns(2)
                c1.markdown(f"**Confusion matrix ({cls.best_model_name})**")
                c1.dataframe(cls.confusion, use_container_width=True)
                fi = cls.feature_importance
                c2.plotly_chart(px.bar(x=fi.values, y=fi.index, orientation="h",
                                       title="Random Forest feature importance",
                                       labels={"x": "importance", "y": "feature"})
                                .update_traces(marker_color="#0B6B47")
                                .update_yaxes(autorange="reversed"),
                                use_container_width=True, theme=None)
                with st.expander("Decision Tree rules (explainable model)"):
                    st.code(cls.tree_rules, language="text")
                with st.expander("Classification report"):
                    st.code(cls.report, language="text")
                st.info(cls.notes[0])

        with t5:
            st.markdown("**Short-term forecasting** predicts the next window's vehicle count from the "
                        "previous three windows. The data is split **in time order**, and every model "
                        "must beat the **naive baseline**, which assumes the next window equals the last one.")
            use_hist = st.checkbox("Use all processed runs as historical data", value=False,
                                   help="Combines windows from every run. Works best when runs come from the same camera.")
            if use_hist:
                hist = load_history()
                if "traffic_level" in hist:
                    fc = forecast_next_window(hist, clus.centroids, group="run")
                st.caption(f"Historical windows: {len(hist)} from "
                           f"{hist['run'].nunique() if len(hist) else 0} run(s)")
            if fc is None:
                st.warning("Forecasting needs at least 8 usable windows. "
                           "Use a longer video or a shorter time window.")
            else:
                c1, c2 = st.columns([2, 1], gap="large")
                with c1:
                    ui.plates([(fc.best_model_name.split(" (")[0], "best model (lowest MAE)"),
                               (f"{fc.next_window_count:.1f}" if fc.next_window_count is not None else "–",
                                "vehicles expected next window")])
                with c2:
                    if fc.next_window_level:
                        st.markdown("**Expected traffic level**")
                        ui.traffic_signal({fc.next_window_level: 1.0})
                for n in fc.notes:
                    st.warning(n)
                st.dataframe(fc.metrics, use_container_width=True)
                long = fc.test_frame.melt(id_vars="start_sec", var_name="series", value_name="vehicles")
                ui.chart(px.line(long, x="start_sec", y="vehicles", color="series", markers=True,
                                 title=f"Test period: actual and predicted ({fc.n_test} windows)"))


# ================================================================ REPORTS & DOWNLOADS
elif page == "Reports & downloads":
    a = need_run()
    if a:
        run_dir = Path(st.session_state["run_dir"])
        ui.page_header("Reports & downloads", "Take the extracted datasets and a full PDF report with you.")
        files = [("detections.csv", "One row per vehicle per frame"),
                 ("vehicles.csv", "One row per vehicle: type, colour, direction, speed"),
                 ("windows.csv", "Time-window features and the discovered traffic level"),
                 ("summary.json", "Processing summary and settings"),
                 (a["summary"]["annotated_video"], "Video with boxes, IDs and the count line")]
        for fname, label in files:
            p = run_dir / fname
            if p.exists():
                c1, c2 = st.columns([4, 1])
                size = f"{p.stat().st_size / 1e6:.1f} MB" if p.stat().st_size > 1e6 else f"{p.stat().st_size / 1024:.1f} KB"
                c1.markdown(f"**{fname}**  \n{label}, {size}")
                c2.download_button("Download", p.read_bytes(), file_name=f"{run_dir.name}_{fname}",
                                   key=fname, use_container_width=True)

        st.subheader("PDF report")
        st.write("Summary, charts, clustering, classification and forecasting results, and limitations.")
        if st.button("Create PDF report", type="primary"):
            with st.spinner("Creating the report..."):
                build_pdf_report(a, run_dir / "traffic_report.pdf")
            st.success("PDF report created.")
        pdf_path = run_dir / "traffic_report.pdf"
        if pdf_path.exists():
            st.download_button("Download PDF report", pdf_path.read_bytes(),
                               file_name=f"{run_dir.name}_traffic_report.pdf", mime="application/pdf")
