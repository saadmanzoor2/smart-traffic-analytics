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

from src import config
from src.data_mining import forecast_next_window, load_history, run_full_analysis
from src.report import LEVEL_COLORS, build_pdf_report
from src.video_utils import InvalidVideoError, extract_frames, get_video_info, validate_extension

config.ensure_dirs()
st.set_page_config(page_title="Smart Traffic Analytics", page_icon="🚦", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetric"] {background: rgba(59,111,182,0.08); border-radius: 10px;
    padding: 10px 14px; border: 1px solid rgba(59,111,182,0.18);}
.level-badge {display:inline-block; padding:4px 14px; border-radius:16px; color:white; font-weight:600;}
</style>
""", unsafe_allow_html=True)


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


def level_badge(level: str) -> str:
    return f'<span class="level-badge" style="background:{LEVEL_COLORS.get(level, "#777")}">{level}</span>'


def need_run() -> dict | None:
    a = current_analysis()
    if a is None:
        st.info("No video analysed yet. Go to **Upload & Process** first, "
                "or pick a previous run in the sidebar.")
    return a


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🚦 Smart Traffic Analytics")
PAGES = ["🏠 Home", "📤 Upload & Process", "📊 Analytics Dashboard",
         "🧠 Data Mining & ML", "📥 Reports & Downloads"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

runs = list_runs()
if runs:
    names = [r.name for r in runs]
    cur = Path(st.session_state["run_dir"]).name if st.session_state.get("run_dir") else names[0]
    choice = st.sidebar.selectbox("Active analysis run", names,
                                  index=names.index(cur) if cur in names else 0)
    st.session_state["run_dir"] = str(config.RUNS_DIR / choice)
st.session_state["window_sec"] = st.sidebar.select_slider(
    "Time window for mining (seconds)", options=[0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
    value=st.session_state.get("window_sec", config.DEFAULT_WINDOW_SECONDS),
    help="Detections are grouped into windows of this length before mining.")
st.sidebar.caption("Detection: YOLOv8n · Tracking: ByteTrack · ML: scikit-learn")


# ================================================================ HOME
if page == PAGES[0]:
    st.title("AI-Based Smart Traffic Video Analytics & Data Mining System")
    st.markdown("Upload a traffic video and the system turns raw pixels into a structured "
                "dataset, then mines it for traffic patterns, density levels and short-term forecasts.")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("#### 1 · Detect\nYOLOv8 finds cars, motorcycles, buses and trucks in every frame.")
    c2.markdown("#### 2 · Track\nByteTrack gives each vehicle a unique ID so it is counted once.")
    c3.markdown("#### 3 · Extract\nType, colour, time, position, speed and direction → CSV dataset.")
    c4.markdown("#### 4 · Mine\nEDA, peak detection, K-Means, classification and forecasting.")
    st.divider()
    st.subheader("Pipeline")
    st.code("Video → Frames (OpenCV) → YOLOv8 detection → ByteTrack IDs → Colour/Direction\n"
            "      → detections.csv / vehicles.csv → time windows → K-Means levels\n"
            "      → Decision Tree / Random Forest → next-window forecast → dashboard + PDF", language="text")
    st.subheader("Processed runs")
    if runs:
        rows = []
        for r in runs:
            s = json.loads((r / "summary.json").read_text())
            rows.append({"run": r.name, "video": s["video_name"], "duration_s": s["video"]["duration_sec"],
                         "vehicles": s["unique_vehicles"], "created": s["created"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("No runs yet. Start with **Upload & Process**.")


# ================================================================ UPLOAD & PROCESS
elif page == PAGES[1]:
    st.title("📤 Upload & Process Video")
    samples = sorted(p for p in config.SAMPLE_VIDEO_DIR.glob("*") if p.suffix.lower() in config.ALLOWED_EXTENSIONS)
    src_mode = st.radio("Video source", ["Upload a video", "Use a sample video"], horizontal=True,
                        index=1 if samples else 0)
    video_path: Path | None = None

    if src_mode == "Upload a video":
        up = st.file_uploader("Traffic video (mp4, avi, mov, mkv)", type=[e[1:] for e in config.ALLOWED_EXTENSIONS])
        if up is not None:
            try:
                validate_extension(up.name)
                if up.size > config.MAX_UPLOAD_MB * 1024 * 1024:
                    raise InvalidVideoError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
                safe = re.sub(r"[^A-Za-z0-9._-]", "_", up.name)
                video_path = config.UPLOAD_DIR / safe
                video_path.write_bytes(up.getbuffer())
                get_video_info(video_path)            # validates it is a real, readable video
            except InvalidVideoError as e:
                st.error(f"Invalid video: {e}")
                video_path = None
    else:
        if samples:
            names = [p.name for p in samples]
            default = names.index("vehicles.mp4") if "vehicles.mp4" in names else 0
            pick = st.selectbox("Sample video", names, index=default)
            video_path = config.SAMPLE_VIDEO_DIR / pick
        else:
            st.warning("No sample videos found. Run `python scripts/download_samples.py`.")

    if video_path:
        info = get_video_info(video_path)
        m = st.columns(3)
        m[0].metric("Duration", f"{info.duration_sec:.1f} s")
        m[1].metric("FPS", f"{info.fps:.1f}")
        m[2].metric("Frames", f"{info.frame_count:,}")
        st.caption(f"Resolution: **{info.width}×{info.height}** · File size: "
                   f"**{video_path.stat().st_size / 1e6:.1f} MB** · Each second = {info.fps:.0f} images (frames)")

        if st.toggle("🎞️ Show extracted frames (OpenCV)"):
            every = st.slider("One frame every N seconds", 0.5, 10.0,
                              float(max(1.0, round(info.duration_sec / 8, 1))))
            frames = cached_frames(str(video_path), every)
            cols = st.columns(4)
            for i, (fn, ts, img) in enumerate(frames):
                cols[i % 4].image(img, caption=f"frame {fn} · {ts}s", use_container_width=True)

        st.subheader("Processing settings")
        s1, s2, s3 = st.columns(3)
        conf = s1.slider("Detection confidence threshold", 0.10, 0.90, config.DEFAULT_CONFIDENCE, 0.05,
                         help="Detections below this YOLO confidence are ignored.")
        stride = s2.selectbox("Process every Nth frame", [1, 2, 3, 4], index=0,
                              help="2 = twice as fast, slightly less accurate tracking.")
        limit = s3.number_input("Max seconds to process (0 = whole video)", 0, 3600, 0)
        est = info.frame_count / stride / 6 if not limit else min(info.frame_count, limit * info.fps) / stride / 6
        st.caption(f"Estimated time on a laptop CPU: ~{max(1, int(est))} s")

        if st.button("🚀 Process video", type="primary"):
            run_name = f"{time.strftime('%Y%m%d-%H%M%S')}_{video_path.stem[:30]}"
            run_dir = config.RUNS_DIR / run_name
            bar = st.progress(0.0, text="Loading YOLO model...")
            from src.detector import process_video
            try:
                summary = process_video(video_path, run_dir, confidence=conf, frame_stride=stride,
                                        max_seconds=limit or None,
                                        progress=lambda p, msg: bar.progress(p, text=msg))
            except Exception as e:  # show the error instead of crashing the app
                st.error(f"Processing failed: {e}")
                st.stop()
            st.session_state["run_dir"] = str(run_dir)
            bar.progress(1.0, text="Done")
            st.success(f"Processed {summary['processed_frames']} frames in {summary['processing_seconds']} s · "
                       f"{summary['unique_vehicles']} unique vehicles · {summary['line_crossings']} line crossings")
            st.video(str(run_dir / summary["annotated_video"]))
            st.info("Open **Analytics Dashboard** and **Data Mining & ML** in the sidebar to explore the results.")


# ================================================================ DASHBOARD
elif page == PAGES[2]:
    st.title("📊 Analytics Dashboard")
    a = need_run()
    if a:
        s, veh, det, win = a["summary"], a["vehicles"], a["detections"], a["windows"]
        st.caption(f"Video: **{s['video_name']}** · processed {s['created']} · "
                   f"confidence ≥ {s['settings']['confidence']}")
        m = st.columns(3)
        m[0].metric("Unique vehicles", s["unique_vehicles"])
        m[1].metric("Crossed count line", s["line_crossings"])
        m[2].metric("Detections (rows)", f"{s['total_detections']:,}")
        m = st.columns(3)
        m[0].metric("Avg confidence", f"{veh['avg_confidence'].mean():.2f}" if len(veh) else "–")
        m[1].metric("Peak vehicles / window", int(win["vehicle_count"].max()))
        m[2].metric("Processing speed", f"{s['processing_fps']} fps")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Processed video")
            vid = Path(st.session_state["run_dir"]) / s["annotated_video"]
            if vid.exists():
                st.video(str(vid))
        with right:
            st.subheader("Vehicle types")
            if len(veh):
                tc = veh["vehicle_type"].value_counts().reset_index()
                st.plotly_chart(px.pie(tc, names="vehicle_type", values="count", hole=0.45),
                                use_container_width=True)

        st.subheader("Traffic over time")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=win["start_sec"], y=win["vehicle_count"], mode="lines",
                                 line=dict(color="#888"), name="vehicles"))
        for lvl, col in LEVEL_COLORS.items():
            sub = win[win["traffic_level"] == lvl]
            fig.add_trace(go.Scatter(x=sub["start_sec"], y=sub["vehicle_count"], mode="markers",
                                     marker=dict(color=col, size=10), name=lvl))
        fig.add_hline(y=a["peaks"]["threshold"], line_dash="dot", annotation_text="peak threshold")
        fig.update_layout(xaxis_title="time (s)", yaxis_title="vehicles in window", height=340,
                          margin=dict(t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        if len(veh):
            cc = veh["color"].value_counts().reset_index()
            c1.plotly_chart(px.bar(cc, x="color", y="count", title="Colours (approximate)",
                                   color="color", color_discrete_map={
                                       "white": "#ddd", "black": "#222", "gray": "#888", "red": "#d33",
                                       "blue": "#36c", "green": "#3a3", "yellow": "#ec3", "orange": "#e83",
                                       "unknown": "#777"}).update_layout(showlegend=False),
                            use_container_width=True)
            dc = veh["direction"].value_counts().reset_index()
            c2.plotly_chart(px.bar(dc, x="direction", y="count", title="Movement direction"),
                            use_container_width=True)
        c3.plotly_chart(px.area(win, x="start_sec", y="occupancy_pct", title="Road occupancy (% of frame)"),
                        use_container_width=True)

        st.subheader("Vehicle positions (heat-map of centres)")
        if len(det):
            hm = px.density_heatmap(det, x="center_x", y="center_y", nbinsx=40, nbinsy=25,
                                    color_continuous_scale="Inferno")
            hm.update_yaxes(autorange="reversed")
            hm.update_layout(height=360, margin=dict(t=10), plot_bgcolor="black")
            st.plotly_chart(hm, use_container_width=True, theme=None)   # keep our colour scale

        st.subheader("Extracted vehicle dataset")
        st.dataframe(veh, hide_index=True, use_container_width=True)


# ================================================================ DATA MINING & ML
elif page == PAGES[3]:
    st.title("🧠 Data Mining & Machine Learning")
    a = need_run()
    if a:
        win, desc, peaks = a["windows"], a["descriptive"], a["peaks"]
        clus, cls, fc = a["clustering"], a["classification"], a["forecast"]
        t1, t2, t3, t4, t5 = st.tabs(["1 · Feature engineering", "2 · Patterns & peaks",
                                      "3 · Clustering (K-Means)", "4 · Classification", "5 · Forecasting"])

        with t1:
            st.markdown("Frame-level detections are **aggregated into time windows**. Each window becomes "
                        "one row of features: this is the dataset the algorithms learn from.")
            st.dataframe(win, hide_index=True, use_container_width=True)
            st.markdown("**Correlation between features**")
            num = win[["vehicle_count", "new_vehicles", "occupancy_pct", "avg_speed_px_s", "heavy_ratio"]]
            st.plotly_chart(px.imshow(num.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r",
                                      zmin=-1, zmax=1), use_container_width=True)

        with t2:
            if desc:
                c1, c2 = st.columns(2)
                c1.markdown("**Vehicle type × colour**")
                c1.dataframe(desc["type_by_color"], use_container_width=True)
                c2.markdown("**Vehicle type × direction**")
                c2.dataframe(desc["type_by_direction"], use_container_width=True)
                st.markdown("**Statistical summary of vehicles**")
                st.dataframe(desc["numeric_summary"], use_container_width=True)
            st.markdown(f"**Peak detection:** a window is a peak when its vehicle count is above "
                        f"mean + 1·std = {peaks['mean']} + {peaks['std']} = **{peaks['threshold']}**.")
            b = peaks["busiest_window"]
            st.success(f"Busiest period starts at **{b['start_sec']:.1f}s** with "
                       f"**{int(b['vehicle_count'])}** vehicles. Peak windows: {len(peaks['peak_windows'])}.")
            st.dataframe(peaks["peak_windows"], hide_index=True, use_container_width=True)

        with t3:
            st.markdown("**K-Means** groups windows with similar *vehicle count, road occupancy and speed* "
                        "without any labels (unsupervised). Clusters are then named Low / Medium / High by "
                        "a congestion score (more vehicles + more occupancy + slower = heavier).")
            c1, c2, c3 = st.columns(3)
            c1.metric("Method", clus.method)
            c2.metric("Silhouette score", f"{clus.silhouette:.3f}" if clus.silhouette is not None else "n/a",
                      help="-1..1, higher means better separated clusters")
            c3.metric("Windows", len(win))
            for n in clus.notes:
                st.warning(n)
            st.dataframe(clus.centroids, use_container_width=True)
            l, r = st.columns(2)
            l.plotly_chart(px.scatter(win, x="vehicle_count", y="occupancy_pct", color="traffic_level",
                                      size="avg_speed_px_s", color_discrete_map=LEVEL_COLORS,
                                      title="Clusters (bubble size = speed)"), use_container_width=True)
            if not clus.elbow.empty:
                r.plotly_chart(px.line(clus.elbow, x="k", y="inertia", markers=True,
                                       title="Elbow method (choosing k)"), use_container_width=True)

        with t4:
            if cls is None:
                st.warning("Not enough windows per class to run cross-validation. Process a longer video.")
            else:
                st.markdown(f"Supervised models learn to assign the traffic level from window features. "
                            f"Evaluated with **stratified {cls.n_splits}-fold cross-validation** and compared "
                            f"against a majority-class baseline.")
                st.dataframe(cls.metrics, use_container_width=True)
                c1, c2 = st.columns(2)
                c1.markdown(f"**Confusion matrix ({cls.best_model_name})**")
                c1.dataframe(cls.confusion, use_container_width=True)
                fi = cls.feature_importance
                c2.plotly_chart(px.bar(x=fi.values, y=fi.index, orientation="h",
                                       title="Random Forest feature importance",
                                       labels={"x": "importance", "y": "feature"}),
                                use_container_width=True)
                with st.expander("Decision Tree rules (explainable model)"):
                    st.code(cls.tree_rules, language="text")
                with st.expander("Classification report"):
                    st.code(cls.report, language="text")
                st.info(cls.notes[0])

        with t5:
            st.markdown("**Short-term forecasting:** predict the next window's vehicle count from the previous "
                        "3 windows (lag features). Data is split **in time order** (no shuffling) and every "
                        "model must beat the **naive baseline** (next = last value).")
            use_hist = st.checkbox("Use all processed runs as historical data", value=False,
                                   help="Combines windows.csv from every run. Best when runs come from the same camera.")
            if use_hist:
                hist = load_history()
                if "traffic_level" in hist:
                    fc = forecast_next_window(hist, clus.centroids, group="run")
                st.caption(f"Historical windows: {len(hist)} from {hist['run'].nunique() if len(hist) else 0} run(s)")
            if fc is None:
                st.warning("Need at least 8 usable windows for forecasting. Use a longer video or smaller window.")
            else:
                for n in fc.notes:
                    st.warning(n)
                c1, c2, c3 = st.columns(3)
                c1.metric("Best model (lowest MAE)", fc.best_model_name.split(" (")[0])
                c2.metric("Next window (vehicles)", f"{fc.next_window_count:.1f}"
                          if fc.next_window_count is not None else "–")
                if fc.next_window_level:
                    c3.markdown("Expected traffic level<br>" + level_badge(fc.next_window_level),
                                unsafe_allow_html=True)
                st.dataframe(fc.metrics, use_container_width=True)
                long = fc.test_frame.melt(id_vars="start_sec", var_name="series", value_name="vehicles")
                st.plotly_chart(px.line(long, x="start_sec", y="vehicles", color="series", markers=True,
                                        title=f"Test period: actual vs predicted ({fc.n_test} windows)"),
                                use_container_width=True)


# ================================================================ REPORTS & DOWNLOADS
elif page == PAGES[4]:
    st.title("📥 Reports & Downloads")
    a = need_run()
    if a:
        run_dir = Path(st.session_state["run_dir"])
        st.markdown("Download the structured datasets extracted from the video, or a full PDF report.")
        files = [("detections.csv", "Frame-level detections (one row per vehicle per frame)"),
                 ("vehicles.csv", "Per-vehicle summary (type, colour, direction, speed...)"),
                 ("windows.csv", "Time-window features + discovered traffic level"),
                 ("summary.json", "Processing summary and settings")]
        for fname, label in files:
            p = run_dir / fname
            if p.exists():
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{fname}** — {label} · {p.stat().st_size / 1024:.1f} KB")
                c2.download_button("Download", p.read_bytes(), file_name=f"{run_dir.name}_{fname}",
                                   key=fname, use_container_width=True)
        vid = run_dir / a["summary"]["annotated_video"]
        if vid.exists():
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"**{vid.name}** — annotated video with boxes and IDs · {vid.stat().st_size / 1e6:.1f} MB")
            c2.download_button("Download", vid.read_bytes(), file_name=f"{run_dir.name}_{vid.name}",
                               key="video", use_container_width=True)

        st.divider()
        if st.button("📄 Generate PDF report", type="primary"):
            with st.spinner("Building report..."):
                pdf_path = build_pdf_report(a, run_dir / "traffic_report.pdf")
            st.success("Report ready.")
        pdf_path = run_dir / "traffic_report.pdf"
        if pdf_path.exists():
            st.download_button("⬇️ Download PDF report", pdf_path.read_bytes(),
                               file_name=f"{run_dir.name}_traffic_report.pdf", mime="application/pdf")
