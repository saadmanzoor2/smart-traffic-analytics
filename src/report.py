"""PDF report generation (fpdf2 + matplotlib)."""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from fpdf import FPDF  # noqa: E402

LEVEL_COLORS = {"Low": "#2e9e5b", "Medium": "#e8a33d", "High": "#d64545"}


def _fig_to_png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _bar_chart(series: pd.Series, title: str, color="#3b6fb6") -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6, 2.8))
    series.plot.bar(ax=ax, color=color)
    ax.set_title(title, fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    ax.spines[["top", "right"]].set_visible(False)
    return _fig_to_png(fig)


def _timeline_chart(windows: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(windows["start_sec"], windows["vehicle_count"], color="#555", lw=1.2, zorder=1)
    for lvl, col in LEVEL_COLORS.items():
        sub = windows[windows["traffic_level"] == lvl]
        ax.scatter(sub["start_sec"], sub["vehicle_count"], color=col, label=lvl, zorder=2, s=28)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("vehicles in window")
    ax.set_title("Traffic over time, coloured by discovered traffic level", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _fig_to_png(fig)


class _PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(90, 90, 90)
        self.cell(0, 8, "AI-Based Smart Traffic Video Analytics & Data Mining System", align="R")
        self.ln(10)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def h1(self, text):
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")

    def h2(self, text):
        self.ln(2)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(40, 70, 140)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)

    def para(self, text, size=10):
        self.set_font("Helvetica", "", size)
        self.multi_cell(0, 5, text.encode("latin-1", "replace").decode("latin-1"))
        self.ln(1)

    def table(self, df: pd.DataFrame, index=True, col_w=None):
        df = df.reset_index() if index else df
        cols = [str(c) for c in df.columns]
        width = col_w or (self.epw / len(cols))
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(230, 236, 246)
        for c in cols:
            self.cell(width, 6, c[:22], border=1, fill=True, align="C")
        self.ln()
        self.set_font("Helvetica", "", 9)
        for _, row in df.iterrows():
            for v in row:
                txt = f"{v:.3f}" if isinstance(v, float) else str(v)
                self.cell(width, 6, txt[:22], border=1, align="C")
            self.ln()
        self.ln(2)


def build_pdf_report(analysis: dict, out_path: str | Path) -> Path:
    s = analysis["summary"]
    veh, windows = analysis["vehicles"], analysis["windows"]
    desc, peaks = analysis["descriptive"], analysis["peaks"]
    clus, cls, fc = analysis["clustering"], analysis["classification"], analysis["forecast"]

    pdf = _PDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    pdf.h1("Traffic Analysis Report")
    pdf.para(f"Video: {s['video_name']}   |   Generated: {s['created']}")

    pdf.h2("1. Video & processing summary")
    v = s["video"]
    info = pd.DataFrame({
        "metric": ["Duration (s)", "FPS", "Original resolution", "Processed frames",
                   "Processing speed (frames/s)", "Unique vehicles", "Line crossings",
                   "Total detections (rows)"],
        "value": [v["duration_sec"], v["fps"], f"{v['width']}x{v['height']}", s["processed_frames"],
                  s["processing_fps"], s["unique_vehicles"], s["line_crossings"], s["total_detections"]],
    })
    pdf.table(info, index=False)

    if desc:
        pdf.h2("2. Vehicle distribution (descriptive mining)")
        pdf.image(_bar_chart(desc["type_distribution"], "Vehicles by type"), w=150)
        pdf.image(_bar_chart(desc["color_distribution"], "Vehicles by colour (approximate)", "#8a5cb8"), w=150)
        pdf.table(desc["direction_distribution"].rename("vehicles").to_frame())

    pdf.add_page()
    pdf.h2("3. Traffic density over time & peak periods")
    pdf.image(_timeline_chart(windows), w=175)
    pdf.para(f"Peak threshold (mean + 1 std of vehicles per window): {peaks['threshold']}. "
             f"{len(peaks['peak_windows'])} peak window(s) found. Busiest window starts at "
             f"{peaks['busiest_window']['start_sec']:.1f}s with "
             f"{int(peaks['busiest_window']['vehicle_count'])} vehicles.")

    pdf.h2("4. K-Means clustering of traffic states")
    sil = f"{clus.silhouette:.3f}" if clus.silhouette is not None else "n/a"
    pdf.para(f"Method: {clus.method}. Silhouette score: {sil} (range -1..1, higher = better separated). "
             "Cluster centres (mean values per traffic level):")
    pdf.table(clus.centroids)
    pdf.table(windows["traffic_level"].value_counts().rename("windows").to_frame())

    if cls is not None:
        pdf.h2("5. Traffic level classification")
        pdf.para(f"Stratified {cls.n_splits}-fold cross-validation. Best model: {cls.best_model_name}.")
        pdf.table(cls.metrics)
        pdf.table(cls.confusion)
        pdf.para(cls.notes[0], size=9)

    if fc is not None:
        pdf.add_page()
        pdf.h2("6. Short-term forecasting (next window vehicle count)")
        pdf.para(f"Time-ordered split: {fc.n_train} training rows, {fc.n_test} test rows. "
                 f"Best model by MAE: {fc.best_model_name}.")
        pdf.table(fc.metrics)
        if fc.next_window_count is not None:
            pdf.para(f"Forecast for the next window: {fc.next_window_count:.1f} vehicles "
                     f"-> expected level: {fc.next_window_level}.")
        for n in fc.notes:
            pdf.para("Note: " + n, size=9)

    pdf.h2("7. Limitations")
    pdf.para("- Detection uses a COCO-pretrained YOLOv8n; small/distant or occluded vehicles may be missed.\n"
             "- Colour is a HSV heuristic and is affected by lighting and shadows.\n"
             "- Speed is in pixels/second (no camera calibration), so it is comparable only within one camera.\n"
             "- Traffic levels are discovered relative to the analysed footage, not to a city-wide standard.\n"
             "- Forecasts need many hours of footage from the same camera to be reliable.")

    out_path = Path(out_path)
    pdf.output(str(out_path))
    return out_path
